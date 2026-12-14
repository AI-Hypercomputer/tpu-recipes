r"""Versioned Harbor dataset snapshots, e.g. in GCS.

A snapshot is a directory (a local path or any fsspec URL such as
`gs://BUCKET/datasets/harbor/swebench-verified/1.0`) with one Harbor task
directory per task and a `STAGING_MANIFEST.json` at its root:

    {"format": 1,
     "dataset_digest": "<sha256>",
     "tasks": {"<task dir name>": "<Harbor content hash>", ...}}

Each task's hash is Harbor's `Packager.compute_content_hash` over the files
Harbor packages for the task. The dataset digest is the sha256 of the sorted
`"<task>\\0<hash>\\n"` lines, so one
value names the exact task set a run used.

Snapshots are written once: `stage` refuses a destination that already has a
manifest, and writes the manifest last, so a partial upload is never a valid
snapshot. `fetch` copies tasks to a local directory and fails unless every
copied task has the hash in the manifest. Runs then never read tasks from
Harbor's public registry or from a workstation.

Usage:
  python -m harbor_env.harbor.datasets stage SRC_DIR DEST [--job-config Y]
  python -m harbor_env.harbor.datasets fetch SRC DEST_DIR [--task-list F]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import concurrent.futures
import hashlib
import json
import logging
import pathlib
import posixpath
import sys
from typing import Any

from harbor.publisher.packager import Packager
from harbor_env.harbor import prewarm

_LOG = logging.getLogger(__name__)

MANIFEST_FILE = "STAGING_MANIFEST.json"
_FORMAT = 1
_DEFAULT_FETCH_WORKERS = 16


class SnapshotError(RuntimeError):
  """A snapshot is missing, incomplete, or does not match its manifest."""


def content_hash(task_dir: pathlib.Path) -> str:
  """Harbor's content hash of a task directory."""
  return Packager.compute_content_hash(task_dir)[0]


def dataset_digest(tasks: Mapping[str, str]) -> str:
  r"""sha256 over the sorted `<task>\0<hash>\n` lines."""
  lines = "".join(f"{name}\0{tasks[name]}\n" for name in sorted(tasks))
  return hashlib.sha256(lines.encode()).hexdigest()


def _fs(uri: str) -> tuple[Any, str]:
  import fsspec  # pylint: disable=g-import-not-at-top

  return fsspec.core.url_to_fs(uri)


def stage(task_dirs: Sequence[pathlib.Path], dest: str) -> dict[str, Any]:
  """Uploads `task_dirs` to `dest` and writes the manifest last.

  Only the files Harbor hashes are uploaded, so `fetch` recomputes the same
  hashes.

  Args:
    task_dirs: Harbor task directories; their names become the task names.
    dest: Snapshot directory (path or fsspec URL); must not have a manifest.

  Returns:
    The manifest.

  Raises:
    SnapshotError: `dest` already has a manifest, or two tasks share a name.
  """
  fs, root = _fs(dest)
  manifest_path = posixpath.join(root, MANIFEST_FILE)
  if fs.exists(manifest_path):
    raise SnapshotError(
        f"{dest} already has {MANIFEST_FILE}; snapshots are"
        " written once, use a new version"
    )
  tasks: dict[str, str] = {}
  for task_dir in task_dirs:
    task_dir = pathlib.Path(task_dir).resolve()
    if task_dir.name in tasks:
      raise SnapshotError(f"two tasks named {task_dir.name!r}")
    digest, files = Packager.compute_content_hash(task_dir)
    for f in files:
      remote = posixpath.join(
          root, task_dir.name, f.relative_to(task_dir).as_posix()
      )
      fs.makedirs(posixpath.dirname(remote), exist_ok=True)
      fs.put_file(str(f), remote)
    tasks[task_dir.name] = digest
    _LOG.info("staged %s (%s)", task_dir.name, digest[:12])
  manifest = {
      "format": _FORMAT,
      "dataset_digest": dataset_digest(tasks),
      "tasks": dict(sorted(tasks.items())),
  }
  with fs.open(manifest_path, "w") as out:
    json.dump(manifest, out, indent=1)
  return manifest


def load_manifest(src: str) -> dict[str, Any]:
  """Reads and checks a snapshot's manifest."""
  fs, root = _fs(src)
  path = posixpath.join(root, MANIFEST_FILE)
  if not fs.exists(path):
    raise SnapshotError(
        f"{src} has no {MANIFEST_FILE} (not a snapshot, or"
        " its upload did not finish)"
    )
  with fs.open(path, "r") as f:
    manifest = json.load(f)
  if manifest.get("format") != _FORMAT:
    raise SnapshotError(
        f"{src}: unknown manifest format {manifest.get('format')}"
    )
  if dataset_digest(manifest["tasks"]) != manifest["dataset_digest"]:
    raise SnapshotError(f"{src}: dataset_digest does not match its tasks")
  return manifest


def _fetch_task(
    fs: Any,
    root: str,
    dest_dir: pathlib.Path,
    name: str,
    expected_hash: str,
) -> None:
  """Copies one task from `fs` under `dest_dir` and checks its content hash."""
  local = dest_dir / name
  fs.get(posixpath.join(root, name), str(local), recursive=True)
  got = content_hash(local)
  if got != expected_hash:
    raise SnapshotError(
        f"{name}: content hash {got[:12]} != manifest {expected_hash[:12]}"
    )


def fetch(
    src: str,
    dest_dir: pathlib.Path,
    task_names: Iterable[str] | None = None,
    max_workers: int = _DEFAULT_FETCH_WORKERS,
) -> dict[str, Any]:
  """Copies tasks from a snapshot to `dest_dir` and checks their hashes.

  Args:
    src: Snapshot directory (path or fsspec URL).
    dest_dir: Local directory; gets one subdirectory per task.
    task_names: Tasks to copy; None copies all of them.
    max_workers: Maximum concurrent task downloads (must be >= 1).

  Returns:
    The manifest, with `tasks` narrowed to the copied tasks.

  Raises:
    ValueError: `max_workers` is less than 1.
    SnapshotError: A task is not in the snapshot, a task name is invalid or
      duplicated, a destination directory already exists, or a copied task's
      hash differs from the manifest.
  """
  if max_workers < 1:
    raise ValueError(f"max_workers must be >= 1, got {max_workers}")
  manifest = load_manifest(src)
  names = sorted(manifest["tasks"]) if task_names is None else list(task_names)
  missing = [n for n in names if n not in manifest["tasks"]]
  if missing:
    raise SnapshotError(f"{src} has no tasks {missing[:5]} ({len(missing)})")
  dest_dir = pathlib.Path(dest_dir)
  seen: set[str] = set()
  for name in names:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
      raise SnapshotError(f"invalid task name {name!r}")
    if name in seen:
      raise SnapshotError(f"duplicate task name {name!r}")
    seen.add(name)
    local = dest_dir / name
    if local.exists():
      raise SnapshotError(f"{local} already exists")
  fs, root = _fs(src)
  dest_dir.mkdir(parents=True, exist_ok=True)
  if max_workers == 1 or len(names) <= 1:
    for name in names:
      _fetch_task(fs, root, dest_dir, name, manifest["tasks"][name])
  else:
    workers = min(max_workers, len(names))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
      futures = [
          pool.submit(
              _fetch_task, fs, root, dest_dir, name, manifest["tasks"][name]
          )
          for name in names
      ]
      try:
        for future in concurrent.futures.as_completed(futures):
          future.result()
      except BaseException:
        for future in futures:
          future.cancel()
        raise
  _LOG.info(
      "fetched %d tasks from %s (dataset %s)",
      len(names),
      src,
      manifest["dataset_digest"][:12],
  )
  return {**manifest, "tasks": {n: manifest["tasks"][n] for n in names}}


def read_task_list(path: pathlib.Path) -> list[str]:
  """Task names from a file: one per line, or JSONL rows with `instance_id`."""
  names = []
  for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
      continue
    names.append(
        json.loads(line)["instance_id"] if line.startswith("{") else line
    )
  return names


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
  """Parses the CLI arguments."""
  p = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.datasets",
      description="Stage or fetch a versioned Harbor dataset snapshot.",
  )
  sub = p.add_subparsers(dest="command", required=True)
  s = sub.add_parser("stage", help="Upload task directories as a snapshot.")
  s.add_argument("src", help="A task directory or a directory of tasks.")
  s.add_argument("dest", help="New snapshot directory (path or URL).")
  s.add_argument(
      "--job-config",
      help="Harbor JobConfig whose task_names select the tasks to stage.",
  )
  f = sub.add_parser("fetch", help="Copy a snapshot's tasks and check them.")
  f.add_argument("src", help="Snapshot directory (path or URL).")
  f.add_argument("dest", help="Local directory to copy the tasks into.")
  f.add_argument(
      "--task-list",
      help=(
          "File with the tasks to copy (one per line, or JSONL rows with"
          " instance_id); default: all."
      ),
  )
  return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the CLI; returns the process exit code."""
  logging.basicConfig(level=logging.INFO)
  args = _parse_args(sys.argv[1:] if argv is None else argv)
  if args.command == "stage":
    task_dirs = prewarm.discover_task_dirs([args.src])
    if args.job_config:
      task_dirs = prewarm.select_by_job_config(task_dirs, args.job_config)
    manifest = stage(task_dirs, args.dest)
  else:
    names = read_task_list(args.task_list) if args.task_list else None
    manifest = fetch(args.src, pathlib.Path(args.dest), names)
  print(
      json.dumps({
          "dataset_digest": manifest["dataset_digest"],
          "tasks": len(manifest["tasks"]),
      })
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
