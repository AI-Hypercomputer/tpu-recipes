"""Tests for harbor_env.harbor.datasets.

Snapshots live on fsspec's in-memory filesystem: google3's fsspec sends local
paths through google3 file APIs, which need InitGoogle.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from unittest import mock
import uuid

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
import fsspec
from harbor.publisher.packager import Packager
from harbor_env.harbor import datasets

# pylint: enable=g-import-not-at-top


def _write_task(
    root: pathlib.Path, name: str, answer: str = "1"
) -> pathlib.Path:
  """Writes a minimal Harbor task directory and returns it."""
  task = root / name
  (task / "environment").mkdir(parents=True)
  (task / "tests").mkdir()
  (task / "solution").mkdir()
  (task / "task.toml").write_text('schema_version = "1.4"\n')
  (task / "instruction.md").write_text(f"Write {answer}.\n")
  (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
  (task / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
  (task / "solution" / "solve.sh").write_text(f"echo {answer}\n")
  return task


class DatasetsTest(unittest.TestCase):
  """Stage / fetch against an in-memory snapshot store."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.src = self.tmp / "src"
    self.tasks = [_write_task(self.src, n, n) for n in ("b-task", "a-task")]
    self.mem = fsspec.filesystem("memory")
    self.root = f"/bucket-{uuid.uuid4().hex}/ds/1.0"
    self.snapshot = f"memory://{self.root}"
    self.addCleanup(self.mem.rm, self.root.rsplit("/", 2)[0], recursive=True)

  def test_stage_then_fetch_round_trips_with_harbor_hashes(self):
    """Hashes are Harbor's; fetched files equal the source files."""
    manifest = datasets.stage(self.tasks, self.snapshot)
    self.assertEqual(list(manifest["tasks"]), ["a-task", "b-task"])
    for task in self.tasks:
      self.assertEqual(
          manifest["tasks"][task.name],
          Packager.compute_content_hash(task)[0],
      )
    self.assertEqual(
        manifest["dataset_digest"], datasets.dataset_digest(manifest["tasks"])
    )
    got = datasets.fetch(self.snapshot, self.tmp / "out")
    self.assertEqual(got, manifest)
    for task in self.tasks:
      self.assertEqual(
          (self.tmp / "out" / task.name / "solution" / "solve.sh").read_text(),
          (task / "solution" / "solve.sh").read_text(),
      )

  def test_snapshots_are_written_once(self):
    datasets.stage(self.tasks, self.snapshot)
    with self.assertRaisesRegex(datasets.SnapshotError, "written once"):
      datasets.stage(self.tasks, self.snapshot)

  def test_upload_without_manifest_is_not_a_snapshot(self):
    datasets.stage(self.tasks, self.snapshot)
    self.mem.rm(f"{self.root}/{datasets.MANIFEST_FILE}")
    with self.assertRaisesRegex(datasets.SnapshotError, "did not finish"):
      datasets.fetch(self.snapshot, self.tmp / "out")

  def test_changed_task_file_fails_the_fetch(self):
    datasets.stage(self.tasks, self.snapshot)
    self.mem.pipe(f"{self.root}/a-task/tests/test.sh", b"#!/bin/bash\nexit 1\n")
    with self.assertRaisesRegex(datasets.SnapshotError, "a-task: content hash"):
      datasets.fetch(self.snapshot, self.tmp / "out")

  def test_edited_manifest_fails_its_digest(self):
    datasets.stage(self.tasks, self.snapshot)
    path = f"{self.root}/{datasets.MANIFEST_FILE}"
    manifest = json.loads(self.mem.cat(path))
    manifest["tasks"]["a-task"] = "0" * 64
    self.mem.pipe(path, json.dumps(manifest).encode())
    with self.assertRaisesRegex(datasets.SnapshotError, "dataset_digest"):
      datasets.fetch(self.snapshot, self.tmp / "out")

  def test_fetch_a_subset_and_unknown_tasks(self):
    datasets.stage(self.tasks, self.snapshot)
    task_list = self.tmp / "dataset.jsonl"
    task_list.write_text('{"instance_id": "b-task", "env_config": {}}\n\n')
    names = datasets.read_task_list(task_list)
    self.assertEqual(names, ["b-task"])
    got = datasets.fetch(self.snapshot, self.tmp / "out", names)
    self.assertEqual(list(got["tasks"]), ["b-task"])
    self.assertFalse((self.tmp / "out" / "a-task").exists())
    with self.assertRaisesRegex(datasets.SnapshotError, "no tasks"):
      datasets.fetch(self.snapshot, self.tmp / "other", ["nope"])

  def test_cli_stage_and_fetch(self):
    """The CLI stages a directory of tasks and fetches a listed subset."""
    plain = self.tmp / "tasks.txt"
    plain.write_text("a-task\n")
    self.assertEqual(datasets.main(["stage", str(self.src), self.snapshot]), 0)
    self.assertEqual(
        datasets.main([
            "fetch",
            self.snapshot,
            str(self.tmp / "o"),
            "--task-list",
            str(plain),
        ]),
        0,
    )
    self.assertTrue((self.tmp / "o" / "a-task" / "task.toml").exists())

  def test_parallel_fetch_downloads_many_tasks_concurrently(self):
    """Multiple tasks download concurrently with `max_workers > 1`."""
    many_src = self.tmp / "many_src"
    many_tasks = [
        _write_task(many_src, f"task-{i:02d}", str(i)) for i in range(24)
    ]
    manifest = datasets.stage(many_tasks, self.snapshot)

    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    entered = 0
    real_get = self.mem.get

    def tracking_get(rpath, lpath, **kwargs):
      nonlocal entered
      should_wait = False
      with lock:
        if entered < 2:
          entered += 1
          should_wait = True
      if should_wait:
        barrier.wait()
      return real_get(rpath, lpath, **kwargs)

    out_dir = self.tmp / "many_out"
    with mock.patch.object(self.mem, "get", side_effect=tracking_get):
      got = datasets.fetch(self.snapshot, out_dir, max_workers=8)
    self.assertEqual(got, manifest)
    self.assertEqual(entered, 2)
    for task in many_tasks:
      self.assertEqual(
          (out_dir / task.name / "solution" / "solve.sh").read_text(),
          (task / "solution" / "solve.sh").read_text(),
      )

  def test_parallel_fetch_propagates_hash_mismatch(self):
    """A corrupted task in a parallel fetch raises SnapshotError."""
    many_src = self.tmp / "corrupt_src"
    many_tasks = [
        _write_task(many_src, f"task-{i:02d}", str(i)) for i in range(20)
    ]
    datasets.stage(many_tasks, self.snapshot)
    self.mem.pipe(
        f"{self.root}/task-13/tests/test.sh", b"#!/bin/bash\nexit 1\n"
    )
    with self.assertRaisesRegex(
        datasets.SnapshotError, "task-13: content hash"
    ):
      datasets.fetch(self.snapshot, self.tmp / "corrupt_out", max_workers=8)

  def test_fetch_prechecks_existing_directories_and_duplicates(self):
    """Existing local dirs and duplicate names fail before any download."""
    datasets.stage(self.tasks, self.snapshot)
    out_dir = self.tmp / "precheck_out"
    (out_dir / "b-task").mkdir(parents=True)
    with self.assertRaisesRegex(datasets.SnapshotError, "already exists"):
      datasets.fetch(self.snapshot, out_dir, max_workers=4)
    self.assertFalse((out_dir / "a-task").exists())

    dup_dir = self.tmp / "dup_out"
    with self.assertRaisesRegex(datasets.SnapshotError, "duplicate task name"):
      datasets.fetch(
          self.snapshot, dup_dir, ["a-task", "a-task"], max_workers=4
      )
    self.assertFalse(dup_dir.exists())

  def test_fetch_rejects_invalid_and_traversal_task_names(self):
    """Manifest task names must be single relative directory components."""
    bad_names = (
        "",
        ".",
        "..",
        "/tmp/out",
        "../out",
        "./a-task",
        "a-task/tests",
        "a\\b",
        "a\x00b",
    )
    for i, bad in enumerate(bad_names):
      with self.subTest(bad=bad):
        root = f"{self.root}_bad_{i}"
        tasks = {"a-task": "0" * 64, bad: "1" * 64}
        manifest = {
            "format": 1,
            "dataset_digest": datasets.dataset_digest(tasks),
            "tasks": tasks,
        }
        self.mem.pipe(
            f"{root}/{datasets.MANIFEST_FILE}", json.dumps(manifest).encode()
        )
        out_dir = self.tmp / f"bad_out_{i}"
        with self.assertRaisesRegex(
            datasets.SnapshotError, "invalid task name"
        ):
          datasets.fetch(f"memory://{root}", out_dir, max_workers=4)
        self.assertFalse(out_dir.exists())

  def test_fetch_max_workers_validation_and_sequential_mode(self):
    """`max_workers < 1` raises ValueError; `max_workers=1` runs inline."""
    datasets.stage(self.tasks, self.snapshot)
    for bad in (0, -1):
      with self.subTest(max_workers=bad):
        with self.assertRaisesRegex(ValueError, "max_workers"):
          datasets.fetch(self.snapshot, self.tmp / "bad", max_workers=bad)

    with mock.patch.object(
        datasets.concurrent.futures,
        "ThreadPoolExecutor",
        side_effect=AssertionError("should not spawn pool for max_workers=1"),
    ):
      got = datasets.fetch(self.snapshot, self.tmp / "seq_out", max_workers=1)
    self.assertEqual(sorted(got["tasks"]), ["a-task", "b-task"])
    self.assertTrue((self.tmp / "seq_out" / "a-task" / "task.toml").exists())


if __name__ == "__main__":
  unittest.main()
