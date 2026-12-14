r"""Builds Harbor task images and writes the warm-pool manifest.

`AgentSandboxEnvironment` claims sandboxes from warm pools. A pool serves one
image, so images must exist in Artifact Registry and the fleet must know them
before the first claim. This tool builds any missing images (Cloud Build, via
`GKEEnvironment`'s content-hash tags) and writes a JSON manifest mapping each
task to its image. Pass that manifest to the Harbor run with
`--ek task_manifest=<path>`; the fleet plans and warms those images when it
starts, so claims hit warm pods instead of on-demand pools.

Example:

  python -m harbor_env.harbor.prewarm -p ./swebench-verified --out tasks.json \
    --ek cluster_name=CLUSTER --ek region=REGION --ek project_id=PROJECT \
    --ek registry_location=REGION --ek registry_name=REPO \
    --ek namespace=SANDBOX_NAMESPACE --ek run_id=RUN_ID

With `--job-config JOB.yaml` (a Harbor JobConfig), only the tasks the job's
datasets select (`task_names` / `exclude_task_names`) are built, so the
manifest matches the run.

With `--quarantine FILE` (written by `harbor_env.harbor.admission`), only
admitted tasks are built and warmed; quarantined tasks and tasks the gate
never judged are skipped. This does not keep them out of the run: pass the
file to the run too (`--ek admitted_tasks=FILE`, `eval_jobset --quarantine`).

Multi-container (docker-compose) tasks cannot run on warm pools and are
reported as skipped. Tasks with a prebuilt `docker_image` are never built; they
are listed if the image is in Artifact Registry and reported as failed
otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import fnmatch
import json
import logging
import pathlib
import sys
import tempfile
from typing import Any

from harbor.models.job.config import JobConfig
from harbor.models.task import config as task_config
from harbor.models.task import verifier_mode
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor_env.harbor import admission
from harbor_env.harbor import agent_sandbox_env

_LOG = logging.getLogger(__name__)

_TASK_CONFIG = "task.toml"
_COMPOSE_FILE = "docker-compose.yaml"


@dataclasses.dataclass
class PrewarmResult:
  """Outcome of `build_manifest`.

  Attributes:
    manifest: Task short name -> image URL, for tasks whose image is ready.
    skipped: Task short name -> reason, for tasks that cannot be warmed.
    failed: Task short name -> error, for tasks whose image build failed.
  """

  manifest: dict[str, str] = dataclasses.field(default_factory=dict)
  skipped: dict[str, str] = dataclasses.field(default_factory=dict)
  failed: dict[str, str] = dataclasses.field(default_factory=dict)


def discover_task_dirs(
    paths: Iterable[str | pathlib.Path],
) -> list[pathlib.Path]:
  """Returns the Harbor task directories named by `paths`.

  Each path is either a task directory (it holds `task.toml`) or a directory
  whose immediate children are task directories, like `harbor run -p`.

  Args:
    paths: Task directories or parents of task directories.

  Returns:
    Sorted, de-duplicated task directories.

  Raises:
    ValueError: If a path is not a directory or contains no tasks.
  """
  found: set[pathlib.Path] = set()
  for raw in paths:
    path = pathlib.Path(raw).resolve()
    if not path.is_dir():
      raise ValueError(f"{path} is not a directory")
    if (path / _TASK_CONFIG).is_file():
      found.add(path)
      continue
    children = [c for c in path.iterdir() if (c / _TASK_CONFIG).is_file()]
    if not children:
      raise ValueError(f"{path} contains no Harbor tasks ({_TASK_CONFIG})")
    found.update(children)
  return sorted(found)


def _filter_names(task_dir: pathlib.Path) -> set[str]:
  """Names `harbor run -c` may filter `task_dir` by.

  Local and registry (git) tasks are filtered by their directory name
  (`LocalTaskId` / `GitTaskId.get_name()`), package-dataset tasks by
  `org/name`. A task's `[task].name` can differ from its directory name (e.g.
  `swe-bench/swebench-verified__<id>` in a directory `<id>`).

  Args:
    task_dir: A Harbor task directory.

  Returns:
    The directory name, plus `[task].name` if it has an org.
  """
  names = {task_dir.name}
  task_name = Task(task_dir).name
  if "/" in task_name:
    names.add(task_name)
  return names


def select_by_job_config(
    task_dirs: Sequence[pathlib.Path], job_config_path: str | pathlib.Path
) -> list[pathlib.Path]:
  """Returns the `task_dirs` that the job config's dataset selects.

  A task is kept if the dataset's `task_names` patterns match its directory
  name (or `org/name` for package datasets) or the dataset has none, and its
  `exclude_task_names` do not, as in `harbor run -c`. Every non-glob
  `task_names` entry must be present. Config features this cannot reproduce
  (top-level `tasks`, `n_tasks`, more than one dataset) are rejected instead of
  building images the run never uses.

  Args:
    task_dirs: Candidate task directories (e.g. a downloaded dataset).
    job_config_path: Harbor JobConfig YAML or JSON file.

  Returns:
    The selected task directories, in input order.

  Raises:
    ValueError: If the config has no or several datasets, uses `tasks` or
      `n_tasks`, lists a missing task, or selects nothing.
  """
  import yaml  # pylint: disable=g-import-not-at-top

  data = yaml.safe_load(pathlib.Path(job_config_path).read_text("utf-8"))
  config = JobConfig.model_validate(data)
  if not config.datasets:
    raise ValueError(f"{job_config_path} has no datasets")
  if len(config.datasets) > 1 or config.tasks:
    raise ValueError(
        f"{job_config_path}: prewarm --job-config supports exactly one dataset"
        " and no top-level tasks (it cannot tell which -p directory belongs"
        " to which); run prewarm once per dataset instead"
    )
  (dataset,) = config.datasets
  if dataset.n_tasks is not None:
    raise ValueError(
        f"{job_config_path}: n_tasks is not supported by prewarm --job-config"
        " (Harbor applies it after filtering); list the tasks in task_names"
    )
  include = dataset.task_names or ["*"]
  exclude = dataset.exclude_task_names or []
  names = {d: _filter_names(d) for d in task_dirs}
  all_names = set().union(*names.values()) if names else set()
  missing = [
      n
      for n in include
      if not any(c in n for c in "*?[") and n not in all_names
  ]
  if missing:
    raise ValueError(
        f"{job_config_path} lists tasks not found under -p: {missing}"
    )

  def matches(task_names: set[str], patterns: Sequence[str]) -> bool:
    return any(
        any(fnmatch.fnmatchcase(n, p) for p in patterns) for n in task_names
    )

  selected = [
      d
      for d in task_dirs
      if matches(names[d], include) and not matches(names[d], exclude)
  ]
  if not selected:
    raise ValueError(f"{job_config_path} selects no tasks under -p")
  return selected


def parse_env_kwargs(items: Sequence[str] | None) -> dict[str, Any]:
  """Parses `--ek key=value` items like Harbor does (JSON values, else str)."""
  result: dict[str, Any] = {}
  for item in items or ():
    if "=" not in item:
      raise ValueError(f"Invalid --ek {item!r}; expected key=value")
    key, value = (part.strip() for part in item.split("=", 1))
    try:
      result[key] = json.loads(value)
    except json.JSONDecodeError:
      result[key] = value
  return result


def _separate_verifier_envs(
    task: Task,
) -> list[tuple[str, verifier_mode.VerifierEnvironmentDefinition]]:
  """Separate verifier environments that need an image of their own.

  Harbor runs these with the task's `environment_name` but their own
  definition (`tests/Dockerfile`, or a verifier `docker_image`). A separate
  verifier that reuses `environment/` needs no extra image.

  Args:
    task: The Harbor task.

  Returns:
    (manifest key, `VerifierEnvironmentDefinition`) pairs, one per distinct
    directory: `<task>__verifier` or, for a step, `<task>__<step>__verifier`.
  """
  envs: list[tuple[str, verifier_mode.VerifierEnvironmentDefinition]] = []
  seen: set[pathlib.Path] = set()
  for step in task.config.steps or [None]:
    definition = verifier_mode.resolve_verifier_environment_definition(
        task.config, task.paths, step
    )
    if (
        definition is None
        or definition.directory == task.paths.environment_dir
        or definition.directory in seen
    ):
      continue
    seen.add(definition.directory)
    is_task_level = definition.directory == task.paths.tests_dir
    key = (
        f"{task.short_name}__verifier"
        if step is None or is_task_level
        else f"{task.short_name}__{step.name}__verifier"
    )
    envs.append((key, definition))
  return envs


async def _prepare_env(
    *,
    key: str,
    environment_dir: pathlib.Path,
    task_env_config: task_config.EnvironmentConfig,
    environment_name: str,
    env_kwargs: Mapping[str, Any],
    work_dir: pathlib.Path,
    force_build: bool,
    result: PrewarmResult,
) -> None:
  """Builds one environment's image if needed and records it under `key`.

  Args:
    key: Manifest key: the task's short name, or `<task>__verifier`.
    environment_dir: Directory with the environment's Dockerfile.
    task_env_config: The environment's `[environment]` settings.
    environment_name: Harbor's `environment_name`, always the task's short name
      (Harbor claims verifier environments under it too).
    env_kwargs: `AgentSandboxEnvironment` keyword arguments.
    work_dir: Scratch directory for trial paths.
    force_build: Rebuild images even if they exist.
    result: Collects the manifest and failed environments.
  """
  trial_paths = TrialPaths(trial_dir=work_dir / key)
  trial_paths.mkdir()
  try:
    env = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=environment_dir,
        environment_name=environment_name,
        session_id=f"prewarm__{key}",
        trial_paths=trial_paths,
        task_env_config=task_env_config,
        **dict(env_kwargs),
    )
    if env.select_image(force_build):
      # Prebuilt `docker_image`: never built. It must already be in Artifact
      # Registry (copy public images there first, pinned by digest).
      if not await env._image_exists():  # pylint: disable=protected-access
        result.failed[key] = (
            f"prebuilt docker_image {env._get_image_url()} not found in"  # pylint: disable=protected-access
            " Artifact Registry; copy it there first"
            " (scripts/mirror_images.sh)"
        )
        return
    elif force_build or not await env._image_exists():  # pylint: disable=protected-access
      if force_build and task_env_config.docker_image:
        _LOG.warning(
            "%s sets docker_image but --force-build builds its Dockerfile;"
            " the Harbor run must also use --force-build, or it claims"
            " docker_image, which this manifest does not list",
            key,
        )
      _LOG.info("Building image for %s", key)
      await env._build_and_push_image()  # pylint: disable=protected-access
    result.manifest[key] = env._get_image_url()  # pylint: disable=protected-access
  except Exception as e:  # pylint: disable=broad-exception-caught
    _LOG.exception("Failed to prepare %s", key)
    result.failed[key] = f"{type(e).__name__}: {e}"


async def _prepare_one(
    task_dir: pathlib.Path,
    env_kwargs: Mapping[str, Any],
    work_dir: pathlib.Path,
    force_build: bool,
    result: PrewarmResult,
) -> None:
  """Builds `task_dir`'s images if needed and records them in `result`.

  That is the agent environment's image, keyed by the task's short name, and
  any separate verifier image (see `_separate_verifier_envs`).

  Args:
    task_dir: Harbor task directory.
    env_kwargs: `AgentSandboxEnvironment` keyword arguments.
    work_dir: Scratch directory for trial paths.
    force_build: Rebuild images even if they exist.
    result: Collects the manifest, skipped and failed tasks.
  """
  task = Task(task_dir)
  name = task.short_name
  if (task.paths.environment_dir / _COMPOSE_FILE).exists():
    result.skipped[name] = "multi-container (docker-compose) task"
    return
  envs = [(name, task.paths.environment_dir, task.config.environment)]
  for key, definition in _separate_verifier_envs(task):
    if (definition.directory / _COMPOSE_FILE).exists():
      result.skipped[key] = "multi-container (docker-compose) verifier"
      continue
    envs.append((key, definition.directory, definition.config))
  for key, environment_dir, task_env_config in envs:
    await _prepare_env(
        key=key,
        environment_dir=environment_dir,
        task_env_config=task_env_config,
        environment_name=name,
        env_kwargs=env_kwargs,
        work_dir=work_dir,
        force_build=force_build,
        result=result,
    )


async def build_manifest(
    task_dirs: Sequence[pathlib.Path],
    env_kwargs: Mapping[str, Any],
    *,
    work_dir: pathlib.Path,
    force_build: bool = False,
    parallelism: int = 8,
) -> PrewarmResult:
  """Builds missing images for `task_dirs` and returns the manifest.

  Args:
    task_dirs: Harbor task directories.
    env_kwargs: `AgentSandboxEnvironment` keyword arguments (the `--ek` values
      the Harbor run will use), so image URLs match the run's.
    work_dir: Scratch directory for per-task trial paths.
    force_build: Rebuild images even if they exist. For a task that sets
      `docker_image` and has `environment/Dockerfile`, this also selects the
      built Dockerfile image instead of `docker_image` (as Harbor's
      `--force-build` does), so it must match the run's `--force-build`.
    parallelism: Maximum concurrent image checks and builds.

  Returns:
    The manifest plus skipped and failed tasks.

  Raises:
    ValueError: If `parallelism` < 1 or two tasks share a short name.
  """
  if parallelism < 1:
    raise ValueError(f"parallelism must be >= 1, got {parallelism}")
  names: dict[str, pathlib.Path] = {}
  for task_dir in task_dirs:
    name = Task(task_dir).short_name
    if name in names:
      raise ValueError(
          f"Tasks {names[name]} and {task_dir} share the short name {name!r}"
      )
    names[name] = task_dir

  result = PrewarmResult()
  semaphore = asyncio.Semaphore(parallelism)

  async def run(task_dir: pathlib.Path) -> None:
    async with semaphore:
      await _prepare_one(task_dir, env_kwargs, work_dir, force_build, result)

  await asyncio.gather(*(run(d) for d in task_dirs))
  result.manifest = dict(sorted(result.manifest.items()))
  return result


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
  """Parses the CLI arguments."""
  parser = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.prewarm",
      description=(
          "Build Harbor task images and write the warm-pool manifest for"
          " AgentSandboxEnvironment."
      ),
  )
  parser.add_argument(
      "-p",
      "--path",
      action="append",
      required=True,
      help="Task directory or a directory of task directories. Repeatable.",
  )
  parser.add_argument(
      "--out", required=True, help="Path of the JSON manifest to write."
  )
  parser.add_argument(
      "--ek",
      action="append",
      default=[],
      help="AgentSandboxEnvironment kwarg, key=value, as for harbor run.",
  )
  parser.add_argument(
      "--job-config",
      help=(
          "Harbor JobConfig (YAML/JSON); build only the tasks its datasets"
          " select."
      ),
  )
  parser.add_argument(
      "--force-build",
      action="store_true",
      help=(
          "Rebuild existing images. Tasks that set docker_image and have a"
          " Dockerfile then use the built image, so pass --force-build to the"
          " Harbor run too."
      ),
  )
  parser.add_argument(
      "--parallelism", type=int, default=8, help="Concurrent image builds."
  )
  parser.add_argument(
      "--quarantine",
      help=(
          "Admission gate output (harbor_env.harbor.admission); build only"
          " its admitted tasks."
      ),
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the CLI; returns the process exit code."""
  logging.basicConfig(level=logging.INFO)
  args = _parse_args(sys.argv[1:] if argv is None else argv)
  task_dirs = discover_task_dirs(args.path)
  if args.job_config:
    task_dirs = select_by_job_config(task_dirs, args.job_config)
  quarantined: dict[str, str] = {}
  if args.quarantine:
    admitted = admission.load_admitted(args.quarantine)
    reasons = {
        admission.short_name(name): reason
        for name, reason in admission.load_quarantine(args.quarantine).items()
    }
    kept = []
    for task_dir in task_dirs:
      task = Task(task_dir)
      names = {
          admission.short_name(n)
          for n in _filter_names(task_dir) | {task.name, task.short_name}
      }
      if names & admitted:
        kept.append(task_dir)
        continue
      hits = sorted(names & reasons.keys())
      quarantined[task_dir.name] = (
          f"quarantined ({reasons[hits[0]]})"
          if hits
          else "not admitted (no Oracle/Nop result)"
      )
    task_dirs = kept
  with tempfile.TemporaryDirectory(prefix="trellis-prewarm-") as work_dir:
    result = asyncio.run(
        build_manifest(
            task_dirs,
            parse_env_kwargs(args.ek),
            work_dir=pathlib.Path(work_dir),
            force_build=args.force_build,
            parallelism=args.parallelism,
        )
    )
  result.skipped.update(quarantined)
  out = pathlib.Path(args.out)
  out.write_text(json.dumps(result.manifest, indent=2) + "\n", encoding="utf-8")
  print(
      f"Wrote {len(result.manifest)} task images to {out};"
      f" {len(result.skipped)} skipped, {len(result.failed)} failed."
  )
  for name, reason in sorted(result.skipped.items()):
    print(f"  skipped {name}: {reason}")
  for name, error in sorted(result.failed.items()):
    print(f"  FAILED {name}: {error}", file=sys.stderr)
  return 1 if result.failed else 0


if __name__ == "__main__":
  sys.exit(main())
