"""Harbor runtime shims for fixes and retry recording that PyPI releases lack.

The first two are carried in google3's Harbor as backports (and skipped where
already present); the third preserves retried attempts' results before
`TrialQueue` deletes them. PyPI Harbor (0.24.0, and 0.25.0 as of Nov 2026)
lacks all three:

- harbor#2735: an exception from `Trial.create()` (e.g. a task whose image or
  whose image or environment class cannot load) escapes the trial queue into
  `harbor run`'s TaskGroup, which cancels every other trial of the job. Here
  it becomes that trial's errored result instead, like a failure inside
  `Trial.run()`, and the job goes on.
- `RetryConfig.wait_multiplier` defaults to 1.0 (google3: 2.0), so retries
  back off too little under API load. Here the trial queue backs off with 2.0
  unless the job config sets it.
- A retried trial's failed attempt is deleted (`TrialQueue` rmtree's its
  directory), so a run that recovered from flaky infrastructure looks clean.
  Here its `result.json` is first kept as
  `<job>/retried_attempts/<trial>__<n>.json`, which
  `harbor_env.harbor.summary` counts.

The first two fixes check the installed Harbor first (feature detection, not
version numbers) and do nothing where Harbor already has them, so a Harbor
upgrade needs no change here.

`python -m harbor_env.harbor.compat run ...` is `harbor run ...` with the
fixes applied; `eval_jobset` drivers use it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import datetime
import functools
import glob
import inspect
import logging
import pathlib
import shutil
import sys
from typing import Any

_LOG = logging.getLogger(__name__)

_WAIT_MULTIPLIER = 2.0
_PATCHED = "_harbor_env_contains_create_failures"
_PATCHED_RETRY = "_harbor_env_retry_backoff"
_PATCHED_RECORD = "_harbor_env_record_retries"
RETRIED_ATTEMPTS_DIR = "retried_attempts"


def record_retried_attempt(trial_dir: Any) -> None:
  """Keeps a to-be-deleted trial attempt's result.json next to the trials."""
  trial_dir = pathlib.Path(trial_dir)
  result = trial_dir / "result.json"
  if not result.is_file():
    return
  dest = trial_dir.parent / RETRIED_ATTEMPTS_DIR
  try:
    dest.mkdir(exist_ok=True)
    n = len(list(dest.glob(f"{glob.escape(trial_dir.name)}__*.json")))
    shutil.copyfile(result, dest / f"{trial_dir.name}__{n}.json")
  except OSError as e:
    _LOG.warning("Could not keep retried attempt %s: %r", trial_dir, e)


def _apply_record_retries() -> bool:
  """Keeps failed attempts that `TrialQueue` deletes before a retry."""
  from harbor.trial import queue  # pylint: disable=g-import-not-at-top

  real = getattr(queue, "shutil", None)
  if real is None or getattr(real, _PATCHED_RECORD, False):
    return False

  class _ShutilProxy:
    """`shutil` for the queue module only: records before rmtree."""

    def __getattr__(self, name):
      return getattr(real, name)

    def rmtree(self, path, *args, **kwargs):
      record_retried_attempt(path)
      return real.rmtree(path, *args, **kwargs)

  proxy = _ShutilProxy()
  setattr(proxy, _PATCHED_RECORD, True)
  queue.shutil = proxy
  return True


def _apply_retry_backoff() -> bool:
  """Makes `TrialQueue` use `wait_multiplier` 2.0 unless the config sets it.

  Applied where the queue takes its config, not to RetryConfig's pydantic
  default: `JobConfig` embeds RetryConfig's validator as compiled at import, so
  a new default never reaches the `retry` that `harbor run` always builds.

  Returns:
    Whether the fix was applied now.
  """
  # pylint: disable=g-import-not-at-top
  from harbor.models.job import config
  from harbor.trial import queue
  # pylint: enable=g-import-not-at-top

  if config.RetryConfig.model_fields["wait_multiplier"].default != 1.0:
    return False  # Upstream changed it (google3: 2.0); keep theirs.
  original = queue.TrialQueue.__init__
  if getattr(original, _PATCHED_RETRY, False):
    return False
  signature = inspect.signature(original)

  @functools.wraps(original)
  def init(self, *args, **kwargs):
    bound = signature.bind(self, *args, **kwargs)
    retry = bound.arguments.get("retry_config") or config.RetryConfig()
    if "wait_multiplier" not in retry.model_fields_set:
      retry = retry.model_copy(update={"wait_multiplier": _WAIT_MULTIPLIER})
    bound.arguments["retry_config"] = retry
    original(*bound.args, **bound.kwargs)

  setattr(init, _PATCHED_RETRY, True)
  queue.TrialQueue.__init__ = init
  return True


def _agent_info(agent: Any) -> Any:
  """The `AgentInfo` a started trial of `agent` (an `AgentConfig`) reports.

  Harbor groups stats, metrics and pass@k by agent name and model name
  (`JobStats.format_agent_evals_key`), so a failed start must report both as
  `BaseAgent.to_agent_info()` would, or it lands in a separate row.

  Args:
    agent: The trial's `AgentConfig`.

  Returns:
    The `AgentInfo`, with version "unknown".
  """
  # pylint: disable=g-import-not-at-top
  from harbor.agents.factory import AgentFactory
  from harbor.agents.installed.acp_registry import is_acp_registry_shorthand
  from harbor.models.trial.result import AgentInfo
  from harbor.models.trial.result import ModelInfo
  # pylint: enable=g-import-not-at-top

  name = agent.name
  if not is_acp_registry_shorthand(name):  # ACP agents report the shorthand.
    try:
      name = AgentFactory.get_agent_class_from_config(agent).name()
    except Exception:  # pylint: disable=broad-exception-caught
      name = agent.import_path or agent.name
  model, provider = agent.model_name, None
  if model and "/" in model:
    provider, model = model.split("/", 1)
  return AgentInfo(
      name=name or "unknown",
      version="unknown",
      model_info=ModelInfo(name=model, provider=provider) if model else None,
  )


def creation_failure_result(trial_config: Any, exc: BaseException) -> Any:
  """Returns an errored `TrialResult` for a trial that failed to start.

  Also writes the trial's `config.json`, `result.json` and the traceback
  (`exception.txt`) to its directory, as a failed `Trial.run()` would, so job
  summaries and resumes see it.

  Args:
    trial_config: The trial's `TrialConfig`.
    exc: What `Trial.create()` (or the queue around it) raised.

  Returns:
    The `TrialResult`.
  """
  # pylint: disable=g-import-not-at-top
  from harbor.models.trial.paths import TrialPaths
  from harbor.models.trial.result import ExceptionInfo
  from harbor.models.trial.result import TrialResult
  # pylint: enable=g-import-not-at-top

  now = datetime.datetime.now(datetime.timezone.utc)
  paths = TrialPaths(
      trial_dir=trial_config.trials_dir / trial_config.trial_name
  )
  task_id = trial_config.task.get_task_id()
  result = TrialResult(
      trial_name=trial_config.trial_name,
      task_name=task_id.get_name(),
      task_id=task_id,
      source=trial_config.task.source,
      task_checksum="unknown",
      trial_uri=paths.trial_dir.expanduser().resolve().as_uri(),
      config=trial_config,
      agent_info=_agent_info(trial_config.agent),
      started_at=now,
      finished_at=now,
      exception_info=ExceptionInfo.from_exception(exc),
  )
  try:
    paths.trial_dir.mkdir(parents=True, exist_ok=True)
    # Resumes read every finished trial's config.json; written as
    # `Trial._init_result` does, so resume matches it to the job's configs.
    paths.config_path.write_text(
        trial_config.model_dump_json(indent=4, exclude_defaults=True)
    )
    paths.result_path.write_text(result.model_dump_json(indent=4))
    paths.exception_message_path.write_text(
        result.exception_info.exception_traceback
    )
  except OSError as e:
    _LOG.warning("Could not record %s: %r", trial_config.trial_name, e)
  return result


def _apply_trial_create_containment() -> bool:
  """Contains exceptions of a trial's start in that trial (harbor#2735)."""
  from harbor.trial import queue  # pylint: disable=g-import-not-at-top

  trial_queue = queue.TrialQueue
  # harbor#2735 adds `set_trial_locks` with the containment.
  if hasattr(trial_queue, "set_trial_locks"):
    return False
  original = getattr(trial_queue, "_execute_trial_with_retries", None)
  if original is None:
    # Fail instead of running without containment: one task that cannot
    # start would cancel the whole job.
    raise RuntimeError(
        "harbor_env.harbor.compat: Harbor's TrialQueue has neither"
        " set_trial_locks (harbor#2735) nor _execute_trial_with_retries."
        " Check whether this Harbor contains Trial.create() failures, then"
        " update or delete harbor_env/harbor/compat.py."
    )
  if getattr(original, _PATCHED, False):
    return False

  async def execute_trial_with_retries(self, trial_config):
    try:
      return await original(self, trial_config)
    except asyncio.CancelledError:
      raise
    except Exception as e:  # pylint: disable=broad-exception-caught
      _LOG.warning("Trial %s failed to start: %r", trial_config.trial_name, e)
      return creation_failure_result(trial_config, e)

  setattr(execute_trial_with_retries, _PATCHED, True)
  trial_queue._execute_trial_with_retries = execute_trial_with_retries  # pylint: disable=protected-access
  return True


def apply() -> list[str]:
  """Applies the fixes the installed Harbor lacks; returns their names."""
  applied = []
  # TODO: Delete once a Harbor release has harbor#2735.
  if _apply_trial_create_containment():
    applied.append("trial_create_containment")
  if _apply_retry_backoff():
    applied.append("retry_wait_multiplier")
  if _apply_record_retries():
    applied.append("record_retried_attempts")
  return applied


def main(argv: Sequence[str] | None = None) -> None:
  """Runs the Harbor CLI with the fixes applied."""
  applied = apply()
  print(
      f"harbor_env.harbor.compat: applied {applied or 'nothing'}",
      file=sys.stderr,
  )
  from harbor.cli.main import app  # pylint: disable=g-import-not-at-top

  app(args=list(sys.argv[1:] if argv is None else argv), prog_name="harbor")


if __name__ == "__main__":
  main()
