"""Summarizes a finished `harbor run` jobs directory and writes it out.

Reads the trial `result.json` files that Harbor writes under
`JOBS_DIR/<job>/<trial>/` and produces one JSON summary:

  * per trial: task, reward, status, exception type and phase timings;
  * totals: trials, solved, mean reward, and errors split into
    `infra_errors` (environment, verifier or harness failures, where the run
    says nothing about the model), `context_limits` (the conversation outgrew
    the model's context window) and `model_errors` (the agent timed out, the
    sandbox ran out of its own memory, or the model ran out of output
    tokens); the last two count against the model like reward 0;
  * provenance: the exact `harbor run` command, the Harbor version and the
    dataset reference.

Trials that end without an exception and without a reward are infra errors.
Attempts that Harbor retried (`harbor run -r`) are counted apart in
`retried_attempts` / `infra_retries` (from `<job>/retried_attempts/`, kept by
`harbor_env.harbor.compat`), so a clean total never hides flaky
infrastructure.
A trial with a model error whose verifier still passed counts as solved.
An installed agent (e.g. mini-SWE-agent) that stops on a context-window error
exits non-zero, which Harbor reports as a generic agent failure (seen as
`NetworkConnectionError`); its trajectory's exit status tells the two apart,
so such trials count as `context_limit`, not as infra errors.

Usage (the eval driver runs this after `harbor run`):

  python -m harbor_env.harbor.summary jobs --out gs://BUCKET/eval/RUN \
      --harbor-command "harbor run ..." --dataset-ref gs://BUCKET/ds/1.0

`--out` is a local directory or an fsspec URL; it gets `summary.json` and,
with `--upload-jobs`, `jobs.tar.gz` (trajectories and logs).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import datetime
import glob
import importlib.metadata
import json
import os
import statistics
import sys
import tarfile
from typing import Any

# Exceptions that end a trial because of the model or agent policy, not the
# infrastructure. They count as attempted (reward 0).
MODEL_ERROR_TYPES = frozenset({
    "AgentTimeoutError",
    "ContextLengthExceededError",
    "ContextWindowExceededError",
    "OutputLengthExceededError",
    "OutputTokenExceededError",
    "AgentSafetyRefusalError",
    # The sandbox went over its own memory limit (pod_io.SandboxOOMError).
    "SandboxOOMError",
})

# Exceptions or agent exit statuses for a conversation longer than the
# model's context window.
CONTEXT_LIMIT_TYPES = frozenset({
    "ContextLengthExceededError",
    "ContextWindowExceededError",
})
# Where installed agents record why they stopped, relative to the trial dir:
# mini-SWE-agent's trajectory has `info.exit_status`.
_AGENT_EXIT_FILES = ("agent/mini-swe-agent.trajectory.json",)

_PHASES = ("environment_setup", "agent_setup", "agent_execution", "verifier")


def _parse_time(value: str | None) -> datetime.datetime | None:
  if not value:
    return None
  return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _seconds(timing: Mapping[str, Any] | None) -> float | None:
  if not timing:
    return None
  start = _parse_time(timing.get("started_at"))
  end = _parse_time(timing.get("finished_at"))
  if start is None or end is None:
    return None
  return round((end - start).total_seconds(), 1)


def _reward(result: Mapping[str, Any]) -> float | None:
  rewards = (result.get("verifier_result") or {}).get("rewards") or {}
  if "reward" in rewards:
    return float(rewards["reward"])
  if len(rewards) == 1:
    return float(next(iter(rewards.values())))
  return None


def agent_exit_status(trial_dir: str) -> str | None:
  """Returns the exit status an installed agent recorded, if any."""
  for name in _AGENT_EXIT_FILES:
    try:
      with open(os.path.join(trial_dir, name), encoding="utf-8") as f:
        info = json.load(f).get("info") or {}
    except (OSError, ValueError, AttributeError):
      continue
    status = info.get("exit_status")
    if isinstance(status, str) and status:
      return status
  return None


def trial_record(
    result: Mapping[str, Any], agent_exit: str | None = None
) -> dict[str, Any]:
  """Returns the summary record of one trial `result.json`.

  Args:
    result: The trial's `result.json`.
    agent_exit: The installed agent's own exit status (`agent_exit_status`).
  """
  exception = (result.get("exception_info") or {}).get("exception_type")
  reward = _reward(result)
  # Harbor's generic agent-failure exception hides why an installed agent
  # stopped; trust its context-window exit only when the verifier still
  # graded, so a trial without a reward stays an infra error.
  context_limit = exception in CONTEXT_LIMIT_TYPES or (
      exception is not None
      and agent_exit in CONTEXT_LIMIT_TYPES
      and reward is not None
  )
  if not context_limit and (
      (exception and exception not in MODEL_ERROR_TYPES)
      or (reward is None and not exception)
  ):
    status = "infra_error"
  elif reward:
    # Harbor still grades after e.g. an agent timeout; a passing grade counts.
    status = "solved"
  elif context_limit:
    status = "context_limit"
  elif exception:
    status = "model_error"
  else:
    status = "failed"
  record: dict[str, Any] = {
      "task": result.get("task_name"),
      "trial": result.get("trial_name"),
      "status": status,
      "reward": reward,
      "exception": exception,
      "seconds": _seconds(result),
  }
  if agent_exit:
    record["agent_exit"] = agent_exit
  for phase in _PHASES:
    record[f"{phase}_seconds"] = _seconds(result.get(phase))
  return record


def _percentiles(values: Iterable[float | None]) -> dict[str, float] | None:
  data = sorted(v for v in values if v is not None)
  if not data:
    return None
  return {
      "p50": round(statistics.median(data), 1),
      "p90": round(data[min(len(data) - 1, int(0.9 * len(data)))], 1),
      "max": round(data[-1], 1),
  }


def summarize(
    trial_results: Sequence[Mapping[str, Any]],
    *,
    agent_exits: Mapping[str, str | None] | None = None,
    retried_attempts: Sequence[Mapping[str, Any]] = (),
    harbor_command: str | None = None,
    dataset_ref: str | None = None,
    harbor_version: str | None = None,
) -> dict[str, Any]:
  """Builds the summary from trial `result.json` contents.

  Args:
    trial_results: Every trial's `result.json`.
    agent_exits: Installed agents' exit statuses by trial name.
    retried_attempts: `result.json` of attempts Harbor retried.
    harbor_command: The `harbor run` command line.
    dataset_ref: The dataset reference.
    harbor_version: The Harbor version.

  Returns:
    The summary dictionary.
  """
  agent_exits = agent_exits or {}
  retries_by_trial: dict[str, int] = {}
  infra_retries: dict[str, int] = {}
  for r in retried_attempts:
    name = r.get("trial_name") or ""
    retries_by_trial[name] = retries_by_trial.get(name, 0) + 1
    kind = (r.get("exception_info") or {}).get("exception_type") or "unknown"
    infra_retries[kind] = infra_retries.get(kind, 0) + 1
  trials = sorted(
      (
          trial_record(r, agent_exits.get(r.get("trial_name") or ""))
          for r in trial_results
      ),
      key=lambda t: (t["task"] or "", t["trial"] or ""),
  )
  for t in trials:
    t["retries"] = retries_by_trial.get(t["trial"] or "", 0)
  counts: dict[str, int] = {}
  exceptions: dict[str, int] = {}
  for t in trials:
    counts[t["status"]] = counts.get(t["status"], 0) + 1
    if t["exception"]:
      exceptions[t["exception"]] = exceptions.get(t["exception"], 0) + 1
  # Model errors and context limits count as reward 0; infra errors are left
  # out of the score.
  scored = [t for t in trials if t["status"] != "infra_error"]
  starts = [_parse_time(r.get("started_at")) for r in trial_results]
  ends = [_parse_time(r.get("finished_at")) for r in trial_results]
  starts = [s for s in starts if s]
  ends = [e for e in ends if e]
  totals = {
      "trials": len(trials),
      "tasks": len({t["task"] for t in trials}),
      "solved": counts.get("solved", 0),
      "failed": counts.get("failed", 0),
      "context_limits": counts.get("context_limit", 0),
      "model_errors": counts.get("model_error", 0),
      "infra_errors": counts.get("infra_error", 0),
      "scored_trials": len(scored),
      "mean_reward": (
          round(sum(t["reward"] or 0.0 for t in scored) / len(scored), 4)
          if scored
          else None
      ),
      "exception_types": dict(sorted(exceptions.items())),
      "retried_attempts": len(retried_attempts),
      "infra_retries": dict(sorted(infra_retries.items())),
  }
  timings: dict[str, Any] = {
      "wall_clock_seconds": (
          round((max(ends) - min(starts)).total_seconds(), 1)
          if starts and ends
          else None
      ),
      "started_at": min(starts).isoformat() if starts else None,
      "finished_at": max(ends).isoformat() if ends else None,
      "trial_seconds": _percentiles(t["seconds"] for t in trials),
  }
  for phase in _PHASES:
    timings[f"{phase}_seconds"] = _percentiles(
        t[f"{phase}_seconds"] for t in trials
    )
  return {
      "totals": totals,
      "timings": timings,
      "provenance": {
          "harbor_command": harbor_command,
          "harbor_version": harbor_version,
          "dataset_ref": dataset_ref,
      },
      "trials": trials,
  }


def load_trial_results(jobs_dir: str) -> list[dict[str, Any]]:
  """Loads every `JOBS_DIR/<job>/<trial>/result.json`."""
  results = []
  for path in sorted(
      glob.glob(os.path.join(jobs_dir, "*", "*", "result.json"))
  ):
    with open(path, encoding="utf-8") as f:
      results.append(json.load(f))
  return results


def load_agent_exits(jobs_dir: str) -> dict[str, str | None]:
  """Returns `agent_exit_status` of every trial, keyed by trial name."""
  exits = {}
  for path in sorted(
      glob.glob(os.path.join(jobs_dir, "*", "*", "result.json"))
  ):
    trial_dir = os.path.dirname(path)
    exits[os.path.basename(trial_dir)] = agent_exit_status(trial_dir)
  return exits


def load_retried_attempts(jobs_dir: str) -> list[dict[str, Any]]:
  """Loads the failed attempts kept in `JOBS_DIR/<job>/retried_attempts/`."""
  results = []
  pattern = os.path.join(jobs_dir, "*", "retried_attempts", "*.json")
  for path in sorted(glob.glob(pattern)):
    with open(path, encoding="utf-8") as f:
      results.append(json.load(f))
  return results


def _harbor_version() -> str | None:
  try:
    return importlib.metadata.version("harbor")
  except importlib.metadata.PackageNotFoundError:
    return None


def _open_out(url: str, name: str):
  """Opens `url/name` for binary writing (local path or fsspec URL)."""
  path = f"{url.rstrip('/')}/{name}"
  if "://" not in url:
    os.makedirs(url, exist_ok=True)
    return open(path, "wb")
  import fsspec  # pylint: disable=g-import-not-at-top

  return fsspec.open(path, "wb").open()


def _write_jobs_tarball(jobs_dir: str, fileobj: Any) -> None:
  with tarfile.open(fileobj=fileobj, mode="w:gz") as tar:
    tar.add(jobs_dir, arcname="jobs")


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.summary",
      description=__doc__.split("\n\n")[0],
  )
  parser.add_argument(
      "jobs_dir", help="Harbor jobs directory (-o of harbor run)."
  )
  parser.add_argument("--out", help="Directory or fsspec URL for the outputs.")
  parser.add_argument("--harbor-command", default=None)
  parser.add_argument("--dataset-ref", default=None)
  parser.add_argument(
      "--upload-jobs",
      action="store_true",
      help="Also write jobs.tar.gz (trajectories and logs) to --out.",
  )
  args = parser.parse_args(argv)
  summary = summarize(
      load_trial_results(args.jobs_dir),
      agent_exits=load_agent_exits(args.jobs_dir),
      retried_attempts=load_retried_attempts(args.jobs_dir),
      harbor_command=args.harbor_command,
      dataset_ref=args.dataset_ref,
      harbor_version=_harbor_version(),
  )
  text = json.dumps(summary, indent=2)
  print(json.dumps({"totals": summary["totals"]}, indent=2))
  if args.out:
    with _open_out(args.out, "summary.json") as f:
      f.write(text.encode())
    if args.upload_jobs:
      with _open_out(args.out, "jobs.tar.gz") as f:
        _write_jobs_tarball(args.jobs_dir, f)
    print(f"wrote {args.out.rstrip('/')}/summary.json")
  return 0


if __name__ == "__main__":
  sys.exit(main())
