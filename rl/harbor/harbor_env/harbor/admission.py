r"""Oracle/Nop admission gate: which Harbor tasks a run may use.

A task is usable for eval or training only if its reference solution passes
and doing nothing fails. This reads the job directories of Oracle and Nop runs
of the same tasks (`harbor run -a oracle` / `-a nop`, or `eval_jobset`) and
writes a quarantine file:

  {
    "admitted": ["task-a", ...],
    "quarantined": {
      "task-b": {"reason": "oracle_fail", "oracle": [0.0], "nop": [0.0]},
      ...
    }
  }

Reasons, in the order they are checked:

- `missing`: no Oracle or no Nop result for the task.
- `infra`: no attempt of one agent produced a verifier result (the trial
  raised before grading: sandbox, image or verifier infrastructure).
- `flaky`: Oracle passed in some attempts and failed in others.
- `oracle_fail`: Oracle never scored 1.0.
- `nop_pass`: Nop scored above 0 in some attempt.

Pass several job directories per agent (repeats of the same run) to find
flaky tasks. Keep the file next to the dataset snapshot it was computed for.

Enforcement is fail closed: only tasks listed as `admitted` may run, so a task
the gate never judged is refused like a quarantined one.

- `AgentSandboxEnvironment(admitted_tasks=FILE)` (`--ek admitted_tasks=...`)
  refuses to start any other task, for `harbor run`, `eval_jobset
  --quarantine FILE` (which mounts the file and sets it) and Tunix
  `harbor_env` alike (put it in `environment_kwargs`; a list of names works
  too). Refused trials end with `TaskNotAdmittedError`.
- `prewarm --quarantine FILE` builds and warms only admitted tasks.

Names are compared without a registry org prefix (`org/name` matches `name`).

Example:

  python -m harbor_env.harbor.admission --oracle jobs/ORACLE_JOB \
    --nop jobs/NOP_JOB --out quarantine.json
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import json
import pathlib
import sys
from typing import Any

_RESULT = "result.json"


def _reward(result: Mapping[str, Any]) -> float | None:
  """The trial's reward, or None if it has no verifier result."""
  rewards = (result.get("verifier_result") or {}).get("rewards")
  if not rewards:
    return None
  value = rewards.get("reward", next(iter(rewards.values())))
  return float(value)


def read_rewards(
    job_dirs: Iterable[str | pathlib.Path],
) -> dict[str, list[float | None]]:
  """Returns task name -> reward of each trial in `job_dirs`.

  Args:
    job_dirs: Harbor job directories (each holds one directory per trial with a
      `result.json`).

  Returns:
    Task name -> one entry per trial: its reward, or None if the trial has no
    verifier result.

  Raises:
    ValueError: If a job directory holds no trial results.
  """
  rewards: dict[str, list[float | None]] = {}
  for job_dir in job_dirs:
    paths = sorted(pathlib.Path(job_dir).glob(f"*/{_RESULT}"))
    if not paths:
      raise ValueError(f"No trial results (*/{_RESULT}) in {job_dir}")
    for path in paths:
      result = json.loads(path.read_text(encoding="utf-8"))
      rewards.setdefault(result["task_name"], []).append(_reward(result))
  return rewards


def classify(
    oracle: Mapping[str, Sequence[float | None]],
    nop: Mapping[str, Sequence[float | None]],
) -> dict[str, Any]:
  """Returns the quarantine file contents for the tasks in `oracle` or `nop`.

  Args:
    oracle: Task name -> Oracle trial rewards (None: no verifier result).
    nop: Task name -> Nop trial rewards.

  Returns:
    `{"admitted": [...], "quarantined": {task: {"reason", "oracle", "nop"}}}`.
  """
  admitted: list[str] = []
  quarantined: dict[str, dict[str, Any]] = {}
  for task in sorted(set(oracle) | set(nop)):
    o, n = list(oracle.get(task, ())), list(nop.get(task, ()))
    o_valid = [r for r in o if r is not None]
    n_valid = [r for r in n if r is not None]
    if not o or not n:
      reason = "missing"
    elif not o_valid or not n_valid:
      reason = "infra"
    elif any(r == 1.0 for r in o_valid) and any(r != 1.0 for r in o_valid):
      reason = "flaky"
    elif all(r != 1.0 for r in o_valid):
      reason = "oracle_fail"
    elif any(r > 0 for r in n_valid):
      reason = "nop_pass"
    else:
      admitted.append(task)
      continue
    quarantined[task] = {"reason": reason, "oracle": o, "nop": n}
  return {"admitted": admitted, "quarantined": quarantined}


def short_name(name: str) -> str:
  """A task name without its registry org prefix (`org/name` -> `name`)."""
  return name.rsplit("/", 1)[-1]


def load_admitted(source: str | pathlib.Path | Sequence[str]) -> frozenset[str]:
  """Returns the short names of the admitted tasks.

  Args:
    source: A file `main` wrote, or task names.

  Returns:
    Names without org prefix; a task may run only if its name is in it.
  """
  if isinstance(source, (str, pathlib.Path)):
    data = json.loads(pathlib.Path(source).read_text(encoding="utf-8"))
    names = data["admitted"]
  else:
    names = source
  return frozenset(short_name(str(name)) for name in names)


def load_quarantine(path: str | pathlib.Path) -> dict[str, str]:
  """Returns task name -> quarantine reason from a file `main` wrote."""
  data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
  return {task: entry["reason"] for task, entry in data["quarantined"].items()}


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the CLI; returns the process exit code."""
  parser = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.admission",
      description="Oracle/Nop admission gate for Harbor tasks.",
  )
  parser.add_argument(
      "--oracle", action="append", required=True, help="Oracle job dir."
  )
  parser.add_argument(
      "--nop", action="append", required=True, help="Nop job dir."
  )
  parser.add_argument("--out", required=True, help="Quarantine JSON to write.")
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)
  result = classify(read_rewards(args.oracle), read_rewards(args.nop))
  out = pathlib.Path(args.out)
  out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
  print(
      f"Wrote {out}: {len(result['admitted'])} admitted,"
      f" {len(result['quarantined'])} quarantined."
  )
  for task, entry in result["quarantined"].items():
    print(
        f"  {entry['reason']}: {task} (oracle {entry['oracle']}, nop"
        f" {entry['nop']})"
    )
  return 0


if __name__ == "__main__":
  sys.exit(main())
