#!/usr/bin/env python3
"""Compares two eval runs of the same benchmark, task by task.

Each run is read from one of:
  * a `summary.json` written by `harbor_env.harbor.summary` (it has a
    "trials" list);
  * a Harbor job directory (`<job>/<trial>/result.json`, from `harbor run`);
  * a directory of per-attempt JSON files with "instance_id" and "reward"
    (a Tunix rollout eval output root containing `attempts/` or the `attempts/`
    directory itself).

A trial counts as solved when its reward is > 0. A task with several trials
counts as solved when at least half of them are. Trials that failed for
infrastructure reasons (summary status "infra_error"; Harbor non-model
exceptions or missing rewards; attempt status "ERROR") are left out, and a
task with no trial left is listed as dropped. A run can be given as several
sources (e.g. a run plus a rerun of its failed tasks): a task found in a later
source replaces that task's trials from earlier ones.

Prints, for the tasks both runs have: the overlap, the 2x2 table of solved
and unsolved, per-task agreement and Cohen's kappa, each run's solve rate with
a Wilson 95% interval, the paired solve-rate difference (A - B) with
Newcombe's interval for paired proportions (Newcombe 1998, method 10), an
exact McNemar p-value, and the tasks where the runs disagree. Uses only the
Python standard library.

Example:
  python3 compare_eval_results.py --a native/summary.json --a-name native \
      --b tunix/attempts --b-name tunix [--json out.json]
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import os
import sys
from typing import Any

_Z95 = 1.959963984540054
# Harbor trial exceptions caused by the model or agent policy rather than
# infrastructure; counted as attempted (reward 0 unless the verifier passed).
_MODEL_ERROR_TYPES = frozenset({
    "AgentTimeoutError",
    "ContextLengthExceededError",
    "ContextWindowExceededError",
    "OutputLengthExceededError",
    "OutputTokenExceededError",
    "AgentSafetyRefusalError",
    "SandboxOOMError",
})


@dataclasses.dataclass
class Run:
  name: str
  # task -> list of trial rewards (infra failures removed).
  rewards: dict[str, list[float]]
  # task -> number of trials left out as infrastructure failures.
  infra: dict[str, int]

  def solved(self, task: str) -> bool:
    r = self.rewards[task]
    return bool(r) and sum(x > 0 for x in r) * 2 >= len(r)


def _add(run: Run, task: str, reward: Any, infra: bool) -> None:
  if infra:
    run.infra[task] = run.infra.get(task, 0) + 1
    run.rewards.setdefault(task, [])
    return
  run.rewards.setdefault(task, []).append(float(reward or 0.0))


def _harbor_reward(result: dict[str, Any]) -> float | None:
  rewards = (result.get("verifier_result") or {}).get("rewards") or {}
  if rewards.get("reward") is not None:
    return float(rewards["reward"])
  if len(rewards) == 1:
    value = next(iter(rewards.values()))
    return float(value) if value is not None else None
  return None


def load_run(path: str, name: str) -> Run:
  """Reads a summary.json, a Harbor job dir, or a Tunix eval/attempts dir."""
  run = Run(name=name, rewards={}, infra={})
  if os.path.isfile(path):
    with open(path, encoding="utf-8") as f:
      data = json.load(f)
    for t in data["trials"]:
      _add(run, t["task"], t.get("reward"), t.get("status") == "infra_error")
    return run
  results = sorted(glob.glob(os.path.join(path, "*", "result.json")))
  if results:
    for p in results:
      with open(p, encoding="utf-8") as f:
        r = json.load(f)
      exc = (r.get("exception_info") or {}).get("exception_type")
      reward = _harbor_reward(r)
      infra = bool(
          (exc and exc not in _MODEL_ERROR_TYPES)
          or (reward is None and not exc)
      )
      _add(run, r["task_name"], reward, infra)
    return run
  attempts_dir = os.path.join(path, "attempts")
  if os.path.isdir(attempts_dir):
    attempts = sorted(glob.glob(os.path.join(attempts_dir, "*.json")))
  else:
    attempts = sorted(glob.glob(os.path.join(path, "*.json")))
  if not attempts:
    raise ValueError(f"{path}: no summary.json, result.json or attempt files")
  for p in attempts:
    with open(p, encoding="utf-8") as f:
      a = json.load(f)
    _add(run, a["instance_id"], a.get("reward"), a.get("status") == "ERROR")
  return run


def wilson(k: int, n: int, z: float = _Z95) -> tuple[float, float]:
  """Wilson score interval for k successes out of n."""
  if n == 0:
    return 0.0, 1.0
  p = k / n
  denom = 1 + z * z / n
  center = (p + z * z / (2 * n)) / denom
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
  return max(0.0, center - half), min(1.0, center + half)


def newcombe_paired(
    both: int, a_only: int, b_only: int, neither: int, z: float = _Z95
) -> tuple[float, float, float]:
  """Paired difference p_A - p_B and its interval (Newcombe 1998, method 10)."""
  n = both + a_only + b_only + neither
  if n == 0:
    return 0.0, -1.0, 1.0
  p1, p2 = (both + a_only) / n, (both + b_only) / n
  l1, u1 = wilson(both + a_only, n, z)
  l2, u2 = wilson(both + b_only, n, z)
  denom = (both + a_only) * (b_only + neither) * (both + b_only)
  denom *= a_only + neither
  cross = both * neither - a_only * b_only
  if cross > n / 2:
    cross -= n / 2
  elif cross > 0:
    cross = 0
  phi = cross / math.sqrt(denom) if denom else 0.0
  diff = p1 - p2
  lower = diff - math.sqrt(
      max(
          0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
      )
  )
  upper = diff + math.sqrt(
      max(
          0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
      )
  )
  return diff, max(-1.0, lower), min(1.0, upper)


def mcnemar_exact(a_only: int, b_only: int) -> float:
  """Two-sided exact McNemar p-value (binomial test on discordant tasks)."""
  m = a_only + b_only
  if m == 0:
    return 1.0
  k = min(a_only, b_only)
  tail = sum(math.comb(m, i) for i in range(k + 1)) / 2**m
  return min(1.0, 2 * tail)


def compare(a: Run, b: Run) -> dict[str, Any]:
  """Returns the per-task comparison of two runs as a JSON-able dict."""
  scored_a = {t for t, r in a.rewards.items() if r}
  scored_b = {t for t, r in b.rewards.items() if r}
  common = sorted(scored_a & scored_b)
  cells = {"both": [], "a_only": [], "b_only": [], "neither": []}
  for t in common:
    sa, sb = a.solved(t), b.solved(t)
    key = (
        "both"
        if sa and sb
        else "a_only"
        if sa
        else "b_only"
        if sb
        else ("neither")
    )
    cells[key].append(t)
  both, a_only, b_only, neither = (len(cells[k]) for k in cells)
  n = len(common)
  agree = (both + neither) / n if n else 0.0
  pa, pb = (both + a_only) / n if n else 0.0, (both + b_only) / n if n else 0.0
  expected = pa * pb + (1 - pa) * (1 - pb)
  kappa = (agree - expected) / (1 - expected) if expected < 1 else 1.0
  diff, lo, hi = newcombe_paired(both, a_only, b_only, neither)
  return {
      "a": a.name,
      "b": b.name,
      "tasks": {
          "a": len(a.rewards),
          "b": len(b.rewards),
          "common": n,
          "only_in_a": sorted(set(a.rewards) - set(b.rewards)),
          "only_in_b": sorted(set(b.rewards) - set(a.rewards)),
          "dropped_infra_a": sorted(set(a.rewards) - scored_a),
          "dropped_infra_b": sorted(set(b.rewards) - scored_b),
      },
      "table": {"both": both, "a_only": a_only, "b_only": b_only,
                "neither": neither},
      "agreement": round(agree, 4),
      "cohen_kappa": round(kappa, 4),
      "solve_rate": {
          a.name: {"solved": both + a_only, "rate": round(pa, 4),
                   "wilson95": [round(x, 4) for x in wilson(both + a_only, n)]},
          b.name: {"solved": both + b_only, "rate": round(pb, 4),
                   "wilson95": [round(x, 4) for x in wilson(both + b_only, n)]},
      },
      "difference": {"a_minus_b": round(diff, 4),
                     "newcombe95": [round(lo, 4), round(hi, 4)],
                     "mcnemar_exact_p": round(mcnemar_exact(a_only, b_only),
                                              4)},
      "disagreements": {f"{a.name}_only": cells["a_only"],
                        f"{b.name}_only": cells["b_only"]},
  }  # fmt: skip


def render(c: dict[str, Any]) -> str:
  """Returns a plain-text report of `compare()` output."""
  a, b, t, tab = c["a"], c["b"], c["tasks"], c["table"]
  ra, rb = c["solve_rate"][a], c["solve_rate"][b]
  d = c["difference"]
  lines = [
      (
          f"Tasks: {a} {t['a']}, {b} {t['b']}, compared {t['common']}"
          f" (only in {a}: {len(t['only_in_a'])}, only in {b}:"
          f" {len(t['only_in_b'])}, dropped as infra errors: {a}"
          f" {t['dropped_infra_a']}, {b} {t['dropped_infra_b']})"
      ),
      (
          f"Both solved {tab['both']}, only {a} {tab['a_only']},"
          f" only {b} {tab['b_only']}, neither {tab['neither']}"
      ),
      f"Agreement {c['agreement']:.1%}, Cohen's kappa {c['cohen_kappa']:.2f}",
  ]
  for name, r in ((a, ra), (b, rb)):
    lo, hi = r["wilson95"]
    lines.append(
        f"{name}: {r['solved']}/{t['common']} = {r['rate']:.1%}"
        f" (Wilson 95% {lo:.1%}..{hi:.1%})"
    )
  lo, hi = d["newcombe95"]
  lines.append(
      f"Difference {a} - {b}: {d['a_minus_b']:+.1%} (Newcombe paired 95%"
      f" {lo:+.1%}..{hi:+.1%}), exact McNemar p = {d['mcnemar_exact_p']:.3f}"
  )
  for key, tasks in c["disagreements"].items():
    lines.append(f"Solved {key.replace('_', ' ')} ({len(tasks)}): "
                 + (", ".join(tasks) or "-"))  # fmt: skip
  return "\n".join(lines)


def load_sources(paths: list[str], name: str) -> Run:
  """Merges several sources; later ones replace a task's earlier trials."""
  run = Run(name=name, rewards={}, infra={})
  for path in paths:
    part = load_run(path, name)
    for task in part.rewards:
      run.rewards[task] = part.rewards[task]
      run.infra.pop(task, None)
      if task in part.infra:
        run.infra[task] = part.infra[task]
  return run


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument(
      "--a",
      required=True,
      action="append",
      help="Run A: file or directory (repeat to merge a rerun).",
  )
  p.add_argument(
      "--b",
      required=True,
      action="append",
      help="Run B: file or directory (repeat to merge a rerun).",
  )
  p.add_argument("--a-name", default="A")
  p.add_argument("--b-name", default="B")
  p.add_argument("--json", help="Also write the comparison here as JSON.")
  args = p.parse_args(argv)
  c = compare(
      load_sources(args.a, args.a_name), load_sources(args.b, args.b_name)
  )
  print(render(c))
  if args.json:
    with open(args.json, "w", encoding="utf-8") as f:
      json.dump(c, f, indent=2)
  return 0


if __name__ == "__main__":
  sys.exit(main())
