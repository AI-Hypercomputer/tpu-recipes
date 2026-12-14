"""Per-trial sandbox claim records and a warm-hit / acquire-latency summary.

`AgentSandboxEnvironment` appends one JSON line per claim to
`<trial dir>/agent_sandbox_claims.jsonl` (a trial with a separate verifier
environment has two). A claim counts as a **warm hit** when its pod was created
before the claim was requested, i.e. a warm pool had it ready; a pod created
after the request was started for this claim (cold). The comparison uses the
API server's pod creation time and the driver's clock, so it assumes the two
agree to within about a second (true for in-cluster drivers).

Summarize a Harbor jobs directory with:

  python -m harbor_env.harbor.claim_stats jobs/
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any

CLAIM_LOG = "agent_sandbox_claims.jsonl"


def record(trial_dir: str | pathlib.Path, entry: Mapping[str, Any]) -> None:
  """Appends one claim record to `trial_dir`'s claim log."""
  path = pathlib.Path(trial_dir) / CLAIM_LOG
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(dict(entry), sort_keys=True) + "\n")


def load(paths: Iterable[str | pathlib.Path]) -> list[dict[str, Any]]:
  """Reads every claim record under `paths` (jobs, job or trial directories)."""
  entries: list[dict[str, Any]] = []
  for root in paths:
    root = pathlib.Path(root)
    logs = [root] if root.is_file() else sorted(root.rglob(CLAIM_LOG))
    for log in logs:
      for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
          entries.append(json.loads(line))
  return entries


def _percentile(sorted_values: Sequence[float], q: float) -> float:
  """Nearest-rank percentile of non-empty, sorted values."""
  rank = max(1, math.ceil(q * len(sorted_values)))
  return sorted_values[rank - 1]


@dataclasses.dataclass(frozen=True)
class ClaimSummary:
  """Warm-hit and acquire-latency statistics over claim records.

  Attributes:
    claims: Number of claim records.
    warm: Claims whose pod existed before the claim was requested.
    cold: Claims whose pod was created after the request.
    unknown: Claims whose pod creation time could not be read.
    warm_hit_rate: warm / (warm + cold), or None without classified claims.
    planned_claims: Claims whose image was in the task manifest (prewarmed).
    planned_warm_hit_rate: The warm-hit rate over planned claims only.
    acquire_s_p50: Median seconds from claim request to claimed sandbox.
    acquire_s_p95: 95th percentile of the same.
    acquire_s_max: Maximum of the same.
  """

  claims: int
  warm: int
  cold: int
  unknown: int
  warm_hit_rate: float | None
  planned_claims: int
  planned_warm_hit_rate: float | None
  acquire_s_p50: float | None
  acquire_s_p95: float | None
  acquire_s_max: float | None


def _rate(entries: Sequence[Mapping[str, Any]]) -> float | None:
  classified = [e["warm"] for e in entries if e.get("warm") is not None]
  return sum(classified) / len(classified) if classified else None


def summarize(entries: Sequence[Mapping[str, Any]]) -> ClaimSummary:
  """Returns warm-hit and latency statistics for claim records."""
  latencies = sorted(
      float(e["acquire_s"]) for e in entries if e.get("acquire_s") is not None
  )
  planned = [e for e in entries if e.get("planned")]
  return ClaimSummary(
      claims=len(entries),
      warm=sum(1 for e in entries if e.get("warm")),
      cold=sum(
          1 for e in entries if e.get("warm") is not None and not e["warm"]
      ),
      unknown=sum(1 for e in entries if e.get("warm") is None),
      warm_hit_rate=_rate(entries),
      planned_claims=len(planned),
      planned_warm_hit_rate=_rate(planned),
      acquire_s_p50=_percentile(latencies, 0.5) if latencies else None,
      acquire_s_p95=_percentile(latencies, 0.95) if latencies else None,
      acquire_s_max=latencies[-1] if latencies else None,
  )


def format_summary(summary: ClaimSummary) -> str:
  """Returns a one-line human-readable summary."""

  def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"

  def sec(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}s"

  return (
      f"sandbox claims: {summary.claims}; warm hits {summary.warm}/"
      f"{summary.warm + summary.cold} ({pct(summary.warm_hit_rate)}), unknown"
      f" {summary.unknown}; prewarmed images {summary.planned_claims} claims,"
      f" warm-hit rate {pct(summary.planned_warm_hit_rate)}; acquire p50"
      f" {sec(summary.acquire_s_p50)}, p95 {sec(summary.acquire_s_p95)}, max"
      f" {sec(summary.acquire_s_max)}"
  )


def main(argv: Sequence[str] | None = None) -> int:
  """Prints the summary for the given directories (default `jobs`)."""
  paths = list(sys.argv[1:] if argv is None else argv) or ["jobs"]
  print(format_summary(summarize(load(paths))))
  return 0


if __name__ == "__main__":
  sys.exit(main())
