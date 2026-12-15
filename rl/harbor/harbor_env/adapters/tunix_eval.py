"""Shared eval row, summary, and checkpoint helpers for Tunix Mode 1 eval.

Used by `harbor_env.adapters.tunix_eval_recipe` to read JSONL dataset rows
(`{"instance_id", "env_config"}`), format per-attempt result rows, compute
`pass@k` summaries and per-task pass-rate JSONL records, resolve MaxText
checkpoint directories, and filter deleted FP8 source arrays during weight
transfer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import os
from typing import Any

# Statuses whose trajectories end without a verifier run (reward 0).
UNGRADED_STATUSES = frozenset({"TIMEOUT", "ENV_TIMEOUT", "FAILED"})
CONTEXT_LIMIT_STATUS = "MAX_CONTEXT_LIMIT_REACHED"
# Tunix's vLLM sampler error when a turn cannot fit in max_model_len.
_CONTEXT_OVERFLOW = "exceeds max_model_len"


# ---------------------------------------------------------------------- rows


def _open(path: str, mode: str = "r"):
  if "://" in path:
    import fsspec  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    return fsspec.open(path, mode).open()
  if "w" in mode:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
  return open(path, mode)


def _exists(path: str) -> bool:
  if "://" in path:
    import fsspec  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    fs, p = fsspec.core.url_to_fs(path)
    return fs.exists(p)
  return os.path.exists(path)


def load_rows(path: str, tasks_limit: int = 0) -> list[dict[str, Any]]:
  """Reads and checks `{"instance_id", "env_config"}` rows."""
  rows = []
  with _open(path) as f:
    for line_no, line in enumerate(f, 1):
      if not line.strip():
        continue
      row = json.loads(line)
      config = row.get("env_config")
      if (
          not row.get("instance_id")
          or not isinstance(config, dict)
          or not config.get("task_dir")
          or not config.get("harness")
      ):
        raise ValueError(
            f"{path}:{line_no}: rows need instance_id and an env_config with"
            " task_dir and harness"
        )
      rows.append(row)
  if tasks_limit > 0:
    rows = rows[:tasks_limit]
  ids = [str(r["instance_id"]) for r in rows]
  if not ids or len(set(ids)) != len(ids):
    raise ValueError("The dataset must be nonempty with unique instance_id")
  return rows


def request_id(row: dict[str, Any], attempt: int) -> str:
  return f"{row['instance_id']}__{attempt}"


def result_row(
    row: dict[str, Any], attempt: int, response: Any, seconds: float
) -> dict[str, Any]:
  """One attempt's result (keys follow Tunix's DeepSWE eval rows)."""
  out: dict[str, Any] = {
      "request_id": request_id(row, attempt),
      "instance_id": str(row["instance_id"]),
      "attempt": attempt,
      "agent_name": "harbor_agent",
      "harness": row["env_config"]["harness"],
      "wall_seconds": round(seconds, 1),
      "reward": 0.0,
      "resolved": False,
      "status": None,
      "error": None,
  }
  error = getattr(response, "error", None)
  payload = getattr(response, "payload", None)
  if error is not None or payload is None:
    message = str(getattr(error, "message", error) or "no trajectory")
    out["error"] = message
    # The sampler refuses a turn whose prompt plus reply cap is longer than
    # max_model_len: the model ran out of context, not an infra failure.
    if _CONTEXT_OVERFLOW in message:
      out["status"] = CONTEXT_LIMIT_STATUS
      out["verifier_ran"] = False
    else:
      out["status"] = "ERROR"
    return out
  traj = payload.traj
  reward = float(traj.get("trajectory_reward") or 0.0)
  status = str(traj.get("status", "")).rsplit(".", 1)[-1]
  out.update(
      reward=reward,
      resolved=reward > 0,
      status=status,
      verifier_ran=status not in UNGRADED_STATUSES,
      steps=len(traj.get("steps") or []) or traj.get("num_steps"),
      prompt_tokens=_length(traj.get("prompt_tokens")),
      episode_tokens=_length(traj.get("conversation_tokens")),
  )
  return out


def _length(tokens: Any) -> int | None:
  """Token count of a token sequence (list or array), or None."""
  try:
    return None if tokens is None else len(tokens)
  except TypeError:
    return None


def pass_at_k(n: int, c: int, k: int) -> float:
  """Unbiased pass@k estimator for `c` successes out of `n` attempts."""
  if n <= 0 or k <= 0 or k > n:
    return 0.0
  c = max(0, min(c, n))
  if n - c < k:
    return 1.0
  return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _numeric_mean(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
  """Arithmetic mean of non-bool numeric values for `key`, or None."""
  values = [
      float(r[key])
      for r in rows
      if isinstance(r.get(key), (int, float))
      and not isinstance(r.get(key), bool)
  ]
  return sum(values) / len(values) if values else None


def task_pass_rates(
    rows: Sequence[Mapping[str, Any]],
    instance_ids: Sequence[str],
    attempts: int,
) -> list[dict[str, Any]]:
  """Builds per-task pass-rate rows in `instance_ids` order."""
  by_id: dict[str, list[Mapping[str, Any]]] = {i: [] for i in instance_ids}
  for r in rows:
    by_id.setdefault(str(r["instance_id"]), []).append(r)
  records: list[dict[str, Any]] = []
  for instance_id, rs in by_id.items():
    resolved = sum(1 for r in rs if r.get("resolved"))
    errors = sum(1 for r in rs if r.get("status") == "ERROR")
    ungraded = sum(1 for r in rs if r.get("status") in UNGRADED_STATUSES)
    non_error = len(rs) - errors
    status_counts: dict[str, int] = {}
    for r in rs:
      key = str(r.get("status"))
      status_counts[key] = status_counts.get(key, 0) + 1
    records.append({
        "instance_id": instance_id,
        "attempts": attempts,
        "completed": len(rs),
        "non_error": non_error,
        "resolved": resolved,
        "errors": errors,
        "ungraded": ungraded,
        "pass_rate": resolved / attempts if attempts > 0 else 0.0,
        "non_error_pass_rate": resolved / non_error if non_error > 0 else None,
        "mean_reward": (
            sum(float(r.get("reward") or 0.0) for r in rs) / attempts
            if attempts > 0
            else 0.0
        ),
        "mean_turns": _numeric_mean(rs, "steps"),
        "mean_episode_tokens": _numeric_mean(rs, "episode_tokens"),
        "status_counts": status_counts,
    })
  return records


def write_pass_rates(
    output_dir: str,
    rows: Sequence[Mapping[str, Any]],
    instance_ids: Sequence[str],
    attempts: int,
) -> list[dict[str, Any]]:
  """Writes per-task pass-rate JSONL records to `<output_dir>/passrates.jsonl`."""
  records = task_pass_rates(rows, instance_ids, attempts)
  path = f"{output_dir.rstrip('/')}/passrates.jsonl"
  with _open(path, "w") as f:
    for record in records:
      f.write(json.dumps(record) + "\n")
  return records


def summarize(
    rows: list[dict[str, Any]],
    instance_ids: list[str],
    attempts: int,
) -> dict[str, Any]:
  """pass@k over all expected attempts (missing and failed count as misses)."""
  by_id: dict[str, list[dict[str, Any]]] = {i: [] for i in instance_ids}
  for r in rows:
    by_id.setdefault(r["instance_id"], []).append(r)
  resolved_ids = sorted(
      i for i, rs in by_id.items() if any(r.get("resolved") for r in rs)
  )
  status_counts: dict[str, int] = {}
  for r in rows:
    status_counts[str(r.get("status"))] = (
        status_counts.get(str(r.get("status")), 0) + 1
    )
  expected = len(instance_ids) * attempts
  resolved_counts = [
      sum(1 for r in rs if r.get("resolved")) for rs in by_id.values()
  ]
  pass_k_keys: dict[str, float] = {}
  for k in (1, 4, 8):
    if attempts >= k:
      if instance_ids:
        mean_pass = sum(
            pass_at_k(attempts, c, k) for c in resolved_counts
        ) / len(instance_ids)
      else:
        mean_pass = 0.0
      pass_k_keys[f"pass_at_{k}"] = mean_pass
  pass_k_keys[f"pass_at_{attempts}"] = (
      len(resolved_ids) / len(instance_ids) if instance_ids else 0.0
  )
  return {
      "instances": len(instance_ids),
      "attempts_per_instance": attempts,
      "expected_attempts": expected,
      "completed_attempts": len(rows),
      "missing_attempts": expected - len(rows),
      "error_attempts": sum(1 for r in rows if r.get("status") == "ERROR"),
      "ungraded_attempts": sum(
          1 for r in rows if r.get("status") in UNGRADED_STATUSES
      ),
      "resolved_attempts": sum(1 for r in rows if r.get("resolved")),
      "resolved_instances": len(resolved_ids),
      "resolved_instance_ids": resolved_ids,
      **pass_k_keys,
      "mean_reward": (
          sum(r.get("reward", 0.0) for r in rows) / expected if expected else 0
      ),
      "mean_turns": _numeric_mean(rows, "steps"),
      "mean_episode_tokens": _numeric_mean(rows, "episode_tokens"),
      "status_counts": status_counts,
      "episode_tokens_max": max(
          (r["episode_tokens"] for r in rows if r.get("episode_tokens")),
          default=None,
      ),
      "complete": len(rows) == expected,
  }


# ------------------------------------------------------------------- model


def _skip_deleted_source_arrays() -> None:
  """Lets Tunix's weight transfer skip source arrays the FP8 converter freed.

  The FP8 conversion deletes bf16 source arrays as it quantizes them, and the
  image's `tunix.generate.utils._collect_src_buffer_ids` then fails on them
  ("Array has been deleted"). Filter deleted arrays out before it runs.
  """
  # pylint: disable=g-import-not-at-top
  from tunix.generate import utils  # pyrefly: ignore[missing-import]
  # pylint: enable=g-import-not-at-top

  collect = utils._collect_src_buffer_ids  # pylint: disable=protected-access
  if getattr(collect, "_trellis_skips_deleted", False):
    return

  def is_deleted(value: Any) -> bool:
    arr = value.value if hasattr(value, "value") else value
    return bool(getattr(arr, "is_deleted", lambda: False)())

  def collect_live(src_flat, *args, **kwargs):
    live = {k: v for k, v in src_flat.items() if not is_deleted(v)}
    return collect(live, *args, **kwargs)

  collect_live._trellis_skips_deleted = True  # pylint: disable=protected-access
  utils._collect_src_buffer_ids = collect_live  # pylint: disable=protected-access


def _resolve_checkpoint(path: Any) -> Any:
  """`.../item` -> `.../items`; a composite dir -> its params subdir."""
  if not path.exists() and str(path).rstrip("/").endswith("/item"):
    alt = type(path)(str(path).rstrip("/") + "s")
    if alt.exists():
      path = alt
  if not path.exists():
    raise FileNotFoundError(f"MaxText checkpoint not found: {path}")
  if not (path / "_METADATA").exists():
    for sub in ("model_params", "items", "default"):
      if (path / sub / "_METADATA").exists():
        return path / sub
  return path
