r"""Rollout-only Mode 1 evaluation on any Tunix `deployment/launch` YAML recipe.

Runs evaluation with zero trainer TPUs by reusing Tunix's recipe launcher
(`tunix/deployment/launch/`, or legacy `tunix/dist_rl/launch/`) for only the
orchestrator and rollout nodes:

* Orchestrator (`cluster_config.roles.orchestrator.main`):
  `harbor_env.adapters.tunix_eval_recipe.main`. Loads a Harbor mixture
  (`data_config.mixture`, 1 ordered pass, `shuffle=False`) or a `tunix_eval`
  JSONL dataset (`data_config.dataset`), skips attempts already present under
  `<output_dir>/attempts/<request_id>.json`, waits ONLY for rollout workers
  (never a trainer), optionally warms sandbox pools via
  `tunix_train.DispatchWarmer` for mixtures with `claim_only=True`, dynamically
  dispatches `(row, attempt)` rollouts across active workers via
  `ActorHandle.dispatch_task` + `poll_responses` with retry and late-worker
  pickup, writes per-attempt JSON rows (`tunix_eval.result_row` schema), and
  writes `<output_dir>/summary.json` (`tunix_eval.summarize` schema) plus
  `<output_dir>/passrates.jsonl` (`tunix_eval.task_pass_rates` schema).
* Rollout (`cluster_config.roles.rollout.main`):
  * For Hugging Face / PyTorch TPU recipes (`rollout_model_config.model_source`
    != `"maxtext"`), use Tunix's stock `tunix.deployment.nodes.rollout.main`
    (or legacy `tunix.dist_rl.launch.nodes.rollout.main`)
    unchanged with `weight_sync_config.mode=none`.
  * For MaxText Orbax checkpoints (`rollout_model_config.model_source=maxtext`),
    set `rollout_engine=inprocess_vllm`, `weight_sync_config.mode=raiden` (to
    satisfy `resolve_config._validate_rollout_weights`), and
    `cluster_config.roles.rollout.main=
    harbor_env.adapters.tunix_eval_recipe.rollout_main`. `rollout_main` forces
    `WeightSyncMode.NONE` and `partial_rollout=False` on `RolloutConfig` and
    loads the checkpoint from `actor_model_config.model_path` (either in-memory
    scanned conversion via `tunix_maxtext.load_and_convert_scanned_checkpoint`
    or unscanned `load_parameters_path`).

`data_config` keys (other recipe keys are ignored):
  mixture: Harbor mixture file (local path or fsspec URI). Mutually exclusive
    with `dataset`.
  dataset: `tunix_eval` JSONL file (local path or fsspec URI). Mutually
    exclusive with `mixture`.
  output_dir: Local path or fsspec URI for `attempts/*.json`, `summary.json`,
    and `passrates.jsonl`. Required for `main()`.
  attempts: Attempts per task instance (default 1).
  tasks_limit: Maximum number of task rows to evaluate, 0 for all (default 0).
  environment_kwargs: `AgentSandboxEnvironment` keyword overrides (cannot
    override `namespace`).
  eval_maxtext_scan_layers: For `rollout_main` on MaxText checkpoints: `true`
    (scanned in-memory conversion), `false` (unscanned direct load), or `"auto"`
    (default; inspects `_METADATA`).
  use_ocdbt_with_pathways: Whether `rollout_main` overrides Orbax's `jax.Array`
    handler for OCDBT checkpoints (default True).
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import importlib
import importlib.util
import json
import logging
import os
import sys
import time
import types
from typing import Any

from harbor_env.adapters import tunix_eval
from harbor_env.adapters import tunix_maxtext
from harbor_env.adapters import tunix_recipe
from harbor_env.adapters import tunix_train

MIXTURE_KEY = "mixture"
DATASET_KEY = "dataset"
OUTPUT_DIR_KEY = "output_dir"
ATTEMPTS_KEY = "attempts"
TASKS_LIMIT_KEY = "tasks_limit"
SCAN_LAYERS_KEY = "eval_maxtext_scan_layers"
OCDBT_PATHWAYS_KEY = "use_ocdbt_with_pathways"

DEFAULT_POLL_TIMEOUT_S = 5.0
DEFAULT_WORKER_POLL_S = 1.0
_REGISTRATION_POLL_S = 1.0
_DEFAULT_CONCURRENT_GB = 96


def _is_missing_module(err: ModuleNotFoundError, module_name: str) -> bool:
  """Returns True when `err` reports `module_name` (or a parent) is absent."""
  missing = err.name
  return bool(missing) and (
      module_name == missing or module_name.startswith(f"{missing}.")
  )


def _has_module_spec(module_name: str) -> bool:
  """Checks if `module_name` exists without loading non-package parents."""
  if module_name in sys.modules:
    return sys.modules[module_name] is not None
  parts = module_name.split(".")
  for i in range(1, len(parts)):
    parent = ".".join(parts[:i])
    if parent in sys.modules:
      mod = sys.modules[parent]
      if mod is None or not hasattr(mod, "__path__"):
        return False
      continue
    try:
      spec = importlib.util.find_spec(parent)
    except ModuleNotFoundError as err:
      if _is_missing_module(err, parent):
        return False
      raise
    except ValueError:
      return False
    if spec is None or spec.submodule_search_locations is None:
      return False
  try:
    return importlib.util.find_spec(module_name) is not None
  except ModuleNotFoundError as err:
    if _is_missing_module(err, module_name):
      return False
    raise
  except ValueError:
    return False


def _import_tunix(new_name: str, legacy_name: str) -> Any:
  """Imports a Tunix module from its new layout, falling back to `dist_rl`."""
  if _has_module_spec(new_name):
    return importlib.import_module(new_name)
  return importlib.import_module(legacy_name)


# ------------------------------------------------------------ config & data


@dataclasses.dataclass(frozen=True)
class EvalSettings:
  """Validated recipe settings consumed by the Mode 1 eval orchestrator.

  Attributes:
    mixture: Harbor mixture URI/path, or None when using `dataset`.
    dataset: `tunix_eval` JSONL URI/path, or None when using `mixture`.
    output_dir: Destination directory/URI for `attempts/*.json`, `summary.json`,
      and `passrates.jsonl`.
    attempts: Number of attempts per task instance.
    tasks_limit: Max task instances to evaluate (0 means all).
    max_turns: Episode turn limit (`agentic_grpo_config.max_turns`).
    max_response_length: Episode response token budget
      (`rollout_config.total_generation_steps`).
    max_concurrency: Concurrent episodes per rollout worker
      (`agentic_grpo_config.max_concurrency`).
    min_rollouts: Minimum rollout replicas to wait for before dispatching.
    max_task_retries: Max retries per `(row, attempt)` after worker failure.
    min_active_rollout_grace_s: Seconds to wait for a replacement rollout worker
      when all active rollout workers disappear.
    environment_kwargs: `data_config.environment_kwargs` overrides.
    strip_think_blocks: Whether the recipe enables thinking mode
      (`chat_parser_config.enable_thinking`), defaulting `strip_think_blocks` to
      True on each request's `env_config` (and `harness_options.enable_think` to
      False for `openhands_tunix`) unless the row sets them.
    rollout_replicas: Total configured rollout replicas
      (`cluster_config.rollout_replicas`), used to size sandbox pre-warming.
  """

  mixture: str | None
  dataset: str | None
  output_dir: str
  attempts: int
  tasks_limit: int
  max_turns: int
  max_response_length: int
  max_concurrency: int
  min_rollouts: int
  max_task_retries: int
  min_active_rollout_grace_s: float
  environment_kwargs: Mapping[str, Any]
  strip_think_blocks: bool = False
  rollout_replicas: int = 1


def _parse_int(value: Any, name: str, *, minimum: int) -> int:
  """Parses a non-bool integer config setting with a lower bound."""
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"{name} must be an integer, got {value!r}")
  if value < minimum:
    raise ValueError(f"{name} must be >= {minimum}, got {value}")
  return value


def eval_settings(hp: Any) -> EvalSettings:
  """Reads and validates Mode 1 eval settings from a resolved recipe config.

  Args:
    hp: Tunix `DistHyperParameters` (`config`, `config_mapping`).

  Returns:
    Validated `EvalSettings`.

  Raises:
    ValueError: If `mixture`/`dataset`, `output_dir`, `TRELLIS_MIXTURE`,
      `environment_kwargs`, or numeric bounds are invalid.
  """
  data_config = hp.config_mapping("data_config")
  grpo = hp.config_mapping("agentic_grpo_config")
  rollout = hp.config_mapping("rollout_config")
  cluster = hp.config_mapping("cluster_config")

  mixture = data_config.get(MIXTURE_KEY) or None
  dataset = data_config.get(DATASET_KEY) or None
  if bool(mixture) == bool(dataset):
    raise ValueError(
        f"Set exactly one of data_config.{MIXTURE_KEY} or"
        f" data_config.{DATASET_KEY}; got mixture={mixture!r},"
        f" dataset={dataset!r}"
    )

  output_dir = str(data_config.get(OUTPUT_DIR_KEY) or "").strip()
  if not output_dir:
    raise ValueError(
        f"data_config.{OUTPUT_DIR_KEY} must be set to a local path or URI"
    )

  if mixture is not None:
    rollout_env = ((cluster.get("roles") or {}).get("rollout") or {}).get(
        "env"
    ) or {}
    rollout_mixture = rollout_env.get(tunix_train.MIXTURE_ENV)
    if rollout_mixture != mixture:
      raise ValueError(
          f"cluster_config.roles.rollout.env.{tunix_train.MIXTURE_ENV}="
          f"{rollout_mixture!r} must match data_config.{MIXTURE_KEY}="
          f"{mixture!r}: rollout workers stage the tasks it names"
      )

  environment_kwargs = dict(data_config.get("environment_kwargs") or {})
  # Reject `namespace` overrides consistently with `tunix_recipe`.
  tunix_recipe.resolve_environment_kwargs({}, environment_kwargs, environ={})

  attempts = _parse_int(
      data_config.get(ATTEMPTS_KEY, 1),
      f"data_config.{ATTEMPTS_KEY}",
      minimum=1,
  )
  tasks_limit = _parse_int(
      data_config.get(TASKS_LIMIT_KEY, 0),
      f"data_config.{TASKS_LIMIT_KEY}",
      minimum=0,
  )
  max_turns = _parse_int(
      grpo["max_turns"], "agentic_grpo_config.max_turns", minimum=1
  )
  max_response_length = _parse_int(
      rollout["total_generation_steps"],
      "rollout_config.total_generation_steps",
      minimum=1,
  )
  max_concurrency = _parse_int(
      grpo["max_concurrency"], "agentic_grpo_config.max_concurrency", minimum=1
  )

  rollout_replicas = _parse_int(
      cluster["rollout_replicas"], "cluster_config.rollout_replicas", minimum=1
  )
  raw_min_rollouts = cluster.get("min_rollout_replicas")
  if raw_min_rollouts is None:
    min_rollouts = rollout_replicas
  else:
    min_rollouts = _parse_int(
        raw_min_rollouts, "cluster_config.min_rollout_replicas", minimum=1
    )

  ft = cluster.get("fault_tolerance") or {}
  ft_enabled = bool(ft.get("enabled", True))
  raw_retries = ft.get("max_task_retries", 1)
  if ft_enabled:
    max_task_retries = _parse_int(
        raw_retries,
        "cluster_config.fault_tolerance.max_task_retries",
        minimum=0,
    )
  else:
    max_task_retries = 0
  grace_s = float(ft.get("min_active_rollout_grace_s", 900.0))

  return EvalSettings(
      mixture=str(mixture) if mixture is not None else None,
      dataset=str(dataset) if dataset is not None else None,
      output_dir=output_dir.rstrip("/"),
      attempts=attempts,
      tasks_limit=tasks_limit,
      max_turns=max_turns,
      max_response_length=max_response_length,
      max_concurrency=max_concurrency,
      min_rollouts=min_rollouts,
      max_task_retries=max_task_retries,
      min_active_rollout_grace_s=grace_s if ft_enabled else 0.0,
      environment_kwargs=environment_kwargs,
      strip_think_blocks=tunix_recipe.enable_thinking_from_hp(hp),
      rollout_replicas=rollout_replicas,
  )


def load_eval_rows(
    *,
    mixture: str | None = None,
    dataset: str | None = None,
    tasks_limit: int = 0,
    environment_kwargs: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], tunix_train.Mixture | None]:
  """Loads ordered eval rows from a Harbor mixture or `tunix_eval` JSONL.

  For a Harbor mixture, produces a single unshuffled pass across all tasks in
  source order with launcher environment defaults and `environment_kwargs`
  overrides applied. For a JSONL dataset, loads rows via `tunix_eval.load_rows`
  and merges launcher defaults and overrides into each row's
  `env_config.environment_kwargs` (defaulting `claim_only` to False unless set
  by the row or overrides, since JSONL runs do not start `DispatchWarmer`).

  Args:
    mixture: Harbor mixture path or fsspec URI.
    dataset: `tunix_eval` JSONL path or fsspec URI.
    tasks_limit: Maximum rows to return (0 returns all).
    environment_kwargs: `AgentSandboxEnvironment` keyword overrides.
    environ: Process environment (default `os.environ`).

  Returns:
    `(rows, resolved_mixture)`, where `resolved_mixture` is None for JSONL.

  Raises:
    ValueError: If neither or both of `mixture`/`dataset` are provided,
      `environment_kwargs` overrides `namespace`, or rows are empty / have
      duplicate `instance_id`s.
  """
  if bool(mixture) == bool(dataset):
    raise ValueError(
        f"Provide exactly one of {MIXTURE_KEY!r} or {DATASET_KEY!r}; got"
        f" mixture={mixture!r}, dataset={dataset!r}"
    )

  if mixture is not None:
    resolved = tunix_recipe.with_environment_kwargs(
        tunix_train.load_mixture(mixture), environment_kwargs, environ
    )
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for source in resolved.sources:
      logging.info(
          "Eval source %s: %d tasks, harness=%s, snapshot=%s",
          source.name,
          len(source.task_ids),
          source.harness,
          source.dataset_uri,
      )
      for task_id in source.task_ids:
        if task_id in seen_ids:
          raise ValueError(
              f"Duplicate task_id {task_id!r} in eval mixture {mixture!r}"
          )
        seen_ids.add(task_id)
        rows.append({
            "instance_id": task_id,
            "task_name": source.name,
            "env_config": tunix_train.request_env_config(
                resolved, source, task_id
            ),
        })
    if tasks_limit > 0:
      rows = rows[:tasks_limit]
    if not rows:
      raise ValueError(f"Eval mixture {mixture!r} produced no task rows")
    return rows, resolved

  assert dataset is not None
  raw_rows = tunix_eval.load_rows(dataset, tasks_limit)
  explicit_claim_only = bool(
      environment_kwargs and "claim_only" in environment_kwargs
  )
  resolved_rows: list[dict[str, Any]] = []
  for row in raw_rows:
    env_cfg = dict(row["env_config"])
    row_ek = dict(env_cfg.get("environment_kwargs") or {})
    merged_ek = tunix_recipe.resolve_environment_kwargs(
        row_ek, environment_kwargs, environ
    )
    if "claim_only" not in row_ek and not explicit_claim_only:
      merged_ek["claim_only"] = False
    env_cfg["environment_kwargs"] = merged_ek
    resolved_rows.append({
        **row,
        "task_name": str(row.get("task_name") or "harbor"),
        "env_config": env_cfg,
    })
  return resolved_rows, None


def create_dataset(
    *,
    mixture: str | None = None,
    dataset: str | None = None,
    tasks_limit: int = 0,
    environment_kwargs: Mapping[str, Any] | None = None,
    **unused: Any,
) -> Any:
  """Returns a 1-pass unshuffled `grain.MapDataset` of eval task records.

  Satisfies `resolve_config.validate_task` when
  `data_module=harbor_env.adapters.tunix_eval_recipe`.

  Args:
    mixture: Harbor mixture file (local path or fsspec URI).
    dataset: `tunix_eval` JSONL file (local path or fsspec URI).
    tasks_limit: Maximum rows to include (0 for all).
    environment_kwargs: Sandbox keyword overrides.
    **unused: Ignored `data_config` keys (such as `output_dir`, `attempts`,
      `shuffle`, or keys inherited from a training recipe).

  Returns:
    A `grain.MapDataset` yielding `{"prompt", "task_name", "metadata"}` records.
  """
  import grain  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  if unused:
    logging.info("Ignoring eval data_config keys %s", sorted(unused))
  rows, _ = load_eval_rows(
      mixture=mixture,
      dataset=dataset,
      tasks_limit=tasks_limit,
      environment_kwargs=environment_kwargs,
  )
  records = [
      {
          "prompt": str(row["instance_id"]),
          "task_name": str(row.get("task_name") or "harbor"),
          "metadata": {
              "instance_id": str(row["instance_id"]),
              tunix_train.SOURCE_KEY: str(row.get("task_name") or "harbor"),
              "env_config": row["env_config"],
              "agent_config": {},
          },
      }
      for row in rows
  ]
  return grain.MapDataset.range(len(records)).map(records.__getitem__)


# ----------------------------------------------------------- resume & summary


def attempt_path(output_dir: str, row: Mapping[str, Any], attempt: int) -> str:
  """Path/URI of one attempt's JSON result row."""
  rid = tunix_eval.request_id(dict(row), attempt)
  return f"{output_dir.rstrip('/')}/attempts/{rid}.json"


def partition_pending_jobs(
    rows: Sequence[Mapping[str, Any]],
    output_dir: str,
    attempts: int,
) -> tuple[list[tuple[dict[str, Any], int]], list[str]]:
  """Splits expected `(row, attempt)` jobs into pending vs already written.

  Args:
    rows: Eval task rows.
    output_dir: Eval output directory/URI.
    attempts: Attempts per task instance.

  Returns:
    `(pending_jobs, existing_request_ids)`.
  """
  pending: list[tuple[dict[str, Any], int]] = []
  existing: list[str] = []
  for row in rows:
    row_dict = dict(row)
    for attempt in range(attempts):
      path = attempt_path(output_dir, row_dict, attempt)
      # pylint: disable-next=protected-access
      if tunix_eval._exists(path):
        existing.append(tunix_eval.request_id(row_dict, attempt))
      else:
        pending.append((row_dict, attempt))
  return pending, existing


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
  """Writes indented JSON to a local path or fsspec URI."""
  # pylint: disable-next=protected-access
  with tunix_eval._open(path, "w") as f:
    f.write(json.dumps(payload, indent=1))


def _read_json(path: str) -> dict[str, Any]:
  """Reads JSON from a local path or fsspec URI."""
  # pylint: disable-next=protected-access
  with tunix_eval._open(path) as f:
    return json.load(f)


def write_eval_summary(
    output_dir: str,
    rows: Sequence[Mapping[str, Any]],
    attempts: int,
    completed_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
  """Merges pre-existing and newly written attempt rows into `summary.json`.

  Also writes per-task pass-rate rows to `<output_dir>/passrates.jsonl`.

  Args:
    output_dir: Eval output directory/URI.
    rows: Full list of eval task rows.
    attempts: Attempts per task instance.
    completed_by_id: Optional in-memory map of `request_id -> result_row` from
      the current run to avoid re-reading newly written files.

  Returns:
    The written summary dictionary (`tunix_eval.summarize` schema).
  """
  completed = completed_by_id or {}
  result_rows: list[dict[str, Any]] = []
  for row in rows:
    row_dict = dict(row)
    for attempt in range(attempts):
      rid = tunix_eval.request_id(row_dict, attempt)
      if rid in completed:
        result_rows.append(dict(completed[rid]))
        continue
      path = attempt_path(output_dir, row_dict, attempt)
      # pylint: disable-next=protected-access
      if tunix_eval._exists(path):
        result_rows.append(_read_json(path))
  instance_ids = [str(row["instance_id"]) for row in rows]
  summary = tunix_eval.summarize(result_rows, instance_ids, attempts)
  _write_json(f"{output_dir.rstrip('/')}/summary.json", summary)
  tunix_eval.write_pass_rates(output_dir, result_rows, instance_ids, attempts)
  return summary


# ----------------------------------------------------------- async dispatch


def build_rollout_request(
    row: Mapping[str, Any],
    attempt: int,
    *,
    max_turns: int,
    max_response_length: int,
    request_cls: Any,
    strip_think_blocks: bool = False,
) -> Any:
  """Builds a head-Tunix `RolloutRequest` for one eval attempt.

  Omits `episode_timeout` and `overlong_filter` from `metadata` because head
  Tunix rollout workers read them from `RolloutConfig` and reject them in
  request metadata.

  Args:
    row: Task row with `instance_id` and `env_config`.
    attempt: 0-based attempt index (`group_index`).
    max_turns: Episode turn limit.
    max_response_length: Cumulative episode response token budget.
    request_cls: `tunix.rl.common.datatypes.RolloutRequest` class.
    strip_think_blocks: When True, defaults `env_config["strip_think_blocks"]`
      to True (and `env_config["harness_options"]["enable_think"]` to False for
      `openhands_tunix`) without overriding explicit values on the row.
      `env_config["harness_options"]["enable_task_tracker"]` also defaults to
      False for `openhands_tunix` unless explicitly set on the row.

  Returns:
    Constructed `RolloutRequest`.
  """
  instance_id = str(row["instance_id"])
  rid = tunix_eval.request_id(dict(row), attempt)
  env_config = {"max_steps": max_turns, **row["env_config"]}
  if strip_think_blocks:
    env_config.setdefault("strip_think_blocks", True)
  if env_config.get("harness") == "openhands_tunix":
    harness_options = dict(env_config.get("harness_options") or {})
    harness_options.setdefault("enable_task_tracker", False)
    if strip_think_blocks:
      harness_options.setdefault("enable_think", False)
    env_config["harness_options"] = harness_options
  metadata: dict[str, Any] = {
      "instance_id": instance_id,
      "env_config": env_config,
      "agent_config": {},
  }
  if row.get("task_name"):
    metadata[tunix_train.SOURCE_KEY] = str(row["task_name"])
  return request_cls(
      request_id=rid,
      prompt=instance_id,
      prompt_id=instance_id,
      group_index=attempt,
      max_turns=max_turns,
      max_response_length=max_response_length,
      metadata=metadata,
  )


def _failed_response(message: str) -> Any:
  """Returns a response stand-in that `tunix_eval.result_row` maps to ERROR."""
  return types.SimpleNamespace(
      error=types.SimpleNamespace(message=message), payload=None
  )


def _unwrap_rollout_response(raw_result: Any) -> Any:
  """Unwraps the single `RolloutResponse` returned by `RolloutWorker.generate`."""
  if isinstance(raw_result, (list, tuple)):
    if len(raw_result) != 1:
      return _failed_response(
          f"Expected 1 RolloutResponse from worker, got {len(raw_result)}"
      )
    return raw_result[0]
  return raw_result


@dataclasses.dataclass
class _PendingJob:
  row: dict[str, Any]
  attempt: int
  retries: int = 0


@dataclasses.dataclass
class _InFlightJob:
  row: dict[str, Any]
  attempt: int
  retries: int
  started_at: float


@dataclasses.dataclass
class _WorkerState:
  worker_id: str
  handle: Any
  in_flight: dict[str, _InFlightJob] = dataclasses.field(default_factory=dict)
  poller_task: asyncio.Task[None] | None = None


def _default_is_transport_error(exc: BaseException, handle: Any) -> bool:
  """Fallback transport error check when `remote_execution` is not supplied."""
  return isinstance(exc, (ConnectionError, TimeoutError)) or bool(
      getattr(handle, "is_closed", False)
  )


async def dispatch_eval_jobs(
    cluster: Any,
    pending_jobs: Sequence[tuple[dict[str, Any], int]],
    settings: EvalSettings,
    completed_by_id: dict[str, dict[str, Any]],
    *,
    warming: Any = None,
    warming_batch_size: int = 1,
    task_index_by_id: Mapping[str, int] | None = None,
    poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
    worker_poll_s: float = DEFAULT_WORKER_POLL_S,
    request_cls: Any = None,
    active_status: Any = None,
    rollout_role: Any = None,
) -> int:
  """Dispatches all pending eval jobs across `ACTIVE` rollout workers.

  Uses `ActorHandle.dispatch_task` + `poll_responses` so long Harbor episodes
  never hit unary RPC deadlines. Dynamically picks up newly-`ACTIVE` late or
  restarted workers, respects `settings.max_concurrency` per worker, and
  requeues jobs from disconnected workers up to `settings.max_task_retries`.

  Args:
    cluster: `ClusterOrchestrator` (or test double with `.registry`).
    pending_jobs: `(row, attempt)` pairs not yet on disk.
    settings: Validated `EvalSettings`.
    completed_by_id: Dict updated in place with `request_id -> result_row`.
    warming: Optional `tunix_train.DispatchWarmer` to advance as tasks dispatch.
    warming_batch_size: Tasks per `DispatchWarmer` batch.
    task_index_by_id: Optional `instance_id -> dispatch_index` map for warming.
    poll_timeout_s: `poll_responses` long-poll timeout in seconds.
    worker_poll_s: Interval to check for newly-`ACTIVE` rollout workers.
    request_cls: `RolloutRequest` class (defaults to Tunix's).
    active_status: `AdmissionStatus.ACTIVE` (defaults to Tunix's).
    rollout_role: `Role.ROLLOUT` (defaults to Tunix's).

  Returns:
    Number of newly completed attempts that ended with status `"ERROR"`.

  Raises:
    RuntimeError: If all active rollout workers disappear past
      `settings.min_active_rollout_grace_s`.
  """
  if request_cls is None or active_status is None or rollout_role is None:
    datatypes = _import_tunix(
        "tunix.rl.common.datatypes", "tunix.dist_rl.common.datatypes"
    )
    worker_registry = _import_tunix(
        "tunix.rl.infra.orchestrator.worker_registry",
        "tunix.dist_rl.orchestrator.worker_registry",
    )

    request_cls = request_cls or datatypes.RolloutRequest
    active_status = active_status or worker_registry.AdmissionStatus.ACTIVE
    rollout_role = rollout_role or datatypes.Role.ROLLOUT

  try:
    remote_execution = _import_tunix(
        "tunix.rl.infra.worker.remote_execution",
        "tunix.dist_rl.worker.remote_execution",
    )

    is_transport_error_fn = (
        lambda exc, handle: remote_execution.is_transport_error(
            exc, handle=handle
        )
    )
  except ImportError:
    is_transport_error_fn = _default_is_transport_error

  queue: collections.deque[_PendingJob] = collections.deque(
      _PendingJob(row=row, attempt=attempt) for row, attempt in pending_jobs
  )
  active_workers: dict[Any, _WorkerState] = {}
  evicted_handles: set[Any] = set()
  pending_writes: set[asyncio.Task[None]] = set()
  write_errors: list[BaseException] = []
  done_event = asyncio.Event()
  progress_event = asyncio.Event()
  errors = 0
  highest_warming_batch = -1

  async def record_result(
      row: dict[str, Any], attempt: int, response: Any, wall_s: float
  ) -> None:
    nonlocal errors
    result = tunix_eval.result_row(row, attempt, response, wall_s)
    if result["status"] == "ERROR":
      errors += 1
    rid = result["request_id"]
    path = attempt_path(settings.output_dir, row, attempt)
    await asyncio.to_thread(_write_json, path, result)
    completed_by_id[rid] = result
    logging.info("Eval attempt %s", json.dumps(result))

  def _on_write_done(task: asyncio.Task[None]) -> None:
    pending_writes.discard(task)
    if not task.cancelled():
      exc = task.exception()
      if exc is not None:
        write_errors.append(exc)
    progress_event.set()

  def schedule_record(
      row: dict[str, Any], attempt: int, response: Any, wall_s: float
  ) -> None:
    task = asyncio.create_task(record_result(row, attempt, response, wall_s))
    pending_writes.add(task)
    task.add_done_callback(_on_write_done)

  async def evict_worker(handle: Any, reason: BaseException | str) -> None:
    state = active_workers.pop(handle, None)
    evicted_handles.add(handle)
    if state is None:
      return
    if (
        state.poller_task is not None
        and state.poller_task is not asyncio.current_task()
    ):
      state.poller_task.cancel()
    logging.warning(
        "Evicting rollout worker %s (%d in-flight jobs): %s",
        state.worker_id,
        len(state.in_flight),
        reason,
    )
    try:
      cluster.registry.unregister_handle(handle)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("Failed to unregister handle for %s", state.worker_id)
    orphans = list(state.in_flight.values())
    state.in_flight.clear()
    # Requeue front-first in reverse so original order stays near the warmer
    # window.
    for job in reversed(orphans):
      if job.retries < settings.max_task_retries:
        logging.info(
            "Requeuing %s (retry %d/%d) after worker %s failure",
            tunix_eval.request_id(job.row, job.attempt),
            job.retries + 1,
            settings.max_task_retries,
            state.worker_id,
        )
        queue.appendleft(
            _PendingJob(
                row=job.row, attempt=job.attempt, retries=job.retries + 1
            )
        )
      else:
        schedule_record(
            job.row,
            job.attempt,
            _failed_response(
                f"Rollout worker {state.worker_id} disconnected after"
                f" {job.retries} retry(ies): {reason}"
            ),
            time.monotonic() - job.started_at,
        )
    progress_event.set()

  async def poll_worker(state: _WorkerState) -> None:
    handle = state.handle
    while not done_event.is_set() and handle in active_workers:
      if not state.in_flight:
        await asyncio.sleep(min(0.05, worker_poll_s))
        continue
      try:
        exec_resp = await handle.poll_responses(timeout_s=poll_timeout_s)
      except asyncio.CancelledError:
        cur_task = asyncio.current_task()
        if (
            (cur_task is None or cur_task.cancelling() == 0)
            and handle in active_workers
            and getattr(handle, "is_closed", False)
        ):
          await evict_worker(handle, "handle closed during poll_responses")
          return
        raise
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if is_transport_error_fn(exc, handle):
          await evict_worker(handle, exc)
          return
        logging.exception(
            "Unexpected error polling rollout worker %s", state.worker_id
        )
        await evict_worker(handle, exc)
        return

      if exec_resp is None:
        continue

      job = state.in_flight.pop(exec_resp.request_id, None)
      if job is None:
        logging.warning(
            "Ignoring response for unknown request_id %r from %s",
            exec_resp.request_id,
            state.worker_id,
        )
        continue

      wall_s = time.monotonic() - job.started_at
      if exec_resp.error_message is not None:
        if (
            getattr(exec_resp, "retryable", False)
            and job.retries < settings.max_task_retries
        ):
          logging.warning(
              "Retryable remote error on %s from %s (%d/%d): %s",
              tunix_eval.request_id(job.row, job.attempt),
              state.worker_id,
              job.retries + 1,
              settings.max_task_retries,
              exec_resp.error_message,
          )
          queue.appendleft(
              _PendingJob(
                  row=job.row, attempt=job.attempt, retries=job.retries + 1
              )
          )
        else:
          err_type = exec_resp.error_type or "RemoteExecutionError"
          schedule_record(
              job.row,
              job.attempt,
              _failed_response(f"{err_type}: {exec_resp.error_message}"),
              wall_s,
          )
      else:
        raw_result = exec_resp.unwrap()
        rollout_resp = _unwrap_rollout_response(raw_result)
        schedule_record(job.row, job.attempt, rollout_resp, wall_s)
      progress_event.set()

  async def sync_active_workers() -> None:
    targets = cluster.registry.targets(rollout_role, statuses=(active_status,))
    live_handles = {handle for _, handle in targets}
    for handle in list(active_workers):
      if handle not in live_handles or getattr(handle, "is_closed", False):
        await evict_worker(handle, "worker handle no longer active in registry")
    for info, handle in targets:
      if (
          handle in active_workers
          or handle in evicted_handles
          or getattr(handle, "is_closed", False)
      ):
        continue
      state = _WorkerState(worker_id=info.worker_id, handle=handle)
      active_workers[handle] = state
      state.poller_task = asyncio.create_task(poll_worker(state))
      logging.info("Activated rollout worker %s for eval", info.worker_id)

  def has_in_flight() -> bool:
    return any(state.in_flight for state in active_workers.values())

  def pick_worker() -> _WorkerState | None:
    candidates = [
        state
        for state in active_workers.values()
        if len(state.in_flight) < settings.max_concurrency
        and not getattr(state.handle, "is_closed", False)
    ]
    if not candidates:
      return None
    return min(candidates, key=lambda s: (len(s.in_flight), s.worker_id))

  no_workers_since: float | None = None
  try:
    while queue or has_in_flight() or pending_writes:
      progress_event.clear()
      if write_errors:
        raise write_errors[0]
      await sync_active_workers()

      if active_workers:
        no_workers_since = None
      elif queue:
        now = time.monotonic()
        if no_workers_since is None:
          no_workers_since = now
          logging.warning(
              "No active rollout workers available (%d jobs pending); waiting"
              " up to %.1fs for recovery",
              len(queue),
              settings.min_active_rollout_grace_s,
          )
        elapsed = now - no_workers_since
        if elapsed >= settings.min_active_rollout_grace_s:
          raise RuntimeError(
              f"No active rollout workers available after {elapsed:.1f}s with"
              f" {len(queue)} eval job(s) remaining"
          )

      while queue:
        worker = pick_worker()
        if worker is None:
          break
        pending = queue.popleft()
        if warming is not None and task_index_by_id is not None:
          task_idx = task_index_by_id.get(str(pending.row["instance_id"]))
          if task_idx is not None:
            batch_idx = task_idx // max(1, warming_batch_size)
            if batch_idx > highest_warming_batch:
              highest_warming_batch = batch_idx
              warming.advance(batch_idx)

        req = build_rollout_request(
            pending.row,
            pending.attempt,
            max_turns=settings.max_turns,
            max_response_length=settings.max_response_length,
            request_cls=request_cls,
            strip_think_blocks=settings.strip_think_blocks,
        )
        dispatch_id = (
            req.request_id
            if pending.retries == 0
            else f"{req.request_id}__retry{pending.retries}"
        )
        started_at = time.monotonic()
        worker.in_flight[dispatch_id] = _InFlightJob(
            row=pending.row,
            attempt=pending.attempt,
            retries=pending.retries,
            started_at=started_at,
        )
        try:
          await worker.handle.dispatch_task(
              dispatch_id, "generate", requests=[req]
          )
        except asyncio.CancelledError as exc:
          cur_task = asyncio.current_task()
          if (cur_task is None or cur_task.cancelling() == 0) and (
              getattr(worker.handle, "is_closed", False)
              or worker.handle in evicted_handles
              or is_transport_error_fn(exc, worker.handle)
          ):
            await evict_worker(worker.handle, exc)
          else:
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
          if is_transport_error_fn(exc, worker.handle):
            await evict_worker(worker.handle, exc)
          elif worker.in_flight.pop(dispatch_id, None) is not None:
            schedule_record(
                pending.row,
                pending.attempt,
                _failed_response(
                    f"dispatch_task failed on {worker.worker_id}: {exc}"
                ),
                time.monotonic() - started_at,
            )

      if write_errors:
        raise write_errors[0]
      if not queue and not has_in_flight() and not pending_writes:
        break

      try:
        await asyncio.wait_for(progress_event.wait(), timeout=worker_poll_s)
      except asyncio.TimeoutError:
        pass
    if write_errors:
      raise write_errors[0]
  finally:
    done_event.set()
    tasks = [
        state.poller_task
        for state in active_workers.values()
        if state.poller_task is not None
    ]
    for task in tasks:
      task.cancel()
    if tasks:
      await asyncio.gather(*tasks, return_exceptions=True)
    if pending_writes:
      await asyncio.gather(*list(pending_writes), return_exceptions=True)

  return errors


# ------------------------------------------------------- orchestrator main


def _pin_control_plane_to_cpu() -> None:
  """Pins control-plane JAX to CPU unless `JAX_PLATFORMS` is already set."""
  import jax  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  if not jax.config.jax_platforms:
    jax.config.update("jax_platforms", "cpu")


def wait_for_rollout_workers(
    hp: Any,
    cluster: Any,
    discovery: Any,
    *,
    rpc_timeout_s: float,
    config_sha256: str,
    min_rollouts: int,
) -> None:
  """Waits ONLY for `min_rollouts` rollout workers (zero trainers).

  Rejects any registering worker whose `config_sha256` differs from the
  orchestrator's, matching `tunix.deployment.nodes.orchestrator`.

  Args:
    hp: Resolved `DistHyperParameters`.
    cluster: `ClusterOrchestrator`.
    discovery: Runtime discovery context.
    rpc_timeout_s: Per-RPC timeout for registered worker handles.
    config_sha256: Orchestrator's resolved config fingerprint.
    min_rollouts: Minimum rollout replicas to wait for.

  Raises:
    ValueError: If a worker resolved a different config.
    TimeoutError: If rollout workers do not register within `init_timeout_s`.
  """
  datatypes = _import_tunix(
      "tunix.rl.common.datatypes", "tunix.dist_rl.common.datatypes"
  )
  orchestrator_node = _import_tunix(
      "tunix.deployment.nodes.orchestrator",
      "tunix.dist_rl.launch.nodes.orchestrator",
  )

  rejected: list[ValueError] = []

  def register(hostname: str, port: int, metadata: bytes) -> None:
    try:
      # pylint: disable-next=protected-access
      orchestrator_node._check_worker_config(hostname, metadata, config_sha256)
    except ValueError as e:
      logging.warning("Rejected a worker registration: %s", e)
      if not rejected:
        rejected.append(e)
      raise
    cluster.registry.register_from_hostname(
        hostname, port, metadata, rpc_timeout_s=rpc_timeout_s
    )

  discovery.on_register(register)
  min_workers = {datatypes.Role.ROLLOUT: min_rollouts}
  init_timeout_s = hp.config_mapping("cluster_config")["init_timeout_s"]
  deadline = (
      None
      if init_timeout_s is None
      else time.monotonic() + float(init_timeout_s)
  )
  logging.info("Waiting for rollout workers to register: %s", min_workers)
  while not rejected:
    poll_s = _REGISTRATION_POLL_S
    if deadline is not None:
      poll_s = max(0.0, min(poll_s, deadline - time.monotonic()))
    try:
      cluster.registry.wait_for_workers(min_workers=min_workers, timeout=poll_s)
      break
    except TimeoutError as e:
      if rejected:
        break
      if deadline is not None and time.monotonic() >= deadline:
        registered = {
            role: len(cluster.registry.infos(role)) for role in min_workers
        }
        raise TimeoutError(
            "Rollout workers did not register within"
            f" cluster_config.init_timeout_s={init_timeout_s}s. Required:"
            f" {min_workers}, registered: {registered}."
        ) from e
  if rejected:
    raise rejected[0]
  logging.info("Registered rollout workers: %s", cluster.registry.infos())


def _fleet_runs(rows: Sequence[Mapping[str, Any]]) -> set[tuple[str, str]]:
  """`(namespace, run_id)` of the rows' in-cluster sandbox fleets."""
  runs = set()
  for row in rows:
    kwargs = row["env_config"].get("environment_kwargs") or {}
    if (
        str(kwargs.get("in_cluster")).lower() in ("1", "true")
        and kwargs.get("namespace")
        and kwargs.get("run_id")
    ):
      runs.add((kwargs["namespace"], kwargs["run_id"]))
  return runs


def _release_fleets(runs: set[tuple[str, str]]) -> None:
  """Deletes the fleets' claims, warm pools, templates and pods (by run id)."""
  from agent_sandbox_rl import reaper  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  for namespace, run_id in sorted(runs):
    try:
      counts = reaper.reap(run_id, namespace=namespace, in_cluster=True)
      logging.info("Released fleet %s/%s: %s", namespace, run_id, counts)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("Could not release fleet %s/%s", namespace, run_id)


def _start_eval_warming(
    resolved_mixture: tunix_train.Mixture | None,
    pending_jobs: Sequence[tuple[dict[str, Any], int]],
    settings: EvalSettings,
) -> tuple[Any, int, dict[str, int]]:
  """Starts `DispatchWarmer` for pending mixture tasks when `claim_only` is on.

  Args:
    resolved_mixture: Resolved `Mixture`, or None for JSONL eval.
    pending_jobs: Pending `(row, attempt)` pairs in dispatch order.
    settings: Validated `EvalSettings`.

  Returns:
    `(warming, batch_size, task_index_by_id)`. `warming` is None when not
    applicable or `claim_only` is False.
  """
  if resolved_mixture is None or not pending_jobs:
    return None, 1, {}

  unique_rows: list[dict[str, Any]] = []
  task_index_by_id: dict[str, int] = {}
  for row, _ in pending_jobs:
    iid = str(row["instance_id"])
    if iid not in task_index_by_id:
      task_index_by_id[iid] = len(unique_rows)
      unique_rows.append(row)

  items = [
      {
          "metadata": {
              tunix_train.SOURCE_KEY: str(row["task_name"]),
              "instance_id": str(row["instance_id"]),
          }
      }
      for row in unique_rows
  ]
  fleet_replicas = max(settings.min_rollouts, settings.rollout_replicas)
  cluster_slots = max(1, fleet_replicas * settings.max_concurrency)
  batch_size = max(1, min(len(items), cluster_slots // settings.attempts or 1))
  warming = tunix_train.start_dispatch_warming(
      resolved_mixture,
      items,
      batch_size=batch_size,
      num_generations=settings.attempts,
      max_staleness=0,
  )
  return warming, batch_size, task_index_by_id


def main(argv: list[str], context: Any = None) -> None:
  """Orchestrator entrypoint for Mode 1 rollout-only recipe evaluation.

  Invoked by `tunix.deployment.runtime.main` (or legacy
  `tunix.dist_rl.distributed.runtime.main`) when
  `cluster_config.roles.orchestrator.main=
  harbor_env.adapters.tunix_eval_recipe.main`.

  Args:
    argv: `override_config_file=...` and `section.key=value` overrides.
    context: Runtime `ProcessContext` providing the discovery API.
  """
  _pin_control_plane_to_cpu()
  datatypes = _import_tunix(
      "tunix.rl.common.datatypes", "tunix.dist_rl.common.datatypes"
  )
  resolve_config = _import_tunix(
      "tunix.deployment.launch.resolve_config",
      "tunix.dist_rl.launch.common.resolve_config",
  )
  node_utils = _import_tunix(
      "tunix.deployment.nodes.node_utils",
      "tunix.dist_rl.launch.nodes.node_utils",
  )
  orchestrator_node = _import_tunix(
      "tunix.deployment.nodes.orchestrator",
      "tunix.dist_rl.launch.nodes.orchestrator",
  )
  cluster_orchestrator = _import_tunix(
      "tunix.rl.infra.orchestrator.orchestrator",
      "tunix.dist_rl.orchestrator.orchestrator",
  )

  discovery = node_utils.require_discovery_context(context).ipc.discovery
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - [EvalOrchestrator] %(message)s",
      force=True,
  )
  hp = resolve_config.initialize(argv)
  resolve_config.validate_task(hp)
  if hp.config_mapping("cluster_config")["debug"]:
    logging.getLogger().setLevel(logging.DEBUG)
  config_sha256 = node_utils.log_resolved_config(hp, "orchestrator")
  node_utils.setup_otel_metrics(hp, "orchestrator", worker_id_str=None)

  settings = eval_settings(hp)
  rows, resolved_mixture = load_eval_rows(
      mixture=settings.mixture,
      dataset=settings.dataset,
      tasks_limit=settings.tasks_limit,
      environment_kwargs=settings.environment_kwargs,
  )
  pending_jobs, existing_ids = partition_pending_jobs(
      rows, settings.output_dir, settings.attempts
  )
  logging.info(
      "Eval plan: %d instances x %d attempts (%d existing, %d pending) -> %s",
      len(rows),
      settings.attempts,
      len(existing_ids),
      len(pending_jobs),
      settings.output_dir,
  )
  if not pending_jobs:
    summary = write_eval_summary(settings.output_dir, rows, settings.attempts)
    logging.info("All eval attempts already done; summary: %s", summary)
    return

  weight_sync_timeouts, rpc_timeout_s = (
      orchestrator_node.resolve_weight_sync_timeouts(hp)
  )
  ft = hp.config_mapping("cluster_config")["fault_tolerance"]
  budget = ft["poll_retry_budget_s"]
  ratio = ft["min_active_rollout_ratio"]
  cluster = cluster_orchestrator.ClusterOrchestrator(
      weight_sync_mode="none",
      trajectory_store_config=node_utils.trajectory_store_config(hp),
      weight_sync_timeouts=weight_sync_timeouts,
      fault_tolerance_config=datatypes.FaultToleranceConfig(
          enabled=bool(ft["enabled"]),
          max_task_retries=int(ft["max_task_retries"]),
          poll_retry_budget_s=None if budget is None else float(budget),
          min_active_rollout_ratio=None if ratio is None else float(ratio),
          min_active_rollout_grace_s=float(ft["min_active_rollout_grace_s"]),
      ),
  )
  stop_workers_on_exit = bool(
      hp.config_mapping("cluster_config")["stop_workers_on_exit"]
  )
  completed_by_id: dict[str, dict[str, Any]] = {}
  warming = None
  fleet_runs = _fleet_runs([row for row, _ in pending_jobs])
  try:
    with cluster_orchestrator.managed_cluster_teardown(
        cluster, stop_workers_on_exit=stop_workers_on_exit
    ):
      try:
        warming, warming_batch_size, task_index_by_id = _start_eval_warming(
            resolved_mixture, pending_jobs, settings
        )
        wait_for_rollout_workers(
            hp,
            cluster,
            discovery,
            rpc_timeout_s=rpc_timeout_s,
            config_sha256=config_sha256,
            min_rollouts=settings.min_rollouts,
        )
        logging.info("Bringing up rollout workers...")
        cluster.bring_up_workers(dummy_data=None)
        errors = asyncio.run(
            dispatch_eval_jobs(
                cluster,
                pending_jobs,
                settings,
                completed_by_id,
                warming=warming,
                warming_batch_size=warming_batch_size,
                task_index_by_id=task_index_by_id,
            )
        )
        logging.info(
            "Eval dispatch finished (%d newly completed, %d ERROR).",
            len(completed_by_id),
            errors,
        )
      finally:
        try:
          summary = write_eval_summary(
              settings.output_dir, rows, settings.attempts, completed_by_id
          )
          logging.info("Wrote eval summary: %s", json.dumps(summary))
        except Exception:  # pylint: disable=broad-exception-caught
          logging.exception(
              "Failed to write eval summary to %s", settings.output_dir
          )
        if warming is not None:
          try:
            warming.close()
          except Exception:  # pylint: disable=broad-exception-caught
            logging.exception("Could not close eval sandbox warm pools")
  finally:
    # Run after managed_cluster_teardown stops rollout workers so any on-demand
    # fallback pools created after warm-pool eviction cannot leak or race.
    if fleet_runs:
      try:
        _release_fleets(fleet_runs)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception(
            "Could not release eval sandbox fleets: %s", sorted(fleet_runs)
        )


# ------------------------------------------------ MaxText eval rollout main


@dataclasses.dataclass(frozen=True)
class CheckpointInfo:
  """Resolved MaxText Orbax checkpoint layout inspected from `_METADATA`.

  Attributes:
    path: Resolved checkpoint directory (with `_METADATA`).
    use_ocdbt: Whether the checkpoint uses OCDBT storage.
    use_zarr3: Whether the checkpoint uses Zarr3 storage.
    prefuse_moe: Whether the checkpoint stores pre-fused MoE `"wi"` weights.
    scan_layers: Whether the checkpoint has scanned layers (requires in-memory
      conversion via `tunix_maxtext.load_and_convert_scanned_checkpoint`).
  """

  path: str
  use_ocdbt: bool
  use_zarr3: bool
  prefuse_moe: bool
  scan_layers: bool


def parse_scan_layers(setting: Any, metadata_text: str | None = None) -> bool:
  """Resolves `eval_maxtext_scan_layers` (`bool` or `"auto"`) to a boolean.

  Args:
    setting: `data_config.eval_maxtext_scan_layers` value (`True`, `False`,
      `"auto"`, `None`, or `"true"`/`"false"`).
    metadata_text: Raw `_METADATA` file contents, used when `setting` is
      `"auto"` or `None`.

  Returns:
    True for scanned checkpoints (in-memory conversion), False for unscanned.

  Raises:
    ValueError: If `setting` is not a valid bool or `"auto"`.
  """
  if isinstance(setting, bool):
    return setting
  if setting is None:
    normalized = "auto"
  elif isinstance(setting, str):
    normalized = setting.strip().lower()
  else:
    raise ValueError(
        f"data_config.{SCAN_LAYERS_KEY} must be a bool or 'auto', got"
        f" {setting!r}"
    )
  if normalized in ("", "auto"):
    if (
        metadata_text
        and '"layers_0"' in metadata_text
        and '"layers"' not in metadata_text
    ):
      return False
    return True
  if normalized in ("true", "1"):
    return True
  if normalized in ("false", "0"):
    return False
  raise ValueError(
      f"data_config.{SCAN_LAYERS_KEY} must be a bool or 'auto', got {setting!r}"
  )


def _has_prefuse_moe_key(meta: Any) -> bool:
  """Returns True if parsed Orbax `_METADATA` contains a prefused MoE `wi` key."""
  if not isinstance(meta, Mapping):
    return False
  tree_meta = meta.get("tree_metadata")
  if isinstance(tree_meta, Mapping):
    for entry in tree_meta.values():
      if isinstance(entry, Mapping):
        key_meta = entry.get("key_metadata")
        if isinstance(key_meta, Sequence) and not isinstance(
            key_meta, (str, bytes)
        ):
          if any(
              isinstance(part, Mapping) and part.get("key") == "wi"
              for part in key_meta
          ):
            return True

  def _walk(node: Any) -> bool:
    if isinstance(node, Mapping):
      return any(
          k == "wi" or str(k).endswith("/wi") or _walk(v)
          for k, v in node.items()
      )
    if isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
      return any(_walk(item) for item in node)
    return False

  return _walk(meta.get("item_metadata"))


def inspect_maxtext_checkpoint(
    model_path: str,
    *,
    default_ocdbt: bool = False,
    default_zarr3: bool = False,
    scan_layers_setting: Any = "auto",
    path_cls: Any = None,
) -> CheckpointInfo:
  """Resolves a MaxText checkpoint path and inspects its `_METADATA`.

  Args:
    model_path: `actor_model_config.model_path` path or GCS URI.
    default_ocdbt: Fallback `checkpoint_storage_use_ocdbt`.
    default_zarr3: Fallback `checkpoint_storage_use_zarr3`.
    scan_layers_setting: `data_config.eval_maxtext_scan_layers`.
    path_cls: Optional `epath.Path` replacement for tests.

  Returns:
    Inspected `CheckpointInfo`.
  """
  if path_cls is None:
    from etils import epath  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    path_cls = epath.Path
  # pylint: disable=protected-access
  ckpt_path = tunix_eval._resolve_checkpoint(path_cls(model_path))
  use_ocdbt = bool(default_ocdbt)
  use_zarr3 = bool(default_zarr3)
  prefuse_moe = False
  meta_text: str | None = None
  metadata_file = ckpt_path / "_METADATA"
  if metadata_file.exists():
    meta_text = metadata_file.read_text()
    meta = json.loads(meta_text)
    use_ocdbt = bool(meta.get("use_ocdbt", use_ocdbt))
    use_zarr3 = bool(meta.get("use_zarr3", use_zarr3))
    prefuse_moe = _has_prefuse_moe_key(meta)
  use_ocdbt = use_ocdbt or (ckpt_path / "manifest.ocdbt").exists()
  scan_layers = parse_scan_layers(scan_layers_setting, meta_text)
  return CheckpointInfo(
      path=str(ckpt_path),
      use_ocdbt=use_ocdbt,
      use_zarr3=use_zarr3,
      prefuse_moe=prefuse_moe,
      scan_layers=scan_layers,
  )


def _enable_dp_attention(extra_add: Mapping[str, Any], dp_size: int) -> bool:
  """Reads `sharding.sharding_strategy.enable_dp_attention` or defaults."""
  sharding = extra_add.get("sharding")
  if isinstance(sharding, Mapping):
    strategy = sharding.get("sharding_strategy")
    if isinstance(strategy, Mapping) and "enable_dp_attention" in strategy:
      return bool(strategy["enable_dp_attention"])
  return dp_size > 1


def build_maxtext_eval_rollout_config(
    hp: Any,
    base_config: Any,
    ckpt: CheckpointInfo,
    *,
    weight_sync_none: Any,
) -> tuple[Any, dict[str, Any], bool]:
  """Adapts a rollout `RolloutConfig` for standalone MaxText Orbax evaluation.

  Forces `weight_sync_mode=WeightSyncMode.NONE` and `partial_rollout=False`,
  propagates `expert_parallel_size` and `rollout_vllm_enable_dp_attention` from
  the recipe, and keeps `rollout_vllm_init_with_random_weights=False`
  (`load_format=auto`) so MaxText takes `tpu_inference`'s standard
  `eval_shape` + `create_jit_model` init path (matching `VllmSampler`'s KV-cache
  sizing and JAX compilation cache keys), either with `load_parameters_path`
  unset (for scanned in-memory conversion) or pointed directly at `ckpt.path`
  (for unscanned checkpoints).

  Args:
    hp: Resolved `DistHyperParameters`.
    base_config: `RolloutConfig` returned by `rollout._rollout_config`.
    ckpt: Inspected `CheckpointInfo`.
    weight_sync_none: `WeightSyncMode.NONE` enum value.

  Returns:
    `(updated_config, scanned_pyconfig_overrides, fp8_moe)`.
  """
  axes = hp.mesh_axes("rollout_model_config")
  dp_size = max(1, int(axes["dp"]) * int(axes["fsdp"]))
  tp_size = int(axes["tp"])
  ep_size = int(axes["expert"])

  base_add = dict(base_config.rollout_vllm_additional_config or {})
  mt_base = dict(base_add.get("maxtext_config") or {})
  vllm_kwargs = dict(base_config.rollout_vllm_kwargs or {})
  extra_add = dict(vllm_kwargs.get("additional_config") or {})
  mt_extra = dict(extra_add.get("maxtext_config") or {})
  combined_mt = {**mt_base, **mt_extra}

  fp8_moe = bool(combined_mt.get("fp8_moe", False))
  dist_extra = (
      hp.config_mapping("dist_training_config").get("maxtext_extra_config")
      or {}
  )
  concurrent_gb = int(
      dist_extra.get("checkpoint_storage_concurrent_gb", _DEFAULT_CONCURRENT_GB)
  )

  # Strict MaxText pyconfig keys for `load_and_convert_scanned_checkpoint`
  # (excludes vLLM-adapter-only keys such as `fp8_moe`).
  actor_kwargs = hp.config_mapping("actor_model_config").get("kwargs") or {}
  scanned_overrides: dict[str, Any] = {
      "model_name": str(combined_mt["model_name"]),
      # Allow recipe keys (such as `base_num_kv_heads`, `weight_dtype`, or
      # `use_multimodal`) to differ from `{model_name}.yml`.
      "override_model_config": True,
      "allow_split_physical_axes": True,
      "enable_dp_attention": False,
      "remat_policy": "none",
      "weight_dtype": str(combined_mt.get("weight_dtype", "bfloat16")),
      "prefuse_moe_weights": True,
      "skip_jax_distributed_system": True,
      "log_config": False,
      "checkpoint_storage_use_ocdbt": ckpt.use_ocdbt,
      "checkpoint_storage_use_zarr3": ckpt.use_zarr3,
      "checkpoint_storage_concurrent_gb": concurrent_gb,
  }
  for opt_key in ("use_multimodal", "float32_gate_logits", "float32_logits"):
    if opt_key in combined_mt and combined_mt[opt_key] is not None:
      scanned_overrides[opt_key] = bool(combined_mt[opt_key])
  raw_kv_heads = actor_kwargs.get("base_num_kv_heads")
  if raw_kv_heads is not None and int(raw_kv_heads) > 0:
    scanned_overrides["base_num_kv_heads"] = int(raw_kv_heads)
  for tp_key in ("kv_tp_size", "moe_mlp_tp_size"):
    if dist_extra.get(tp_key) is not None:
      scanned_overrides[tp_key] = int(dist_extra[tp_key])

  mt_base.pop("load_parameters_path", None)
  mt_extra.pop("load_parameters_path", None)
  mt_base["scan_layers"] = False
  if not ckpt.scan_layers:
    mt_base["load_parameters_path"] = ckpt.path
    mt_base["checkpoint_storage_use_ocdbt"] = ckpt.use_ocdbt
    mt_base["checkpoint_storage_use_zarr3"] = ckpt.use_zarr3
    mt_base["checkpoint_storage_concurrent_gb"] = concurrent_gb
    for ckpt_key in (
        "checkpoint_storage_use_ocdbt",
        "checkpoint_storage_use_zarr3",
        "checkpoint_storage_concurrent_gb",
    ):
      mt_extra.pop(ckpt_key, None)

  base_add["maxtext_config"] = mt_base
  if extra_add:
    if "maxtext_config" in extra_add:
      extra_add["maxtext_config"] = mt_extra
    vllm_kwargs["additional_config"] = extra_add

  replace_kwargs: dict[str, Any] = {
      "weight_sync_mode": weight_sync_none,
      "partial_rollout": False,
      "tensor_parallel_size": tp_size,
      "data_parallel_size": dp_size,
      "expert_parallel_size": ep_size,
      "rollout_vllm_enable_dp_attention": _enable_dp_attention(
          extra_add, dp_size
      ),
      "rollout_vllm_init_with_random_weights": False,
      "rollout_vllm_additional_config": base_add,
      "rollout_vllm_kwargs": vllm_kwargs,
  }
  base_fields = {f.name for f in dataclasses.fields(base_config)}
  if "weight_sync_auto_h2d" in base_fields:
    replace_kwargs["weight_sync_auto_h2d"] = True
  if "overlong_filter" in base_fields:
    # Always grade truncated episodes in eval even if the training recipe
    # enables overlong_filter.
    replace_kwargs["overlong_filter"] = False
  updated = dataclasses.replace(base_config, **replace_kwargs)
  return updated, scanned_overrides, fp8_moe


def _register_ocdbt_array_handler_if_needed(
    ckpt: CheckpointInfo, *, use_ocdbt_with_pathways: bool
) -> None:
  """Registers Orbax's `ArrayHandler` for OCDBT checkpoints under Pathways."""
  if not (use_ocdbt_with_pathways and ckpt.use_ocdbt):
    return
  # pylint: disable=g-import-not-at-top
  import jax  # pyrefly: ignore[missing-import]
  from orbax.checkpoint._src.serialization import jax_array_handlers  # pyrefly: ignore[missing-import]
  from orbax.checkpoint._src.serialization import type_handler_registry  # pyrefly: ignore[missing-import]
  # pylint: enable=g-import-not-at-top

  type_handler_registry.register_type_handler(
      jax.Array, jax_array_handlers.ArrayHandler(), override=True
  )


def _attach_scanned_checkpoint_loader(
    sampler: Any,
    ckpt: CheckpointInfo,
    *,
    mesh_tp: int,
    scanned_overrides: Mapping[str, Any],
    fp8_moe: bool,
) -> None:
  """Hooks `sampler.initialize` to load and convert a scanned checkpoint."""
  orig_initialize = sampler.initialize
  loaded = False

  def initialize_and_load() -> None:
    nonlocal loaded
    orig_initialize()
    if loaded:
      return
    # pylint: disable-next=protected-access
    tunix_eval._skip_deleted_source_arrays()
    tunix_maxtext.load_and_convert_scanned_checkpoint(
        path=ckpt.path,
        sampler=sampler,
        mesh_tp=mesh_tp,
        ckpt_prefuse_moe=ckpt.prefuse_moe,
        maxtext_config_overrides=dict(scanned_overrides),
        fp8_moe=fp8_moe,
    )
    loaded = True

  sampler.initialize = initialize_and_load


def create_maxtext_eval_worker(
    hp: Any,
    worker_id: str,
    tokenizer: Any,
    *,
    rollout_node: Any = None,
    inprocess_vllm_sampler_mod: Any = None,
    rollout_worker_mod: Any = None,
    tokenizer_adapter_mod: Any = None,
    weight_sync_lib: Any = None,
    maxtext_vllm_adapter_mod: Any = None,
    inspect_checkpoint_fn: Callable[..., CheckpointInfo] | None = None,
    register_ocdbt_fn: Callable[..., None] | None = None,
) -> Any:
  """Builds a `RolloutWorker` that serves a MaxText Orbax checkpoint directly.

  Args:
    hp: Resolved `DistHyperParameters`.
    worker_id: Worker ID string for registration.
    tokenizer: Loaded Hugging Face tokenizer.
    rollout_node: Optional `tunix.deployment.nodes.rollout` (or legacy
      `tunix.dist_rl.launch.nodes.rollout`) override.
    inprocess_vllm_sampler_mod: Optional `inprocess_vllm_sampler` override.
    rollout_worker_mod: Optional `rollout_worker` override.
    tokenizer_adapter_mod: Optional `tokenizer_adapter` override.
    weight_sync_lib: Optional `weight_sync` override.
    maxtext_vllm_adapter_mod: Optional `maxtext_vllm_adapter` override.
    inspect_checkpoint_fn: Optional checkpoint inspector override.
    register_ocdbt_fn: Optional OCDBT handler registration override.

  Returns:
    Constructed `RolloutWorker`.

  Raises:
    ValueError: If the recipe is not a MaxText `inprocess_vllm` rollout or
      `actor_model_config.model_path` is empty.
  """
  rollout_model = hp.config_mapping("rollout_model_config")
  if rollout_model["model_source"] != "maxtext":
    raise ValueError(
        "tunix_eval_recipe.rollout_main is only for"
        " rollout_model_config.model_source='maxtext'; got"
        f" {rollout_model['model_source']!r}. Use"
        " tunix.deployment.nodes.rollout.main (or legacy"
        " tunix.dist_rl.launch.nodes.rollout.main) for non-MaxText rollouts."
    )
  if str(hp.config["rollout_engine"]) != "inprocess_vllm":
    raise ValueError(
        "tunix_eval_recipe.rollout_main requires"
        " rollout_engine='inprocess_vllm'; got"
        f" {hp.config['rollout_engine']!r}."
    )
  model_path = str(hp.config_mapping("actor_model_config")["model_path"] or "")
  if not model_path:
    raise ValueError(
        "actor_model_config.model_path must name the MaxText checkpoint."
    )

  if rollout_node is None:
    rollout_node = _import_tunix(
        "tunix.deployment.nodes.rollout",
        "tunix.dist_rl.launch.nodes.rollout",
    )
  if weight_sync_lib is None:
    weight_sync_lib = _import_tunix(
        "tunix.rl.weight_sync.weight_sync",
        "tunix.dist_rl.weight_sync.weight_sync",
    )
  if rollout_worker_mod is None:
    rollout_worker_mod = _import_tunix(
        "tunix.rl.infra.worker.rollout_worker",
        "tunix.dist_rl.worker.rollout_worker",
    )
  if tokenizer_adapter_mod is None:
    from tunix.generate import tokenizer_adapter as tokenizer_adapter_mod  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  if maxtext_vllm_adapter_mod is None:
    from maxtext.integration.vllm import maxtext_vllm_adapter as maxtext_vllm_adapter_mod  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  maxtext_vllm_adapter_mod.register()

  data_config = hp.config_mapping("data_config")
  dist_extra = (
      hp.config_mapping("dist_training_config").get("maxtext_extra_config")
      or {}
  )
  inspector = inspect_checkpoint_fn or inspect_maxtext_checkpoint
  ckpt = inspector(
      model_path,
      default_ocdbt=bool(dist_extra.get("checkpoint_storage_use_ocdbt", False)),
      default_zarr3=bool(dist_extra.get("checkpoint_storage_use_zarr3", False)),
      scan_layers_setting=data_config.get(SCAN_LAYERS_KEY, "auto"),
  )
  (register_ocdbt_fn or _register_ocdbt_array_handler_if_needed)(
      ckpt,
      use_ocdbt_with_pathways=bool(data_config.get(OCDBT_PATHWAYS_KEY, True)),
  )

  # pylint: disable-next=protected-access
  base_config = rollout_node._rollout_config(
      hp, tokenizer, sampler_type="inprocess_vllm"
  )
  config, scanned_overrides, fp8_moe = build_maxtext_eval_rollout_config(
      hp,
      base_config,
      ckpt,
      weight_sync_none=weight_sync_lib.WeightSyncMode.NONE,
  )

  if inprocess_vllm_sampler_mod is None:
    # pylint: disable-next=protected-access
    rollout_node._import_vllm_sampler()
    inprocess_vllm_sampler_mod = _import_tunix(
        "tunix.rl.rollout.inprocess_vllm_sampler",
        "tunix.dist_rl.rollout.inprocess_vllm_sampler",
    )

  max_concurrency = int(
      hp.config_mapping("agentic_grpo_config")["max_concurrency"]
  )
  # Pass mesh=None so vLLM creates its standard mesh without pinning
  # device_indexes, matching VllmSampler rollout JAX compilation cache keys.
  sampler = inprocess_vllm_sampler_mod.InprocessVllmSampler(
      server_id=worker_id,
      tokenizer=tokenizer,
      config=config,
      mesh=None,
      max_concurrency=max_concurrency,
  )
  if ckpt.scan_layers:
    mesh_tp = int(hp.mesh_axes("rollout_model_config")["tp"])
    _attach_scanned_checkpoint_loader(
        sampler,
        ckpt,
        mesh_tp=mesh_tp,
        scanned_overrides=scanned_overrides,
        fp8_moe=fp8_moe,
    )

  return rollout_worker_mod.RolloutWorker(
      worker_id=worker_id,
      config=config,
      sampler=sampler,
      tokenizer=tokenizer_adapter_mod.TokenizerAdapter(tokenizer),
      # pylint: disable-next=protected-access
      chat_parser=rollout_node._create_chat_parser(hp, tokenizer),
      env_name=str(hp.config["env_class_path"]),
      agent_name=str(hp.config["agent_class_path"]),
      env_config=hp.config_mapping("env_kwargs"),
      agent_config=hp.config_mapping("agent_kwargs"),
      max_concurrency=max_concurrency,
  )


def rollout_main(argv: list[str], context: Any = None) -> None:
  """Rollout worker entrypoint for standalone MaxText Orbax evaluation.

  Reuses `tunix.deployment.nodes.rollout` (or legacy
  `tunix.dist_rl.launch.nodes.rollout`) setup (cache restore, registry
  import, tokenizer, `serve_worker`), but serves weights directly from
  `actor_model_config.model_path` with `WeightSyncMode.NONE` and no trainer.

  Args:
    argv: `override_config_file=...` and `section.key=value` overrides.
    context: Runtime `ProcessContext` providing discovery.
  """
  os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
  execution_target = _import_tunix(
      "tunix.rl.common.execution_target",
      "tunix.dist_rl.common.execution_target",
  )
  gcs_cache = _import_tunix(
      "tunix.rl.common.gcs_cache", "tunix.dist_rl.common.gcs_cache"
  )
  resolve_config = _import_tunix(
      "tunix.deployment.launch.resolve_config",
      "tunix.dist_rl.launch.common.resolve_config",
  )
  node_utils = _import_tunix(
      "tunix.deployment.nodes.node_utils",
      "tunix.dist_rl.launch.nodes.node_utils",
  )
  rollout_node = _import_tunix(
      "tunix.deployment.nodes.rollout",
      "tunix.dist_rl.launch.nodes.rollout",
  )

  process_context = node_utils.require_discovery_context(context)
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - [EvalRolloutNode] %(message)s",
      force=True,
  )

  hp = resolve_config.initialize(argv)
  resolve_config.validate_task(hp)
  node_utils.apply_library_env(hp, "rollout")
  # pylint: disable-next=protected-access
  rollout_node._validate_rollout_config(hp)
  worker_id = node_utils.worker_id(hp, "rollout", rollout_node.LOCAL_WORKER_ID)
  port = node_utils.service_port(hp, "rollout")
  node_utils.setup_otel_metrics(hp, "rollout", worker_id)
  if hp.config_mapping("cluster_config")["debug"]:
    logging.getLogger().setLevel(logging.DEBUG)
    os.environ["TUNIX_LOG_ROLLOUT_TEXT"] = "1"

  node_utils.ensure_repo_root_on_path()

  registry_module = str(hp.config["registry_module"])
  logging.info("Importing rollout registry module: %s", registry_module)
  importlib.import_module(registry_module)

  rollout_target = hp.cluster_targets.rollout
  if rollout_target.framework == execution_target.Framework.JAX:
    gcs_cache.restore_jax_cache(params=resolve_config.rollout_cache_params(hp))

  os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
  if rollout_target.accelerator == execution_target.Accelerator.TPU:
    os.environ.setdefault("VLLM_TPU_RPA_VERSION", "2")
    os.environ.setdefault("DISABLE_MOSAIC_ATTN", "1")
  os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
  os.environ.setdefault("NEW_MODEL_DESIGN", "1")
  config_sha256 = node_utils.log_resolved_config(hp, "rollout")

  tokenizer = node_utils.load_hf_tokenizer(hp)

  async def grpc_server_main() -> None:
    logging.info("Creating MaxText eval rollout worker service...")
    worker_service = create_maxtext_eval_worker(hp, worker_id, tokenizer)

    async def _drain() -> None:
      try:
        worker_service.stop()
      finally:
        await worker_service.sampler.stop()

    await node_utils.serve_worker(
        worker_service,
        process_context=process_context,
        role="rollout",
        worker_id_str=worker_id,
        port=port,
        config_sha256=config_sha256,
        extra_metadata={
            "trajectory_store_config": (
                worker_service.trajectory_store.to_config()
                if worker_service.trajectory_store is not None
                else None
            ),
        },
        drain_fn=_drain,
    )

  asyncio.run(grpc_server_main())


if __name__ == "__main__":
  main(sys.argv[1:])
