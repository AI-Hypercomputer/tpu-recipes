r"""Harbor mixtures as the task of a Tunix `deployment/launch` YAML recipe.

Tunix's recipe launcher (`tunix/deployment/launch/`, or legacy
`tunix/dist_rl/launch/`) runs Tunix's own
orchestrator, trainer and rollout nodes from one YAML config. A task plugs in
with `data_module` (the orchestrator's records, see `create_dataset` and
`prompt_items_context`) and `registry_module` (imported by every rollout node
to register the env and agent). Any recipe, for any model size, trains on a
Harbor mixture with these settings added to it:

    data_module: harbor_env.adapters.tunix_recipe
    registry_module: harbor_env.adapters.tunix_train_rollout
    env_class_path: harbor_env
    agent_class_path: harbor_agent
    data_config:
      mixture: gs://BUCKET/mixture.json
    cluster_config:
      roles:
        rollout:
          env:
            TRELLIS_MIXTURE: gs://BUCKET/mixture.json  # The same file.

and an image with harbor_env and its dependencies installed. The mixture file
is the one `tunix_train` reads (see its docstring). The run's sizes come from
the recipe: `batch_size`, `agentic_grpo_config` (`num_generations`,
`off_policy_steps`, `max_turns`, `max_concurrency`, and `episode_timeout` and
`overlong_filter`, which the rollout workers apply to every episode),
`rl_training_config.max_steps` and `cluster_config.rollout_replicas`.

`data_config` keys (others, e.g. the replaced task's `split`, are ignored):
  mixture: The mixture file (local path or fsspec URI). Required.
  shuffle: Shuffle each source's tasks on every pass (default true).
  seed: Seed of the shuffles and of weighted sampling (default 42).
  passes: Length of the dispatch order before Tunix repeats it, in passes
    over the slowest source (default 100).
  max_warm_replicas: Optional global ceiling on warm sandbox replicas across
    all images in `DispatchWarmer` (default uncapped).
  pass_rate_log_path: Optional local `.jsonl` file, directory, or fsspec URI
    prefix where per-step, per-task pass-rate rows (kept and dropped groups)
    are written.
  environment_kwargs: `AgentSandboxEnvironment` keywords that override the
    mixture's, e.g. the sandbox sizing: `max_warmpool_size` (warm replicas per
    image, at most `num_generations` are used), `max_concurrent` (the fleet's
    concurrency budget, which sizes pools and claim parallelism) and
    `sandbox_cpu_request` / `sandbox_memory_request`. Cannot override
    `namespace` (set `kubernetes_config.namespace` or the mixture file so
    rollout workers see the same namespace). The hard limit on a rollout
    worker's concurrent episodes (so sandboxes) is the recipe's
    `agentic_grpo_config.max_concurrency`.

Sandbox settings the mixture and `data_config` leave out default to the ones
Tunix's launcher gives the orchestrator and rollout pods: `namespace` from
`NAMESPACE` (or the pod's service-account namespace file inside Kubernetes),
`node_selector` from `NODE_SELECTOR_KEY`/`NODE_SELECTOR_VAL` (both from the
recipe's `kubernetes_config`), `run_id` and `created_by` from
`ORCHESTRATOR_ID`, and `in_cluster` to true inside a Kubernetes pod
(`KUBERNETES_SERVICE_HOST` set). `claim_only` defaults to true: the
orchestrator warms the pools in dispatch order (`tunix_train.DispatchWarmer`)
and rollout workers only claim. Every request carries the resolved keywords, so
the rollout workers' fleets use the same pools.
"""

from __future__ import annotations

import array
from collections.abc import Iterable, Iterator, Mapping
import contextlib
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import itertools
import logging
import math
import os
import pathlib
import random
import sys
from typing import Any

from harbor_env.adapters import tunix_train

# `data_config` key of the mixture file.
MIXTURE_KEY = "mixture"
# Default `data_config.passes`.
DEFAULT_PASSES = 100
# Environment variables Tunix's launcher sets on orchestrator and rollout pods
# (from `kubernetes_config` and the orchestrator's JobSet name).
_LAUNCHER_ENV = {
    "namespace": "NAMESPACE",
    "run_id": "ORCHESTRATOR_ID",
    "created_by": "ORCHESTRATOR_ID",
}
_NODE_SELECTOR_ENV = ("NODE_SELECTOR_KEY", "NODE_SELECTOR_VAL")
_IN_CLUSTER_ENV = "KUBERNETES_SERVICE_HOST"
# Service-account namespace file mounted inside Kubernetes pods.
_POD_NAMESPACE_FILE = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
# Keyword arguments of `StandardRLProgram._collect_and_log_step_metrics` that
# `tunix_train.log_step_source_metrics` reads.
_STEP_METRICS_ARGS = frozenset({"all_step_items", "log_step"})


def _check_environment_kwargs_overrides(
    overrides: Mapping[str, Any] | None,
) -> None:
  """Rejects `data_config.environment_kwargs` keys rollout workers do not see."""
  if overrides and "namespace" in overrides:
    raise ValueError(
        "data_config.environment_kwargs cannot override 'namespace': rollout"
        " workers do not read data_config, so set kubernetes_config.namespace"
        " or the mixture file's environment_kwargs instead"
    )


def _read_pod_namespace() -> str:
  """Returns the pod's Kubernetes namespace from its service-account file."""
  try:
    return pathlib.Path(_POD_NAMESPACE_FILE).read_text(encoding="utf-8").strip()
  except OSError:
    return ""


def resolve_environment_kwargs(
    mixture_kwargs: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
  """The `AgentSandboxEnvironment` keywords of the run's episodes.

  Args:
    mixture_kwargs: The mixture's `environment_kwargs`.
    overrides: `data_config.environment_kwargs`, which take precedence.
    environ: Process environment (default `os.environ`); Tunix's launcher's
      variables fill in what neither sets (see the module docstring).

  Returns:
    The keywords: launcher defaults, then the mixture's, then the overrides.

  Raises:
    ValueError: If `overrides` sets `namespace`.
  """
  _check_environment_kwargs_overrides(overrides)
  environ = os.environ if environ is None else environ
  defaults: dict[str, Any] = {"claim_only": True}
  if environ.get(_IN_CLUSTER_ENV):
    defaults["in_cluster"] = True
  for key, name in _LAUNCHER_ENV.items():
    if environ.get(name):
      defaults[key] = environ[name]
  if "namespace" not in defaults and environ.get(_IN_CLUSTER_ENV):
    pod_namespace = _read_pod_namespace()
    if pod_namespace:
      defaults["namespace"] = pod_namespace
  selector_key, selector_val = (environ.get(n) for n in _NODE_SELECTOR_ENV)
  if selector_key and selector_val:
    defaults["node_selector"] = {selector_key: selector_val}
  return {**defaults, **mixture_kwargs, **(overrides or {})}


def with_environment_kwargs(
    mixture: tunix_train.Mixture,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tunix_train.Mixture:
  """`mixture` with its keywords resolved (`resolve_environment_kwargs`)."""
  return dataclasses.replace(
      mixture,
      environment_kwargs=resolve_environment_kwargs(
          mixture.environment_kwargs, overrides, environ
      ),
  )


# ------------------------------------------------------------ dispatch order


def _integer_weight_period(
    sources: Iterable[tunix_train.Source],
) -> int | None:
  """The sum of integer weights, or `None` if any weight is non-integer."""
  weights = [s.weight for s in sources]
  if not weights or not all(float(w).is_integer() for w in weights):
    return None
  return sum(int(w) for w in weights)


class DispatchOrder:
  """The source and task of every prompt group, by dispatch index.

  Integer weights repeat a period of `sum(weights)` groups holding exactly
  `weight` groups of each source, so every step whose batch size is a
  multiple of the period has exactly that mix. Other weights draw each
  group's source with probability proportional to its weight (seeded). Each
  source's tasks are used in order, reshuffled on every pass with `shuffle`.
  Computed lazily for integer weights; weighted sampling keeps two ints per
  group.
  """

  def __init__(
      self,
      mixture: tunix_train.Mixture,
      *,
      seed: int,
      shuffle: bool,
      passes: int = DEFAULT_PASSES,
  ):
    """Initializes the order.

    Args:
      mixture: The mixture.
      seed: Seed of the shuffles and of weighted sampling.
      shuffle: Whether to shuffle each pass over a source's tasks.
      passes: Length of the order, in passes over the slowest source (integer
        weights) or over all tasks (other weights); Tunix repeats it.

    Raises:
      ValueError: If `passes` is not positive.
    """
    if passes < 1:
      raise ValueError(f"passes must be positive, got {passes}")
    self._sources = mixture.sources
    self._seed = seed
    self._shuffle = shuffle
    self._order = functools.lru_cache(maxsize=64)(self._pass_order)
    weights = [s.weight for s in self._sources]
    self.period: int | None = _integer_weight_period(self._sources)
    self._sampled = False
    if self.period is not None:
      self._slots = []
      for i, w in enumerate(weights):
        self._slots += [i] * int(w)
      # The occurrence of the slot's source within the period.
      seen = [0] * len(weights)
      self._slot_rank = []
      for i in self._slots:
        self._slot_rank.append(seen[i])
        seen[i] += 1
      cycles = max(
          math.ceil(len(s.task_ids) / int(w))
          for s, w in zip(self._sources, weights, strict=True)
      )
      self._length = self.period * cycles * passes
    else:
      # As many groups as `passes` over every task, drawn once.
      rng = random.Random(seed)
      length = sum(len(s.task_ids) for s in self._sources) * passes
      counts = [0] * len(weights)
      self._sampled_source = array.array("i")
      self._sampled_occurrence = array.array("i")
      for i in rng.choices(range(len(weights)), weights=weights, k=length):
        self._sampled_source.append(i)
        self._sampled_occurrence.append(counts[i])
        counts[i] += 1
      self._sampled = True
      self._length = length

  def __len__(self) -> int:
    return self._length

  def _pass_order(self, source: int, pass_index: int) -> tuple[str, ...]:
    order = list(self._sources[source].task_ids)
    if self._shuffle:
      name = self._sources[source].name
      random.Random(f"{self._seed}/{name}/{pass_index}").shuffle(order)
    return tuple(order)

  def __getitem__(self, index: int) -> tuple[tunix_train.Source, str]:
    """The source and task of the group dispatched `index`-th."""
    if not 0 <= index < self._length:
      raise IndexError(index)
    if not self._sampled:
      period, slot = divmod(index, self.period)
      source = self._slots[slot]
      weight = int(self._sources[source].weight)
      occurrence = period * weight + self._slot_rank[slot]
    else:
      source = self._sampled_source[index]
      occurrence = self._sampled_occurrence[index]
    num_tasks = len(self._sources[source].task_ids)
    pass_index, task = divmod(occurrence, num_tasks)
    return self._sources[source], self._order(source, pass_index)[task]


class MixtureRecords:
  """The orchestrator records of a mixture, in dispatch order (lazy).

  A record is `{"prompt", "task_name", "metadata"}`, as Tunix's recipe
  orchestrator takes them: the source is the record's `task_name` (Tunix's
  lineage task name) and `metadata[tunix_train.SOURCE_KEY]`, and
  `metadata["env_config"]` names the task, harness and sandbox settings. Run-
  wide episode settings (`max_steps`, timeouts) are not part of a record.
  """

  def __init__(self, mixture: tunix_train.Mixture, order: DispatchOrder):
    self._mixture = mixture
    self._order = order

  def __len__(self) -> int:
    return len(self._order)

  def __getitem__(self, index: int) -> dict[str, Any]:
    source, task_id = self._order[index]
    return {
        # The env's reset messages are the prompt.
        "prompt": task_id,
        "task_name": source.name,
        "metadata": {
            "instance_id": task_id,
            tunix_train.SOURCE_KEY: source.name,
            "env_config": tunix_train.request_env_config(
                self._mixture, source, task_id
            ),
            "agent_config": {},
        },
    }


def create_dataset(
    *,
    mixture: str,
    shuffle: bool = True,
    seed: int = 42,
    passes: int = DEFAULT_PASSES,
    environment_kwargs: Mapping[str, Any] | None = None,
    **unused: Any,
) -> Any:
  """The mixture's records (`data_module.create_dataset(**data_config)`).

  Args:
    mixture: The mixture file (local path or fsspec URI).
    shuffle: Shuffle each source's tasks on every pass.
    seed: Seed of the shuffles and of weighted sampling.
    passes: Passes over the slowest source before the order repeats.
    environment_kwargs: Overrides of the mixture's sandbox keywords.
    **unused: Other `data_config` keys (e.g. the recipe's own task's).

  Returns:
    A `grain.MapDataset` of `MixtureRecords`.
  """
  import grain  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  if unused:
    logging.info("Ignoring data_config keys %s", sorted(unused))
  resolved = with_environment_kwargs(
      tunix_train.load_mixture(mixture), environment_kwargs
  )
  order = DispatchOrder(resolved, seed=seed, shuffle=shuffle, passes=passes)
  for s in resolved.sources:
    logging.info(
        "Source %s: %d tasks, harness=%s, weight=%g, snapshot=%s",
        s.name,
        len(s.task_ids),
        s.harness,
        s.weight,
        s.dataset_uri,
    )
  records = MixtureRecords(resolved, order)
  return grain.MapDataset.range(len(records)).map(records.__getitem__)


# ------------------------------------------------------------- run context


@dataclasses.dataclass(frozen=True)
class RunSettings:
  """The recipe settings `harbor_run` needs.

  Attributes:
    mixture: The mixture file (`data_config.mixture`).
    environment_kwargs: `data_config.environment_kwargs`.
    batch_size: Prompt groups per step.
    num_generations: Episodes per prompt group.
    max_staleness: `agentic_grpo_config.off_policy_steps`.
    max_turns: Turn limit of an episode; also the harness's.
    max_steps: Training steps.
    rollout_replicas: Rollout workers.
    max_concurrency: Concurrent episodes per rollout worker.
    strip_think_blocks: Whether the recipe enables thinking mode
      (`chat_parser_config.enable_thinking`), defaulting `strip_think_blocks` to
      True on each item's `env_config` (and `harness_options.enable_think` to
      False for `openhands_tunix`) unless the mixture sets them.
    drop_zero_variance_groups: Whether dynamic sampling
      (`agentic_grpo_config.drop_zero_variance_groups`) is enabled. When True,
      warm pools slide lazily over the endless prompt stream with active-item
      tracking and a dispatch-ahead fallback window instead of truncating to a
      fixed prefix of `max_steps` batches.
    max_dispatch_ahead_batches: Optional cap from
      `agentic_grpo_config.max_dispatch_ahead_batches` (`<= max_staleness`)
      limiting in-flight prompt batches ahead of the trained batch.
    max_warm_replicas: Optional global ceiling from
      `data_config.max_warm_replicas` on warm sandbox replicas across all
      images.
    pass_rate_log_path: Optional path or URI from
      `data_config.pass_rate_log_path` for per-step per-task pass-rate JSONL
      logging.
  """

  mixture: str
  environment_kwargs: Mapping[str, Any]
  batch_size: int
  num_generations: int
  max_staleness: int
  max_turns: int
  max_steps: int
  rollout_replicas: int
  max_concurrency: int
  strip_think_blocks: bool = False
  drop_zero_variance_groups: bool = False
  max_dispatch_ahead_batches: int | None = None
  max_warm_replicas: int | None = None
  pass_rate_log_path: str | None = None

  @property
  def effective_dispatch_ahead(self) -> int:
    """In-flight lookahead batches (`<= max_staleness`)."""
    if self.max_dispatch_ahead_batches is None:
      return self.max_staleness
    return min(self.max_staleness, self.max_dispatch_ahead_batches)


def _parse_optional_int(
    raw: Any, name: str, *, minimum: int, maximum: int | None = None
) -> int | None:
  """Parses an optional non-bool integer config setting with bounds."""
  if raw is None or (isinstance(raw, str) and not raw):
    return None
  if isinstance(raw, bool) or not isinstance(raw, int):
    raise ValueError(f"{name} must be an integer or null, got {raw!r}")
  if raw < minimum:
    raise ValueError(f"{name} must be >= {minimum}, got {raw}")
  if maximum is not None and raw > maximum:
    raise ValueError(f"{name} must be <= {maximum}, got {raw}")
  return raw


def _parse_bool_flag(raw: Any) -> bool:
  """Parses a bool or string boolean config setting safely."""
  if isinstance(raw, str):
    return raw.strip().lower() in ("true", "1", "yes")
  return bool(raw)


def enable_thinking_from_hp(hp: Any) -> bool:
  """Returns whether `chat_parser_config.enable_thinking` is enabled in `hp`.

  Safely returns False when `chat_parser_config` is absent or null (for example
  on older Tunix configs or minimal test doubles).

  Args:
    hp: Tunix's `DistHyperParameters` (`config_mapping`).

  Returns:
    True when `chat_parser_config.enable_thinking` is enabled, else False.
  """
  try:
    chat_parser = hp.config_mapping("chat_parser_config")
  except (KeyError, TypeError):
    return False
  if not isinstance(chat_parser, Mapping):
    return False
  return _parse_bool_flag(chat_parser.get("enable_thinking"))


def run_settings(hp: Any) -> RunSettings:
  """Reads and checks the run's settings from the resolved recipe config.

  Args:
    hp: Tunix's `DistHyperParameters` (`config`, `config_mapping`).

  Returns:
    The settings.

  Raises:
    ValueError: If `data_config.mixture` is missing, the rollout workers'
      `TRELLIS_MIXTURE` is not the same file, or
      `data_config.environment_kwargs` overrides `namespace`.
  """
  data_config = hp.config_mapping("data_config")
  grpo = hp.config_mapping("agentic_grpo_config")
  cluster = hp.config_mapping("cluster_config")
  mixture = data_config.get(MIXTURE_KEY)
  if not mixture:
    raise ValueError(f"data_config.{MIXTURE_KEY} must name the mixture file")
  rollout_env = ((cluster.get("roles") or {}).get("rollout") or {}).get(
      "env"
  ) or {}
  rollout_mixture = rollout_env.get(tunix_train.MIXTURE_ENV)
  if rollout_mixture != mixture:
    raise ValueError(
        "cluster_config.roles.rollout.env."
        f"{tunix_train.MIXTURE_ENV}={rollout_mixture!r} must be the same file"
        f" as data_config.{MIXTURE_KEY}={mixture!r}: rollout workers stage"
        " the tasks it names"
    )
  environment_kwargs = dict(data_config.get("environment_kwargs") or {})
  _check_environment_kwargs_overrides(environment_kwargs)
  max_staleness = int(grpo["off_policy_steps"])
  max_dispatch_ahead = _parse_optional_int(
      grpo.get("max_dispatch_ahead_batches"),
      "agentic_grpo_config.max_dispatch_ahead_batches",
      minimum=0,
      maximum=max_staleness,
  )
  max_warm_replicas = _parse_optional_int(
      data_config.get("max_warm_replicas"),
      "data_config.max_warm_replicas",
      minimum=1,
  )
  raw_pass_rate_log = data_config.get("pass_rate_log_path")
  pass_rate_log_path = (
      str(raw_pass_rate_log).strip() or None
      if raw_pass_rate_log is not None
      else None
  )
  return RunSettings(
      mixture=str(mixture),
      environment_kwargs=environment_kwargs,
      batch_size=int(hp.config["batch_size"]),
      num_generations=int(grpo["num_generations"]),
      max_staleness=max_staleness,
      max_turns=int(grpo["max_turns"]),
      max_steps=int(hp.config_mapping("rl_training_config")["max_steps"]),
      rollout_replicas=int(cluster["rollout_replicas"]),
      max_concurrency=int(grpo["max_concurrency"]),
      strip_think_blocks=enable_thinking_from_hp(hp),
      drop_zero_variance_groups=_parse_bool_flag(
          grpo.get("drop_zero_variance_groups", False)
      ),
      max_dispatch_ahead_batches=max_dispatch_ahead,
      max_warm_replicas=max_warm_replicas,
      pass_rate_log_path=pass_rate_log_path,
  )


def _stamp_env_config(
    item: Mapping[str, Any],
    *,
    max_turns: int,
    strip_think_blocks: bool = False,
) -> dict[str, Any]:
  """Stamps run-level `env_config` settings onto an orchestrator item."""
  metadata = dict(item["metadata"])
  env_config = {**metadata["env_config"], "max_steps": max_turns}
  if strip_think_blocks:
    env_config.setdefault("strip_think_blocks", True)
  if env_config.get("harness") == "openhands_tunix":
    harness_options = dict(env_config.get("harness_options") or {})
    harness_options.setdefault("enable_task_tracker", False)
    if strip_think_blocks:
      harness_options.setdefault("enable_think", False)
    env_config["harness_options"] = harness_options
  metadata["env_config"] = env_config
  return {**item, "metadata": metadata}


def _cpu_cores(quantity: str) -> float:
  """Cores of a Kubernetes CPU quantity ("500m", "2")."""
  if quantity.endswith("m"):
    return float(quantity[:-1]) / 1000
  return float(quantity)


def log_sandbox_sizing(
    settings: RunSettings,
    environment_kwargs: Mapping[str, Any],
    peak_warm: int | None,
) -> dict[str, float]:
  """Logs (and returns) the run's expected sandbox load.

  Args:
    settings: The run's settings.
    environment_kwargs: The resolved sandbox keywords.
    peak_warm: Most warm replicas the orchestrator keeps at once, if it warms.

  Returns:
    claims (episodes holding a sandbox at once), claims_per_worker,
    warm_replicas, sandbox_cpu (cores requested by claimed plus warm pods).
  """
  # pylint: disable-next=g-import-not-at-top
  from harbor_env.harbor import agent_sandbox_env

  fleet = agent_sandbox_env.environment_fleet_settings(environment_kwargs)
  dispatch_ahead = settings.effective_dispatch_ahead
  claims = (dispatch_ahead + 1) * settings.batch_size * settings.num_generations
  per_worker = claims / max(1, settings.rollout_replicas)
  warm = peak_warm or 0
  sizing = {
      "claims": float(claims),
      "claims_per_worker": per_worker,
      "warm_replicas": float(warm),
      "sandbox_cpu": (claims + warm) * _cpu_cores(fleet.cpu_request),
  }
  ahead_label = (
      f"max_dispatch_ahead_batches={dispatch_ahead}"
      if settings.max_dispatch_ahead_batches is not None
      else "off_policy_steps"
  )
  extras = []
  if settings.max_warm_replicas is not None:
    extras.append(f"max_warm_replicas {settings.max_warm_replicas}")
  if settings.drop_zero_variance_groups:
    extras.append("drop_zero_variance_groups=true (active-tracked)")
  extra_note = f"; {', '.join(extras)}" if extras else ""
  logging.info(
      "Sandbox sizing: up to %d claimed sandboxes ((%s + 1) x"
      " batch_size x num_generations), %.1f per rollout worker"
      " (max_concurrency %d), up to %d warm replicas (max_warmpool_size %d,"
      " max_concurrent %d), ~%.0f CPU requested at %s each%s",
      claims,
      ahead_label,
      per_worker,
      settings.max_concurrency,
      warm,
      fleet.max_warmpool_size,
      fleet.max_concurrent,
      sizing["sandbox_cpu"],
      fleet.cpu_request,
      extra_note,
  )
  if per_worker > settings.max_concurrency:
    logging.warning(
        "%.1f episodes per rollout worker exceed max_concurrency %d: the rest"
        " wait on the workers",
        per_worker,
        settings.max_concurrency,
    )
  return sizing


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


@contextlib.contextmanager
def log_source_metrics(
    program_class: Any = None,
    *,
    pass_rate_log_path: str | None = None,
) -> Iterator[bool]:
  """Logs per-source metrics (including dropped tied groups) while active.

  Tunix's recipe orchestrator builds `StandardRLProgram` itself and its step
  hooks do not see the step's rollouts, so this wraps the program's private
  `_collect_and_log_step_metrics` (and `_drop_tied_group` when present) while
  the context is active. If this Tunix's `_collect_and_log_step_metrics` lacks
  the keyword arguments it reads, it logs one warning and leaves the class
  alone. The wrappers never raise into Tunix.

  Args:
    program_class: The class to patch (default: Tunix's `StandardRLProgram`).
    pass_rate_log_path: Optional local `.jsonl` file, directory, or fsspec URI
      prefix for per-step per-task pass-rate logging.

  Yields:
    Whether per-source metrics are logged.
  """
  if program_class is None:
    try:
      if _has_module_spec("tunix.rl.rl_program"):
        rl_program = importlib.import_module("tunix.rl.rl_program")
      else:
        rl_program = importlib.import_module(
            "tunix.dist_rl.orchestrator.rl_program"
        )
    except ImportError as e:
      logging.warning("Per-source metrics are not logged: %s", e)
      yield False
      return
    program_class = rl_program.StandardRLProgram
  original = getattr(program_class, "_collect_and_log_step_metrics", None)
  try:
    parameters = inspect.signature(original).parameters if original else {}
  except (TypeError, ValueError):
    parameters = {}
  if not _STEP_METRICS_ARGS <= set(parameters):
    logging.warning(
        "Per-source metrics are not logged: %s._collect_and_log_step_metrics"
        " has no %s arguments in this Tunix",
        getattr(program_class, "__name__", program_class),
        sorted(_STEP_METRICS_ARGS),
    )
    yield False
    return

  @functools.wraps(original)
  def collect_and_log_step_metrics(self: Any, *args: Any, **kwargs: Any) -> Any:
    summary = original(self, *args, **kwargs)
    tunix_train.log_step_source_metrics(
        self, kwargs, pass_rate_log_path=pass_rate_log_path
    )
    return summary

  original_drop = getattr(program_class, "_drop_tied_group", None)
  wrapped_drop = None
  if callable(original_drop):

    @functools.wraps(original_drop)
    def drop_tied_group(
        self: Any, group: Any, *args: Any, **kwargs: Any
    ) -> Any:
      dropped = args[0] if args else kwargs.get("dropped")
      tunix_train.record_dropped_tied_group(
          self,
          group,
          dropped,
          record_pass_rates=bool(
              pass_rate_log_path
              or os.environ.get(tunix_train.PASS_RATE_LOG_ENV)
          ),
      )
      return original_drop(self, group, *args, **kwargs)

    wrapped_drop = drop_tied_group

  program_class._collect_and_log_step_metrics = collect_and_log_step_metrics  # pylint: disable=protected-access
  if wrapped_drop is not None:
    program_class._drop_tied_group = wrapped_drop  # pylint: disable=protected-access
  try:
    yield True
  finally:
    program_class._collect_and_log_step_metrics = original  # pylint: disable=protected-access
    if wrapped_drop is not None:
      program_class._drop_tied_group = original_drop  # pylint: disable=protected-access


@contextlib.contextmanager
def harbor_run(
    prompt_items: Any,
    settings: RunSettings,
    *,
    program_class: Any = None,
    start_warming: Any = None,
    environ: Mapping[str, str] | None = None,
) -> Iterator[Iterable[dict[str, Any]]]:
  """Wraps the run's prompt items (see `prompt_items_context`).

  Args:
    prompt_items: The orchestrator's endless prompt items (indexable).
    settings: The run's settings.
    program_class: Passed to `log_source_metrics`.
    start_warming: `tunix_train.start_dispatch_warming` (tests replace it).
    environ: Process environment (default `os.environ`).

  Yields:
    The prompt items, with the env's turn limit set and the warm pools
    following the dispatch order.
  """
  start_warming = start_warming or tunix_train.start_dispatch_warming
  mixture = with_environment_kwargs(
      tunix_train.load_mixture(settings.mixture),
      settings.environment_kwargs,
      environ,
  )
  stamp = functools.partial(
      _stamp_env_config,
      max_turns=settings.max_turns,
      strip_think_blocks=settings.strip_think_blocks,
  )
  period = _integer_weight_period(mixture.sources)
  if period and settings.batch_size % period:
    logging.warning(
        "batch_size %d is not a multiple of the mixture's period %d (its"
        " integer weights' sum): steps do not all have the same source mix",
        settings.batch_size,
        period,
    )
  warm_kwargs: dict[str, Any] = {
      "batch_size": settings.batch_size,
      "num_generations": settings.num_generations,
      "max_staleness": settings.max_staleness,
      "defer_start": True,
  }
  if settings.max_dispatch_ahead_batches is not None:
    warm_kwargs["max_dispatch_ahead_batches"] = (
        settings.max_dispatch_ahead_batches
    )
  if settings.max_warm_replicas is not None:
    warm_kwargs["max_total_replicas"] = settings.max_warm_replicas
  if settings.drop_zero_variance_groups:
    # Dynamic sampling can draw arbitrarily many replacement groups past
    # `max_steps * batch_size`; slide lazily with active-item tracking and a
    # bounded dispatch-ahead fallback window instead of a fixed prefix.
    warming = start_warming(
        mixture,
        prompt_items,
        lazy=True,
        track_active_items=True,
        **warm_kwargs,
    )
  else:
    # The items the dispatch window can reach during the run: match Tunix's
    # `dataset_utils.total_prompt_groups` off-policy headroom (for stale /
    # `max_version_span`-filtered replacement batches) plus `DispatchWarmer`'s
    # 2-batch lookahead.
    extra_steps = (
        max(settings.max_staleness * 4, 6, settings.max_steps // 4)
        if settings.max_staleness > 0
        else 0
    )
    known = (settings.max_steps + extra_steps + 2) * settings.batch_size
    warming = start_warming(
        mixture,
        [stamp(prompt_items[i]) for i in range(known)],
        **warm_kwargs,
    )
  try:
    peak_warm = None
    if warming is not None:
      peak_warm = max(
          (sum(warming.window(b).values()) for b in range(settings.max_steps)),
          default=0,
      )
    log_sandbox_sizing(settings, mixture.environment_kwargs, peak_warm)

    def items() -> Iterator[dict[str, Any]]:
      for i in itertools.count():
        yield stamp(prompt_items[i])

    with log_source_metrics(
        program_class, pass_rate_log_path=settings.pass_rate_log_path
    ):
      yield warming.wrap(items()) if warming is not None else items()
  finally:
    if warming is not None:
      try:
        warming.close()
      except Exception:  # pylint: disable=broad-exception-caught
        # The pools are owned by this pod; Kubernetes deletes them with it.
        logging.exception("Could not delete the warm pools")


def prompt_items_context(
    hp: Any, prompt_items: Any
) -> contextlib.AbstractContextManager[Iterable[dict[str, Any]]]:
  """Tunix's `PromptItemsContext`: warm pools, turn limit, per-source metrics.

  Args:
    hp: The resolved recipe config (`DistHyperParameters`).
    prompt_items: The orchestrator's endless prompt items from `create_dataset`.

  Returns:
    The context manager the orchestrator enters around the run.
  """
  return harbor_run(prompt_items, run_settings(hp))
