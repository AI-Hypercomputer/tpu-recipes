"""Shared Harbor mixture helpers for Tunix distributed RL training and eval.

Provides mixture parsing/loading, task staging (`stage_tasks`), dispatch-order
warm-pool management (`DispatchWarmer`), pod-ownership lookup, and per-source
step metrics used by `harbor_env.adapters.tunix_recipe`,
`harbor_env.adapters.tunix_eval_recipe`, and
`harbor_env.adapters.tunix_train_rollout`.

Mixture file format (JSON, local path or fsspec URI):

  {"sources": [
     {"name": "swe_rebench", "dataset_uri": "gs://BUCKET/datasets/a/1",
      "manifest": "gs://BUCKET/datasets/a/1/images.json",
      "task_ids": ["t1", "t2"], "harness": "openhands_tunix",
      "harness_options": {}, "weight": 3},
     ...],
   "environment_kwargs": {...},
   "env_config": {...}}

`dataset_uri` is a snapshot written by `harbor_env.harbor.datasets stage`;
`task_ids` defaults to all of its tasks. `manifest` maps Harbor task names to
prebuilt images (as written by `prewarm`): rollout pods cannot build images.
`environment_kwargs` (shared across episodes in a process) and `env_config`
(other `HarborEnvConfig` fields, e.g. timeouts or `trial_upload_uri`) apply to
every source; individual `sources[]` entries may also set `env_config` to
override the mixture defaults.

Rollout workers read the same mixture file (`TRELLIS_MIXTURE`) and copy the
tasks to `STAGE_ROOT` when they import `tunix_train_rollout`.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
import concurrent.futures
import dataclasses
import functools
import json
import logging
import math
import os
import pathlib
import re
import shutil
import socket
import threading
import time
from typing import Any
import weakref

from harbor_env.harbor import datasets

# Environment variable with the mixture file, for rollout workers.
MIXTURE_ENV = "TRELLIS_MIXTURE"
# Optional path/URI for per-step per-task pass-rate JSONL logging.
PASS_RATE_LOG_ENV = "TRELLIS_PASS_RATE_LOG_PATH"
# Where rollout workers keep the mixture's tasks and the merged manifest.
STAGE_ROOT = "/tmp/trellis_train"
# Request metadata key holding the prompt's source name.
SOURCE_KEY = "trellis_source"
# The namespace of the pod this process runs in.
_POD_NAMESPACE_FILE = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
# `HarborEnvConfig` fields set per request; the mixture's env_config cannot.
_REQUEST_ENV_KEYS = frozenset(
    {"task_dir", "harness", "harness_options", "environment_kwargs"}
)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_TIMEOUT_STATUSES = frozenset({"TIMEOUT", "ENV_TIMEOUT"})
_ERROR_STATUSES = frozenset({"FAILED", "CANCELLED"})
# Trailing-edge debounce before the first deferred pool update so checkpoint
# resume skip loops finish before any warm pools are created.
_DEFERRED_START_SETTLE_S = 0.25


# ------------------------------------------------------------------ mixture


@dataclasses.dataclass(frozen=True)
class Source:
  """One dataset of the mixture, with its harness."""

  name: str
  dataset_uri: str
  manifest: str
  harness: str
  weight: float
  task_ids: tuple[str, ...]
  harness_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
  env_config: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Mixture:
  """The sources and the settings shared by all their episodes."""

  sources: tuple[Source, ...]
  environment_kwargs: Mapping[str, Any] = dataclasses.field(
      default_factory=dict
  )
  env_config: Mapping[str, Any] = dataclasses.field(default_factory=dict)


def _read_text(path: str) -> str:
  if "://" in path:
    import fsspec  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    with fsspec.open(path, "r") as f:
      return f.read()
  return pathlib.Path(path).read_text(encoding="utf-8")


def parse_mixture(
    data: Mapping[str, Any], snapshot_tasks: Any = None
) -> Mixture:
  """Checks a mixture file's contents.

  Args:
    data: The parsed JSON.
    snapshot_tasks: `f(dataset_uri) -> task names`, for sources without
      `task_ids` (default: the snapshot manifest's tasks, sorted).

  Returns:
    The mixture.

  Raises:
    ValueError: If the file is malformed.
  """
  if snapshot_tasks is None:
    snapshot_tasks = lambda uri: sorted(datasets.load_manifest(uri)["tasks"])
  unknown = set(data) - {"sources", "environment_kwargs", "env_config"}
  if unknown:
    raise ValueError(f"Unknown mixture keys {sorted(unknown)}")
  reserved = _REQUEST_ENV_KEYS & set(data.get("env_config") or {})
  if reserved:
    raise ValueError(f"env_config cannot set {sorted(reserved)}")
  sources = []
  for raw in data.get("sources") or []:
    unknown = set(raw) - {
        "name",
        "dataset_uri",
        "manifest",
        "task_ids",
        "exclude_task_ids",
        "harness",
        "harness_options",
        "env_config",
        "weight",
    }
    if unknown:
      raise ValueError(f"Unknown source keys {sorted(unknown)}")
    for key in ("name", "dataset_uri", "manifest", "harness"):
      if not raw.get(key):
        raise ValueError(f"Every source needs {key!r}: {raw}")
    name = raw["name"]
    if not _NAME_RE.match(name):
      raise ValueError(f"Source name {name!r} must match {_NAME_RE.pattern}")
    weight = float(raw.get("weight", 1))
    if weight <= 0:
      raise ValueError(f"Source {name}: weight must be positive")
    source_env_config = dict(raw.get("env_config") or {})
    source_reserved = _REQUEST_ENV_KEYS & set(source_env_config)
    if source_reserved:
      raise ValueError(
          f"Source {name}: env_config cannot set {sorted(source_reserved)}"
      )
    raw_exclude = raw.get("exclude_task_ids")
    if raw_exclude is not None and (
        isinstance(raw_exclude, (str, bytes))
        or not isinstance(raw_exclude, Sequence)
    ):
      raise ValueError(
          f"Source {name}: exclude_task_ids must be a list of task names"
      )
    exclude = set(raw_exclude or ())
    raw_task_ids = tuple(
        raw.get("task_ids") or snapshot_tasks(raw["dataset_uri"])
    )
    if not raw_task_ids or len(set(raw_task_ids)) != len(raw_task_ids):
      raise ValueError(f"Source {name}: task_ids must be nonempty and unique")
    task_ids = tuple(t for t in raw_task_ids if t not in exclude)
    if not task_ids:
      raise ValueError(
          f"Source {name}: no task_ids left after exclude_task_ids"
      )
    sources.append(
        Source(
            name=name,
            dataset_uri=raw["dataset_uri"],
            manifest=raw["manifest"],
            harness=raw["harness"],
            weight=weight,
            task_ids=task_ids,
            harness_options=dict(raw.get("harness_options") or {}),
            env_config=source_env_config,
        )
    )
  names = [s.name for s in sources]
  if not sources or len(set(names)) != len(names):
    raise ValueError("The mixture needs sources with unique names")
  return Mixture(
      sources=tuple(sources),
      environment_kwargs=dict(data.get("environment_kwargs") or {}),
      env_config=dict(data.get("env_config") or {}),
  )


def load_mixture(path: str) -> Mixture:
  """Reads and checks a mixture file (local path or fsspec URI)."""
  return parse_mixture(json.loads(_read_text(path)))


def task_dir(source: str, task_id: str, root: str = STAGE_ROOT) -> str:
  """Where rollout workers keep a source's task."""
  return f"{root}/tasks/{source}/{task_id}"


def manifest_path(root: str = STAGE_ROOT) -> str:
  """Where rollout workers keep the merged task -> image manifest."""
  return f"{root}/manifest.json"


def request_env_config(
    mixture: Mixture, source: Source, task_id: str
) -> dict[str, Any]:
  """A task's `HarborEnv` settings (`metadata["env_config"]`), sans max_steps."""
  return {
      **mixture.env_config,
      **source.env_config,
      "task_dir": task_dir(source.name, task_id),
      "harness": source.harness,
      "harness_options": dict(source.harness_options),
      "environment_kwargs": {
          **mixture.environment_kwargs,
          "task_manifest": manifest_path(),
      },
  }


# ------------------------------------------------------------- rollout side


def _task_short_name(path: pathlib.Path) -> str:
  """The key `prewarm` gives a task's image: Harbor's `Task.short_name`."""
  from harbor.models.task.task import Task  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return Task(path).short_name


def stage_tasks(
    mixture: Mixture, root: str = STAGE_ROOT, short_name: Any = None
) -> dict[str, str]:
  """Copies the mixture's tasks under `root` and writes their manifest.

  Tasks are checked against their snapshot's hashes (`datasets.fetch`). The
  manifest keeps only these tasks' images (keyed as `prewarm` keys them: the
  task's short name, plus `<name>__...__verifier` for separate verifier
  images), so the fleet warms only images the run uses. An existing `root` is
  replaced.

  Args:
    mixture: The mixture.
    root: Local directory.
    short_name: `f(task_dir) -> manifest key` (default: Harbor's short name).

  Returns:
    The merged manifest.

  Raises:
    ValueError: A task has no image, or two sources map one key to different
      images.
  """
  short_name = short_name or _task_short_name
  shutil.rmtree(root, ignore_errors=True)
  merged: dict[str, str] = {}
  for source in mixture.sources:
    dest = pathlib.Path(root, "tasks", source.name)  # as in task_dir()
    datasets.fetch(source.dataset_uri, dest, source.task_ids)
    images = json.loads(_read_text(source.manifest))
    for task_id in source.task_ids:
      name = short_name(dest / task_id)
      entries = {
          key: image
          for key, image in images.items()
          if key == name
          or (key.startswith(f"{name}__") and key.endswith("__verifier"))
      }
      if name not in entries:
        raise ValueError(f"{source.manifest} has no image for {name}")
      for key, image in entries.items():
        if merged.setdefault(key, image) != image:
          raise ValueError(f"Two images for {key}: {merged[key]}, {image}")
  pathlib.Path(manifest_path(root)).write_text(
      json.dumps(merged, indent=1), encoding="utf-8"
  )
  logging.info(
      "Staged %d tasks of %d sources in %s",
      sum(len(s.task_ids) for s in mixture.sources),
      len(mixture.sources),
      root,
  )
  return merged


def task_images(
    mixture: Mixture, root: str = STAGE_ROOT, short_name: Any = None
) -> dict[tuple[str, str], str]:
  """Stages the mixture's tasks (`stage_tasks`); returns each task's image.

  Args:
    mixture: The mixture.
    root: Local directory.
    short_name: `f(task_dir) -> manifest key` (default: Harbor's short name).

  Returns:
    (source name, task id) -> the image its sandboxes run.
  """
  short_name = short_name or _task_short_name
  manifest = stage_tasks(mixture, root, short_name)
  images = {}
  for source in mixture.sources:
    for task_id in source.task_ids:
      key = short_name(pathlib.Path(task_dir(source.name, task_id, root)))
      images[(source.name, task_id)] = manifest[key]
  return images


# Downward API env vars mapped to the JobSet / Indexed Job pod labels they
# mirror. `ORCHESTRATOR_ID` is intentionally omitted because rollout pods also
# carry it.
_POD_LABEL_ENV = (
    ("jobset.sigs.k8s.io/jobset-name", "JOBSET_NAME"),
    ("jobset.sigs.k8s.io/replicatedjob-name", "REPLICATED_JOB_NAME"),
    ("jobset.sigs.k8s.io/job-index", "JOB_INDEX"),
    ("batch.kubernetes.io/job-completion-index", "POD_INDEX"),
    ("batch.kubernetes.io/job-completion-index", "JOB_COMPLETION_INDEX"),
)


def _is_active_pod(pod: Any) -> bool:
  """Returns True if `pod` is Running and not terminating."""
  if pod.metadata.deletion_timestamp is not None:
    return False
  return pod.status is not None and pod.status.phase == "Running"


def _active_pod_env_filters(env: Mapping[str, str]) -> list[str]:
  """Returns `VAR=value` strings for active Downward API identity filters."""
  keys = ("POD_NAME", "POD_UID", *(var for _, var in _POD_LABEL_ENV))
  return [f"{key}={env[key]}" for key in keys if env.get(key)]


def _matches_pod_env(pod: Any, env: Mapping[str, str]) -> bool:
  """Returns True if `pod` matches every Downward API var set in `env`."""
  pod_name = env.get("POD_NAME")
  if pod_name and pod.metadata.name != pod_name:
    return False
  pod_uid = env.get("POD_UID")
  if pod_uid and pod.metadata.uid != pod_uid:
    return False
  labels = pod.metadata.labels or {}
  for label, var in _POD_LABEL_ENV:
    expected = env.get(var)
    if expected and labels.get(label) != expected:
      return False
  return True


def find_pod(
    core_api: Any,
    namespace: str,
    hostname: str,
    pod_ip: str,
    env: Mapping[str, str] | None = None,
) -> str:
  """Returns `name:uid` of the single running pod matching IP, hostname, and env.

  The hostname is not always the pod's name: JobSet sets `spec.hostname`, and
  a pod on the host network (Tunix's TPU and CPU pods) has its node's hostname
  and IP. Completed or terminating pods linger on the same host IP, and several
  active host-network pods can share a CPU node, so candidates are filtered to
  non-terminating `Running` pods and narrowed by any Downward API identity vars
  present in `env` (`POD_NAME`, `POD_UID`, and JobSet/Indexed-Job labels).

  Args:
    core_api: A kubernetes CoreV1Api.
    namespace: The pod's namespace.
    hostname: The hostname the pod sees.
    pod_ip: The IP the pod sees.
    env: Optional process environment for Downward API identity filtering. Pass
      None to skip env-based filtering.

  Returns:
    The pod as `owner_pod` takes it (`name:uid`).

  Raises:
    LookupError: Not exactly one running pod matches.
  """
  pods = core_api.list_namespaced_pod(
      namespace, field_selector=f"status.podIP={pod_ip}"
  ).items

  def names(pod: Any) -> tuple[str | None, ...]:
    if pod.spec.host_network:
      return (pod.metadata.name, pod.spec.hostname, pod.spec.node_name)
    return (pod.metadata.name, pod.spec.hostname)

  matches = [
      pod
      for pod in pods
      if _is_active_pod(pod)
      and hostname in names(pod)
      and (env is None or _matches_pod_env(pod, env))
  ]
  if len(matches) != 1:
    filters = _active_pod_env_filters(env) if env is not None else []
    suffix = f" matching {', '.join(filters)}" if filters else ""
    raise LookupError(
        f"{len(matches)} running pods in {namespace} have IP {pod_ip} and"
        f" hostname {hostname}{suffix}"
    )
  return f"{matches[0].metadata.name}:{matches[0].metadata.uid}"


def worker_owner_pod(mixture: Mixture) -> str | None:
  """This pod as the owner of its sandbox resources, if it can be one.

  For rollout workers (their claims, and pools they create) and the
  orchestrator (the pools it warms). With `owner_pod`, Kubernetes deletes the
  pod's sandbox claims, warm pools and templates when the pod goes (e.g. when
  its JobSet is deleted), which the process's own teardown cannot do once it
  is killed. The owner must be in the sandboxes' namespace. Lookup failures
  are logged, not raised: training runs on, and the cluster reapers remain the
  fallback.

  Args:
    mixture: The mixture (its `environment_kwargs` name the namespace).

  Returns:
    `name:uid`, or None outside a pod, in another namespace, or on failure.
  """
  if "KUBERNETES_SERVICE_HOST" not in os.environ:
    return None
  try:
    namespace = pathlib.Path(_POD_NAMESPACE_FILE).read_text().strip()
    if mixture.environment_kwargs.get("namespace") != namespace:
      logging.warning(
          "This pod is in %s, sandboxes in %s: not owning them",
          namespace,
          mixture.environment_kwargs.get("namespace"),
      )
      return None
    from kubernetes import client as k8s_client  # pylint: disable=g-import-not-at-top
    from kubernetes import config as k8s_config  # pylint: disable=g-import-not-at-top

    k8s_config.load_incluster_config()
    hostname = socket.gethostname()
    pod_ip = socket.getaddrinfo(hostname, None, socket.AF_INET)[0][4][0]
    owner = find_pod(
        k8s_client.CoreV1Api(), namespace, hostname, pod_ip, env=os.environ
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.error("This pod not found; its sandboxes have no owner: %s", e)
    return None
  logging.info("Sandboxes of this process are owned by pod %s", owner)
  return owner


# ---------------------------------------------------------------- warm pools


class _LazyTaskImages:
  """On-demand image lookup over an indexable (possibly endless) prompt stream.

  Used when dynamic sampling (`drop_zero_variance_groups=True`) can advance
  past any fixed prefix of `max_steps` batches, so `DispatchWarmer.window()`
  never runs off the end of a pre-materialized list. A bounded LRU cache avoids
  re-materializing overlapping sliding-window indices on startup sizing and
  batch advances.
  """

  def __init__(
      self,
      items: Any,
      by_task: Mapping[tuple[str, str], str],
      cache_size: int = 4096,
  ) -> None:
    @functools.lru_cache(maxsize=cache_size)
    def lookup(index: int) -> str:
      meta = items[index]["metadata"]
      return by_task[(meta[SOURCE_KEY], meta["instance_id"])]

    self._image_at = lookup

  def __getitem__(self, key: int | slice) -> str | list[str]:
    if isinstance(key, slice):
      start = max(0, key.start or 0)
      stop = key.stop
      if stop is None:
        raise ValueError("Slice stop is required for lazy prompt images")
      step = key.step or 1
      images: list[str] = []
      for i in range(start, stop, step):
        try:
          images.append(self._image_at(i))
        except IndexError:
          break
      return images
    return self._image_at(key)


class _WrappedDispatchItems:
  """Non-closing iterator forwarding `release_item` to `DispatchWarmer`.

  Implements Tunix's `ReleasableDataset` protocol (`release_item(item_idx)`)
  without exposing `close()`, so hitting dataset EOF never tears down warm
  pools while final batches are still rolling out.
  """

  def __init__(self, warmer: DispatchWarmer, items: Any):
    self._warmer = warmer
    self._items = items
    self._it: Iterator[Any] | None = None
    self._next_index = 0

  def __iter__(self) -> _WrappedDispatchItems:
    if self._it is None:
      self._it = iter(self._items)
    return self

  def __next__(self) -> Any:
    if self._it is None:
      self._it = iter(self._items)
    item = next(self._it)
    index = self._next_index
    self._next_index += 1
    self._warmer.record_item(index)
    if index % self._warmer.batch_size == 0:
      self._warmer.advance(index // self._warmer.batch_size)
    return item

  def release_item(self, item_idx: int) -> bool:
    """Marks the 0-based `item_idx` yielded by this stream as finished."""
    return self._warmer.release_item(item_idx)


class DispatchWarmer:
  """Keeps the run's warm pools sized for the prompt groups being dispatched.

  Runs in the orchestrator, the one process that knows the dispatch order;
  rollout workers only claim (`claim_only`). Each prompt group makes
  `num_generations` claims of its task's image at once. Tunix reads the
  dataset one batch ahead of dispatch and keeps up to `dispatch_ahead + 1`
  batches in flight (where `dispatch_ahead` is `max_dispatch_ahead_batches`
  capped at `max_staleness`), so when the dataset reaches batch `b` the pools
  cover batches `b - (dispatch_ahead + 2)` to `b + 1`: per image, groups x
  `num_generations`, at most `cap`.
  When `track_active_items` is enabled (for `drop_zero_variance_groups=True`)
  and Tunix calls `release_item(idx)` as prompts finish or drop, trailing
  retention switches to exact active-item tracking so slow stragglers stay warm
  even when low keep rates advance the stream many batches ahead. An optional
  `max_total_replicas` cap bounds total warm replicas across all images,
  prioritizing upcoming lookahead batches over older trailing items. Pools of
  images no longer in the window are deleted. Updates run on a background
  thread, which applies only the latest batch, so a fast skip (checkpoint
  resume) does not create and delete pools for skipped batches. Once
  `stopped()` is true (the process got SIGTERM), the window stops moving.
  """

  _BATCH_ID = "dispatch-window"

  def __init__(
      self,
      warmer: Any,
      images: Sequence[str] | _LazyTaskImages,
      *,
      batch_size: int,
      num_generations: int,
      max_staleness: int,
      cap: int,
      max_dispatch_ahead_batches: int | None = None,
      track_active_items: bool = False,
      max_total_replicas: int | None = None,
      initial_settle_s: float = 0.0,
      stopped: Callable[[], bool] = lambda: False,
  ):
    """Initializes the warmer.

    Args:
      warmer: An agent-sandbox-rl `LookaheadWarmer` (`add`, `close`).
      images: The image of each prompt item, in dispatch order (a concrete
        sequence or a lazy `_LazyTaskImages` view over an endless stream).
      batch_size: Prompt groups per step.
      num_generations: Claims per prompt group.
      max_staleness: Maximum off-policy steps ahead of the trained batch.
      cap: Most warm replicas per image.
      max_dispatch_ahead_batches: Optional cap on batches dispatched ahead of
        the trained batch (`0 <= value <= max_staleness`). Defaults to
        `max_staleness`.
      track_active_items: Whether to retain warm pools for every yielded item
        until `release_item(item_idx)` marks it finished or dropped.
      max_total_replicas: Optional global ceiling on the sum of warm replicas
        across all images in `window()`. None leaves the sum uncapped.
      initial_settle_s: Trailing-edge settle delay (seconds) before applying the
        first background update when `start()` was deferred, so fast
        checkpoint-resume skip loops coalesce to the resumed batch without
        creating batch-0 pools.
      stopped: Whether the process is stopping; then pools stop changing.

    Raises:
      ValueError: If `max_dispatch_ahead_batches`, `max_total_replicas`, or
        `initial_settle_s` is invalid.
    """
    if max_dispatch_ahead_batches is not None:
      if isinstance(max_dispatch_ahead_batches, bool) or not isinstance(
          max_dispatch_ahead_batches, int
      ):
        raise ValueError(
            "max_dispatch_ahead_batches must be an int or None, got"
            f" {max_dispatch_ahead_batches!r}"
        )
      if max_dispatch_ahead_batches < 0:
        raise ValueError(
            "max_dispatch_ahead_batches must be >= 0, got"
            f" {max_dispatch_ahead_batches}"
        )
      dispatch_ahead = min(max_staleness, max_dispatch_ahead_batches)
    else:
      dispatch_ahead = max_staleness
    if max_total_replicas is not None:
      if isinstance(max_total_replicas, bool) or not isinstance(
          max_total_replicas, int
      ):
        raise ValueError(
            "max_total_replicas must be an int or None, got"
            f" {max_total_replicas!r}"
        )
      if max_total_replicas < 1:
        raise ValueError(
            f"max_total_replicas must be >= 1, got {max_total_replicas}"
        )
    if isinstance(initial_settle_s, bool) or not isinstance(
        initial_settle_s, (int, float)
    ):
      raise ValueError(
          f"initial_settle_s must be a number, got {initial_settle_s!r}"
      )
    if initial_settle_s < 0:
      raise ValueError(f"initial_settle_s must be >= 0, got {initial_settle_s}")
    self._warmer = warmer
    self._images = (
        images if isinstance(images, _LazyTaskImages) else list(images)
    )
    self._batch_size = batch_size
    self._num_generations = num_generations
    self._keep = dispatch_ahead + 2
    self._cap = cap
    self._track_active_items = bool(track_active_items)
    self._max_total_replicas = max_total_replicas
    self._initial_settle_s = float(initial_settle_s)
    self._stopped = stopped
    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._active_items: collections.OrderedDict[int, str] = (
        collections.OrderedDict()
    )
    self._seen_release = False
    # Bounds `_active_items` memory when running on an older Tunix that never
    # invokes `release_item`.
    self._max_unreleased_fallback = max(4096, (self._keep + 4) * batch_size)
    self._target = 0
    self._last_advance = 0.0
    self._update_scheduled = False
    self._applied: int | None = None
    self._closed = False
    self._executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="dispatch-warmer"
    )

  @property
  def batch_size(self) -> int:
    """Prompt groups per batch."""
    return self._batch_size

  def record_item(self, item_idx: int) -> None:
    """Records `item_idx` as active when active-item tracking is enabled."""
    if not self._track_active_items:
      return
    try:
      image = self._images[item_idx]
    except IndexError:
      return
    with self._lock:
      self._active_items[item_idx] = image
      if (
          not self._seen_release
          and len(self._active_items) > self._max_unreleased_fallback
      ):
        self._active_items.popitem(last=False)

  def release_item(self, item_idx: int) -> bool:
    """Marks `item_idx` finished or dropped; frees its pool on next shift."""
    if not self._track_active_items:
      return False
    with self._lock:
      self._seen_release = True
      return self._active_items.pop(item_idx, None) is not None

  def _apply_replica_budget(
      self, prioritized_images: Sequence[str]
  ) -> dict[str, int]:
    """Allocates up to `cap` per image and `max_total_replicas` overall."""
    if self._max_total_replicas is None:
      groups = collections.Counter(prioritized_images)
      return {
          image: min(self._cap, n * self._num_generations)
          for image, n in groups.items()
      }
    remaining = self._max_total_replicas
    replicas: dict[str, int] = {}
    for image in prioritized_images:
      if remaining <= 0:
        break
      current = replicas.get(image, 0)
      headroom = self._cap - current
      if headroom <= 0:
        continue
      add = min(headroom, self._num_generations, remaining)
      if add > 0:
        replicas[image] = current + add
        remaining -= add
    return replicas

  def window(self, batch: int) -> dict[str, int]:
    """Warm replicas per image when the dataset reaches `batch`."""
    lookahead_start = max(0, batch) * self._batch_size
    lookahead_end = (max(0, batch) + 2) * self._batch_size
    lookahead_images = list(self._images[lookahead_start:lookahead_end])
    use_active = False
    active_trailing: list[str] = []
    if self._track_active_items:
      with self._lock:
        if self._seen_release:
          use_active = True
          # Most-recent active items first so budget trimming drops oldest.
          active_trailing = [
              image
              for idx, image in reversed(self._active_items.items())
              if not (lookahead_start <= idx < lookahead_end)
          ]
    if use_active:
      trailing_images = active_trailing
    else:
      trail_start = max(0, batch - self._keep) * self._batch_size
      trailing_images = list(
          reversed(self._images[trail_start:lookahead_start])
      )
    return self._apply_replica_budget(lookahead_images + trailing_images)

  def start(self) -> None:
    """Warms the first two batches' pools (without waiting for them).

    Raises:
      RuntimeError: If a pool could not be created (e.g. missing RBAC), so a
        misconfigured run fails at once instead of claiming cold.
    """
    report = self._warmer.add(self._BATCH_ID, self.window(0))
    if report.errors:
      raise RuntimeError(f"Could not warm sandbox pools: {report.errors}")
    self._applied = 0

  def wrap(self, items: Any) -> _WrappedDispatchItems:
    """Wraps `items`, moving the window per batch and forwarding releases."""
    return _WrappedDispatchItems(self, items)

  def advance(self, batch: int) -> None:
    """Moves the window to `batch` in the background (no-op once closed)."""
    with self._cond:
      if self._closed or self._stopped():
        return
      self._target = batch
      self._last_advance = time.monotonic()
      if not self._update_scheduled:
        self._update_scheduled = True
        self._executor.submit(self._update)

  def _update(self) -> None:
    """Applies the latest batch's window, unless it is applied already."""
    with self._cond:
      if self._applied is None and self._initial_settle_s > 0:
        while not self._closed and not self._stopped():
          remaining = self._initial_settle_s - (
              time.monotonic() - self._last_advance
          )
          if remaining <= 0:
            break
          self._cond.wait(timeout=remaining)
      self._update_scheduled = False
      if self._closed or self._stopped():
        return
      batch = self._target
    if batch == self._applied or self._stopped():
      return
    try:
      report = self._warmer.add(self._BATCH_ID, self.window(batch))
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception("Could not move the warm pools to batch %d", batch)
      return
    self._applied = batch
    if report.errors:
      logging.warning(
          "Batch %d: could not warm %s; their claims start cold",
          batch,
          report.errors,
      )

  def close(self) -> None:
    """Stops updating and deletes every pool this warmer created."""
    with self._cond:
      self._closed = True
      self._cond.notify_all()
    self._executor.shutdown(wait=True, cancel_futures=True)
    self._warmer.close()


def start_dispatch_warming(
    mixture: Mixture,
    items: Sequence[Mapping[str, Any]] | Any,
    *,
    batch_size: int,
    num_generations: int,
    max_staleness: int,
    max_dispatch_ahead_batches: int | None = None,
    lazy: bool = False,
    track_active_items: bool = False,
    max_total_replicas: int | None = None,
    defer_start: bool = False,
) -> DispatchWarmer | None:
  """Starts warming pools from the orchestrator, if the workers only claim.

  The fleet is built from the mixture's `environment_kwargs`, i.e. with the
  workers' own fleet settings, so the pools it warms are the ones their claims
  look for. They are owned by this pod from creation (as the workers' are by
  theirs), so Kubernetes deletes them if the run ends without `close()`, even
  during warm-up; after SIGTERM no more pools are created or resized.

  Args:
    mixture: The mixture; warming is on if its `environment_kwargs` set
      `claim_only`.
    items: The run's prompt items, in dispatch order (indexable).
    batch_size: Prompt groups per step.
    num_generations: Claims per prompt group.
    max_staleness: Maximum off-policy steps ahead of the trained batch.
    max_dispatch_ahead_batches: Optional cap on batches dispatched ahead of the
      trained batch (`<= max_staleness`). Defaults to `max_staleness`.
    lazy: When True, resolve task images on demand from `items[i]` instead of
      materializing a fixed prefix list (needed for unbounded replacement
      streams such as `drop_zero_variance_groups=True`).
    track_active_items: When True, retain active items until `release_item`
      fires so stragglers stay warm under dynamic sampling.
    max_total_replicas: Optional global ceiling on total warm replicas across
      all images.
    defer_start: When True, skip the eager synchronous `start()` call for batch
      0 so checkpoint resumes can skip straight to the resumed batch without
      creating and deleting batch 0 pools.

  Returns:
    The started warmer, or None if the workers warm their own pools.
  """
  # pylint: disable=g-import-not-at-top
  from harbor_env.harbor import agent_sandbox_env
  from harbor_env.harbor import fleet
  # pylint: enable=g-import-not-at-top

  settings = agent_sandbox_env.environment_fleet_settings(
      mixture.environment_kwargs
  )
  if not settings.claim_only:
    return None
  by_task = task_images(mixture)
  if lazy:
    images: Sequence[str] | _LazyTaskImages = _LazyTaskImages(items, by_task)
    unique_images = len(set(by_task.values()))
  else:
    images = [
        by_task[(item["metadata"][SOURCE_KEY], item["metadata"]["instance_id"])]
        for item in items
    ]
    unique_images = len(set(images))
  cap = min(num_generations, settings.max_warmpool_size)
  owner = worker_owner_pod(mixture)
  # Pool names do not depend on the owner, so the workers still find them.
  settings = dataclasses.replace(settings, owner_pod=owner)
  dispatch_ahead = (
      max_staleness
      if max_dispatch_ahead_batches is None
      else min(max_staleness, max(0, max_dispatch_ahead_batches))
  )
  kept = dispatch_ahead + 2
  settle_s = _DEFERRED_START_SETTLE_S if defer_start else 0.0
  warming = DispatchWarmer(
      fleet.start_warmer(settings, cap),
      images,
      batch_size=batch_size,
      num_generations=num_generations,
      max_staleness=max_staleness,
      cap=cap,
      max_dispatch_ahead_batches=max_dispatch_ahead_batches,
      track_active_items=track_active_items,
      max_total_replicas=max_total_replicas,
      initial_settle_s=settle_s,
      stopped=fleet.stopping,
  )
  if not defer_start:
    warming.start()
  modes = []
  if lazy:
    modes.append("lazy")
  if track_active_items:
    modes.append("active-tracked")
  if defer_start:
    modes.append("deferred")
  if max_total_replicas is not None:
    modes.append(f"max_total={max_total_replicas}")
  mode_note = f" ({', '.join(modes)})" if modes else ""
  logging.info(
      "Warming sandbox pools from the orchestrator: %d images, up to %d"
      " replicas each, %d batches kept%s",
      unique_images,
      cap,
      kept,
      mode_note,
  )
  return warming


# ------------------------------------------------------------------ metrics


@dataclasses.dataclass
class SourceDropStats:
  """Compact per-step scalar counters for tied-reward dropped groups.

  Attributes:
    groups: Total tied-reward groups dropped for this source in the step.
    rollouts: Total trajectories in those dropped groups.
    valid_rollouts: Valid trajectories with finite rewards in dropped groups.
    valid_reward_sum: Sum of valid finite rewards in dropped groups.
    resolved_rollouts: Valid trajectories with reward > 0 in dropped groups.
    all_fail_groups: Dropped groups whose mean valid reward is <= 0.5.
    all_pass_groups: Dropped groups whose mean valid reward is > 0.5.
    all_fail_rollouts: Trajectories belonging to all-fail dropped groups.
    all_pass_rollouts: Trajectories belonging to all-pass dropped groups.
  """

  groups: int = 0
  rollouts: int = 0
  valid_rollouts: int = 0
  valid_reward_sum: float = 0.0
  resolved_rollouts: int = 0
  all_fail_groups: int = 0
  all_pass_groups: int = 0
  all_fail_rollouts: int = 0
  all_pass_rollouts: int = 0


@dataclasses.dataclass
class _PendingStepDrops:
  by_source: dict[str, SourceDropStats] = dataclasses.field(
      default_factory=dict
  )
  pass_rate_rows: list[dict[str, Any]] = dataclasses.field(default_factory=list)


_PENDING_DROPS_LOCK = threading.Lock()
_PENDING_DROPS: weakref.WeakKeyDictionary[Any, _PendingStepDrops] = (
    weakref.WeakKeyDictionary()
)


def _finite_reward(item: Any) -> float | None:
  """Extracts a finite float trajectory reward from `item`, or None."""
  traj = getattr(item, "traj", None)
  if not isinstance(traj, Mapping):
    return None
  raw = traj.get("trajectory_reward")
  if raw is None:
    return None
  try:
    value = float(raw)
  except (TypeError, ValueError):
    return None
  return value if math.isfinite(value) else None


def record_dropped_tied_group(
    program: Any,
    group: Sequence[Any],
    dropped: Any = None,
    *,
    record_pass_rates: bool = False,
) -> None:
  """Accumulates compact per-source drop stats for a tied-reward dropped group.

  Works with both Tunix's 1-argument `_drop_tied_group(group)` (reading valid
  `traj["trajectory_reward"]` directly) and Tunix's 2-argument
  `_drop_tied_group(group, dropped)` carrying a precomputed scalar summary.
  Never raises into Tunix.

  Args:
    program: The `StandardRLProgram` instance.
    group: Raw trajectory items of the dropped prompt group.
    dropped: Optional `_TiedDroppedGroup` scalar summary from Tunix.
    record_pass_rates: Whether to also retain a compact per-group dict for
      `write_step_pass_rates`.
  """
  if not group:
    return
  try:
    first = group[0]
    metadata = getattr(first, "metadata", None)
    if not isinstance(metadata, Mapping) or SOURCE_KEY not in metadata:
      return
    source = str(metadata[SOURCE_KEY])
    valid_rewards: list[float] = []
    for item in group:
      if getattr(item, "is_valid", True):
        reward = _finite_reward(item)
        if reward is not None:
          valid_rewards.append(reward)
    if (
        dropped is not None
        and hasattr(dropped, "valid_reward_sum")
        and hasattr(dropped, "valid_reward_count")
        and hasattr(dropped, "is_all_correct")
    ):
      valid_count = int(dropped.valid_reward_count)
      valid_sum = float(dropped.valid_reward_sum)
      is_all_pass = bool(dropped.is_all_correct)
      resolved = (
          sum(1 for r in valid_rewards if r > 0)
          if valid_rewards
          else (valid_count if is_all_pass else 0)
      )
    else:
      valid_count = len(valid_rewards)
      valid_sum = sum(valid_rewards)
      resolved = sum(1 for r in valid_rewards if r > 0)
      is_all_pass = bool(valid_count) and (valid_sum / valid_count) > 0.5
    group_size = len(group)
    with _PENDING_DROPS_LOCK:
      pending = _PENDING_DROPS.get(program)
      if pending is None:
        pending = _PendingStepDrops()
        _PENDING_DROPS[program] = pending
      stats = pending.by_source.setdefault(source, SourceDropStats())
      stats.groups += 1
      stats.rollouts += group_size
      stats.valid_rollouts += valid_count
      stats.valid_reward_sum += valid_sum
      stats.resolved_rollouts += resolved
      if is_all_pass:
        stats.all_pass_groups += 1
        stats.all_pass_rollouts += group_size
      else:
        stats.all_fail_groups += 1
        stats.all_fail_rollouts += group_size
      if record_pass_rates:
        prompt_id = str(getattr(first, "prompt_id", "") or "")
        instance_id = str(metadata.get("instance_id") or prompt_id)
        pending.pass_rate_rows.append({
            "source": source,
            "instance_id": instance_id,
            "prompt_id": prompt_id or instance_id,
            "passed": resolved,
            "total": group_size,
            "valid": valid_count,
            "pass_rate": resolved / group_size if group_size else 0.0,
            "kept": False,
            "drop_reason": "all_pass" if is_all_pass else "all_fail",
        })
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("[mixture] failed to record dropped tied group")


def take_dropped_tied_groups(
    program: Any,
) -> tuple[dict[str, SourceDropStats], list[dict[str, Any]]]:
  """Atomically returns and clears pending dropped-group stats for `program`."""
  with _PENDING_DROPS_LOCK:
    pending = _PENDING_DROPS.pop(program, None)
  if pending is None:
    return {}, []
  return pending.by_source, pending.pass_rate_rows


def source_metrics(
    items: Sequence[Any],
    rewards: Sequence[float],
    *,
    dropped_by_source: Mapping[str, SourceDropStats] | None = None,
) -> dict[str, float]:
  """Per-source metrics of a step's scored (and optionally dropped) rollouts.

  Args:
    items: The step's scored `TrajectoryItem`s (metadata[SOURCE_KEY], is_valid,
      traj["status"], traj["conversation_text"]).
    rewards: Their rewards, aligned with `items`.
    dropped_by_source: Optional per-source `SourceDropStats` for tied-reward
      groups dropped by dynamic sampling in this step. When non-empty, also
      emits `unfiltered_reward_mean`, `unfiltered_resolved_rate`, `kept_yield`,
      `dropped_all_fail_groups`, `dropped_all_pass_groups`,
      `dropped_all_fail_frac`, and `dropped_all_pass_frac` across all sources
      (including sources whose groups were 100% dropped).

  Returns:
    `sources/<name>/<metric>` -> value: num_rollouts, reward_mean (over valid
    rollouts, like Tunix's `rewards/mean`), resolved_rate (reward > 0 over all
    rollouts), num_turns_mean, timeout_count (TIMEOUT, ENV_TIMEOUT),
    error_count (FAILED, CANCELLED), plus unfiltered and drop-rate metrics when
    `dropped_by_source` is non-empty.
  """
  by_source: dict[str, list[tuple[Any, float]]] = {}
  for item, reward in zip(items, rewards, strict=True):
    by_source.setdefault(item.metadata[SOURCE_KEY], []).append((item, reward))
  drops = dropped_by_source or {}
  has_drops = any(d.groups > 0 for d in drops.values())
  all_sources = sorted(set(by_source) | (set(drops) if has_drops else set()))
  out: dict[str, float] = {}
  for name in all_sources:
    pairs = by_source.get(name, [])
    prefix = f"sources/{name}"
    valid = [r for item, r in pairs if item.is_valid]
    kept_resolved = sum(1 for item, r in pairs if item.is_valid and r > 0)
    out[f"{prefix}/num_rollouts"] = float(len(pairs))
    if pairs:
      statuses = []
      for item, _ in pairs:
        status = item.traj.get("status")
        if status is None:
          statuses.append("")
        else:
          statuses.append(getattr(status, "name", str(status)))
      turns = [
          sum(
              1
              for m in conv
              if isinstance(m, Mapping) and m.get("role") == "assistant"
          )
          for item, _ in pairs
          if isinstance(conv := item.traj.get("conversation_text"), list)
      ]
      out[f"{prefix}/reward_mean"] = sum(valid) / len(valid) if valid else 0.0
      out[f"{prefix}/resolved_rate"] = kept_resolved / len(pairs)
      if turns:
        out[f"{prefix}/num_turns_mean"] = sum(turns) / len(turns)
      out[f"{prefix}/timeout_count"] = float(
          sum(s in _TIMEOUT_STATUSES for s in statuses)
      )
      out[f"{prefix}/error_count"] = float(
          sum(s in _ERROR_STATUSES for s in statuses)
      )
    if has_drops:
      drop = drops.get(name) or SourceDropStats()
      total_rollouts = len(pairs) + drop.rollouts
      total_valid = len(valid) + drop.valid_rollouts
      total_reward_sum = sum(valid) + drop.valid_reward_sum
      total_resolved = kept_resolved + drop.resolved_rollouts
      out[f"{prefix}/unfiltered_reward_mean"] = (
          total_reward_sum / total_valid if total_valid else 0.0
      )
      out[f"{prefix}/unfiltered_resolved_rate"] = (
          total_resolved / total_rollouts if total_rollouts else 0.0
      )
      out[f"{prefix}/kept_yield"] = (
          len(pairs) / total_rollouts if total_rollouts else 0.0
      )
      out[f"{prefix}/dropped_all_fail_groups"] = float(drop.all_fail_groups)
      out[f"{prefix}/dropped_all_pass_groups"] = float(drop.all_pass_groups)
      out[f"{prefix}/dropped_all_fail_frac"] = (
          drop.all_fail_rollouts / total_rollouts if total_rollouts else 0.0
      )
      out[f"{prefix}/dropped_all_pass_frac"] = (
          drop.all_pass_rollouts / total_rollouts if total_rollouts else 0.0
      )
  return out


def _open_pass_rate_sink(path: str, step: int) -> Any:
  """Opens a JSONL pass-rate shard or local append file for `step`."""
  if "://" in path:
    import fsspec  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    base = path.rstrip("/")
    if base.endswith(".jsonl"):
      shard = f"{base[:-6]}_step_{step:06d}.jsonl"
    else:
      shard = f"{base}/step_{step:06d}.jsonl"
    return fsspec.open(shard, "w", encoding="utf-8").open()
  if path.endswith(".jsonl"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return open(path, "a", encoding="utf-8")
  shard = os.path.join(path, f"step_{step:06d}.jsonl")
  os.makedirs(os.path.dirname(shard) or ".", exist_ok=True)
  return open(shard, "w", encoding="utf-8")


def write_step_pass_rates(
    path: str,
    step: int,
    items: Sequence[Any],
    rewards: Sequence[float],
    dropped_rows: Sequence[Mapping[str, Any]] = (),
) -> int:
  """Writes per-task pass-rate rows for a step (kept and dropped groups).

  Local `.jsonl` paths append one line per group; local directories and remote
  `fsspec` URIs write one shard per step (`step_<step:06d>.jsonl`).

  Args:
    path: Output `.jsonl` file, directory, or fsspec URI prefix.
    step: Training step index.
    items: Kept scored `TrajectoryItem`s from the step.
    rewards: Aligned rewards for `items`.
    dropped_rows: Compact group dicts recorded for dropped tied groups.

  Returns:
    Number of group rows written.
  """
  grouped: dict[tuple[str, str], list[tuple[Any, float]]] = {}
  for item, reward in zip(items, rewards, strict=True):
    metadata = item.metadata
    source = str(metadata[SOURCE_KEY])
    prompt_id = str(getattr(item, "prompt_id", "") or "")
    instance_id = str(metadata.get("instance_id") or prompt_id)
    key = (source, prompt_id or instance_id)
    grouped.setdefault(key, []).append((item, reward))
  rows: list[dict[str, Any]] = []
  for (source, group_key), pairs in grouped.items():
    first = pairs[0][0]
    instance_id = str(first.metadata.get("instance_id") or group_key)
    prompt_id = str(getattr(first, "prompt_id", "") or instance_id)
    total = len(pairs)
    valid = sum(1 for item, _ in pairs if item.is_valid)
    passed = sum(1 for item, r in pairs if item.is_valid and r > 0)
    rows.append({
        "step": step,
        "source": source,
        "instance_id": instance_id,
        "prompt_id": prompt_id,
        "passed": passed,
        "total": total,
        "valid": valid,
        "pass_rate": passed / total if total else 0.0,
        "kept": True,
        "drop_reason": None,
    })
  for dropped in dropped_rows:
    rows.append({"step": step, **dropped})
  if not rows:
    return 0
  with _open_pass_rate_sink(path, step) as f:
    for row in rows:
      f.write(json.dumps(row, sort_keys=True) + "\n")
  return len(rows)


def log_step_source_metrics(
    program: Any,
    kwargs: Mapping[str, Any],
    *,
    pass_rate_log_path: str | None = None,
) -> None:
  """Logs `source_metrics` of a step through the program's metrics logger.

  Also drains any tied-reward drop stats recorded for `program` via
  `record_dropped_tied_group`, and writes per-task pass-rate JSONL rows when
  `pass_rate_log_path` (or `TRELLIS_PASS_RATE_LOG_PATH`) is set. Never raises:
  per-source metrics must never stop training.

  Args:
    program: The `StandardRLProgram` (its `_log_metric`).
    kwargs: The keyword arguments of its `_collect_and_log_step_metrics` call
      (`all_step_items`, `log_step`, and `step_rewards` on older Tunix).
    pass_rate_log_path: Optional output `.jsonl` path, directory, or fsspec URI
      for per-task pass-rate logs.
  """
  # Tunix head passes no step_rewards; each item's reward is in
  # traj["trajectory_reward"].
  try:
    items = kwargs["all_step_items"]
    rewards = kwargs.get("step_rewards")
    if rewards is None:
      rewards = [
          float(item.traj.get("trajectory_reward") or 0.0) for item in items
      ]
    dropped_by_source, dropped_rows = take_dropped_tied_groups(program)
    metrics = source_metrics(
        items, rewards, dropped_by_source=dropped_by_source
    )
    for name, value in metrics.items():
      program._log_metric(name, value, kwargs["log_step"])  # pylint: disable=protected-access
    logging.info(
        "[mixture] step=%d %s",
        kwargs["log_step"],
        json.dumps(metrics, sort_keys=True),
    )
    sink = pass_rate_log_path or os.environ.get(PASS_RATE_LOG_ENV)
    if sink:
      write_step_pass_rates(
          sink, int(kwargs["log_step"]), items, rewards, dropped_rows
      )
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("[mixture] per-source metrics failed")
