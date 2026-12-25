r"""Harbor environment backend that claims warm pods from agent-sandbox-rl.

Load it with stock Harbor, for example:

  harbor run -p ./tasks -a oracle \
    --env harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment \
    --ek cluster_name=CLUSTER --ek region=REGION --ek project_id=PROJECT \
    --ek registry_location=REGION --ek registry_name=REPO \
    --ek namespace=SANDBOX_NAMESPACE --ek run_id=RUN_ID

Add `--ek image_project_id=PROJECT` when Cloud Build and Artifact Registry live
in a different project from the cluster (for example when the cluster's
project cannot run Cloud Build).

`AgentSandboxEnvironment` subclasses Harbor's `GKEEnvironment` and changes only
the pod lifecycle: instead of creating and deleting a bare pod per trial, it
claims a sandbox from the shared agent-sandbox-rl fleet (warm pools, run
isolation, verified teardown and reaper) and releases the claim afterwards.
Image builds (Cloud Build to Artifact Registry, content-hash tags) and cluster
credentials are reused unchanged. Exec / upload / download run on the claimed
pod over Kubernetes exec streams (not `SandboxHandle.exec()`, which returns
only merged output without the exit code Harbor needs), through `pod_io`:
binary-safe, off the event loop, exit-code-checked, and raising
`pod_io.SandboxInfraError` instead of reporting transport failures as command
failures.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import dataclasses
import datetime
import functools
import ipaddress
import json
import logging
import math
import os
import pathlib
import posixpath
import re
import shlex
import socket
import tempfile
import threading
import time
from typing import Any
import urllib.parse

from harbor.environments import gke
from harbor.environments.base import ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.definition import should_use_prebuilt_docker_image
from harbor.environments.tar_transfer import extract_dir_from_bytes
from harbor.environments.tar_transfer import pack_dir_to_bytes
from harbor.models.task.config import NetworkMode
from harbor.models.task.config import NetworkPolicy
from harbor_env.harbor import admission
from harbor_env.harbor import claim_stats
from harbor_env.harbor import fleet as fleet_lib
from harbor_env.harbor import grader_deps
from harbor_env.harbor import ownership
from harbor_env.harbor import pod_io

# Whole-transfer attempts when the stream breaks mid-transfer (uploads and
# downloads are idempotent).
_TRANSFER_ATTEMPTS = 3
_TRANSFER_TIMEOUT_SEC = 900
_EXEC_READY_PROBE_TIMEOUT_SEC = 15.0
# exec(timeout_sec=...): seconds between `timeout`'s SIGTERM and its SIGKILL,
# and extra seconds before the client gives up on a command that `timeout`
# did not stop (e.g. an image without `timeout`).
_KILL_GRACE_SEC = 5
_EXEC_HEADROOM_SEC = 15
# Exit codes of a command stopped by `timeout`: GNU timeout after SIGTERM
# (124), BusyBox timeout after SIGTERM (143), or either after SIGKILL (137).
_TIMEOUT_EXIT_CODES = frozenset({124, 137, 143})
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_MAX_EXEC_OUTPUT_BYTES = 16 << 20
# Exec arguments travel URL-encoded in the stream's handshake request, which
# the API server rejects above its header size limit (HTTP 431, seen for long
# agent commands), and one argument may not exceed 128 KiB in the pod. exec()
# sends longer commands on stdin instead.
_MAX_URL_SCRIPT_BYTES = 8 << 10
# Waits before the 2nd and 3rd claim attempt when a claim fails in a way that
# a new attempt can fix (see `is_transient_acquire_error`). MLPerf's DeepSWE
# env retries its claims the same way (5 attempts, 5-20 s apart).
_ACQUIRE_RETRY_DELAYS_SEC = (5.0, 10.0)
# Kubernetes API statuses worth a new claim: conflict, throttling, server
# errors.
_TRANSIENT_ACQUIRE_STATUSES = frozenset({409, 429, 500, 502, 503, 504})
# k8s_agent_sandbox errors for a warm pool or template that is missing while
# the claim is made (e.g. deleted and created again by another run).
_TRANSIENT_ACQUIRE_ERRORS = frozenset(
    {"SandboxWarmPoolNotFoundError", "SandboxTemplateNotFoundError"}
)
# A dropped connection to the API server, as urllib3 reports it.
_TRANSIENT_ACQUIRE_MARKERS = ("connection reset by peer", "connection aborted")
# agent-sandbox-rl's name for the container that runs the task image
# (`agent_sandbox_rl.constants.RUNTIME_CONTAINER`). Execs name it explicitly,
# since `dynamic_network_policy` pods also run the network guard sidecar.
RUNTIME_CONTAINER = "agent-runtime"

# Constructor keywords consumed here rather than by GKEEnvironment.
_FLEET_KWARGS = (
    "run_id",
    "node_selector",
    "node_tolerations",
    "created_by",
    "kube_context",
    "in_cluster",
    "max_concurrent",
    "max_warmpool_size",
    "ready_timeout_s",
    "sandbox_cpu_request",
    "sandbox_memory_request",
    "sandbox_cpu_limit",
    "sandbox_memory_limit",
    "sandbox_service_account",
    "sandbox_termination_grace_seconds",
    "metadata_guard_image",
    "owner_pod",
    "task_manifest",
    "warm_window",
    "claim_only",
)


# (namespace, run_id) pairs whose warm pools and templates this process owns.
_OWNED_RUNS: set[tuple[str, str]] = set()

_IN_CLUSTER_CONFIG_LOCK = threading.Lock()
_in_cluster_config_loaded = False


def is_transient_acquire_error(exc: Exception) -> bool:
  """Whether a failed claim (`fleet.acquire`) may succeed when made again.

  Errors from agent-sandbox-rl itself (`FleetError`, including the fail-fast
  `SandboxStartError` for an image that cannot be pulled or a pod that cannot
  be scheduled) are final. Errors are matched by class name because the
  agent-sandbox packages are imported only by the fleet.

  Args:
    exc: The error `fleet.acquire` raised.

  Returns:
    True for Kubernetes API conflicts, throttling and server errors, a
    missing warm pool or template, and dropped connections.
  """
  names = {cls.__name__ for cls in type(exc).__mro__}
  if "FleetError" in names:
    return False
  if names & _TRANSIENT_ACQUIRE_ERRORS or isinstance(exc, ConnectionError):
    return True
  if "ApiException" in names:
    return getattr(exc, "status", None) in _TRANSIENT_ACQUIRE_STATUSES
  text = str(exc).lower()
  return any(m in text for m in _TRANSIENT_ACQUIRE_MARKERS)


# Releases of sandboxes claimed after their trial stopped waiting (see
# `AgentSandboxEnvironment._acquire`), kept so they are not garbage-collected.
_LATE_RELEASES: set[asyncio.Task[None]] = set()


def _release_late_claim(
    fleet: fleet_lib.FleetLike,
    logger: logging.Logger,
    claim: asyncio.Future[fleet_lib.HandleLike],
) -> None:
  """Done callback of an abandoned claim: releases the sandbox it got."""
  if claim.cancelled() or claim.exception() is not None:
    return  # No sandbox was claimed (agent-sandbox-rl rolls its own back).
  handle = claim.result()
  logger.warning(
      f"Releasing sandbox claim {handle.claim_name}: it was claimed after its"
      " trial stopped waiting"
  )
  release = asyncio.ensure_future(_release_quietly(fleet, handle, logger))
  _LATE_RELEASES.add(release)
  release.add_done_callback(_LATE_RELEASES.discard)


async def _release_quietly(
    fleet: fleet_lib.FleetLike,
    handle: fleet_lib.HandleLike,
    logger: logging.Logger,
) -> None:
  try:
    await fleet.release(handle)
  except Exception as e:  # pylint: disable=broad-exception-caught
    # The run-scoped reaper and cluster_reaper.py remain the fallback.
    logger.warning(f"Failed to release sandbox claim {handle.claim_name}: {e}")


def _load_in_cluster_config_once() -> None:
  """Loads the pod's service-account credentials into the kubernetes client."""
  global _in_cluster_config_loaded
  from kubernetes import config as k8s_config  # pylint: disable=g-import-not-at-top

  with _IN_CLUSTER_CONFIG_LOCK:
    if not _in_cluster_config_loaded:
      k8s_config.load_incluster_config()
      _in_cluster_config_loaded = True


def _parse_node_selector(value: Any) -> dict[str, str] | None:
  """Accepts a mapping, a JSON object string, or "k1=v1,k2=v2"."""
  if value is None or (isinstance(value, str) and not value):
    return None
  if isinstance(value, Mapping):
    return {str(k): str(v) for k, v in value.items()}
  if isinstance(value, str):
    stripped = value.strip()
    if stripped.startswith("{"):
      return _parse_node_selector(json.loads(stripped))
    pairs = [p for p in stripped.split(",") if p]
    if all("=" in p for p in pairs):
      return dict(p.split("=", 1) for p in pairs)
  raise ValueError(
      "node_selector must be a mapping or 'key=value[,key=value]', got"
      f" {value!r}"
  )


_parse_tolerations = fleet_lib.parse_tolerations


def _parse_bool(value: Any) -> bool:
  if isinstance(value, bool):
    return value
  if isinstance(value, str) and value.lower() in ("true", "1", "yes"):
    return True
  if isinstance(value, str) and value.lower() in ("false", "0", "no", ""):
    return False
  raise ValueError(f"Expected a boolean, got {value!r}")


def fleet_settings_from_kwargs(
    namespace: str, kwargs: dict[str, Any]
) -> fleet_lib.FleetSettings:
  """Pops the fleet keywords from `kwargs` and returns the fleet settings."""
  values = {k: kwargs.pop(k) for k in _FLEET_KWARGS if k in kwargs}
  settings: dict[str, Any] = {"namespace": namespace}
  if "run_id" in values:
    settings["run_id"] = str(values["run_id"])
  if "node_selector" in values:
    settings["node_selector"] = _parse_node_selector(values["node_selector"])
  if "node_tolerations" in values:
    settings["tolerations"] = _parse_tolerations(values["node_tolerations"])
  if "created_by" in values:
    settings["created_by"] = str(values["created_by"])
  if "kube_context" in values:
    settings["kube_context"] = values["kube_context"] or None
  if "in_cluster" in values:
    settings["in_cluster"] = _parse_bool(values["in_cluster"])
  for key in ("max_concurrent", "max_warmpool_size", "ready_timeout_s"):
    if key in values:
      settings[key] = int(values[key])
  if "warm_window" in values:
    settings["warm_window"] = int(values["warm_window"] or 0)
  if "claim_only" in values:
    settings["claim_only"] = _parse_bool(values["claim_only"])
  # Requests are required (FleetSettings rejects empty ones); an empty limit
  # means no limit.
  for key in ("cpu_request", "memory_request"):
    if f"sandbox_{key}" in values:
      settings[key] = str(values[f"sandbox_{key}"])
  for key in ("cpu_limit", "memory_limit"):
    if f"sandbox_{key}" in values:
      settings[key] = str(values[f"sandbox_{key}"]) or None
  if "sandbox_service_account" in values:
    settings["service_account"] = values["sandbox_service_account"] or None
  if "sandbox_termination_grace_seconds" in values:
    settings["termination_grace_seconds"] = int(
        values["sandbox_termination_grace_seconds"]
    )
  if "metadata_guard_image" in values:
    settings["metadata_guard_image"] = values["metadata_guard_image"] or None
  if "owner_pod" in values:
    settings["owner_pod"] = values["owner_pod"] or None
  if "task_manifest" in values:
    settings["task_manifest"] = values["task_manifest"] or None
  return fleet_lib.FleetSettings(**settings)


def environment_fleet_settings(
    environment_kwargs: Mapping[str, Any],
) -> fleet_lib.FleetSettings:
  """The fleet settings of an `AgentSandboxEnvironment` with these keywords.

  For a process that warms the pools such environments claim from (the
  training orchestrator): pool names depend on these settings.

  Args:
    environment_kwargs: `AgentSandboxEnvironment` keyword arguments.

  Returns:
    The settings, as the environment's `fleet_settings` property has them.
  """
  kwargs = dict(environment_kwargs)
  namespace = kwargs.get("namespace")
  if not namespace:
    raise ValueError("environment_kwargs need namespace= (the fleet namespace)")
  return dataclasses.replace(
      fleet_settings_from_kwargs(namespace, kwargs),
      no_network=_parse_bool(kwargs.get("egress_enforced", False)),
      dynamic_network=_parse_bool(kwargs.get("dynamic_network_policy", False)),
  )


def _timeout_arg(timeout_sec: float) -> int:
  """Whole seconds for `timeout`, rounded up; 0 would disable it."""
  return max(1, math.ceil(timeout_sec))


def _with_timeout(script: str, timeout_sec: float) -> str:
  """Runs `script` under coreutils/BusyBox `timeout` when the image has it.

  `timeout` signals the command's whole process group, then SIGKILLs it after
  `_KILL_GRACE_SEC`, so a timed-out command does not keep running in the
  sandbox.

  Args:
    script: Shell command line.
    timeout_sec: Seconds before SIGTERM (rounded up to whole seconds).

  Returns:
    The wrapped command line.
  """
  quoted = shlex.quote(script)
  return (
      "if command -v timeout >/dev/null 2>&1; then"
      f" timeout -k {_KILL_GRACE_SEC} {_timeout_arg(timeout_sec)}"
      f" sh -c {quoted};"
      f" else sh -c {quoted}; fi"
  )


def _ensure_workdir_command(workdir: str) -> str:
  """Shell command ensuring `workdir` exists in a prebuilt container.

  Must run in the container's default OCI WORKDIR (for example via `cwd="."`).
  When `workdir` is absent and the current working directory is a non-root git
  repository (and not an ancestor of `workdir`), symlinks `workdir` to it
  instead of creating an empty directory; otherwise falls back to `mkdir -p`.

  Args:
    workdir: Task working directory from `task.toml`.

  Returns:
    The shell command for `bash -c`.
  """
  target = posixpath.normpath(workdir)
  if target.startswith("//"):
    target = "/" + target.lstrip("/")
  quoted = shlex.quote(target)
  if not target.startswith("/"):
    return f"mkdir -p {quoted}"
  return (
      f"_target={quoted}; "
      'if [ ! -e "$_target" ] && [ ! -L "$_target" ]; then '
      '_wd="$(pwd -P)"; '
      'if [ "$_wd" != "/" ] && [ -e "$_wd/.git" ] &&'
      ' [ "${_target#"$_wd/"}" = "$_target" ]; then '
      'mkdir -p "$(dirname "$_target")" && ln -s "$_wd" "$_target"; '
      'else mkdir -p "$_target"; fi; fi'
  )


_AR_HOST_RE = re.compile(r"^[a-z0-9-]+-docker\.pkg\.dev$")
_DOCKER_HUB_HOSTS = frozenset(
    {"docker.io", "index.docker.io", "registry-1.docker.io"}
)
_VALID_AR_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*$")
_INVALID_AR_CHARS_RE = re.compile(r"[^a-z0-9._-]+")
_SEP_RUN_RE = re.compile(r"[._-]+")


def _sanitize_ar_segment(segment: str) -> str:
  """Normalizes an OCI path/host segment to an Artifact Registry path segment."""
  lower = segment.lower()
  if _VALID_AR_SEGMENT_RE.match(lower):
    return lower
  cleaned = _INVALID_AR_CHARS_RE.sub("-", lower).strip("._-")
  if _VALID_AR_SEGMENT_RE.match(cleaned):
    return cleaned
  return _SEP_RUN_RE.sub("-", cleaned).strip("-")


def _split_image_ref(image: str) -> tuple[list[str], str]:
  """Splits an image reference into `(repo_parts, version)`.

  Tags keep their original case (OCI tags are case-sensitive); digests are
  lowercased and supersede any tag.

  Args:
    image: An OCI image reference.

  Returns:
    `(repo_parts, version)` where `version` is `@digest`, `:tag`, or `""`.
  """
  if "@" in image:
    before_digest, digest = image.split("@", 1)
    version = f"@{digest.lower()}"
  else:
    before_digest, version = image, ""
  slash = before_digest.rfind("/")
  colon = before_digest.rfind(":")
  if colon > slash:
    repo_part = before_digest[:colon]
    if not version:
      version = f":{before_digest[colon + 1 :]}"
  else:
    repo_part = before_digest
  return [p for p in repo_part.split("/") if p], version


def _is_ar_ref(parts: list[str]) -> bool:
  """Whether `parts` is a `<region>-docker.pkg.dev/<proj>/<repo>/<img...>`."""
  return len(parts) >= 4 and bool(_AR_HOST_RE.match(parts[0].lower()))


def _is_mirrored_copy(source: str, candidate: str) -> bool:
  """Returns True when `candidate` is a mirrored copy of `source`.

  Matches exact case-sensitive tags (or lowercased digests) and full normalized
  repository paths rather than only the final path segment:
  - AR-to-AR region mirrors share `<project>/<repo>/<path>`.
  - External-to-AR mirrors match the normalized external path (dropping Docker
    Hub hosts, adding `library/` for bare single-segment names, and sanitizing
    non-Hub registry hosts) against the candidate's subpath under
    `<region>-docker.pkg.dev/<project>/<repo>/`.
  - Other registry mirrors match when the candidate's normalized path ends with
    the source's full normalized path under a non-empty mirror prefix.

  Args:
    source: Original `task.toml` `docker_image`.
    candidate: Manifest entry under one of this task's own keys.

  Returns:
    True if `candidate` is a mirrored copy of `source`.
  """
  src_parts, src_ver = _split_image_ref(source)
  cand_parts, cand_ver = _split_image_ref(candidate)
  if not src_parts or not cand_parts or src_ver != cand_ver:
    return False

  if _is_ar_ref(src_parts):
    return _is_ar_ref(cand_parts) and [p.lower() for p in cand_parts[1:]] == [
        p.lower() for p in src_parts[1:]
    ]

  first = src_parts[0]
  has_host = len(src_parts) > 1 and (
      "." in first or ":" in first or first.lower() == "localhost"
  )
  if has_host and first.lower() in _DOCKER_HUB_HOSTS:
    norm = src_parts[1:]
    if len(norm) == 1:
      norm = ["library", norm[0]]
  elif not has_host and len(src_parts) == 1:
    norm = ["library", src_parts[0]]
  else:
    norm = src_parts
  norm_src = [_sanitize_ar_segment(p) for p in norm]

  if _is_ar_ref(cand_parts):
    return [p.lower() for p in cand_parts[3:]] == norm_src

  cand_norm = [_sanitize_ar_segment(p) for p in cand_parts]
  return len(cand_norm) > len(norm_src) and cand_norm[-len(norm_src) :] == (
      norm_src
  )


# DisruptionTarget condition reasons (Kubernetes 1.26+) and failed-pod reasons,
# as `PodEnd` reasons.
_DISRUPTION_REASONS = {
    "PreemptionByScheduler": "preempted",
    "PreemptionByKubeScheduler": "preempted",
    "EvictionByEvictionAPI": "evicted",
    "TerminationByKubelet": "evicted",
    "DeletionByTaintManager": "node_lost",
    "DeletionByPodGC": "node_lost",
}
_FAILED_POD_REASONS = {
    "Evicted": "evicted",
    "Preempting": "preempted",
    "NodeLost": "node_lost",
    "NodeShutdown": "node_lost",
    "Shutdown": "node_lost",
    "Terminated": "node_lost",
}


def _memory_limit(pod: Any, container: str) -> str | None:
  for spec in getattr(pod.spec, "containers", None) or ():
    if spec.name == container:
      limits = getattr(spec.resources, "limits", None) or {}
      return limits.get("memory")
  return None


def classify_pod_end(pod: Any) -> pod_io.PodEnd | None:
  """Why a sandbox pod can no longer run commands, or None if it can.

  Only definitive signals count, and every one is an infra fault except an
  out-of-memory kill of the sandbox container at its own memory limit (the
  agent used the memory). In order:

  1. A `DisruptionTarget` condition or a failed pod's reason (eviction,
     preemption, node loss): infra, whatever happened to the containers.
  2. The sandbox container terminated, now or before a restart (a restart
     wipes the sandbox), with reason `OOMKilled`: `OOM_KILLED` if the
     container has a memory limit, else "node_oom" (killed for node memory).
  3. The pod is being deleted ("deleted"), failed or succeeded ("failed"), or
     the container ended for another reason.

  Args:
    pod: A `V1Pod`.

  Returns:
    The pod's end, or None.
  """
  status = pod.status
  for condition in (status.conditions if status else None) or ():
    if condition.type == "DisruptionTarget" and condition.status == "True":
      return pod_io.PodEnd(
          _DISRUPTION_REASONS.get(condition.reason, "deleted"),
          f"DisruptionTarget {condition.reason}: {condition.message}",
      )
  if status is not None and status.phase == "Failed":
    reason = _FAILED_POD_REASONS.get(status.reason or "")
    if reason is not None:
      return pod_io.PodEnd(reason, f"pod {status.reason}: {status.message}")
  terminated, restarted = None, False
  for container in (status.container_statuses if status else None) or ():
    if container.name != RUNTIME_CONTAINER:
      continue
    if container.state is not None and container.state.terminated is not None:
      terminated = container.state.terminated
    elif container.restart_count:
      restarted = True
      if container.last_state is not None:
        terminated = container.last_state.terminated
  detail = ""
  if terminated is not None:
    detail = (
        f"container {RUNTIME_CONTAINER} {terminated.reason}"
        f" (exit {terminated.exit_code}{', restarted' if restarted else ''})"
    )
    if terminated.reason == "OOMKilled":
      limit = _memory_limit(pod, RUNTIME_CONTAINER)
      return pod_io.PodEnd(
          pod_io.OOM_KILLED if limit else "node_oom",
          f"{detail}, memory limit {limit or 'none'}",
      )
  if pod.metadata is not None and pod.metadata.deletion_timestamp:
    return pod_io.PodEnd("deleted", "the pod is being deleted")
  if status is not None and status.phase in ("Failed", "Succeeded"):
    return pod_io.PodEnd("failed", f"pod {status.phase}: {status.reason}")
  if terminated is not None or restarted:
    return pod_io.PodEnd(
        "container_restarted" if restarted else "container_terminated",
        detail or f"container {RUNTIME_CONTAINER} restarted",
    )
  return None


class TaskNotAdmittedError(ValueError):
  """The task is not in the run's `admitted_tasks`."""


class AgentSandboxEnvironment(gke.GKEEnvironment):
  """GKE Harbor backend whose pods are claimed from agent-sandbox-rl pools.

  Exec and transfer failures raise `pod_io.SandboxInfraError` instead of
  returning an exit code (`raises_on_infra_errors`), so `HarborSandboxEnv` can
  score a missing reward file as the agent's outcome.

  Keyword arguments, in addition to `GKEEnvironment`'s (`cluster_name`,
  `region`, `project_id`, `registry_location`, `registry_name` and
  `namespace`, which is the fleet's namespace):

    image_project_id: Project for Cloud Build and Artifact Registry, when it
      differs from the cluster's `project_id`.
    run_id: Run id shared by the job's processes (run isolation and reaper).
    node_selector: Sandbox nodepool selector, as a mapping, JSON object or
      "key=value[,key=value]".
    node_tolerations: Sandbox pod tolerations, as toleration mappings, a JSON
      list, or "key=value:Effect[,key:Effect]" (e.g.
      "workload=sandbox:NoSchedule").
    created_by: `app.kubernetes.io/created-by` label value for fleet
      resources (default "harbor-env"); in-cluster runners set it to their
      JobSet name prefix so `cluster_reaper.py` keeps their claims.
    kube_context: Kubeconfig context for the fleet; default is the current one.
    in_cluster: Run from a pod in the cluster: the fleet and Harbor's own
      exec / upload / download client use the pod's service account instead of
      a kubeconfig or `gcloud container clusters get-credentials`.
    max_concurrent, max_warmpool_size, ready_timeout_s: Fleet sizing.
    sandbox_cpu_request, sandbox_memory_request, sandbox_cpu_limit,
      sandbox_memory_limit: Sandbox container resources.
    sandbox_service_account: Kubernetes service account for sandbox pods; use
      one with no cloud identity and no RBAC (see README). Unset means the
      namespace's `default` account.
    sandbox_termination_grace_seconds: `terminationGracePeriodSeconds` of
      sandbox pods (default 1; see `FleetSettings.termination_grace_seconds`).
    metadata_guard_image: Image with `iptables` for an init container that
      blocks the sandbox's traffic to the metadata server (see README). Unset
      means sandboxes can reach it.
    task_manifest: JSON file mapping task id to image (written by
      `harbor_env.harbor.prewarm`). Its images are warmed at fleet start, and
      a task whose manifest image equals its content-hash image URL is trusted
      as built, so no `gcloud` image lookup or build runs (as in a pod).
    warm_window: Warm only the next this many not yet claimed manifest images
      (in manifest order) instead of all of them at fleet start; an image's
      pool goes once its claims are released. 0 (default) warms all.
    claim_only: Warm nothing; another process of the run (the training
      orchestrator) warms the pools, and claims use them (or an on-demand
      pool of size one). Excludes `warm_window`.
    egress_enforced: Give every sandbox no network (default deny): the guard
      init container (`metadata_guard_image`, required) rejects all of the
      pod's traffic except loopback, and the sandbox container cannot change
      that (no NET_ADMIN or NET_RAW). Only then does this backend advertise
      `disable_internet`, so Harbor accepts no-network tasks; otherwise Harbor
      rejects them instead of running them with network access. Tasks that ask
      for network also run without it; use `offline_grader_deps` so their
      verifiers still work.
    max_exec_output_bytes: Most bytes `exec` keeps per output stream (the
      start and the end of a longer one); default 16 MiB, 0 means no limit.
    exec_liveness_interval_sec: While a command or transfer runs, check this
      often (default 60 s) that the pod still exists and its sandbox container
      runs, and check again when a command is killed (exit 137 without its
      status line, as when the pod is deleted); if the pod is lost, close the
      stream and raise `pod_io.PodNotFoundError` (infra) instead of waiting
      for the command's deadline or returning the kill as its exit code, or
      `pod_io.SandboxOOMError` (the agent's fault) if the sandbox container
      went over its memory limit (see `classify_pod_end`). 0 disables the
      checks.
    offline_grader_deps: Build task images that grade without network (see
      `grader_deps`): the task image plus the caches its `tests/test.sh` fills
      when run once at build time. Tasks with a prebuilt `docker_image` get one
      too (built on top of it), so they need no copy in Artifact Registry. Pass
      it to `prewarm` and to the run alike, so both use the same image tags.
    dynamic_network_policy: Honor each task's per-phase network policy
      (Harbor's `[agent]` / `[verifier]` `network_mode` and
      `--allow-agent-host`), switching a running sandbox between public
      access, no network and an allowlist. Sandboxes then run a guard sidecar
      with `NET_ADMIN` that the driver execs into (see
      `fleet.network_policy_script`); the metadata server stays blocked in
      every mode. Allowlist host names are resolved to IPv4 addresses by the
      driver when the policy is applied. Needs `metadata_guard_image`; not
      with `egress_enforced`. Off by default: sandboxes then keep one fixed
      policy and Harbor rejects tasks that switch.
    admitted_tasks: Oracle/Nop admission gate output
      (`harbor_env.harbor.admission`), or a list of task names. Only those
      tasks may start; any other raises `TaskNotAdmittedError` before a build
      or claim (fail closed).
  """

  raises_on_infra_errors = True

  def __init__(self, *args: Any, **kwargs: Any):
    self._egress_enforced = _parse_bool(kwargs.pop("egress_enforced", False))
    self._dynamic_network = _parse_bool(
        kwargs.pop("dynamic_network_policy", False)
    )
    max_output = kwargs.pop(
        "max_exec_output_bytes", _DEFAULT_MAX_EXEC_OUTPUT_BYTES
    )
    self._max_exec_output_bytes = int(max_output) or None
    self._liveness_interval_sec = float(
        kwargs.pop(
            "exec_liveness_interval_sec", pod_io.POD_LIVENESS_INTERVAL_SEC
        )
    )
    self._offline_grader_deps = _parse_bool(
        kwargs.pop("offline_grader_deps", False)
    )
    admitted = kwargs.pop("admitted_tasks", None)
    self._admitted: frozenset[str] | None = (
        admission.load_admitted(admitted) if admitted else None
    )
    namespace = kwargs.get("namespace")
    if not namespace:
      raise ValueError(
          "AgentSandboxEnvironment needs namespace= (the fleet namespace)"
      )
    self._fleet_settings = dataclasses.replace(
        fleet_settings_from_kwargs(namespace, kwargs),
        no_network=self._egress_enforced,
        dynamic_network=self._dynamic_network,
    )
    image_project_id = kwargs.pop("image_project_id", None) or None
    self._handle: fleet_lib.HandleLike | None = None
    self._pod_end_seen: pod_io.PodEnd | None = None
    # UID of the claimed pod: the sandbox controller recreates a deleted pod
    # under the same name, as a fresh copy of the image.
    self._pod_uid: str | None = None
    super().__init__(*args, **kwargs)
    # GKEEnvironment uses self.project_id for cluster credentials and for image
    # builds (Cloud Build, Artifact Registry URL and lookup). Keep the cluster
    # project for _ensure_client() and point self.project_id at the image
    # project.
    self._cluster_project_id = self.project_id
    if image_project_id:
      self.project_id = str(image_project_id)
    self._use_prebuilt = False
    # Offline grading: the task's tests/ and its image (prebuilt or built),
    # which the grading image is built on; None when not used.
    self._grader_tests_dir: pathlib.Path | None = None
    self._grader_base_prebuilt = False
    self._building_grader_base = False
    self.select_image(force_build=False)

  def select_image(self, force_build: bool) -> bool:
    """Chooses between the task's prebuilt image and a built one.

    As in Harbor's other backends (`should_use_prebuilt_docker_image`), a task
    whose task.toml sets `[environment] docker_image` runs that image as-is,
    with no build, unless `force_build` is set and `environment/Dockerfile`
    exists. Other tasks use GKEEnvironment's content-hash image, built by Cloud
    Build into Artifact Registry.

    Args:
      force_build: Whether the run forces image builds.

    Returns:
      True if the prebuilt `docker_image` is used.
    """
    prebuilt = should_use_prebuilt_docker_image(
        self.environment_dir,
        docker_image=self.task_env_config.docker_image,
        force_build=force_build,
    )
    self._grader_tests_dir = (
        grader_deps.tests_dir_for(pathlib.Path(self.environment_dir))
        if self._offline_grader_deps
        else None
    )
    # An offline-grading image is always built, also on a prebuilt image.
    self._grader_base_prebuilt = prebuilt and self._grader_tests_dir is not None
    self._use_prebuilt = prebuilt and not self._grader_base_prebuilt
    return self._use_prebuilt

  def _task_image_url(self) -> str:
    """The task image: the prebuilt `docker_image` if selected, else built."""
    if self._use_prebuilt:
      return self._manifest_copy(str(self.task_env_config.docker_image))
    if self._grader_base_prebuilt:
      return str(self.task_env_config.docker_image)
    return super()._get_image_url()

  def _manifest_copy(self, image: str) -> str:
    """The task manifest's copy of a prebuilt `image`, else `image` itself.

    `mirror_mixture_images.sh` copies prebuilt images (for example from Docker
    Hub) into Artifact Registry and rewrites the manifest, not each task's
    task.toml. When this task's manifest entries (its short name, or
    `<name>__...__verifier`) do not list `image` verbatim but list a mirrored
    copy of it (matching full normalized repository path and case-sensitive
    tag, or digest), sandboxes run that copy, so they claim the warm pools
    warmed from the manifest. The offline-grading base image is not swapped:
    its `og-*` tag hashes the original reference.

    Args:
      image: The task.toml `docker_image`.

    Returns:
      The image sandboxes run.
    """
    if not self._fleet_settings.task_manifest:
      return image
    manifest = fleet_lib.load_task_manifest(self._fleet_settings.task_manifest)
    name = admission.short_name(self.environment_name)
    own_entries = [
        listed
        for key, listed in sorted(manifest.items())
        if key == name
        or (key.startswith(f"{name}__") and key.endswith("__verifier"))
    ]
    if image in own_entries:
      return image
    for listed in own_entries:
      if _is_mirrored_copy(image, listed):
        return listed
    return image

  def _grader_base_key(self) -> str:
    """Returns the content identity baked into an offline-grading tag.

    A prebuilt `docker_image` identifies itself. For a Dockerfile-built task,
    using `<environment_name>:<environment_id>` omits the Artifact Registry
    region, project and repository so mirroring a prewarmed image across
    regions keeps the same `og-*` tag.
    """
    base_url = self._task_image_url()
    if self._grader_base_prebuilt:
      return base_url
    return base_url.rsplit("/", 1)[-1]

  def _get_image_url(self) -> str:
    """The image sandboxes run: the task image, or its offline-grading one."""
    if self._grader_tests_dir is None or self._building_grader_base:
      return self._task_image_url()
    repository = super()._get_image_url().rsplit(":", 1)[0]
    canonical = (
        f"{repository}:"
        f"{grader_deps.image_tag(self._grader_base_key(), self._grader_tests_dir)}"
    )
    # Existing manifests built before region-independent tags hashed the full
    # registry URL; keep matching them without rebuilding.
    if self._fleet_settings.task_manifest and not self._grader_base_prebuilt:
      listed = fleet_lib.manifest_images(self._fleet_settings)
      if canonical not in listed:
        legacy = (
            f"{repository}:"
            f"{grader_deps.image_tag(self._task_image_url(), self._grader_tests_dir)}"
        )
        if legacy in listed:
          return legacy
    return canonical

  async def _build_and_push_image(self) -> None:
    """Builds the image; for offline grading, the task image first if needed."""
    if self._grader_tests_dir is None:
      await super()._build_and_push_image()
      return
    if not self._grader_base_prebuilt:
      self._building_grader_base = True
      try:
        if not await self._image_exists():
          await super()._build_and_push_image()
      finally:
        self._building_grader_base = False
    environment_dir = self.environment_dir
    with tempfile.TemporaryDirectory(prefix="trellis-grader-") as context:
      grader_deps.write_build_context(
          pathlib.Path(context),
          tests_dir=self._grader_tests_dir,
          base_image=self._task_image_url(),
      )
      self.environment_dir = pathlib.Path(context)
      try:
        await super()._build_and_push_image()
      finally:
        self.environment_dir = environment_dir

  def _validate_definition(self) -> None:
    """Like GKEEnvironment's, but a `docker_image` task needs no Dockerfile."""
    if self.task_env_config.docker_image and not self._compose_mode:
      return
    super()._validate_definition()

  @classmethod
  def preflight(cls) -> None:
    """Skips GKEEnvironment's gcloud and kubeconfig checks inside a pod.

    In a pod, credentials come from the service account (`in_cluster`) and
    images come from the task manifest, so neither `gcloud` nor a kubeconfig
    file is needed.
    """
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
      return
    super().preflight()

  @property
  def capabilities(self) -> EnvironmentCapabilities:
    if getattr(self, "_dynamic_network", False):
      return EnvironmentCapabilities(
          gpus=False,
          tpus=False,
          disable_internet=True,
          network_allowlist=True,
          network_allowlist_hostnames=True,
          network_allowlist_ipv4_addresses=True,
          network_allowlist_ipv4_cidrs=True,
          dynamic_network_policy=True,
          docker_compose=False,
      )
    return EnvironmentCapabilities(
        gpus=False,
        tpus=False,
        disable_internet=getattr(self, "_egress_enforced", False),
        docker_compose=False,
    )

  @property
  def fleet_settings(self) -> fleet_lib.FleetSettings:
    return self._fleet_settings

  @property
  def cluster_project_id(self) -> str:
    """Project of the GKE cluster (self.project_id is the image project)."""
    return self._cluster_project_id

  async def _ensure_client(self) -> None:
    """Like GKEEnvironment._ensure_client, with the cluster's own project.

    With `in_cluster`, the client uses the pod's service account. Each
    environment gets its own `ApiClient` because the kubernetes `stream()` exec
    is not thread-safe across a shared client (as in KubernetesClientManager).
    """
    if self._fleet_settings.in_cluster:
      if self._core_api is None:
        from kubernetes import client as k8s_client  # pylint: disable=g-import-not-at-top

        _load_in_cluster_config_once()
        self._core_api = k8s_client.CoreV1Api(k8s_client.ApiClient())
      return
    if self._client_manager is None:
      self._client_manager = await gke.KubernetesClientManager.get_instance()
    if self._core_api is None:
      self._core_api = await self._client_manager.get_client(
          self.cluster_name, self.region, self._cluster_project_id
      )

  @property
  def claim_name(self) -> str | None:
    """Name of the current SandboxClaim, if a sandbox is claimed."""
    return self._handle.claim_name if self._handle is not None else None

  async def start(self, force_build: bool) -> None:
    """Builds the task image if needed and claims a sandbox running it."""
    if self._compose_mode:
      raise ValueError(
          f"{self.environment_name}: multi-container (docker-compose) tasks are"
          " not supported on agent-sandbox warm pools; run them on a cold-pod"
          " GKE backend instead."
      )
    if (
        self._admitted is not None
        and admission.short_name(self.environment_name) not in self._admitted
    ):
      raise TaskNotAdmittedError(
          f"{self.environment_name} is not admitted by the Oracle/Nop gate"
          " (admitted_tasks)"
      )
    await self._ensure_client()
    if self.select_image(force_build):
      pass  # A prebuilt image is never built or looked up.
    elif force_build:
      await self._build_and_push_image()
    elif (
        not self._image_listed_in_manifest() and not await self._image_exists()
    ):
      await self._build_and_push_image()

    fleet = await fleet_lib.get_fleet(self._fleet_settings)
    image = self._get_image_url()
    # Counted before the claim, so a concurrent release of the same image does
    # not drop the pool this claim is waiting on; undone if the claim fails.
    # `acquire_s` covers every claim attempt and the waits between them.
    try:
      await asyncio.to_thread(fleet_lib.note_claiming, image)
      requested_at = datetime.datetime.now(datetime.timezone.utc)
      started = time.monotonic()
      handle = await self._acquire(
          fleet,
          fleet_lib.make_task(
              self.environment_name, image, {"session_id": self.session_id}
          ),
      )
    except BaseException:
      fleet_lib.note_released(image)
      raise
    acquire_s = time.monotonic() - started
    self._handle = handle
    try:
      await self._own_fleet_resources(handle)
      await self._record_claim(handle, requested_at, acquire_s)
      # GKEEnvironment's exec / upload / download target self.pod_name in
      # self.namespace, which now name the claimed pod.
      self.pod_name = handle.pod_name
      self.logger.debug(
          f"Claimed sandbox {handle.claim_name} (pod {handle.pod_name}) for"
          f" {self.environment_name}"
      )
      await self._wait_for_container_exec_ready()
      if (
          self._dynamic_network
          and self.network_policy.network_mode != NetworkMode.PUBLIC
      ):
        # The pod starts with only the metadata server blocked.
        await self._apply_network_policy(self.network_policy)
      if (
          self._use_prebuilt or self._grader_base_prebuilt
      ) and self.task_env_config.workdir:
        # A Dockerfile's WORKDIR creates the workdir; a prebuilt image need not
        # contain it. Run in `cwd="."` so the image's default WORKDIR is
        # preserved: link it when it is a git repo, else `mkdir -p`.
        workdir_result = await self.exec(
            _ensure_workdir_command(self.task_env_config.workdir),
            cwd=".",
            user="root",
        )
        if workdir_result.return_code != 0:
          raise RuntimeError(
              f"Failed to create workdir in {handle.pod_name}:"
              f" stdout={workdir_result.stdout},"
              f" stderr={workdir_result.stderr}"
          )
      mkdir_result = await self.ensure_dirs(
          self._mount_targets(writable_only=True)
      )
      if mkdir_result is not None and mkdir_result.return_code != 0:
        raise RuntimeError(
            f"Failed to create mount targets in {handle.pod_name}:"
            f" stdout={mkdir_result.stdout}, stderr={mkdir_result.stderr}"
        )
      await self._upload_environment_dir_after_start()
    except BaseException:
      await self._release_claim()
      raise

  async def _acquire(
      self, fleet: fleet_lib.FleetLike, task: Any
  ) -> fleet_lib.HandleLike:
    """Claims a sandbox, trying again after transient errors.

    Args:
      fleet: The process's fleet.
      task: The fleet task to claim a sandbox for.

    Returns:
      The claimed sandbox.

    Raises:
      Exception: The last error, if it is not transient or every attempt
        failed. Cancellation is never retried.
    """
    retries = len(_ACQUIRE_RETRY_DELAYS_SEC)
    for attempt, delay in enumerate((*_ACQUIRE_RETRY_DELAYS_SEC, None), 1):
      # agent-sandbox-rl claims in a worker thread that cancelling the await
      # does not stop, so the claim runs as its own task: if this call is
      # cancelled first, a sandbox claimed later is released, not leaked.
      claim = asyncio.ensure_future(fleet.acquire(task))
      try:
        return await asyncio.shield(claim)
      except BaseException as e:
        if not claim.done():
          claim.add_done_callback(
              functools.partial(_release_late_claim, fleet, self.logger)
          )
          raise
        # The claim can finish just as this call is cancelled (the
        # CancelledError then arrives with the claim already done): release
        # its sandbox. A failed claim has nothing to release.
        _release_late_claim(fleet, self.logger, claim)
        if (
            not isinstance(e, Exception)
            or delay is None
            or not is_transient_acquire_error(e)
        ):
          raise
        self.logger.warning(
            f"Claiming a sandbox for {self.environment_name} failed"
            f" ({type(e).__name__}: {e}); retry {attempt}/{retries} in"
            f" {delay:g} s"
        )
        await asyncio.sleep(delay)
    raise AssertionError("unreachable")

  async def _own_fleet_resources(self, handle: fleet_lib.HandleLike) -> None:
    """Makes the driver pod own the claim and the run's pools and templates.

    No-op without `owner_pod`. Fleet-created claims, pools, and templates carry
    the owner reference from creation (`_guard_creates`), so `ownership.own`
    short-circuits on read without patching. This post-claim pass covers custom
    fleets and on-demand pools, with claim and run ownership isolated so a
    forbidden patch on one does not skip the other. Failures are logged, not
    raised: the reapers remain the fallback.

    Args:
      handle: The claimed sandbox.
    """
    settings = self._fleet_settings
    if not settings.owner_pod or not settings.run_id:
      return
    owner = ownership.OwnerPod.parse(settings.owner_pod)
    try:
      custom_api = self._custom_objects_api()
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.logger.warning(
          f"Could not make pod {owner.name} own {handle.claim_name} and the"
          f" run's warm pools: {e}"
      )
      return
    try:
      await asyncio.to_thread(
          ownership.own,
          custom_api,
          self.namespace,
          ownership.CLAIMS,
          [handle.claim_name],
          owner,
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.logger.warning(
          f"Could not make pod {owner.name} own {handle.claim_name}: {e}"
      )
    key = (self.namespace, settings.run_id)
    claimed_run_key = False
    try:
      planned = self._get_image_url() in fleet_lib.manifest_images(settings)
      # A warm window creates pools as the run goes, so own them per claim.
      if key not in _OWNED_RUNS or not planned or settings.warm_window:
        if key not in _OWNED_RUNS:
          _OWNED_RUNS.add(key)
          claimed_run_key = True
        await asyncio.to_thread(
            ownership.own_run,
            custom_api,
            self.namespace,
            settings.run_id,
            owner,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
      if claimed_run_key:
        _OWNED_RUNS.discard(key)
      self.logger.warning(
          f"Could not make pod {owner.name} own the run's warm pools: {e}"
      )
    except BaseException:
      if claimed_run_key:
        _OWNED_RUNS.discard(key)
      raise

  def _custom_objects_api(self) -> Any:
    """A CustomObjectsApi sharing the CoreV1Api's client."""
    from kubernetes import client as k8s_client  # pylint: disable=g-import-not-at-top

    return k8s_client.CustomObjectsApi(self._api.api_client)

  async def _record_claim(
      self,
      handle: fleet_lib.HandleLike,
      requested_at: datetime.datetime,
      acquire_s: float,
  ) -> None:
    """Writes the claim to the trial's claim log; never fails the trial.

    A claim is a warm hit when its pod was created before it was requested
    (see `claim_stats`). The pod's creation time comes from the API server in
    whole seconds, so the request time is rounded down to the second first: a
    pod created later in the request's second counts as cold, and a pool pod
    created less than a second before the request also counts as cold (the
    safe side for a warm-hit gate).

    Args:
      handle: The claimed sandbox.
      requested_at: When the claim was requested (UTC).
      acquire_s: Seconds from the request to the claimed sandbox.
    """
    pod_created_at = None
    try:
      pod = await asyncio.to_thread(
          self._api.read_namespaced_pod, handle.pod_name, self.namespace
      )
      pod_created_at = pod.metadata.creation_timestamp
      uid = getattr(pod.metadata, "uid", None)
      self._pod_uid = uid if isinstance(uid, str) else None
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.logger.warning(
          f"Could not read pod {handle.pod_name} to classify the claim: {e}"
      )
    image = self._get_image_url()
    entry = {
        "environment": self.environment_name,
        "environment_dir": self.environment_dir.name,
        "session_id": self.session_id,
        "image": image,
        "planned": image in fleet_lib.manifest_images(self._fleet_settings),
        "claim": handle.claim_name,
        "pod": handle.pod_name,
        "requested_at": requested_at.isoformat(),
        "pod_created_at": (
            pod_created_at.isoformat() if pod_created_at is not None else None
        ),
        "warm": (
            pod_created_at < requested_at.replace(microsecond=0)
            if pod_created_at is not None
            else None
        ),
        "acquire_s": round(acquire_s, 3),
    }
    self.logger.info(
        f"Claimed {handle.claim_name} for {self.environment_name}:"
        f" warm={entry['warm']} acquire_s={entry['acquire_s']}"
    )
    try:
      claim_stats.record(self.trial_paths.trial_dir, entry)
    except OSError as e:
      self.logger.warning(f"Could not write the claim log: {e}")

  def _image_listed_in_manifest(self) -> bool:
    """Whether the task manifest lists this exact image, under any key.

    The image tag is a content hash of the environment definition, so a listed
    image was built by `prewarm` for this exact definition. Matching by image
    rather than by `environment_name` also covers a separate verifier
    environment, which Harbor creates with the task's `environment_name` but
    its own definition (and image); `prewarm` lists it as
    `<task>__verifier`. A stale image does not match and falls back to the
    registry lookup.

    Returns:
      True if the manifest lists exactly this image URL.
    """
    return self._get_image_url() in fleet_lib.manifest_images(
        self._fleet_settings
    )

  async def stop(self, delete: bool) -> None:
    """Releases the claim and the shared Kubernetes client.

    The claim is always released, whatever `delete` says: a claimed sandbox is
    single-use, and the warm pool replaces it.

    Args:
      delete: Ignored; see above.
    """
    del delete
    try:
      await self._release_claim()
    finally:
      if self._client_manager is not None:
        try:
          await self._client_manager.release_client()
        except Exception as e:  # pylint: disable=broad-exception-caught
          self.logger.error(f"Error releasing Kubernetes client: {e}")
        finally:
          self._client_manager = None
          self._core_api = None

  async def _release_claim(self) -> None:
    handle, self._handle = self._handle, None
    if handle is None:
      return
    try:
      fleet = await fleet_lib.get_fleet(self._fleet_settings)
      await fleet.release(handle)
    except Exception as e:  # pylint: disable=broad-exception-caught
      # A failed release must not fail the trial: the run-scoped reaper and
      # cluster_reaper.py delete orphaned claims by their run labels.
      self.logger.warning(
          f"Failed to release sandbox claim {handle.claim_name}: {e}"
      )
    finally:
      # Also when the release is cancelled, or the window keeps the pool.
      fleet_lib.note_released(self._get_image_url())

  @property
  def pod_end(self) -> pod_io.PodEnd | None:
    """Why the claimed pod stopped running commands, once a check found it."""
    return self._pod_end_seen

  async def check_pod(self) -> pod_io.PodEnd | None:
    """Checks the claimed pod now; returns `pod_end` (None while it runs).

    A sandbox container that restarted (e.g. killed for memory while no
    command ran) comes back as a fresh copy of the image, without the agent's
    work or the reset's preparation, so graders should check this first. Off
    with `exec_liveness_interval_sec=0`, like the other checks.

    Returns:
      Why the pod stopped running commands, or None.
    """
    if (
        self._pod_end_seen is None
        and self._liveness_interval_sec > 0
        and self._handle is not None
    ):
      await self._pod_end()
    return self._pod_end_seen

  async def _pod_end(self) -> pod_io.PodEnd | None:
    """Reads the claimed pod; returns why it can no longer run commands.

    Only definitive signals count (see `classify_pod_end`), plus 404 and a
    pod recreated under the same name ("replaced": the sandbox controller
    replaces a deleted pod with a fresh copy of the image, so the agent's work
    and the reset's preparation are gone). Other API errors return None, so a
    transient error never fails a healthy sandbox. A found end is kept as
    `pod_end`.

    Returns:
      The pod's end, or None while it can run commands.
    """
    try:
      pod = await asyncio.to_thread(
          self._api.read_namespaced_pod, self.pod_name, self.namespace
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      if not pod_io.is_pod_not_found(e):
        return None
      end = pod_io.PodEnd("not_found", "the pod no longer exists")
    else:
      uid = getattr(pod.metadata, "uid", None)
      if self._pod_uid is not None and uid != self._pod_uid:
        end = pod_io.PodEnd(
            "replaced",
            f"the pod was recreated under the same name (uid {self._pod_uid}"
            f" -> {uid}), without the sandbox's state",
        )
      else:
        end = classify_pod_end(pod)
    if end is not None and self._pod_end_seen is None:
      self._pod_end_seen = end
    return end

  # Exec and file transfer on the claimed pod (see pod_io for why these
  # replace GKEEnvironment's versions). Compose tasks are rejected in start(),
  # so there is no DinD path here.

  def _stream_opener(
      self,
      command: list[str],
      *,
      stdin: bool,
      binary: bool,
      container: str = RUNTIME_CONTAINER,
  ) -> Callable[[], Any]:
    def open_stream() -> Any:
      return gke.stream(
          self._api.connect_get_namespaced_pod_exec,
          self.pod_name,
          self.namespace,
          command=command,
          container=container,
          stderr=True,
          stdin=stdin,
          stdout=True,
          tty=False,
          binary=binary,
          _preload_content=False,
      )

    return open_stream

  async def _probe_exec_ready(self, container: str) -> pod_io.StreamResult:
    """Runs one single-attempt `true` exec to test container exec readiness."""
    what = f"exec readiness of {container} in pod {self.pod_name}"
    token = pod_io.new_status_token()
    resp = await self._open_stream(
        self._stream_opener(
            pod_io.guarded(["true"], token),
            stdin=False,
            binary=True,
            container=container,
        ),
        what,
        attempts=1,
    )
    return await pod_io.read_stream(
        resp,
        pod_lost=self._pod_end,
        liveness_interval_sec=self._liveness_interval_sec,
        timeout_sec=_EXEC_READY_PROBE_TIMEOUT_SEC,
        status_token=token,
    )

  async def _wait_for_container_exec_ready(self, max_attempts: int = 60):
    """Probes the sandbox container (and guard sidecar) for exec readiness.

    Uses single-attempt probes via `self._probe_exec_ready`
    (`pod_io.open_stream` with `attempts=1`) for all pods rather than delegating
    to `GKEEnvironment._wait_for_container_exec_ready`, because
    `kubernetes.stream` wraps WebSocket HTTP 500 handshakes (such as `error
    dialing backend: dial timeout, backstop`) as `ApiException(status=0)` which
    Harbor's `e.status == 500` check fails to retry, while avoiding nested retry
    compounding with `_run_transfer` or `pod_io.open_stream`. When
    `dynamic_network_policy` is enabled, the pod has two containers and the
    Kubernetes API refuses an exec that names none; probing the guard sidecar
    here too ensures `start()` does not call `_apply_network_policy` before
    kubelet accepts execs into `trellis-network-guard`.

    Args:
      max_attempts: Attempts, 3 s apart, before giving up.

    Raises:
      pod_io.PodNotFoundError: The pod disappeared before becoming ready.
      pod_io.SandboxInfraError: The final exec-readiness probe failed.
      RuntimeError: The container did not accept execs within `max_attempts`.
    """
    await self._ensure_client()
    pending = (
        [RUNTIME_CONTAINER, fleet_lib.NETWORK_GUARD_CONTAINER]
        if self._dynamic_network
        else [RUNTIME_CONTAINER]
    )
    for attempt in range(1, max_attempts + 1):
      await self._check_pod_terminated()
      try:
        while pending:
          result = await self._probe_exec_ready(pending[0])
          if result.return_code != 0:
            break
          pending.pop(0)
        if not pending:
          return
      except pod_io.PodNotFoundError:
        raise
      except pod_io.SandboxInfraError as e:
        if attempt == max_attempts:
          raise
        self.logger.debug(f"Container not ready ({e}), attempt {attempt}")
      await asyncio.sleep(3)
    raise RuntimeError(
        f"Container not ready for exec after {max_attempts} attempts"
    )

  async def _resolve_allowlist(self, hosts: list[str]) -> list[str]:
    """Returns the IPv4 addresses and CIDRs that `hosts` allow.

    Host names are resolved here, in the driver, when the policy is applied;
    their addresses at that moment are what the sandbox may reach.

    Args:
      hosts: Harbor allowlist entries (host names, IPv4 addresses or CIDRs).

    Raises:
      ValueError: For IPv6 entries, wildcard names, or names that do not
        resolve to an IPv4 address (fail closed).
    """
    allowed: list[str] = []
    for host in hosts:
      try:
        network = ipaddress.ip_network(host, strict=False)
      except ValueError:
        network = None
      if network is not None:
        if network.version != 4:
          raise ValueError(f"IPv6 allowlist entries are not supported: {host}")
        allowed.append(str(network))
        continue
      if host.startswith("*."):
        raise ValueError(
            f"wildcard allowlist entries are not supported: {host}"
        )
      infos = await asyncio.to_thread(
          socket.getaddrinfo, host, None, socket.AF_INET, socket.SOCK_STREAM
      )
      addresses = sorted({info[4][0] for info in infos})
      if not addresses:
        raise ValueError(f"allowlist host {host} has no IPv4 address")
      allowed.extend(addresses)
    return list(dict.fromkeys(allowed))

  async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
    """Switches the claimed pod's egress rules to `network_policy`.

    Runs `fleet.network_policy_script` in the guard sidecar. Any failure
    raises (`SandboxInfraError` for a transport fault, RuntimeError for a
    failed rule), so a trial never runs with a policy other than the one
    Harbor asked for.

    Args:
      network_policy: The policy to enforce from now on.
    """
    if not self._dynamic_network:
      raise RuntimeError(
          f"{self.environment_name}: set dynamic_network_policy=true to switch"
          " network policies"
      )
    mode = network_policy.network_mode
    allow: list[str] = []
    if mode == NetworkMode.ALLOWLIST:
      allow = await self._resolve_allowlist(list(network_policy.allowed_hosts))
    script = fleet_lib.network_policy_script(str(mode.value), allow)
    await self._ensure_client()
    what = f"network policy {mode.value} in pod {self.pod_name}"
    result = await self._run_transfer(
        ["sh", "-c", script],
        what=what,
        container=fleet_lib.NETWORK_GUARD_CONTAINER,
    )
    if result.return_code != 0:
      raise RuntimeError(
          f"{what} failed (exit {result.return_code}):"
          f" {result.stderr.decode('utf-8', errors='replace')[-2000:]}"
      )
    self.logger.info(
        f"{self.environment_name}: network policy {mode.value}"
        + (f" (allow {', '.join(allow)})" if allow else "")
    )

  def _shell_command(
      self,
      command: str,
      cwd: str | None,
      env: Mapping[str, str] | None,
      user: str | int | None,
      timeout_sec: float | None = None,
      command_file: str | None = None,
  ) -> str:
    """GKEEnvironment.exec's command line, with an optional in-sandbox timeout.

    The timeout wraps the command inside the user switch, so `timeout` runs
    in the target user's session and its SIGKILL reaches the command's
    process group (`su` starts a new session and forwards only SIGTERM).

    Args:
      command: Shell command, run with `bash -c`.
      cwd: Working directory; defaults to the task's workdir.
      env: Extra environment variables.
      user: User to run as.
      timeout_sec: Seconds before `timeout` stops the command; None for none.
      command_file: Run this file holding `command` with `bash` instead, so the
        command line stays short.

    Returns:
      The command line for `sh -c`.
    """
    if command_file is not None:
      full_command = f"bash {shlex.quote(command_file)}"
    else:
      full_command = f"bash -c {shlex.quote(command)}"
    for key, value in (env or {}).items():
      if not _ENV_KEY_RE.fullmatch(key):
        raise ValueError(f"Invalid environment variable name: {key!r}")
      full_command = f"{key}={shlex.quote(value)} {full_command}"
    effective_cwd = cwd or self.task_env_config.workdir
    if effective_cwd:
      full_command = f"cd -- {shlex.quote(effective_cwd)} && {full_command}"
    if timeout_sec is not None:
      full_command = _with_timeout(full_command, timeout_sec)
    if user is not None:
      # Run directly when the session already is that user: `su` may be
      # missing, or fail without a PAM setup, in minimal images. If `id`
      # fails, both sides are empty, so fall back to `su` (fail closed).
      quoted = shlex.quote(full_command)
      if isinstance(user, int):
        if isinstance(user, bool) or user < 0:
          raise ValueError(f"Invalid user id: {user!r}")
        target_uid = str(user)
        su_branch = (
            f'__target_user="$(getent passwd {user} 2>/dev/null | cut -d: -f1)";'
            ' if [ -z "$__target_user" ]; then'
            f' echo "unknown uid {user}" >&2; exit 1;'
            f' else su "$__target_user" -s /bin/bash -c {quoted}; fi'
        )
      else:
        if not user or user.startswith("-"):
          raise ValueError(f"Invalid user: {user!r}")
        user_arg = shlex.quote(user)
        target_uid = f"$(id -u {user_arg} 2>/dev/null)"
        su_branch = f"su {user_arg} -s /bin/bash -c {quoted}"
      full_command = (
          f'__uid="$(id -u 2>/dev/null)"; __target="{target_uid}";'
          ' if [ -n "$__uid" ] && [ "$__uid" = "$__target" ]; then'
          f" sh -c {quoted}; else {su_branch}; fi"
      )
    return full_command

  async def exec(
      self,
      command: str,
      cwd: str | None = None,
      env: dict[str, str] | None = None,
      timeout_sec: float | None = None,
      user: str | int | None = None,
  ) -> ExecResult:
    """Runs `command` in the sandbox and returns its output and exit code.

    A command timeout returns exit code 124, as in GKEEnvironment, plus the
    output printed until then. The command is stopped inside the sandbox
    (`timeout`, then SIGKILL after a grace period), not just abandoned by the
    client. Unlike GKEEnvironment, failures of the pod or the Kubernetes API
    raise `pod_io.SandboxInfraError` (stream opens are retried first) instead
    of returning exit code 1, so they are never scored as the agent's or the
    tests' failure; that includes a stream that ends with exit 0 before the
    command finished. Each output stream keeps at most
    `max_exec_output_bytes` (its start and its end).

    Args:
      command: Shell command, run with `bash -c`.
      cwd: Working directory; defaults to the task's workdir.
      env: Extra environment variables.
      timeout_sec: Command timeout in seconds; None or <= 0 for none.
      user: User to run as.

    Returns:
      The command's stdout, stderr and exit code.
    """
    user = self._resolve_user(user)
    env = self._merge_env(env)
    await self._ensure_client()
    what = f"exec in pod {self.pod_name}"
    if timeout_sec is not None and timeout_sec <= 0:
      timeout_sec = None
    script = self._shell_command(command, cwd, env, user, timeout_sec)
    deadline = None
    if timeout_sec is not None:
      deadline = (
          _timeout_arg(timeout_sec) + _KILL_GRACE_SEC + _EXEC_HEADROOM_SEC
      )
    token = pod_io.new_status_token()
    stdin = None
    argv = ["sh", "-c", script]
    if len(urllib.parse.quote(script)) > _MAX_URL_SCRIPT_BYTES:
      path = f"/tmp/.trellis_exec_{token}.sh"
      script = self._shell_command(
          command, cwd, env, user, timeout_sec, command_file=path
      )
      stdin = command.encode("utf-8")
      argv = pod_io.stdin_script_command(len(stdin), path, script)
    opener = self._stream_opener(
        pod_io.guarded(argv, token), stdin=stdin is not None, binary=True
    )
    started = [0.0]

    def open_and_time() -> Any:
      # The command starts during the handshake, so time from just before it.
      started[0] = time.monotonic()
      return opener()

    resp = await self._open_stream(open_and_time, what)
    try:
      result = await pod_io.read_stream(
          resp,
          pod_lost=self._pod_end,
          liveness_interval_sec=self._liveness_interval_sec,
          stdin=stdin,
          timeout_sec=deadline,
          status_token=token,
          max_output_bytes=self._max_exec_output_bytes,
      )
    except pod_io.StreamDeadlineError:
      return ExecResult(
          stdout=None,
          stderr=f"Command timed out after {timeout_sec} seconds",
          return_code=124,
      )
    except pod_io.SandboxInfraError as e:
      error = type(e)(f"{what}: {e}")
      if isinstance(e, pod_io.PodNotFoundError):
        error.end = e.end
      raise error from e
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    return_code = result.return_code
    if (
        timeout_sec is not None
        and return_code in _TIMEOUT_EXIT_CODES
        and time.monotonic() - started[0] >= timeout_sec
    ):
      stderr += f"\nCommand timed out after {timeout_sec} seconds"
      return_code = 124
    return ExecResult(stdout=stdout, stderr=stderr, return_code=return_code)

  async def _run_transfer(
      self,
      argv: list[str],
      *,
      what: str,
      stdin: bytes | None = None,
      container: str = RUNTIME_CONTAINER,
  ) -> pod_io.StreamResult:
    """Runs one binary exec, retrying the whole transfer on mid-stream faults."""
    for attempt in range(1, _TRANSFER_ATTEMPTS + 1):
      token = pod_io.new_status_token()
      resp = await self._open_stream(
          self._stream_opener(
              pod_io.guarded(argv, token),
              stdin=stdin is not None,
              binary=True,
              container=container,
          ),
          what,
      )
      try:
        return await pod_io.read_stream(
            resp,
            pod_lost=self._pod_end,
            liveness_interval_sec=self._liveness_interval_sec,
            stdin=stdin,
            timeout_sec=_TRANSFER_TIMEOUT_SEC,
            status_token=token,
        )
      except pod_io.PodNotFoundError:
        raise
      except pod_io.SandboxInfraError as e:
        if attempt == _TRANSFER_ATTEMPTS:
          raise
        self.logger.warning(
            f"{what} failed ({e}); retry {attempt}/{_TRANSFER_ATTEMPTS - 1}"
        )
        await asyncio.sleep(2**attempt)
    raise AssertionError("unreachable")

  async def _open_stream(
      self,
      opener: Callable[[], Any],
      what: str,
      *,
      attempts: int | None = None,
  ) -> Any:
    """`pod_io.open_stream`; on a 404, reads the pod to record why it ended."""
    kwargs: dict[str, Any] = {}
    if attempts is not None:
      kwargs["attempts"] = attempts
    try:
      return await pod_io.open_stream(opener, what=what, **kwargs)
    except pod_io.PodNotFoundError as e:
      if e.end is None:
        e.end = await self._pod_end() or pod_io.PodEnd(
            "not_found", "the pod no longer runs the sandbox container"
        )
        if self._pod_end_seen is None:
          self._pod_end_seen = e.end
      if e.end.agent_fault:
        raise pod_io.pod_end_error(e.end, what) from e
      raise

  async def _mkdir_as_root(self, path: str) -> None:
    result = await self.exec(f"mkdir -p {shlex.quote(path)}", user="root")
    if result.return_code != 0:
      raise RuntimeError(f"Failed to create {path}: {result.stderr}")

  async def _upload_archive(
      self, archive: bytes, target_dir: str, what: str
  ) -> None:
    result = await self._run_transfer(
        pod_io.upload_command(len(archive), target_dir),
        what=what,
        stdin=archive,
    )
    if result.return_code != 0:
      raise RuntimeError(
          f"{what}: tar exited {result.return_code}:"
          f" {result.stderr.decode('utf-8', errors='replace').strip()}"
      )

  async def upload_dir(
      self, source_dir: pathlib.Path | str, target_dir: str
  ) -> None:
    """Uploads a local directory; fails unless tar extracts all of it."""
    await self._ensure_client()
    await self._wait_for_container_exec_ready()
    source_dir = pathlib.Path(source_dir)
    if not source_dir.is_dir():
      self.logger.warning(f"No files to upload from {source_dir}")
      return
    archive = pack_dir_to_bytes(source_dir).getvalue()
    await self._mkdir_as_root(target_dir)
    await self._upload_archive(
        archive, target_dir, f"upload_dir {source_dir} -> {target_dir}"
    )

  async def upload_file(
      self, source_path: pathlib.Path | str, target_path: str
  ) -> None:
    """Uploads one local file; fails unless tar extracts it."""
    await self._ensure_client()
    await self._wait_for_container_exec_ready()
    parent, name = posixpath.split(target_path)
    parent = parent or "/"
    archive = pod_io.file_tar(source_path, arcname=name)
    await self._mkdir_as_root(parent)
    await self._upload_archive(
        archive, parent, f"upload_file {source_path} -> {target_path}"
    )

  def _raise_for_tar_status(
      self, result: pod_io.StreamResult, source: str, what: str
  ) -> None:
    if result.return_code == 0:
      return
    stderr = result.stderr.decode("utf-8", errors="replace").strip()
    if pod_io.is_tar_changed_while_read(result):
      # e.g. a leftover process still writing to /logs; the archive is whole.
      self.logger.warning(f"{what}: {stderr}")
      return
    if pod_io.is_missing_path(result.stderr):
      raise FileNotFoundError(f"{what}: {source} not found: {stderr}")
    raise RuntimeError(f"{what}: tar exited {result.return_code}: {stderr}")

  async def download_dir(
      self, source_dir: str, target_dir: pathlib.Path | str
  ) -> None:
    """Downloads a directory byte-for-byte.

    Raises:
      FileNotFoundError: `source_dir` does not exist in the sandbox.
    """
    await self._ensure_client()
    target_dir = pathlib.Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    what = f"download_dir {source_dir} from pod {self.pod_name}"
    result = await self._run_transfer(
        pod_io.download_dir_command(source_dir), what=what
    )
    self._raise_for_tar_status(result, source_dir, what)
    extract_dir_from_bytes(result.stdout, target_dir)

  async def download_file(
      self, source_path: str, target_path: pathlib.Path | str
  ) -> None:
    """Downloads a regular file byte-for-byte.

    Raises:
      FileNotFoundError: `source_path` does not exist in the sandbox.
    """
    await self._ensure_client()
    target_path = pathlib.Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    what = f"download_file {source_path} from pod {self.pod_name}"
    result = await self._run_transfer(
        pod_io.download_file_command(source_path), what=what
    )
    self._raise_for_tar_status(result, source_path, what)
    pod_io.extract_single_file(
        result.stdout,
        posixpath.basename(posixpath.normpath(source_path)),
        target_path,
    )
