"""Process-wide agent-sandbox-rl fleet shared by harbor_env Harbor backends.

Harbor creates one environment object per trial, but warm pools, run isolation
and teardown belong to one `agent_sandbox_rl.AsyncSandboxFleet` per process.
This module owns that fleet. `agent_sandbox_rl` is imported lazily so the
package (and its Blaze tests) do not require it; it is not on PyPI and is
installed from the pinned kubernetes-sigs/agent-sandbox commit below.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import dataclasses
import functools
import hashlib
import ipaddress
import json
import logging
import os
import pathlib
import signal
import threading
from typing import Any, Protocol

from harbor_env.harbor import ownership

_LOG = logging.getLogger(__name__)

# kubernetes-sigs/agent-sandbox commit whose `agent_sandbox_rl` API this module
# is written and tested against.
AGENT_SANDBOX_COMMIT = "1b7d5336539b9acd44ec431a61f4e83700a0a392"

# Label stamped on every fleet resource. `cluster_reaper.py` keeps a claim older
# than its grace period only while this label's value starts with the name
# prefix of an active in-cluster JobSet, so in-cluster runners set it to their
# JobSet prefix (`created_by`).
_CREATED_BY_LABEL = "app.kubernetes.io/created-by"

# GCE metadata server, and the GKE metadata server it is redirected to on nodes
# with Workload Identity.
_METADATA_IPS = ("169.254.169.254", "169.254.169.252")
# `no_network`: loopback only, in both directions.
_NO_NETWORK_RULES = (
    "-A OUTPUT -o lo -j ACCEPT",
    "-A OUTPUT -j REJECT",
    "-A INPUT -i lo -j ACCEPT",
    "-A INPUT -j DROP",
)
# `dynamic_network`: the sandbox's outgoing traffic passes the metadata rules,
# then `TRELLIS-EGRESS`, whose only rule jumps to one of two policy chains. A
# new policy is written into the unused chain and swapped in with one rule
# replace, so no packet ever sees a half-written policy.
EGRESS_CHAIN = "TRELLIS-EGRESS"
_EGRESS_POLICY_CHAINS = ("TRELLIS-EGRESS-A", "TRELLIS-EGRESS-B")
# Long-running container that holds `NET_ADMIN` so the driver can change the
# pod's egress rules after start (by exec, through the Kubernetes API). The
# sandbox container cannot reach it: separate process namespace, no service
# account token, and it drops `NET_ADMIN` / `NET_RAW` itself.
NETWORK_GUARD_CONTAINER = "trellis-network-guard"
# Policy modes for `network_policy_script`.
NETWORK_PUBLIC = "public"
NETWORK_NONE = "no-network"
NETWORK_ALLOWLIST = "allowlist"
# Unless IPv6 is off, or only loopback has an IPv6 address: fail if grep cannot
# tell (exit 2 or 127).
_NO_IPV6_CHECK = (
    "[ ! -e /proc/net/if_inet6 ] ||"
    " { grep -qv ' lo$' /proc/net/if_inet6; [ $? -eq 1 ]; }"
)


class HandleLike(Protocol):
  """The parts of `agent_sandbox_rl.SandboxHandle` harbor_env relies on."""

  pod_name: str
  claim_name: str


class FleetLike(Protocol):
  """The parts of `agent_sandbox_rl.AsyncSandboxFleet` harbor_env relies on."""

  def load_tasks(self, source: Sequence[Any]) -> Any:
    ...

  async def setup(self) -> Any:
    ...

  async def acquire(self, task: Any) -> HandleLike:
    ...

  async def release(self, handle: HandleLike) -> None:
    ...


@dataclasses.dataclass(frozen=True)
class FleetSettings:
  """Configuration of the process-wide fleet.

  Attributes:
    namespace: Kubernetes namespace that holds the warm pools and claims.
    run_id: Run id shared by a job's processes. With `run_isolation="names"` it
      is baked into every template and pool name, so concurrent runs in one
      namespace never share or delete each other's pools. Empty means the fleet
      picks a random id.
    node_selector: Node selector for sandbox pods (dedicated sandbox nodepool).
    tolerations: Kubernetes tolerations for sandbox pods, e.g. for a nodepool
      tainted `workload=sandbox:NoSchedule`.
    created_by: Value of the `app.kubernetes.io/created-by` label on every fleet
      resource. In-cluster runners set it to their JobSet name prefix so
      `cluster_reaper.py` keeps their claims.
    kube_context: Kubeconfig context to use; None uses the current context.
    in_cluster: Use the in-cluster service account instead of a kubeconfig. The
      fleet then skips agent-sandbox-rl's cluster-scoped preflight (see
      `namespace_scoped_fleet_class`).
    max_concurrent: Concurrency budget; sizes pools and parallelizes claims.
    max_warmpool_size: Hard cap on warm replicas per image pool.
    ready_timeout_s: Seconds to wait for a claimed sandbox to become ready.
    cpu_request: Sandbox container CPU request.
    memory_request: Sandbox container memory request.
    cpu_limit: Sandbox container CPU limit.
    memory_limit: Sandbox container memory limit.
    task_manifest: Optional JSON file mapping task id to image. Its images are
      planned and warmed when the fleet starts, so their claims hit warm pools;
      other images get an on-demand pool of size one.
    service_account: Kubernetes service account that sandbox pods run as. Use
      one with no cloud identity and no RBAC bindings. None uses the namespace's
      `default` account, which on GKE may be bound to a Google service account
      through Workload Identity.
    metadata_guard_image: Image with `iptables` for an init container that
      blocks the pod's IP traffic to the GCE / GKE metadata server. Only the
      init container gets `NET_ADMIN`; the sandbox container drops it
      explicitly, so it cannot undo the rules, and loses `NET_RAW`, so it cannot
      send packets around them (packet sockets bypass iptables). If the rules
      cannot be installed, the pod does not start. None disables the guard.
    owner_pod: `name:uid` of the in-cluster driver pod. The run's claims, warm
      pools and templates get it as owner, so Kubernetes deletes them (and their
      pods) as soon as the driver pod is gone. None (workstation runs) leaves
      cleanup to the exit-time teardown and the reapers.
    no_network: Give sandbox pods no network at all (default deny): the guard
      init container rejects all of the pod's outgoing traffic except loopback,
      which also covers the metadata server, DNS and replies to incoming
      connections. Needs `metadata_guard_image`.
    warm_window: With a task manifest, keep only the next `warm_window` not yet
      claimed manifest images warm (in manifest order), instead of warming every
      image before the first claim. An image's pool goes once its claims are
      released. 0 warms the whole manifest at start.
    claim_only: Warm nothing: another process of the run (the training
      orchestrator, see `start_warmer`) warms the pools. The fleet plans no
      tasks, so every claim goes through agent-sandbox-rl's on-demand path: it
      claims from the run's pool of its image (same `run_id`, same name), or
      first creates a pool of size one if there is none. With a shared `run_id`,
      the fleet never resizes or deletes a pool it did not warm.
    dynamic_network: Let the driver change each sandbox's egress rules after
      start (`network_policy_script`), for Harbor tasks whose agent or verifier
      phase has a different network policy than the environment. Sandbox pods
      then also run the `NETWORK_GUARD_CONTAINER` sidecar (with `NET_ADMIN`),
      and start with only the metadata server blocked. Needs
      `metadata_guard_image`; not with `no_network`.
    termination_grace_seconds: `terminationGracePeriodSeconds` of sandbox pods.
      Their PID 1 (`sleep infinity`) ignores SIGTERM, so a deleted pod (released
      claim, scaled-down pool) otherwise sits Terminating for the Kubernetes
      default of 30 s while still counted against node capacity, and a command
      in flight on it keeps running. The network guard sidecar exits on SIGTERM
      at once and the init containers are done by then, so nothing needs the
      time. 1 s still sends SIGTERM before SIGKILL; 0 would skip it.
  """

  namespace: str
  run_id: str = ""
  node_selector: Mapping[str, str] | None = None
  tolerations: Sequence[Mapping[str, Any]] = ()
  created_by: str = "harbor-env"
  kube_context: str | None = None
  in_cluster: bool = False
  max_concurrent: int = 64
  max_warmpool_size: int = 8
  ready_timeout_s: int = 900
  cpu_request: str = "500m"
  memory_request: str = "1Gi"
  cpu_limit: str | None = "2"
  memory_limit: str | None = "16Gi"
  task_manifest: str | None = None
  service_account: str | None = None
  metadata_guard_image: str | None = None
  owner_pod: str | None = None
  no_network: bool = False
  warm_window: int = 0
  claim_only: bool = False
  dynamic_network: bool = False
  termination_grace_seconds: int = 1

  def __post_init__(self) -> None:
    if not self.namespace:
      raise ValueError("FleetSettings.namespace must be set")
    if self.termination_grace_seconds < 0:
      raise ValueError(
          "termination_grace_seconds must be >= 0, got"
          f" {self.termination_grace_seconds}"
      )
    if self.warm_window < 0:
      raise ValueError(f"warm_window must be >= 0, got {self.warm_window}")
    if self.claim_only and self.warm_window:
      raise ValueError("claim_only and warm_window exclude each other")
    if self.no_network and not self.metadata_guard_image:
      raise ValueError(
          "FleetSettings.no_network needs metadata_guard_image (the iptables"
          " image of the guard init container)"
      )
    if self.dynamic_network and not self.metadata_guard_image:
      raise ValueError(
          "FleetSettings.dynamic_network needs metadata_guard_image (the"
          " iptables image of the guard containers)"
      )
    if self.dynamic_network and self.no_network:
      raise ValueError(
          "FleetSettings.dynamic_network and no_network are exclusive: the"
          " first switches each sandbox's policy, the second fixes it to none"
      )
    if self.max_concurrent < 1:
      raise ValueError(
          f"max_concurrent must be >= 1, got {self.max_concurrent}"
      )
    if self.max_warmpool_size < 1:
      raise ValueError(
          f"max_warmpool_size must be >= 1, got {self.max_warmpool_size}"
      )
    if not self.created_by:
      raise ValueError("FleetSettings.created_by must be set")
    if self.owner_pod is not None:
      ownership.OwnerPod.parse(self.owner_pod)
    if not self.cpu_request or not self.memory_request:
      raise ValueError(
          "FleetSettings.cpu_request and memory_request must be non-empty, got"
          f" {self.cpu_request!r} and {self.memory_request!r}"
      )
    # Copy into plain containers so callers cannot mutate the fleet's view.
    if self.node_selector is not None:
      object.__setattr__(self, "node_selector", dict(self.node_selector))
    object.__setattr__(
        self,
        "tolerations",
        tuple(_validate_toleration_mapping(t) for t in self.tolerations),
    )


_TOLERATION_EFFECTS = frozenset({"NoSchedule", "PreferNoSchedule", "NoExecute"})
_TOLERATION_OPERATORS = frozenset({"Equal", "Exists"})
_TOLERATION_STR_FIELDS = ("key", "operator", "value", "effect")


def _validate_toleration_mapping(item: Mapping[Any, Any]) -> dict[str, Any]:
  """Validates and copies a Kubernetes toleration dict."""
  if not isinstance(item, Mapping):
    raise ValueError(f"tolerations must be mappings, got {item!r}")
  if not all(isinstance(k, str) for k in item):
    raise ValueError(f"toleration keys must be strings, got {item!r}")
  toleration = dict(item)
  for field in _TOLERATION_STR_FIELDS:
    if field in toleration and toleration[field] is not None:
      if not isinstance(toleration[field], str):
        raise ValueError(
            f"toleration {field!r} must be a string, got {toleration[field]!r}"
        )
  operator = toleration.get("operator")
  if operator and operator not in _TOLERATION_OPERATORS:
    raise ValueError(
        f"Invalid toleration operator {operator!r}; expected one of"
        f" {sorted(_TOLERATION_OPERATORS)}"
    )
  if operator == "Exists" and toleration.get("value"):
    raise ValueError(
        "toleration 'value' must be empty when operator is 'Exists'"
    )
  effect = toleration.get("effect")
  if effect and effect not in _TOLERATION_EFFECTS:
    raise ValueError(
        f"Invalid toleration effect {effect!r}; expected one of"
        f" {sorted(_TOLERATION_EFFECTS)}"
    )
  if "tolerationSeconds" in toleration and (
      toleration["tolerationSeconds"] is not None
  ):
    seconds = toleration["tolerationSeconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, int):
      raise ValueError(
          f"toleration 'tolerationSeconds' must be an integer, got {seconds!r}"
      )
  return toleration


def parse_tolerations(value: Any) -> tuple[dict[str, Any], ...]:
  """Accepts toleration dicts, a JSON list, or 'k=v:Effect[,k:Effect]'.

  Args:
    value: None, empty string, sequence of toleration mappings, JSON list of
      toleration objects, or comma-separated `key=value:Effect` / `key:Effect`
      entries.

  Returns:
    Tuple of validated Kubernetes toleration dicts.

  Raises:
    ValueError: If `value` is malformed or has invalid field types, operators,
      or effects.
  """
  if value is None or (isinstance(value, str) and not value):
    return ()
  if isinstance(value, (list, tuple)):
    return tuple(_validate_toleration_mapping(t) for t in value)
  if isinstance(value, str):
    stripped = value.strip()
    if not stripped:
      raise ValueError(
          f"Invalid tolerations {value!r}; pass empty string to clear or"
          " key=value:Effect / JSON list"
      )
    if stripped.startswith("["):
      parsed = json.loads(stripped)
      if not isinstance(parsed, list):
        raise ValueError(
            f"tolerations JSON must be a list of objects, got {value!r}"
        )
      return parse_tolerations(parsed)
    raw_items = [i.strip() for i in stripped.split(",")]
    if any(not item for item in raw_items):
      raise ValueError(
          f"Invalid tolerations {value!r}; empty entry in comma-separated list"
      )
    tolerations = []
    for item in raw_items:
      key_value, sep, effect = item.rpartition(":")
      key_value = key_value.strip()
      effect = effect.strip()
      if not sep or not key_value or not effect:
        raise ValueError(
            f"Invalid toleration {item!r}; expected key=value:Effect or"
            " key:Effect"
        )
      if effect not in _TOLERATION_EFFECTS:
        raise ValueError(
            f"Invalid toleration effect {effect!r} in {item!r}; expected one of"
            f" {sorted(_TOLERATION_EFFECTS)}"
        )
      key, eq, val = key_value.partition("=")
      key = key.strip()
      val = val.strip()
      if not key:
        raise ValueError(f"Invalid toleration {item!r}: empty key")
      toleration: dict[str, Any] = {"key": key, "effect": effect}
      toleration.update(
          {"operator": "Equal", "value": val} if eq else {"operator": "Exists"}
      )
      tolerations.append(toleration)
    return tuple(tolerations)
  raise ValueError(f"Unsupported tolerations value {value!r}")


def _metadata_guard_container(
    image: str, no_network: bool = False, dynamic_network: bool = False
) -> dict[str, Any]:
  """Returns the init container that blocks the metadata server for the pod.

  The rules live in the pod's network namespace. On GKE nodes without the GKE
  metadata server, 169.254.169.254 serves the node service account's token to
  every pod; with it, the same address is redirected to 169.254.169.252. REJECT
  (not DROP) makes metadata lookups fail at once instead of timing out.

  With `no_network`, it blocks all traffic except loopback instead, for IPv4
  and IPv6: outgoing packets are rejected (so connects fail at once) and
  incoming ones dropped. If `ip6tables` fails, the pod still starts only when
  IPv6 is off or only loopback has an IPv6 address.

  With `dynamic_network`, it blocks the metadata server as usual and then sends
  all other outgoing traffic (IPv4 and IPv6) through the empty, swappable
  `EGRESS_CHAIN`, which `network_policy_script` fills later. The same IPv6 rule
  applies: no `ip6tables` chain only when the pod has no IPv6 beyond loopback.

  Args:
    image: Image that provides `iptables`.
    no_network: Block all traffic, not just the metadata server.
    dynamic_network: Prepare the policy chains for `network_policy_script`.
  """
  if no_network:
    rules = " && ".join([
        *(f"iptables {rule}" for rule in _NO_NETWORK_RULES),
        # If ip6tables fails, go on only if IPv6 is off (no if_inet6) or only
        # loopback has an address; fail if grep cannot tell (exit 2 or 127).
        "{ { "
        + " && ".join(f"ip6tables {rule}" for rule in _NO_NETWORK_RULES)
        + f"; }} || {_NO_IPV6_CHECK}; }}",
    ])
  else:
    rules = " && ".join(
        f"iptables -I OUTPUT -d {ip}/32 -j REJECT" for ip in _METADATA_IPS
    )
    if dynamic_network:

      def chains(tool: str) -> str:
        return " && ".join([
            *(
                f"{tool} -N {chain}"
                for chain in (EGRESS_CHAIN, *_EGRESS_POLICY_CHAINS)
            ),
            f"{tool} -A {EGRESS_CHAIN} -j {_EGRESS_POLICY_CHAINS[0]}",
            f"{tool} -A OUTPUT -j {EGRESS_CHAIN}",
        ])

      rules = " && ".join([
          rules,
          chains("iptables"),
          f"{{ {{ {chains('ip6tables')}; }} || {_NO_IPV6_CHECK}; }}",
      ])
  return {
      "name": "trellis-metadata-guard",
      "image": image,
      "command": ["sh", "-c", rules],
      "securityContext": {"capabilities": {"add": ["NET_ADMIN"]}},
      "resources": {
          "requests": {"cpu": "50m", "memory": "32Mi"},
          "limits": {"cpu": "200m", "memory": "64Mi"},
      },
  }


def _network_guard_sidecar(image: str) -> dict[str, Any]:
  """Returns the sidecar the driver execs into to change the egress rules.

  It only sleeps; `network_policy_script` runs in it by `kubectl exec`-style
  calls from the driver. It shares the pod's network namespace (so its
  `iptables` changes apply to the sandbox container) but not its process
  namespace, and the pod mounts no service account token, so code in the
  sandbox can neither signal it nor exec into it.

  Args:
    image: Image that provides `iptables` and `sh`.
  """
  return {
      "name": NETWORK_GUARD_CONTAINER,
      "image": image,
      # PID 1 ignores SIGTERM by default; exit on it so pods stop promptly.
      "command": [
          "sh",
          "-c",
          "trap 'exit 0' TERM; while :; do sleep 3600 & wait $!; done",
      ],
      "securityContext": {
          "capabilities": {"add": ["NET_ADMIN"]},
          "allowPrivilegeEscalation": False,
      },
      "resources": {
          "requests": {"cpu": "10m", "memory": "16Mi"},
          "limits": {"cpu": "200m", "memory": "64Mi"},
      },
  }


def network_policy_script(
    mode: str,
    allow_ipv4: Sequence[str] = (),
) -> str:
  """Returns the shell script that switches a sandbox's egress policy.

  Run it in the `NETWORK_GUARD_CONTAINER` of a `dynamic_network` pod. It writes
  the new rules into the unused policy chain and swaps it in with one rule
  replace, so the change is atomic; the metadata server stays blocked by the
  rules before `EGRESS_CHAIN` in every mode.

  Modes:
    public: no further rules.
    no-network: loopback only (connections elsewhere are rejected).
    allowlist: loopback, DNS to the pod's IPv4 nameservers (from
      /etc/resolv.conf, so the sandbox can resolve allowed host names), and the
      given IPv4 addresses or CIDRs; IPv6 gets loopback only.

  Args:
    mode: `NETWORK_PUBLIC`, `NETWORK_NONE` or `NETWORK_ALLOWLIST`.
    allow_ipv4: IPv4 addresses or CIDRs reachable in allowlist mode.

  Returns:
    A POSIX `sh` script that exits non-zero if any rule fails.
  """
  if mode not in (NETWORK_PUBLIC, NETWORK_NONE, NETWORK_ALLOWLIST):
    raise ValueError(f"unknown network policy mode {mode!r}")
  if allow_ipv4 and mode != NETWORK_ALLOWLIST:
    raise ValueError("allow_ipv4 is only valid in allowlist mode")
  for entry in allow_ipv4:
    ipaddress.IPv4Network(entry, strict=False)  # Raises on anything else.
  a, b = _EGRESS_POLICY_CHAINS
  v4_rules: list[str] = []
  v6_rules: list[str] = []
  if mode != NETWORK_PUBLIC:
    v4_rules.append('"$t" -A "$nxt" -o lo -j ACCEPT')
    v6_rules.append('"$t" -A "$nxt" -o lo -j ACCEPT')
  if mode == NETWORK_ALLOWLIST:
    v4_rules.append(
        "for ns in $(awk '$1 == \"nameserver\" && $2 !~ /:/ {print $2}'"
        " /etc/resolv.conf); do"
        ' "$t" -A "$nxt" -d "$ns" -p udp --dport 53 -j ACCEPT &&'
        ' "$t" -A "$nxt" -d "$ns" -p tcp --dport 53 -j ACCEPT; done'
    )
    v4_rules.extend(
        f'"$t" -A "$nxt" -d {entry} -j ACCEPT' for entry in allow_ipv4
    )
  if mode != NETWORK_PUBLIC:
    v4_rules.append('"$t" -A "$nxt" -j REJECT')
    v6_rules.append('"$t" -A "$nxt" -j REJECT')

  def swap(tool: str, rules: list[str]) -> str:
    body = "\n".join(f"  {rule}" for rule in rules)
    return (
        f"t={tool}\n"
        f'if "$t" -C {EGRESS_CHAIN} -j {a} 2>/dev/null; then'
        f" cur={a}; nxt={b}; else cur={b}; nxt={a}; fi\n"
        '"$t" -F "$nxt"\n'
        + (body + "\n" if body else "")
        + f'"$t" -R {EGRESS_CHAIN} 1 -j "$nxt"\n'
        + '"$t" -F "$cur"\n'
    )

  return (
      "set -eu\n"
      + swap("iptables", v4_rules)
      # The guard made the IPv6 chains unless the pod has no IPv6 address
      # beyond loopback.
      + f"if ip6tables -n -L {EGRESS_CHAIN} >/dev/null 2>&1; then\n"
      + swap("ip6tables", v6_rules)
      + "fi\n"
  )


def _pod_spec_digest(extra_pod_spec: Mapping[str, Any], resources: Any) -> str:
  """Six hex digits that change whenever the sandbox pod spec changes.

  agent-sandbox-rl reuses an existing SandboxTemplate of the same name as it
  is (it never updates its pod spec), and names it from the run id and the
  image only. With this digest in the name, a run whose guard, service
  account, tolerations or resources differ gets new templates instead of a
  leftover template without them.

  Args:
    extra_pod_spec: Pod spec additions passed to agent-sandbox-rl.
    resources: The `agent_sandbox_rl.config.ResourceSpec`.

  Returns:
    The first six hex digits of the spec's SHA-256.
  """
  spec = {"extra_pod_spec": extra_pod_spec, "resources": resources.model_dump()}
  encoded = json.dumps(spec, sort_keys=True, default=str).encode()
  return hashlib.sha256(encoded).hexdigest()[:6]


def build_fleet_config(settings: FleetSettings) -> Any:
  """Returns the `agent_sandbox_rl.FleetConfig` for `settings`."""
  import agent_sandbox_rl  # pylint: disable=g-import-not-at-top
  from agent_sandbox_rl import config as asrl_config  # pylint: disable=g-import-not-at-top
  from agent_sandbox_rl import constants as asrl_constants  # pylint: disable=g-import-not-at-top

  labels = dict(asrl_config.FleetConfig().labels)
  labels[_CREATED_BY_LABEL] = settings.created_by
  node_selector = (
      dict(settings.node_selector) if settings.node_selector else None
  )
  # agent-sandbox-rl also applies these tolerations to pre-pull pods. Set
  # automountServiceAccountToken: False explicitly instead of relying on
  # agent-sandbox-rl's default, so a token is never mounted into sandboxes.
  # Run as root whatever the image's USER, as Harbor's GKEEnvironment does:
  # Harbor's setup (`ensure_dirs`, workdir creation) needs root, and so does
  # `su` to the task's user. Prebuilt `docker_image`s often end with a
  # non-root USER.
  extra_pod_spec: dict[str, Any] = {
      "automountServiceAccountToken": False,
      "securityContext": {"runAsUser": 0, "runAsGroup": 0},
      "terminationGracePeriodSeconds": settings.termination_grace_seconds,
  }
  if settings.tolerations:
    extra_pod_spec["tolerations"] = [dict(t) for t in settings.tolerations]
  if settings.service_account:
    extra_pod_spec["serviceAccountName"] = settings.service_account
  if settings.metadata_guard_image:
    extra_pod_spec["initContainers"] = [
        _metadata_guard_container(
            settings.metadata_guard_image,
            settings.no_network,
            settings.dynamic_network,
        )
    ]
    # With CAP_NET_RAW (in the runtime's default set) sandbox code could send
    # hand-built frames through an AF_PACKET socket, which never pass the
    # guard's iptables rules. agent-sandbox-rl merges this entry into its
    # runtime container by name.
    extra_pod_spec["containers"] = [{
        "name": asrl_constants.RUNTIME_CONTAINER,
        "securityContext": {"capabilities": {"drop": ["NET_ADMIN", "NET_RAW"]}},
    }]
    if settings.dynamic_network:
      extra_pod_spec["containers"].append(
          _network_guard_sidecar(settings.metadata_guard_image)
      )
  resource_spec = asrl_config.ResourceSpec(
      cpu=settings.cpu_request,
      memory=settings.memory_request,
      cpu_limit=settings.cpu_limit,
      memory_limit=settings.memory_limit,
  )
  kwargs: dict[str, Any] = {
      "clusters": [
          agent_sandbox_rl.ClusterConfig(
              name="default",
              namespace=settings.namespace,
              context=settings.kube_context,
              in_cluster=settings.in_cluster,
              node_selector=node_selector,
          )
      ],
      "max_concurrent": settings.max_concurrent,
      "max_warmpool_size": settings.max_warmpool_size,
      "ready_timeout": settings.ready_timeout_s,
      "run_isolation": "names",
      "labels": labels,
      "template_name_prefix": (
          f"harbor-env-{_pod_spec_digest(extra_pod_spec, resource_spec)}-"
      ),
      "template": asrl_config.TemplateSpec(
          node_selector=node_selector,
          # No controller-made NetworkPolicy per template (the default,
          # "Managed", adds one per image): network rules are namespace-wide
          # and owned by the cluster operator, as for the other agent-sandbox
          # users in shared namespaces.
          network_policy_management="Unmanaged",
          extra_pod_spec=extra_pod_spec,
          resources=resource_spec,
      ),
      "install_teardown_hooks": True,
  }
  if settings.run_id:
    kwargs["run_id"] = settings.run_id
  return agent_sandbox_rl.FleetConfig(**kwargs)


@functools.cache
def namespace_scoped_fleet_class() -> type[Any]:
  """Returns a `SandboxFleet` subclass that skips the cluster-scoped preflight.

  agent-sandbox-rl's preflight reads the agent-sandbox CRDs and the controller
  Deployment at cluster scope. In-cluster runners use their namespace's service
  account, which usually lacks those reads, so preflight would fail although
  the service account can create every fleet resource in its namespace. Tunix's
  `sandbox_utils.py` never runs preflight for the same reason. The rest of
  `setup()` (plan, warm pools, teardown hooks) is unchanged; a missing CRD or
  RBAC rule then surfaces on the first template create.
  """
  from agent_sandbox_rl import fleet as asrl_fleet  # pylint: disable=g-import-not-at-top

  class NamespaceScopedSandboxFleet(asrl_fleet.SandboxFleet):

    def preflight(self) -> dict[str, Any]:
      _LOG.info(
          "Skipping agent-sandbox-rl cluster-scoped preflight (in-cluster run)"
      )
      return {}

  return NamespaceScopedSandboxFleet


def _default_fleet_factory(settings: FleetSettings) -> FleetLike:
  import agent_sandbox_rl  # pylint: disable=g-import-not-at-top

  return agent_sandbox_rl.AsyncSandboxFleet(sync_fleet=sync_fleet(settings))


class FleetStoppingError(RuntimeError):
  """A pool, template, or claim was about to be created after stopping."""


# Set by `stop_creating` (e.g. on SIGTERM): from then on the process creates
# no SandboxTemplates, SandboxWarmPools, or SandboxClaims.
_STOPPING = threading.Event()
_SIGTERM_LOCK = threading.Lock()
_sigterm_installed = False
_sigterm_skip_logged = False


def stopping() -> bool:
  """Whether this process has stopped creating pools, templates, and claims."""
  return _STOPPING.is_set()


def stop_creating() -> None:
  """Stops creating pools, templates, and claims (deletes still run)."""
  _STOPPING.set()


def stop_creating_on_sigterm() -> None:
  """Calls `stop_creating` on SIGTERM, then the previous handler.

  A driver asked to stop (its pod or JobSet deleted) gets SIGTERM and a grace
  period. Harbor turns SIGTERM into KeyboardInterrupt, but agent-sandbox-rl
  warms pools in worker threads that the interrupt does not stop, so without
  this they would go on creating pools until the pod is killed. Installs once,
  from the main thread only (Python's rule for signal handlers); elsewhere it
  logs once and does nothing. Skips installation when SIGTERM is `SIG_IGN`.
  """
  global _sigterm_installed, _sigterm_skip_logged
  with _SIGTERM_LOCK:
    if _sigterm_installed:
      return
    if threading.current_thread() is not threading.main_thread():
      if not _sigterm_skip_logged:
        _LOG.info(
            "Skipping SIGTERM stop-creating hook on non-main thread %r;"
            " call stop_creating_on_sigterm() or stop_creating() from the"
            " main thread.",
            threading.current_thread().name,
        )
        _sigterm_skip_logged = True
      return
    previous = signal.getsignal(signal.SIGTERM)
    if previous == signal.SIG_IGN:
      return

    def handler(signum: int, frame: Any) -> None:
      _LOG.warning("SIGTERM: creating no more sandbox pools or templates")
      stop_creating()
      if callable(previous):
        previous(signum, frame)
      elif previous in (signal.SIG_DFL, None):
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, handler)
    _sigterm_installed = True


def _with_owner(
    body: Mapping[str, Any], owner: ownership.OwnerPod
) -> dict[str, Any]:
  """Returns a shallow copy of `body` with `owner` in its ownerReferences."""
  updated = dict(body)
  metadata = dict(updated.get("metadata") or {})
  refs = list(metadata.get("ownerReferences") or [])
  if not any(r.get("uid") == owner.uid for r in refs):
    refs.append(owner.reference())
  metadata["ownerReferences"] = refs
  updated["metadata"] = metadata
  return updated


def _guard_creates(fleet: Any, owner: ownership.OwnerPod | None) -> None:
  """Owns every template, pool, and claim `fleet` creates; none when stopping.

  agent-sandbox-rl builds each SandboxTemplate and SandboxWarmPool body with
  `Resources._template_manifest` / `_warmpool_manifest` and creates every
  SandboxClaim via `cluster.custom_api.create_namespaced_custom_object` (used
  by `K8sHelper.create_sandbox_claim`; pinned commit, see the contract test).
  Wrapping them puts `owner` in each body's ownerReferences at creation time,
  so a driver killed during warm-up or claiming leaves nothing for Kubernetes
  to keep, namespaces without `patch` on `sandboxclaims` still own claims
  without a post-create patch, and creates fail with `FleetStoppingError` once
  the process is stopping.

  Args:
    fleet: A `SandboxFleet` (its `registry` lists the clusters).
    owner: The pod that owns the resources, or None.
  """
  for cluster in fleet.registry:
    resources = cluster.resources
    for name in ("_template_manifest", "_warmpool_manifest"):

      def manifest(
          *args: Any, _build: Any = getattr(resources, name), **kwargs: Any
      ) -> dict[str, Any]:
        if _STOPPING.is_set():
          raise FleetStoppingError(
              "Stopping: not creating more sandbox pools or templates"
          )
        body = _build(*args, **kwargs)
        if owner is not None:
          body = _with_owner(body, owner)
        return body

      setattr(resources, name, manifest)

    custom_api = getattr(cluster, "custom_api", None)
    create = (
        getattr(custom_api, "create_namespaced_custom_object", None)
        if custom_api is not None
        else None
    )
    if callable(create):

      def create_custom_object(
          *args: Any, _create: Any = create, **kwargs: Any
      ) -> Any:
        plural = args[3] if len(args) >= 4 else kwargs.get("plural")
        if plural == ownership.CLAIMS:
          if _STOPPING.is_set():
            raise FleetStoppingError(
                "Stopping: not creating more sandbox claims"
            )
          if owner is not None:
            if len(args) >= 5 and isinstance(args[4], Mapping):
              args = (*args[:4], _with_owner(args[4], owner), *args[5:])
            elif isinstance(kwargs.get("body"), Mapping):
              kwargs = dict(kwargs)
              kwargs["body"] = _with_owner(kwargs["body"], owner)
        return _create(*args, **kwargs)

      custom_api.create_namespaced_custom_object = create_custom_object


def _default_task_factory(
    task_id: str, image: str, metadata: Mapping[str, Any]
) -> Any:
  import agent_sandbox_rl  # pylint: disable=g-import-not-at-top

  return agent_sandbox_rl.Task(id=task_id, image=image, metadata=dict(metadata))


FleetFactory = Callable[[FleetSettings], FleetLike]
TaskFactory = Callable[[str, str, Mapping[str, Any]], Any]

_LOCK = threading.Lock()
_fleet_factory: FleetFactory = _default_fleet_factory
_task_factory: TaskFactory = _default_task_factory
_fleet: FleetLike | None = None
_fleet_settings: FleetSettings | None = None
_fleet_ready: asyncio.Future[None] | None = None
_window: WarmWindow | None = None


class WarmWindow:
  """Keeps the next `size` not yet claimed images of an ordered list warm.

  Each image is one batch of an agent-sandbox-rl `LookaheadWarmer`: it is
  warmed while it is in the window or has a claim in flight, and its pool goes
  once its last claim is released and it is not in the window. A claim of an
  image that is not warm (out of order, or a repeat after its pool went) warms
  it through the warmer first and waits, so every claim targets a pool that
  exists and that the window later removes. Claim-time warm failures raise;
  look-ahead warms only log, as their claims warm again when they come.
  """

  def __init__(self, warmer: Any, images: Sequence[str], size: int):
    self._warmer = warmer
    self._order = list(dict.fromkeys(images))
    self._listed = frozenset(self._order)
    self._size = size
    self._lock = threading.Lock()
    # Manifest entries of each image not claimed yet (an image can serve
    # several tasks), and claims started but not yet released.
    self._remaining: collections.Counter[str] = collections.Counter(images)
    self._in_use: collections.Counter[str] = collections.Counter()
    self._warm: set[str] = set()
    self._pending: dict[str, concurrent.futures.Future[Any]] = {}
    self._executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="warm-window"
    )

  def _ahead_locked(self) -> list[str]:
    """The window: the next `size` images with unclaimed manifest entries."""
    return [i for i in self._order if self._remaining[i] > 0][: self._size]

  def _take_new(self) -> list[str]:
    """Marks the window's images that are not warm yet as warm; returns them."""
    with self._lock:
      new = [i for i in self._ahead_locked() if i not in self._warm]
      self._warm.update(new)
    return new

  def _add(self, images: Sequence[str]) -> dict[str, str]:
    """Warms `images`; returns image -> error for those that failed."""
    errors: dict[str, str] = {}
    for image in images:
      report = self._warmer.add(image, {image: 1})
      errors.update(getattr(report, "errors", None) or {})
    return errors

  def _advance(self) -> None:
    errors = self._add(self._take_new())
    if errors:
      _LOG.warning("Warm window could not warm %s; claims warm again", errors)

  def start(self, timeout_s: float) -> None:
    """Warms the first window and waits (best effort) until it is ready.

    Args:
      timeout_s: Longest wait for the first window's pools.

    Raises:
      RuntimeError: If a pool could not be created (e.g. missing RBAC or a
        name owned by another run), instead of waiting `timeout_s` for it.
    """
    new = self._take_new()
    errors = self._add(new)
    if errors:
      raise RuntimeError(f"Warm window could not warm {errors}")
    if new:
      self._warmer.wait_ready(new, timeout=timeout_s)

  def claiming(self, image: str) -> None:
    """Records a claim about to be made; blocks until `image`'s pool exists.

    Call before the claim, and `released` after it (also if it failed).

    Args:
      image: The claimed image.

    Raises:
      RuntimeError: If the image's pool could not be created.
    """
    if image not in self._listed:
      return
    with self._lock:
      self._in_use[image] += 1
      if self._remaining[image] > 0:
        self._remaining[image] -= 1
      pending = self._pending.get(image)
      if pending is None and image not in self._warm:
        self._warm.add(image)
        pending = self._executor.submit(self._add, [image])
        self._pending[image] = pending
    self._executor.submit(self._log_errors, self._advance)
    if pending is not None:
      try:
        errors = pending.result()
      except BaseException:
        errors = None
        raise
      finally:
        with self._lock:
          if self._pending.get(image) is pending:
            del self._pending[image]
          if errors is None or errors:
            self._warm.discard(image)  # Not warm: the next claim retries.
      if errors:
        raise RuntimeError(f"Could not warm a pool for {image}: {errors}")

  def released(self, image: str) -> None:
    """Records a release; drops the pool after the last claim if not ahead."""
    if image not in self._listed:
      return
    with self._lock:
      self._in_use[image] -= 1
      done = self._in_use[image] <= 0 and image not in self._ahead_locked()
      if done:
        self._warm.discard(image)
    if done:
      self._executor.submit(
          self._log_errors, lambda: self._warmer.finish(image)
      )

  def _log_errors(self, fn: Callable[[], Any]) -> None:
    try:
      fn()
    except Exception:  # pylint: disable=broad-exception-caught
      _LOG.exception("Warm window update failed; claims may start cold")


def note_claiming(image: str) -> None:
  """Tells the warm window (if any) a claim of `image` is about to be made.

  Blocks until the image's pool exists; call it off the event loop.

  Args:
    image: The image to claim.
  """
  window = _window
  if window is not None:
    window.claiming(image)


def note_released(image: str) -> None:
  """Tells the warm window (if any) that a claim of `image` was released."""
  window = _window
  if window is not None:
    window.released(image)


def _default_warmer_factory(fleet: FleetLike) -> Any:
  from agent_sandbox_rl import lookahead  # pylint: disable=g-import-not-at-top

  # fail_fast: a pool name owned by another run raises instead of being
  # recorded, so the run does not claim against it.
  return lookahead.LookaheadWarmer(fleet, register_images=True, fail_fast=True)


_warmer_factory: Callable[[FleetLike], Any] = _default_warmer_factory


def sync_fleet(settings: FleetSettings) -> Any:
  """Returns a synchronous `agent_sandbox_rl.SandboxFleet` for `settings`.

  Its templates and pools are owned by `settings.owner_pod` from creation, and
  none is created once the process is stopping (see `_guard_creates`).

  Args:
    settings: The fleet's settings.

  Returns:
    The fleet (not set up yet).
  """
  import agent_sandbox_rl  # pylint: disable=g-import-not-at-top

  config = build_fleet_config(settings)
  if settings.in_cluster:
    fleet = namespace_scoped_fleet_class()(config)
  else:
    fleet = agent_sandbox_rl.SandboxFleet(config)
  owner = (
      ownership.OwnerPod.parse(settings.owner_pod)
      if settings.owner_pod
      else None
  )
  _guard_creates(fleet, owner)
  return fleet


def _warn_insecure_settings(settings: FleetSettings) -> None:
  """Logs warnings when sandboxes lack metadata blocking or a dedicated SA."""
  if not settings.metadata_guard_image:
    _LOG.warning(
        "Sandboxes in namespace %s can reach the metadata server, which may"
        " hand out cloud credentials to code in the sandbox. Set"
        " metadata_guard_image to block it.",
        settings.namespace,
    )
  if not settings.service_account or settings.service_account == "default":
    _LOG.warning(
        "Sandboxes in namespace %s use the default ServiceAccount, which may"
        " carry namespace RBAC bindings. Set sandbox_service_account to a"
        " dedicated zero-RBAC ServiceAccount.",
        settings.namespace,
    )


def start_warmer(settings: FleetSettings, cap: int) -> Any:
  """Sets up a fleet that plans no tasks; returns a `LookaheadWarmer` on it.

  For a process that warms pools for other processes of its run, which claim
  with `claim_only`: with equal settings (run id, namespace, pod spec) both
  derive the same pool name from an image. The fleet's teardown hooks delete
  only the pools it warmed (a shared `run_id` never sweeps the run).

  Args:
    settings: The claiming processes' fleet settings.
    cap: Most warm replicas per image.

  Returns:
    The warmer (`add` / `close`).
  """
  from agent_sandbox_rl import lookahead  # pylint: disable=g-import-not-at-top

  _warn_insecure_settings(settings)
  stop_creating_on_sigterm()
  fleet = sync_fleet(settings)
  fleet.load_tasks([])
  fleet.setup()
  return lookahead.LookaheadWarmer(fleet, cap=cap, register_images=True)


def make_task(
    task_id: str, image: str, metadata: Mapping[str, Any] | None = None
) -> Any:
  """Returns an `agent_sandbox_rl.Task` (or the test factory's equivalent)."""
  return _task_factory(task_id, image, metadata or {})


def load_task_manifest(path: str | pathlib.Path) -> dict[str, str]:
  """Reads a JSON manifest mapping task id to image."""
  return dict(_load_task_manifest_cached(str(path)))


@functools.lru_cache(maxsize=8)
def _load_task_manifest_cached(path: str) -> dict[str, str]:
  data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
  if not isinstance(data, dict) or not all(
      isinstance(k, str) and isinstance(v, str) and v for k, v in data.items()
  ):
    raise ValueError(
        f"Task manifest {path} must be a JSON object of task id -> image"
    )
  return data


def manifest_images(settings: FleetSettings) -> frozenset[str]:
  """Returns the images the task manifest lists (empty without a manifest)."""
  if not settings.task_manifest:
    return frozenset()
  return frozenset(load_task_manifest(settings.task_manifest).values())


async def _setup(fleet: FleetLike, settings: FleetSettings) -> None:
  """Plans the manifest's tasks and sets up `fleet` (warm pools, teardown).

  With `warm_window`, the fleet starts with no planned tasks and a
  `WarmWindow` warms the manifest's images as the run reaches them. With
  `claim_only`, it plans and warms nothing.

  Args:
    fleet: The new fleet.
    settings: Its settings.
  """
  global _window
  _warn_insecure_settings(settings)
  tasks: list[Any] = []
  manifest = (
      load_task_manifest(settings.task_manifest)
      if settings.task_manifest
      else {}
  )
  if not settings.warm_window and not settings.claim_only:
    tasks = [make_task(task_id, image) for task_id, image in manifest.items()]
  # `setup()` runs preflight, plans the loaded tasks' images, starts their warm
  # pools and installs the teardown hooks. With no tasks every claim gets an
  # on-demand pool of size one.
  fleet.load_tasks(tasks)
  await fleet.setup()
  if settings.warm_window and manifest:
    window = WarmWindow(
        _warmer_factory(fleet), list(manifest.values()), settings.warm_window
    )
    await asyncio.to_thread(window.start, settings.ready_timeout_s)
    _window = window
  mode = ""
  if settings.warm_window:
    mode = f", warming {settings.warm_window} of {len(manifest)} ahead"
  elif settings.claim_only:
    mode = ", claim only"
  _LOG.info(
      "agent-sandbox-rl fleet ready in namespace %s (%d planned tasks%s)",
      settings.namespace,
      len(tasks),
      mode,
  )


def _forget_failed_setup(fleet: FleetLike, ready: asyncio.Future[None]) -> None:
  """Drops `fleet` if its setup failed or was cancelled, so callers retry.

  A done callback on the setup task rather than an `except` in the callers:
  callers may be cancelled (e.g. by a trial timeout) before setup ends, and a
  setup task cancelled before it starts never runs its own body.

  Args:
    fleet: The fleet whose setup ended.
    ready: Its setup task.
  """
  global _fleet, _fleet_settings, _fleet_ready, _window
  if ready.cancelled() or ready.exception() is not None:
    with _LOCK:
      if _fleet is fleet:
        _fleet, _fleet_settings, _fleet_ready = None, None, None
        _window = None


async def get_fleet(settings: FleetSettings) -> FleetLike:
  """Returns the process-wide fleet, creating and setting it up on first use.

  Concurrent first callers share one setup. A failed setup is not cached, so a
  later call retries it.

  Args:
    settings: Fleet configuration. Every caller in a process must pass equal
      settings; one process cannot serve two fleets.

  Returns:
    The ready fleet.

  Raises:
    ValueError: If `settings` differs from the running fleet's settings.
  """
  global _fleet, _fleet_settings, _fleet_ready
  stop_creating_on_sigterm()
  with _LOCK:
    if _fleet is None:
      fleet = _fleet_factory(settings)
      _fleet, _fleet_settings = fleet, settings
      _fleet_ready = asyncio.ensure_future(_setup(fleet, settings))
      _fleet_ready.add_done_callback(
          functools.partial(_forget_failed_setup, fleet)
      )
    elif settings != _fleet_settings:
      raise ValueError(
          "This process already runs an agent-sandbox-rl fleet with different"
          f" settings: {_fleet_settings!r} != {settings!r}"
      )
    fleet, ready = _fleet, _fleet_ready
  assert ready is not None
  # shield(): a cancelled caller must not cancel the setup other callers share.
  await asyncio.shield(ready)
  return fleet


def set_factories_for_testing(
    fleet_factory: FleetFactory | None = None,
    task_factory: TaskFactory | None = None,
    warmer_factory: Callable[[FleetLike], Any] | None = None,
) -> None:
  """Replaces the fleet and task factories and drops any running fleet.

  Passing None restores the real `agent_sandbox_rl` factory.

  Args:
    fleet_factory: Builds a fleet from settings.
    task_factory: Builds a task from (task_id, image, metadata).
    warmer_factory: Builds the warm window's `LookaheadWarmer` for a fleet.
  """
  global _fleet_factory, _task_factory, _fleet, _fleet_settings, _fleet_ready
  global _warmer_factory, _window
  with _LOCK:
    _fleet_factory = fleet_factory or _default_fleet_factory
    _task_factory = task_factory or _default_task_factory
    _warmer_factory = warmer_factory or _default_warmer_factory
    _fleet, _fleet_settings, _fleet_ready = None, None, None
    _window = None
