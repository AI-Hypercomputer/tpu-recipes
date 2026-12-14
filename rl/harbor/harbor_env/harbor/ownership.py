"""Ties a run's agent-sandbox resources to the pods that use them.

agent-sandbox-rl's exit-time teardown cannot run when its process is killed,
and `cluster_reaper.py` only deletes orphaned claims minutes later. Owner
references on the run's SandboxClaims, SandboxWarmPools and SandboxTemplates,
pointing at the in-cluster driver pod (eval) or the rollout worker pods
(training), let Kubernetes garbage-collect them as soon as their owners are
gone (force-deleted, evicted, or deleted with their JobSet). Deleting a claim
or warm pool also deletes its sandbox pods.

The owner must live in the fleet's namespace (Kubernetes does not allow
cross-namespace owners), which `eval_jobset` guarantees.
"""

from __future__ import annotations

from collections.abc import Iterable
import dataclasses
from typing import Any

# agent-sandbox-rl constants (pinned commit; checked by the contract test).
GROUP = "extensions.agents.x-k8s.io"
VERSION = "v1beta1"
CLAIMS = "sandboxclaims"
WARMPOOLS = "sandboxwarmpools"
TEMPLATES = "sandboxtemplates"
RUN_ID_LABEL = "agents.x-k8s.io/asrl-run-id"


@dataclasses.dataclass(frozen=True)
class OwnerPod:
  """The pod that owns a run's fleet resources."""

  name: str
  uid: str

  @classmethod
  def parse(cls, value: str) -> OwnerPod:
    """Parses `name:uid` (as `eval_jobset` passes it)."""
    name, sep, uid = value.partition(":")
    if not sep or not name or not uid:
      raise ValueError(f"owner_pod must be 'name:uid', got {value!r}")
    return cls(name=name, uid=uid)

  def reference(self) -> dict[str, Any]:
    """Returns the ownerReferences entry for this pod."""
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "name": self.name,
        "uid": self.uid,
        "blockOwnerDeletion": False,
    }


def _owned_by(obj: dict[str, Any], owner: OwnerPod) -> bool:
  refs = (obj.get("metadata") or {}).get("ownerReferences") or []
  return any(r.get("uid") == owner.uid for r in refs)


def own(
    custom_api: Any,
    namespace: str,
    plural: str,
    names: Iterable[str],
    owner: OwnerPod,
    attempts: int = 5,
) -> None:
  """Adds `owner` to the named resources' owner references, keeping others.

  Several pods may own one resource (a training run's rollout workers share
  its warm pools); Kubernetes deletes it once all of them are gone. The
  reference is appended with a JSON patch that first tests the resource
  version, so concurrent owners do not overwrite each other; a conflict is
  retried.

  Args:
    custom_api: A kubernetes CustomObjectsApi.
    namespace: The resources' namespace.
    plural: Their kind's plural (e.g. `CLAIMS`).
    names: Their names.
    owner: The pod to add.
    attempts: Tries per resource.
  """
  for name in names:
    for attempt in range(1, attempts + 1):
      obj = custom_api.get_namespaced_custom_object(
          GROUP, VERSION, namespace, plural, name
      )
      if _owned_by(obj, owner):
        break
      meta = obj["metadata"]
      if meta.get("ownerReferences"):
        add = {
            "op": "add",
            "path": "/metadata/ownerReferences/-",
            "value": owner.reference(),
        }
      else:
        add = {
            "op": "add",
            "path": "/metadata/ownerReferences",
            "value": [owner.reference()],
        }
      test = {
          "op": "test",
          "path": "/metadata/resourceVersion",
          "value": meta["resourceVersion"],
      }
      try:
        custom_api.patch_namespaced_custom_object(
            GROUP,
            VERSION,
            namespace,
            plural,
            name,
            [test, add],
            _content_type="application/json-patch+json",
        )
        break
      except Exception as e:  # pylint: disable=broad-exception-caught
        # 422: the test failed (changed since read); 409: write conflict.
        if getattr(e, "status", None) not in (409, 422) or attempt == attempts:
          raise


def own_run(
    custom_api: Any, namespace: str, run_id: str, owner: OwnerPod
) -> int:
  """Owns the run's warm pools and templates that `owner` does not own yet.

  Args:
    custom_api: A kubernetes CustomObjectsApi.
    namespace: The fleet's namespace.
    run_id: The fleet's run id (agent-sandbox-rl's run-id label).
    owner: The driver pod.

  Returns:
    How many resources were patched.
  """
  patched = 0
  for plural in (WARMPOOLS, TEMPLATES):
    items = custom_api.list_namespaced_custom_object(
        GROUP,
        VERSION,
        namespace,
        plural,
        label_selector=f"{RUN_ID_LABEL}={run_id}",
    )["items"]
    names = [o["metadata"]["name"] for o in items if not _owned_by(o, owner)]
    own(custom_api, namespace, plural, names, owner)
    patched += len(names)
  return patched
