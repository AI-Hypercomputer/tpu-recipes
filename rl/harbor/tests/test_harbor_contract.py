"""Contract tests for the Harbor and agent-sandbox-rl APIs harbor_env uses.

`AgentSandboxEnvironment` reuses private `GKEEnvironment` members and the
`agent_sandbox_rl` fleet API. These tests fail loudly when a Harbor or
agent-sandbox upgrade changes them. Under Blaze they check the vendored Harbor;
in a clean venv with PyPI `harbor[gke]==0.24.0` and the pinned agent-sandbox
wheels they also check the real `agent_sandbox_rl` package.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import unittest
from unittest import mock

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
  sys.path.append(_TESTS_DIR)

# pylint: disable=g-import-not-at-top
import fake_kubernetes

# Must run before harbor.environments.gke is first imported.
fake_kubernetes.install()

from harbor.environments import base
from harbor.environments import gke
from harbor_env.harbor import fleet as fleet_lib

# pylint: enable=g-import-not-at-top

_HAS_AGENT_SANDBOX_RL = importlib.util.find_spec("agent_sandbox_rl") is not None


_AS_ROOT = {"runAsUser": 0, "runAsGroup": 0}
# Pod spec entries every sandbox template gets.
_BASE_POD_SPEC = {
    "automountServiceAccountToken": False,
    "securityContext": _AS_ROOT,
    "terminationGracePeriodSeconds": 1,
}


class HarborGkeContractTest(unittest.TestCase):
  """Checks the GKEEnvironment members AgentSandboxEnvironment reuses."""

  def test_reused_gke_members_exist(self):
    """Every reused GKEEnvironment / BaseEnvironment member still exists."""
    for name in (
        "_ensure_client",
        "_image_exists",
        "_build_and_push_image",
        "_get_image_url",
        "_wait_for_container_exec_ready",
        "exec",
        "upload_file",
        "upload_dir",
        "download_file",
        "download_dir",
    ):
      with self.subTest(name=name):
        self.assertTrue(callable(getattr(gke.GKEEnvironment, name, None)))
    for name in (
        "ensure_dirs",
        "_mount_targets",
        "_upload_environment_dir_after_start",
    ):
      with self.subTest(name=name):
        self.assertTrue(callable(getattr(base.BaseEnvironment, name, None)))

  def test_gke_io_targets_pod_name_and_namespace(self):
    """GKE I/O still addresses self.pod_name in self.namespace."""
    # AgentSandboxEnvironment redirects these calls to the claimed pod by
    # setting self.pod_name; that only works while they read it.
    for name in (
        "exec",
        "upload_file",
        "upload_dir",
        "download_file",
        "download_dir",
        "_wait_for_container_exec_ready",
    ):
      with self.subTest(name=name):
        source = inspect.getsource(getattr(gke.GKEEnvironment, name))
        self.assertIn("self.pod_name", source)
        self.assertIn("self.namespace", source)

  def test_project_id_uses_are_known(self):
    """AgentSandboxEnvironment splits project_id by these uses; flag new ones."""
    users = {
        name
        for name, member in vars(gke.GKEEnvironment).items()
        if inspect.isfunction(member)
        and "self.project_id" in inspect.getsource(member)
    }
    self.assertEqual(
        users,
        {
            "__init__",
            "_ensure_client",
            "_get_image_url",
            "_image_exists",
            "_build_and_push_image",
        },
    )

  def test_client_manager_api(self):
    params = inspect.signature(
        gke.KubernetesClientManager.get_client
    ).parameters
    self.assertEqual(
        list(params), ["self", "cluster_name", "region", "project_id"]
    )
    self.assertTrue(
        inspect.iscoroutinefunction(gke.KubernetesClientManager.get_instance)
    )

  def test_gke_client_attributes_are_set_in_init(self):
    source = inspect.getsource(gke.GKEEnvironment.__init__)
    for attr in (
        "self._client_manager",
        "self._core_api",
        "self.pod_name",
        "self.namespace",
        "self._compose_mode",
        "self._kwargs",
    ):
      with self.subTest(attr=attr):
        self.assertIn(attr, source)

  def test_start_signature(self):
    params = inspect.signature(gke.GKEEnvironment.start).parameters
    self.assertEqual(list(params), ["self", "force_build"])
    params = inspect.signature(gke.GKEEnvironment.stop).parameters
    self.assertEqual(list(params), ["self", "delete"])


@unittest.skipUnless(_HAS_AGENT_SANDBOX_RL, "agent_sandbox_rl not installed")
class AgentSandboxRlContractTest(unittest.TestCase):
  """Checks the agent_sandbox_rl API at the pinned commit."""

  def test_fleet_config_accepts_trellis_settings(self):
    """FleetConfig accepts the fields build_fleet_config sets."""
    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(
            namespace="harbor-env",
            run_id="run-1",
            node_selector={"cloud.google.com/gke-nodepool": "sandbox"},
            kube_context="ctx",
        )
    )
    self.assertEqual(config.run_isolation, "names")
    self.assertEqual(config.run_id, "run-1")
    self.assertEqual(config.clusters[0].namespace, "harbor-env")
    self.assertEqual(config.clusters[0].context, "ctx")
    self.assertEqual(config.template.resources.cpu, "500m")
    self.assertEqual(config.template.resources.memory_limit, "16Gi")
    self.assertEqual(
        config.labels["app.kubernetes.io/created-by"], "harbor-env"
    )
    self.assertTrue(config.install_teardown_hooks)
    self.assertEqual(config.template.network_policy_management, "Unmanaged")

  def test_fleet_config_tolerations_and_created_by(self):
    """Tolerations reach the pod template; created_by reaches the labels."""
    toleration = {
        "key": "workload",
        "operator": "Equal",
        "value": "sandbox",
        "effect": "NoSchedule",
    }
    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(
            namespace="ns", tolerations=[toleration], created_by="runner-eval"
        )
    )
    self.assertEqual(
        config.template.extra_pod_spec,
        {**_BASE_POD_SPEC, "tolerations": [toleration]},
    )
    self.assertEqual(
        config.labels["app.kubernetes.io/created-by"], "runner-eval"
    )
    plain = fleet_lib.build_fleet_config(fleet_lib.FleetSettings(namespace="n"))
    self.assertEqual(plain.template.extra_pod_spec, _BASE_POD_SPEC)

  def test_sandbox_service_account_reaches_the_rendered_template(self):
    """The pod template runs as the service account, with no token mounted."""
    from agent_sandbox_rl import resources  # pylint: disable=g-import-not-at-top

    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(namespace="ns", service_account="sandbox-sa")
    )
    self.assertEqual(
        config.template.extra_pod_spec,
        {**_BASE_POD_SPEC, "serviceAccountName": "sandbox-sa"},
    )
    # Rendering needs no API clients.
    manager = resources.Resources(None, None, "ns")
    manifest = manager._template_manifest(  # pylint: disable=protected-access
        "registry/image:1", "harbor-env-t", config.template
    )
    pod_spec = manifest["spec"]["podTemplate"]["spec"]
    self.assertEqual(pod_spec["serviceAccountName"], "sandbox-sa")
    # Root whatever the image's USER, as Harbor's GKEEnvironment does.
    self.assertEqual(pod_spec["securityContext"], _AS_ROOT)
    self.assertIs(pod_spec["automountServiceAccountToken"], False)

  def test_termination_grace_reaches_the_rendered_template(self):
    """Sandbox pods get a short grace period; the guard pieces still fit it."""
    from agent_sandbox_rl import resources  # pylint: disable=g-import-not-at-top

    manager = resources.Resources(None, None, "ns")
    for settings, grace in (
        (fleet_lib.FleetSettings(namespace="ns"), 1),
        (
            fleet_lib.FleetSettings(
                namespace="ns",
                metadata_guard_image="registry/guard:1",
                dynamic_network=True,
                termination_grace_seconds=5,
            ),
            5,
        ),
    ):
      config = fleet_lib.build_fleet_config(settings)
      manifest = manager._template_manifest(  # pylint: disable=protected-access
          "registry/image:1", "harbor-env-t", config.template
      )
      pod_spec = manifest["spec"]["podTemplate"]["spec"]
      self.assertEqual(pod_spec["terminationGracePeriodSeconds"], grace)
      # No preStop hook would outlast the grace period.
      for container in pod_spec["containers"] + pod_spec.get(
          "initContainers", []
      ):
        self.assertNotIn("lifecycle", container)
    # The guard sidecar exits on SIGTERM instead of waiting for SIGKILL.
    _, sidecar = pod_spec["containers"]
    self.assertIn("trap 'exit 0' TERM", sidecar["command"][-1])

  def test_ownership_constants_match_agent_sandbox_rl(self):
    """harbor_env.harbor.ownership hardcodes agent-sandbox-rl's names."""
    from agent_sandbox_rl import constants  # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import agent_sandbox_env  # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import ownership  # pylint: disable=g-import-not-at-top

    self.assertEqual(
        agent_sandbox_env.RUNTIME_CONTAINER, constants.RUNTIME_CONTAINER
    )
    self.assertEqual(ownership.GROUP, constants.GROUP)
    self.assertEqual(ownership.VERSION, constants.VERSION)
    self.assertEqual(ownership.CLAIMS, constants.CLAIMS_PLURAL)
    self.assertEqual(ownership.WARMPOOLS, constants.WARMPOOLS_PLURAL)
    self.assertEqual(ownership.TEMPLATES, constants.TEMPLATES_PLURAL)
    self.assertEqual(ownership.RUN_ID_LABEL, constants.RUN_ID_LABEL)

  def test_creation_time_owner_reaches_every_created_body(self):
    """`_guard_creates` wraps the builders and claim create path."""
    from agent_sandbox_rl import cluster as asrl_cluster  # pylint: disable=g-import-not-at-top
    from agent_sandbox_rl import resources  # pylint: disable=g-import-not-at-top
    from k8s_agent_sandbox import k8s_helper  # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import ownership  # pylint: disable=g-import-not-at-top

    self.assertIn(
        "self._template_manifest(",
        inspect.getsource(resources.Resources.ensure_template),
    )
    for method in (
        resources.Resources.create_warmpool,
        resources.Resources.warm_shared_pool,
    ):
      self.assertIn("self._warmpool_manifest(", inspect.getsource(method))
    self.assertIn(
        "helper.custom_objects_api = self.custom_api",
        inspect.getsource(asrl_cluster.Cluster.k8s_helper.fget),
    )
    self.assertIn(
        "self.custom_objects_api.create_namespaced_custom_object(",
        inspect.getsource(k8s_helper.K8sHelper.create_sandbox_claim),
    )
    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(namespace="ns")
    )
    manager = resources.Resources(None, None, "ns")
    underlying_create = mock.Mock()
    custom_api = mock.Mock(create_namespaced_custom_object=underlying_create)
    fleet = mock.Mock(
        registry=[mock.Mock(resources=manager, custom_api=custom_api)]
    )
    owner = ownership.OwnerPod("driver-0", "uid-1")
    fleet_lib._guard_creates(fleet, owner)  # pylint: disable=protected-access
    template = manager._template_manifest(  # pylint: disable=protected-access
        "registry/image:1", "harbor-env-t", config.template
    )
    pool = manager._warmpool_manifest("pool-t", "harbor-env-t", 2)  # pylint: disable=protected-access
    for body in (template, pool):
      self.assertEqual(body["metadata"]["ownerReferences"], [owner.reference()])
      self.assertIn("labels", body["metadata"])

    # Real K8sHelper.create_sandbox_claim sends the body through custom_api.
    helper = object.__new__(k8s_helper.K8sHelper)
    helper.custom_objects_api = custom_api
    helper.create_sandbox_claim(
        name="claim-1", warmpool="pool-t", namespace="ns"
    )
    underlying_create.assert_called_once()
    claim_body = underlying_create.call_args.kwargs["body"]
    self.assertEqual(
        claim_body["metadata"]["ownerReferences"], [owner.reference()]
    )
    self.assertIn("labels", claim_body["metadata"])

  def test_metadata_guard_reaches_the_rendered_template(self):
    """Only the guard init container gets NET_ADMIN; it rejects both IPs."""
    from agent_sandbox_rl import resources  # pylint: disable=g-import-not-at-top

    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(
            namespace="ns", metadata_guard_image="registry/guard:1"
        )
    )
    manifest = resources.Resources(None, None, "ns")._template_manifest(  # pylint: disable=protected-access
        "registry/image:1", "harbor-env-t", config.template
    )
    pod_spec = manifest["spec"]["podTemplate"]["spec"]
    (guard,) = pod_spec["initContainers"]
    self.assertEqual(guard["image"], "registry/guard:1")
    self.assertEqual(
        guard["securityContext"], {"capabilities": {"add": ["NET_ADMIN"]}}
    )
    rules = guard["command"][-1]
    for ip in ("169.254.169.254", "169.254.169.252"):
      self.assertIn(f"iptables -I OUTPUT -d {ip}/32 -j REJECT", rules)
    # The runtime container keeps its image and command and only loses
    # NET_RAW (agent-sandbox-rl merges our entry into it by name).
    (runtime,) = pod_spec["containers"]
    self.assertEqual(runtime["image"], "registry/image:1")
    self.assertEqual(
        runtime["securityContext"],
        {"capabilities": {"drop": ["NET_ADMIN", "NET_RAW"]}},
    )

  def test_no_network_rules_reach_the_rendered_template(self):
    """egress_enforced's settings render loopback-only rules into the pod."""
    from agent_sandbox_rl import resources  # pylint: disable=g-import-not-at-top

    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(
            namespace="ns",
            metadata_guard_image="registry/guard:1",
            no_network=True,
        )
    )
    manifest = resources.Resources(None, None, "ns")._template_manifest(  # pylint: disable=protected-access
        "registry/image:1", "harbor-env-t", config.template
    )
    pod_spec = manifest["spec"]["podTemplate"]["spec"]
    (guard,) = pod_spec["initContainers"]
    rules = guard["command"][-1]
    for tool in ("iptables", "ip6tables"):
      for rule in (
          "-A OUTPUT -o lo -j ACCEPT",
          "-A OUTPUT -j REJECT",
          "-A INPUT -i lo -j ACCEPT",
          "-A INPUT -j DROP",
      ):
        self.assertIn(f"{tool} {rule}", rules)
    self.assertNotIn("169.254.169.254", rules)

  def test_dynamic_network_renders_the_guard_sidecar(self):
    """dynamic_network: chains in the init guard, a NET_ADMIN-only sidecar."""
    from agent_sandbox_rl import resources  # pylint: disable=g-import-not-at-top

    config = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(
            namespace="ns",
            metadata_guard_image="registry/guard:1",
            dynamic_network=True,
        )
    )
    manifest = resources.Resources(None, None, "ns")._template_manifest(  # pylint: disable=protected-access
        "registry/image:1", "harbor-env-t", config.template
    )
    pod_spec = manifest["spec"]["podTemplate"]["spec"]
    (guard,) = pod_spec["initContainers"]
    rules = guard["command"][-1]
    for ip in ("169.254.169.254", "169.254.169.252"):
      self.assertIn(f"iptables -I OUTPUT -d {ip}/32 -j REJECT", rules)
    self.assertIn("iptables -A OUTPUT -j TRELLIS-EGRESS", rules)
    runtime, sidecar = pod_spec["containers"]
    self.assertEqual(runtime["name"], "agent-runtime")
    self.assertEqual(runtime["image"], "registry/image:1")
    self.assertEqual(
        runtime["securityContext"],
        {"capabilities": {"drop": ["NET_ADMIN", "NET_RAW"]}},
    )
    self.assertEqual(sidecar["name"], fleet_lib.NETWORK_GUARD_CONTAINER)
    self.assertEqual(sidecar["image"], "registry/guard:1")
    self.assertEqual(
        sidecar["securityContext"],
        {
            "capabilities": {"add": ["NET_ADMIN"]},
            "allowPrivilegeEscalation": False,
        },
    )
    # The sandbox can neither see the sidecar's processes nor call the API.
    self.assertIs(pod_spec["shareProcessNamespace"], False)
    self.assertIs(pod_spec["automountServiceAccountToken"], False)
    # A different pod spec, so never a leftover template without the sidecar.
    plain = fleet_lib.build_fleet_config(
        fleet_lib.FleetSettings(
            namespace="ns", metadata_guard_image="registry/guard:1"
        )
    )
    self.assertNotEqual(plain.template_name_prefix, config.template_name_prefix)

  def test_template_names_change_with_the_pod_spec(self):
    """A changed pod spec never reuses a leftover template of the same run."""
    settings = dict(namespace="ns", run_id="swev-smoke-30-chars-long-xxxxx")
    names = set()
    for extra in (
        {},
        {"metadata_guard_image": "registry/guard:1"},
        {"service_account": "sandbox-sa"},
        {"cpu_request": "2"},
        {"metadata_guard_image": "registry/guard:1", "no_network": True},
        {"termination_grace_seconds": 30},
    ):
      config = fleet_lib.build_fleet_config(
          fleet_lib.FleetSettings(**settings, **extra)
      )
      config.apply_run_isolation(settings["run_id"])  # Checks 63-char limit.
      names.add(config.template_name("registry/image:1"))
    self.assertEqual(len(names), 6)
    again = fleet_lib.build_fleet_config(fleet_lib.FleetSettings(**settings))
    again.apply_run_isolation(settings["run_id"])
    self.assertIn(again.template_name("registry/image:1"), names)

  def test_task_factory_builds_real_tasks(self):
    import agent_sandbox_rl  # pylint: disable=g-import-not-at-top

    task = fleet_lib.make_task("task-a", "reg/img:1", {"k": "v"})
    self.assertIsInstance(task, agent_sandbox_rl.Task)
    self.assertEqual(
        (task.id, task.image, task.metadata),
        ("task-a", "reg/img:1", {"k": "v"}),
    )

  def test_async_fleet_methods(self):
    import agent_sandbox_rl  # pylint: disable=g-import-not-at-top

    fleet_cls = agent_sandbox_rl.AsyncSandboxFleet
    for name in ("setup", "acquire", "release"):
      with self.subTest(name=name):
        self.assertTrue(
            inspect.iscoroutinefunction(getattr(fleet_cls, name)), name
        )
    self.assertFalse(inspect.iscoroutinefunction(fleet_cls.load_tasks))

  def test_namespace_scoped_fleet_skips_preflight(self):
    """In-cluster fleets wrap a SandboxFleet whose preflight makes no calls."""
    import agent_sandbox_rl  # pylint: disable=g-import-not-at-top
    from agent_sandbox_rl import fleet as asrl_fleet  # pylint: disable=g-import-not-at-top

    self.assertIn(
        "sync_fleet",
        inspect.signature(agent_sandbox_rl.AsyncSandboxFleet).parameters,
    )
    fleet_cls = fleet_lib.namespace_scoped_fleet_class()
    self.assertTrue(issubclass(fleet_cls, asrl_fleet.SandboxFleet))
    # setup() must still reach preflight through the overridable method.
    self.assertIn("self.preflight()", inspect.getsource(fleet_cls.setup))
    # Unbound call on a spec'd mock: constructing a fleet would load a
    # kubeconfig. Any Kubernetes access would go through the mock and fail.
    fake = mock.create_autospec(fleet_cls, instance=True)
    self.assertEqual(fleet_cls.preflight(fake), {})
    self.assertEqual(fake.mock_calls, [])

  def test_sandbox_handle_fields(self):
    from agent_sandbox_rl import handles  # pylint: disable=g-import-not-at-top

    fields = inspect.get_annotations(handles.SandboxHandle, eval_str=False)
    for name in ("pod_name", "claim_name"):
      with self.subTest(name=name):
        self.assertIn(name, fields)


if __name__ == "__main__":
  unittest.main()
