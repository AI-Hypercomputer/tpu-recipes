"""Unit tests for harbor_env.harbor.fleet and AgentSandboxEnvironment."""

# Tests stub GKEEnvironment internals and inspect parsed kwargs.
# pylint: disable=protected-access

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import dataclasses
import datetime
import getpass
import importlib.util
import io
import json
import os
import pathlib
import re
import shlex
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import types
from typing import Any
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

from harbor.environments import gke
from harbor.models.task import config as task_config
from harbor.models.trial.paths import TrialPaths
from harbor_env.harbor import agent_sandbox_env
from harbor_env.harbor import claim_stats
from harbor_env.harbor import fleet as fleet_lib
from harbor_env.harbor import grader_deps
from harbor_env.harbor import ownership
from harbor_env.harbor import pod_io

# pylint: enable=g-import-not-at-top


@dataclasses.dataclass
class _FakeHandle:
  pod_name: str
  claim_name: str


class _FakeFleet:
  """In-memory stand-in for agent_sandbox_rl.AsyncSandboxFleet."""

  instances: list[_FakeFleet] = []

  def __init__(self, settings: fleet_lib.FleetSettings):
    self.settings = settings
    self.loaded_tasks: list[dict[str, Any]] | None = None
    self.setup_calls = 0
    self.fail_setup = False
    self.fail_release = False
    self.acquired: list[tuple[dict[str, Any], _FakeHandle]] = []
    self.released: list[_FakeHandle] = []
    _FakeFleet.instances.append(self)

  def load_tasks(self, source: list[dict[str, Any]]) -> None:
    self.loaded_tasks = list(source)

  async def setup(self) -> None:
    self.setup_calls += 1
    if self.fail_setup:
      raise RuntimeError("preflight failed")

  async def acquire(self, task: dict[str, Any]) -> _FakeHandle:
    n = len(self.acquired)
    handle = _FakeHandle(pod_name=f"sandbox-pod-{n}", claim_name=f"claim-{n}")
    self.acquired.append((task, handle))
    return handle

  async def release(self, handle: _FakeHandle) -> None:
    if self.fail_release:
      raise RuntimeError("api server unavailable")
    self.released.append(handle)


def _fake_task(
    task_id: str, image: str, metadata: Mapping[str, Any]
) -> dict[str, Any]:
  return {"id": task_id, "image": image, "metadata": dict(metadata)}


class _ApiException(Exception):
  """Stands in for kubernetes.client.ApiException (matched by name)."""

  def __init__(self, status: int):
    super().__init__(f"({status}) Reason: test")
    self.status = status


_ApiException.__name__ = "ApiException"


def _k8s_sandbox_error(name: str, message: str) -> Exception:
  """A k8s_agent_sandbox error class `name` (a SandboxError subclass)."""
  base = type("SandboxError", (RuntimeError,), {})
  return type(name, (base,), {})(message)


def _fleet_error(name: str, message: str) -> Exception:
  """An agent_sandbox_rl error class `name` (a FleetError subclass)."""
  base = type("FleetError", (Exception,), {})
  return type(name, (base,), {})(message)


def _sandbox_start_error() -> Exception:
  return _fleet_error(
      "SandboxStartError", "sandbox failed to start: ImagePullBackOff"
  )


class _FleetTestCase(unittest.IsolatedAsyncioTestCase):
  """Installs fake fleet/task factories and builds environments."""

  def setUp(self):
    super().setUp()
    _FakeFleet.instances = []
    # pylint: disable=protected-access
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    self.addCleanup(
        signal.signal,
        signal.SIGTERM,
        signal.SIG_DFL if previous_sigterm is None else previous_sigterm,
    )
    prev_installed = fleet_lib._sigterm_installed
    prev_skip_logged = fleet_lib._sigterm_skip_logged
    self.addCleanup(setattr, fleet_lib, "_sigterm_installed", prev_installed)
    self.addCleanup(
        setattr, fleet_lib, "_sigterm_skip_logged", prev_skip_logged
    )
    self.addCleanup(fleet_lib._STOPPING.clear)
    # pylint: enable=protected-access
    fleet_lib.set_factories_for_testing(_FakeFleet, _fake_task)
    self.addCleanup(fleet_lib.set_factories_for_testing)
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def only_fleet(self) -> _FakeFleet:
    """Returns the single fake fleet, failing unless exactly one exists."""
    self.assertEqual(len(_FakeFleet.instances), 1)
    return _FakeFleet.instances[0]

  def make_env(
      self,
      name: str = "swebench__django-1",
      *,
      compose: bool = False,
      network_policy: task_config.NetworkPolicy | None = None,
      docker_image: str | None = None,
      dockerfile: bool = True,
      workdir: str | None = None,
      **kwargs: Any,
  ) -> agent_sandbox_env.AgentSandboxEnvironment:
    """Builds an AgentSandboxEnvironment with GKE internals stubbed."""
    env_dir = self.tmp / name / "environment"
    env_dir.mkdir(parents=True)
    if dockerfile:
      (env_dir / "Dockerfile").write_text("FROM python:3.12-slim\n")
    if compose:
      (env_dir / "docker-compose.yaml").write_text("services: {}\n")
    trial_paths = TrialPaths(trial_dir=self.tmp / name / "trial")
    trial_paths.mkdir()
    env_kwargs: dict[str, Any] = {
        "cluster_name": "sandbox-cluster",
        "region": "us-central1",
        "namespace": "harbor-env",
        "registry_location": "us-central1",
        "registry_name": "trellis-tasks",
        "project_id": "test-project",
        "run_id": "run-1",
    }
    env_kwargs.update(kwargs)
    if network_policy is not None:
      env_kwargs["network_policy"] = network_policy
    env = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=env_dir,
        environment_name=name,
        session_id=f"{name}__abc123",
        trial_paths=trial_paths,
        task_env_config=task_config.EnvironmentConfig(
            cpus=1,
            memory_mb=1024,
            storage_mb=1024,
            docker_image=docker_image,
            workdir=workdir,
        ),
        **env_kwargs,
    )
    # Cluster and registry calls are GKEEnvironment's, tested upstream.
    env._ensure_client = mock.AsyncMock()
    env._image_exists = mock.AsyncMock(return_value=True)
    env._build_and_push_image = mock.AsyncMock()
    env._wait_for_container_exec_ready = mock.AsyncMock()
    env.ensure_dirs = mock.AsyncMock(return_value=None)
    env._upload_environment_dir_after_start = mock.AsyncMock()
    return env


class FleetTest(_FleetTestCase):
  """Tests for the process-wide fleet in harbor_env.harbor.fleet."""

  async def test_fleet_is_created_and_set_up_once_per_process(self):
    settings = fleet_lib.FleetSettings(namespace="ns", run_id="r")
    with self.assertLogs(fleet_lib.__name__, "WARNING") as logs:
      first = await fleet_lib.get_fleet(settings)
    self.assertIn("metadata server", logs.output[0])
    second = await fleet_lib.get_fleet(
        fleet_lib.FleetSettings(namespace="ns", run_id="r")
    )
    self.assertIs(first, second)
    self.assertEqual(len(_FakeFleet.instances), 1)
    self.assertEqual(_FakeFleet.instances[0].setup_calls, 1)
    self.assertEqual(_FakeFleet.instances[0].loaded_tasks, [])

  async def test_default_service_account_logs_warning(self):
    """Unset or default sandbox_service_account warns; dedicated SA stays quiet."""
    for sa in (None, "default"):
      with self.subTest(service_account=sa):
        fleet_lib.set_factories_for_testing(_FakeFleet, _fake_task)
        settings = fleet_lib.FleetSettings(
            namespace="ns",
            metadata_guard_image="registry/guard:1",
            service_account=sa,
        )
        with self.assertLogs(fleet_lib.__name__, "WARNING") as logs:
          await fleet_lib.get_fleet(settings)
        self.assertTrue(
            any("ServiceAccount" in msg for msg in logs.output), logs.output
        )

    fleet_lib.set_factories_for_testing(_FakeFleet, _fake_task)
    safe_settings = fleet_lib.FleetSettings(
        namespace="ns",
        metadata_guard_image="registry/guard:1",
        service_account="sandbox-sa",
    )
    with self.assertNoLogs(fleet_lib.__name__, "WARNING"):
      await fleet_lib.get_fleet(safe_settings)

  async def test_different_settings_in_one_process_raise(self):
    await fleet_lib.get_fleet(fleet_lib.FleetSettings(namespace="ns"))
    with self.assertRaisesRegex(ValueError, "different settings"):
      await fleet_lib.get_fleet(fleet_lib.FleetSettings(namespace="other"))

  async def test_failed_setup_is_not_cached(self):
    """A failed setup is dropped so the next call builds a new fleet."""
    settings = fleet_lib.FleetSettings(namespace="ns")

    def failing_factory(s: fleet_lib.FleetSettings) -> _FakeFleet:
      fleet = _FakeFleet(s)
      fleet.fail_setup = len(_FakeFleet.instances) == 1
      return fleet

    fleet_lib.set_factories_for_testing(failing_factory, _fake_task)
    with self.assertRaisesRegex(RuntimeError, "preflight failed"):
      await fleet_lib.get_fleet(settings)
    fleet = await fleet_lib.get_fleet(settings)
    self.assertEqual(len(_FakeFleet.instances), 2)
    self.assertIs(fleet, _FakeFleet.instances[1])

  async def test_setup_failure_after_caller_cancelled_is_not_cached(self):
    """A setup that fails after its only caller timed out is still dropped."""
    settings = fleet_lib.FleetSettings(namespace="ns")
    release = asyncio.Event()

    class _SlowFailingFleet(_FakeFleet):

      async def setup(self) -> None:
        """Fails only after the caller has timed out."""
        await release.wait()
        raise RuntimeError("preflight failed")

    def factory(s: fleet_lib.FleetSettings) -> _FakeFleet:
      if not _FakeFleet.instances:
        return _SlowFailingFleet(s)
      return _FakeFleet(s)

    fleet_lib.set_factories_for_testing(factory, _fake_task)
    with self.assertRaises(asyncio.TimeoutError):
      await asyncio.wait_for(fleet_lib.get_fleet(settings), timeout=0.01)
    release.set()
    for _ in range(10):  # Let the shielded setup task fail.
      await asyncio.sleep(0)
    fleet = await fleet_lib.get_fleet(settings)
    self.assertEqual(len(_FakeFleet.instances), 2)
    self.assertIs(fleet, _FakeFleet.instances[1])

  async def test_cancelled_setup_is_not_cached(self):
    settings = fleet_lib.FleetSettings(namespace="ns")
    release = asyncio.Event()

    class _BlockedFleet(_FakeFleet):

      async def setup(self) -> None:
        """Never finishes on its own; the test cancels it."""
        await release.wait()

    def factory(s: fleet_lib.FleetSettings) -> _FakeFleet:
      if not _FakeFleet.instances:
        return _BlockedFleet(s)
      return _FakeFleet(s)

    fleet_lib.set_factories_for_testing(factory, _fake_task)
    first = asyncio.ensure_future(fleet_lib.get_fleet(settings))
    await asyncio.sleep(0)
    fleet_lib._fleet_ready.cancel()
    with self.assertRaises(asyncio.CancelledError):
      await first
    fleet = await fleet_lib.get_fleet(settings)
    self.assertIs(fleet, _FakeFleet.instances[1])

  async def test_manifest_tasks_are_planned_at_setup(self):
    manifest = self.tmp / "manifest.json"
    manifest.write_text(
        json.dumps({"task-a": "reg/img-a:1", "task-b": "reg/img-b:1"})
    )
    await fleet_lib.get_fleet(
        fleet_lib.FleetSettings(namespace="ns", task_manifest=str(manifest))
    )
    self.assertEqual(
        _FakeFleet.instances[0].loaded_tasks,
        [
            {"id": "task-a", "image": "reg/img-a:1", "metadata": {}},
            {"id": "task-b", "image": "reg/img-b:1", "metadata": {}},
        ],
    )

  async def _window_with(self, manifest: dict[str, str], size: int, warmer):
    """Sets up a fleet whose warm window drives `warmer`; returns the window."""
    # A new file per call: manifests are cached by path.
    path = self.tmp / f"manifest-{len(_FakeFleet.instances)}.json"
    path.write_text(json.dumps(manifest))
    fleet_lib.set_factories_for_testing(
        _FakeFleet, _fake_task, lambda fleet: warmer
    )
    await fleet_lib.get_fleet(
        fleet_lib.FleetSettings(
            namespace="ns",
            task_manifest=str(path),
            warm_window=size,
            ready_timeout_s=60,
        )
    )
    return fleet_lib._window  # pylint: disable=protected-access

  def _calls(self, window, warmer) -> list[tuple[str, Any]]:
    """The warmer calls made so far (after the window's queued work)."""
    window._executor.submit(lambda: None).result()  # pylint: disable=protected-access
    out = [(c[0], c.args[0]) for c in warmer.mock_calls]
    warmer.reset_mock()
    return out

  async def test_warm_window_warms_ahead_and_follows_claims(self):
    """Only the next unclaimed images stay warm; a pool goes after release."""
    warmer = mock.Mock()
    warmer.add.return_value = mock.Mock(errors={})
    with self.assertLogs(fleet_lib.__name__, "INFO") as logs:
      window = await self._window_with(
          {f"task-{c}": f"reg/img-{c}:1" for c in "abcd"}, 2, warmer
      )
    self.assertIn("warming 2 of 4 ahead", logs.output[-1])
    self.assertEqual(self.only_fleet().loaded_tasks, [])
    calls = lambda: self._calls(window, warmer)
    self.assertEqual(
        calls(),
        [
            ("add", "reg/img-a:1"),
            ("add", "reg/img-b:1"),
            ("wait_ready", ["reg/img-a:1", "reg/img-b:1"]),
        ],
    )
    fleet_lib.note_claiming("reg/img-a:1")
    self.assertEqual(calls(), [("add", "reg/img-c:1")])
    fleet_lib.note_claiming("reg/img-a:1")  # A second attempt of task-a.
    fleet_lib.note_released("reg/img-a:1")
    self.assertEqual(calls(), [])  # One claim of img-a is still live.
    fleet_lib.note_released("reg/img-a:1")
    self.assertEqual(calls(), [("finish", "reg/img-a:1")])
    fleet_lib.note_claiming("reg/other:1")  # Not in the manifest.
    fleet_lib.note_released("reg/other:1")
    self.assertEqual(calls(), [])
    fleet_lib.note_claiming("reg/img-b:1")
    self.assertEqual(calls(), [("add", "reg/img-d:1")])

  async def test_cold_claims_warm_first_and_their_pools_go(self):
    """Out-of-order and repeat claims get a pool first, which goes after."""
    warmer = mock.Mock()
    warmer.add.return_value = mock.Mock(errors={})
    window = await self._window_with(
        {f"task-{c}": f"reg/img-{c}:1" for c in "abc"}, 1, warmer
    )
    calls = lambda: self._calls(window, warmer)
    calls()
    fleet_lib.note_claiming("reg/img-c:1")  # Out of order: window is a.
    self.assertEqual(calls(), [("add", "reg/img-c:1")])
    fleet_lib.note_released("reg/img-c:1")
    self.assertEqual(calls(), [("finish", "reg/img-c:1")])
    fleet_lib.note_claiming("reg/img-c:1")  # A retry after its pool went.
    self.assertEqual(calls(), [("add", "reg/img-c:1")])
    fleet_lib.note_released("reg/img-c:1")
    self.assertEqual(calls(), [("finish", "reg/img-c:1")])

  async def test_shared_image_pool_stays_for_its_unclaimed_tasks(self):
    """A pool serving two manifest tasks stays until both were claimed."""
    warmer = mock.Mock()
    warmer.add.return_value = mock.Mock(errors={})
    window = await self._window_with(
        {"task-a": "reg/img-x:1", "task-b": "reg/img-x:1"}, 1, warmer
    )
    calls = lambda: self._calls(window, warmer)
    self.assertEqual(
        calls(), [("add", "reg/img-x:1"), ("wait_ready", ["reg/img-x:1"])]
    )
    fleet_lib.note_claiming("reg/img-x:1")
    fleet_lib.note_released("reg/img-x:1")
    self.assertEqual(calls(), [])  # task-b has not claimed yet.
    fleet_lib.note_claiming("reg/img-x:1")
    fleet_lib.note_released("reg/img-x:1")
    self.assertEqual(calls(), [("finish", "reg/img-x:1")])

  async def test_warm_failures_raise(self):
    """A pool that cannot be created fails setup or the claim, not a wait."""
    warmer = mock.Mock()
    warmer.add.return_value = mock.Mock(errors={"reg/img-a:1": "403"})
    with self.assertRaisesRegex(RuntimeError, "could not warm.*403"):
      await self._window_with({"task-a": "reg/img-a:1"}, 1, warmer)
    warmer.wait_ready.assert_not_called()
    warmer = mock.Mock()
    warmer.add.return_value = mock.Mock(errors={})
    window = await self._window_with(
        {"task-a": "reg/img-a:1", "task-b": "reg/img-b:1"}, 1, warmer
    )
    self._calls(window, warmer)
    warmer.add.return_value = mock.Mock(errors={"reg/img-b:1": "owned"})
    with self.assertRaisesRegex(RuntimeError, "img-b.*owned"):
      fleet_lib.note_claiming("reg/img-b:1")
    warmer.add.return_value = mock.Mock(errors={})
    fleet_lib.note_released("reg/img-b:1")  # The caller's rollback.
    fleet_lib.note_claiming("reg/img-b:1")  # Retried, not marked warm.
    self.assertIn(("add", "reg/img-b:1"), self._calls(window, warmer))

  def test_default_warmer_fails_fast(self):
    """The real warmer raises pool-name collisions instead of recording them."""
    fake = types.ModuleType("agent_sandbox_rl.lookahead")
    fake.LookaheadWarmer = mock.Mock()
    with mock.patch.dict(
        sys.modules,
        {
            "agent_sandbox_rl": types.ModuleType("agent_sandbox_rl"),
            "agent_sandbox_rl.lookahead": fake,
        },
    ):
      sys.modules["agent_sandbox_rl"].lookahead = fake
      fleet_lib._default_warmer_factory("fleet")  # pylint: disable=protected-access
    fake.LookaheadWarmer.assert_called_once_with(
        "fleet", register_images=True, fail_fast=True
    )

  async def test_claim_only_plans_and_warms_nothing(self):
    """Claim-only workers leave the warming to the orchestrator."""
    manifest = self.tmp / "manifest-claim.json"
    manifest.write_text(json.dumps({"task-a": "reg/img-a:1"}))
    warmer_factory = mock.Mock()
    fleet_lib.set_factories_for_testing(_FakeFleet, _fake_task, warmer_factory)
    with self.assertLogs(fleet_lib.__name__, "INFO") as logs:
      await fleet_lib.get_fleet(
          fleet_lib.FleetSettings(
              namespace="ns", task_manifest=str(manifest), claim_only=True
          )
      )
    self.assertIn("claim only", logs.output[-1])
    self.assertEqual(self.only_fleet().loaded_tasks, [])
    self.assertIsNone(fleet_lib._window)  # pylint: disable=protected-access
    warmer_factory.assert_not_called()
    with self.assertRaisesRegex(ValueError, "exclude each other"):
      fleet_lib.FleetSettings(namespace="ns", claim_only=True, warm_window=2)

  def test_start_warmer_sets_up_a_fleet_with_no_tasks(self):
    """The orchestrator's warmer: empty plan, set up, capped per image."""
    fake = types.ModuleType("agent_sandbox_rl.lookahead")
    fake.LookaheadWarmer = mock.Mock()
    fleet = mock.Mock()
    settings = fleet_lib.FleetSettings(namespace="ns", run_id="r")
    with mock.patch.dict(
        sys.modules,
        {
            "agent_sandbox_rl": types.ModuleType("agent_sandbox_rl"),
            "agent_sandbox_rl.lookahead": fake,
        },
    ), mock.patch.object(fleet_lib, "sync_fleet", return_value=fleet) as sync:
      sys.modules["agent_sandbox_rl"].lookahead = fake
      warmer = fleet_lib.start_warmer(settings, 8)
    sync.assert_called_once_with(settings)
    self.assertEqual(
        fleet.mock_calls, [mock.call.load_tasks([]), mock.call.setup()]
    )
    fake.LookaheadWarmer.assert_called_once_with(
        fleet, cap=8, register_images=True
    )
    self.assertIs(warmer, fake.LookaheadWarmer.return_value)

  def test_start_warmer_logs_security_warnings(self):
    """start_warmer warns on missing guard or default SA; quiet when set."""
    fake = types.ModuleType("agent_sandbox_rl.lookahead")
    fake.LookaheadWarmer = mock.Mock()

    def run_warmer(settings: fleet_lib.FleetSettings) -> None:
      with mock.patch.dict(
          sys.modules,
          {
              "agent_sandbox_rl": types.ModuleType("agent_sandbox_rl"),
              "agent_sandbox_rl.lookahead": fake,
          },
      ), mock.patch.object(fleet_lib, "sync_fleet", return_value=mock.Mock()):
        sys.modules["agent_sandbox_rl"].lookahead = fake
        fleet_lib.start_warmer(settings, 8)

    with self.assertLogs(fleet_lib.__name__, "WARNING") as logs:
      run_warmer(
          fleet_lib.FleetSettings(namespace="ns", service_account="sandbox-sa")
      )
    self.assertTrue(
        any("metadata_guard_image" in msg for msg in logs.output), logs.output
    )
    self.assertFalse(
        any("ServiceAccount" in msg for msg in logs.output), logs.output
    )

    for sa in (None, "default"):
      with self.subTest(service_account=sa):
        with self.assertLogs(fleet_lib.__name__, "WARNING") as logs:
          run_warmer(
              fleet_lib.FleetSettings(
                  namespace="ns",
                  metadata_guard_image="registry/guard:1",
                  service_account=sa,
              )
          )
        self.assertTrue(
            any("ServiceAccount" in msg for msg in logs.output), logs.output
        )
        self.assertFalse(
            any("metadata_guard_image" in msg for msg in logs.output),
            logs.output,
        )

    with self.assertNoLogs(fleet_lib.__name__, "WARNING"):
      run_warmer(
          fleet_lib.FleetSettings(
              namespace="ns",
              metadata_guard_image="registry/guard:1",
              service_account="sandbox-sa",
          )
      )

  def test_environment_fleet_settings_match_the_environments(self):
    """The orchestrator derives the workers' exact fleet settings."""
    ek = {
        "namespace": "harbor-env",
        "run_id": "run-1",
        "node_selector": "pool=sandbox",
        "node_tolerations": "workload=sandbox:NoSchedule",
        "created_by": "job",
        "in_cluster": True,
        "max_warmpool_size": 16,
        "sandbox_service_account": "sandbox-sa",
        "metadata_guard_image": "guard:1",
        "egress_enforced": True,
        "claim_only": True,
    }
    env = self.make_env("task-s", **ek)
    self.assertEqual(
        agent_sandbox_env.environment_fleet_settings(ek), env.fleet_settings
    )
    self.assertTrue(env.fleet_settings.claim_only)
    self.assertTrue(env.fleet_settings.no_network)
    dyn_ek = {
        **{k: v for k, v in ek.items() if k != "egress_enforced"},
        "dynamic_network_policy": True,
    }
    dyn_env = self.make_env("task-s-dyn", **dyn_ek)
    self.assertEqual(
        agent_sandbox_env.environment_fleet_settings(dyn_ek),
        dyn_env.fleet_settings,
    )
    self.assertTrue(dyn_env.fleet_settings.dynamic_network)
    with self.assertRaisesRegex(ValueError, "namespace"):
      agent_sandbox_env.environment_fleet_settings({"run_id": "r"})

  async def test_env_reports_claims_and_releases_to_the_window(self):
    """AgentSandboxEnvironment tells the window before its claim and after."""
    manifest = self.tmp / "manifest.json"
    manifest.write_text(json.dumps({"task-w": "reg/img-w:1"}))
    warmer = mock.Mock()
    warmer.add.return_value = mock.Mock(errors={})
    fleet_lib.set_factories_for_testing(
        _FakeFleet, _fake_task, lambda fleet: warmer
    )
    env = self.make_env("task-w", task_manifest=str(manifest), warm_window=4)
    self.assertEqual(env._fleet_settings.warm_window, 4)  # pylint: disable=protected-access
    image = env._get_image_url()  # pylint: disable=protected-access
    with mock.patch.object(
        fleet_lib, "note_claiming"
    ) as claiming, mock.patch.object(fleet_lib, "note_released") as released:
      await env.start(force_build=False)
      claiming.assert_called_once_with(image)
      released.assert_not_called()
      await env.stop(delete=True)
      released.assert_called_once_with(image)

  async def test_failed_claim_or_setup_releases_the_window_count(self):
    """A failed acquire, or a failure right after it, undoes the count."""
    manifest = self.tmp / "manifest.json"
    manifest.write_text(json.dumps({"task-f": "reg/img-f:1"}))
    env = self.make_env("task-f", task_manifest=str(manifest))
    image = env._get_image_url()  # pylint: disable=protected-access
    await fleet_lib.get_fleet(env._fleet_settings)  # pylint: disable=protected-access
    fleet = self.only_fleet()
    with mock.patch.object(fleet_lib, "note_released") as released:
      with mock.patch.object(
          fleet, "acquire", mock.AsyncMock(side_effect=RuntimeError("quota"))
      ):
        with self.assertRaisesRegex(RuntimeError, "quota"):
          await env.start(force_build=False)
      released.assert_called_once_with(image)
      released.reset_mock()
      env._record_claim = mock.AsyncMock(side_effect=asyncio.CancelledError)  # pylint: disable=protected-access
      with self.assertRaises(asyncio.CancelledError):
        await env.start(force_build=False)
      released.assert_called_once_with(image)
      self.assertEqual(len(fleet.released), 1)  # The claim was released.

  async def _start_with_acquire(
      self, *outcomes: Any
  ) -> tuple[agent_sandbox_env.AgentSandboxEnvironment, mock.AsyncMock, Any]:
    """Starts an env whose claims return or raise `outcomes` in order."""
    _FakeFleet.instances = []
    fleet_lib.set_factories_for_testing(_FakeFleet, _fake_task)
    self.starts = getattr(self, "starts", 0) + 1
    env = self.make_env(f"task-r{self.starts}")
    await fleet_lib.get_fleet(env._fleet_settings)  # pylint: disable=protected-access
    fleet = self.only_fleet()
    acquire = mock.AsyncMock(side_effect=list(outcomes))
    self.enterContext(mock.patch.object(fleet, "acquire", acquire))
    self.enterContext(
        mock.patch.object(
            agent_sandbox_env, "_ACQUIRE_RETRY_DELAYS_SEC", (0.0, 0.0)
        )
    )
    released = self.enterContext(mock.patch.object(fleet_lib, "note_released"))
    claiming = self.enterContext(mock.patch.object(fleet_lib, "note_claiming"))
    error = None
    try:
      await env.start(force_build=False)
    except BaseException as e:  # pylint: disable=broad-exception-caught
      error = e
    self.assertEqual(claiming.call_count, 1)
    self.assertEqual(released.call_count, 0 if error is None else 1)
    return env, acquire, error

  async def test_transient_claim_errors_are_retried(self):
    """API errors and a missing warm pool get new claims; one log entry."""
    handle = _FakeHandle(pod_name="sandbox-pod-r", claim_name="claim-r")
    env, acquire, error = await self._start_with_acquire(
        _ApiException(503),
        _k8s_sandbox_error("SandboxWarmPoolNotFoundError", "pool gone"),
        handle,
    )
    self.assertIsNone(error)
    self.assertEqual(acquire.await_count, 3)
    self.assertEqual(env.claim_name, "claim-r")
    (entry,) = claim_stats.load([env.trial_paths.trial_dir])
    self.assertEqual(entry["claim"], "claim-r")

  async def test_final_claim_errors_are_not_retried(self):
    """Fail-fast verdicts, other API errors and cancellation raise at once."""
    for outcome in (
        _sandbox_start_error(),
        _ApiException(403),
        RuntimeError("quota"),
        asyncio.CancelledError(),
    ):
      with self.subTest(error=type(outcome).__name__):
        _, acquire, error = await self._start_with_acquire(outcome)
        # A cancelled claim task surfaces as a new CancelledError.
        self.assertIsInstance(error, type(outcome))
        if not isinstance(outcome, asyncio.CancelledError):
          self.assertIs(error, outcome)
        self.assertEqual(acquire.await_count, 1)

  async def test_claim_retries_run_out_with_the_last_error(self):
    last = ConnectionResetError("reset 3")
    _, acquire, error = await self._start_with_acquire(
        ConnectionResetError("reset 1"), _ApiException(429), last
    )
    self.assertIs(error, last)
    self.assertEqual(acquire.await_count, 3)

  def test_transient_acquire_errors(self):
    cases = [
        (_ApiException(409), True),
        (_ApiException(429), True),
        (_ApiException(500), True),
        (_ApiException(503), True),
        (_ApiException(403), False),
        (_ApiException(404), False),
        (_k8s_sandbox_error("SandboxWarmPoolNotFoundError", "x"), True),
        (_k8s_sandbox_error("SandboxTemplateNotFoundError", "x"), True),
        (_k8s_sandbox_error("SandboxNotReadyError", "timed out"), False),
        (ConnectionResetError("reset"), True),
        (
            RuntimeError(
                "('Connection aborted.', ConnectionResetError(104,"
                " 'Connection reset by peer'))"
            ),
            True,
        ),
        (_sandbox_start_error(), False),
        (_fleet_error("PreflightError", "connection reset by peer"), False),
        (RuntimeError("quota"), False),
    ]
    for error, transient in cases:
      with self.subTest(error=f"{type(error).__name__}: {error}"):
        self.assertIs(
            agent_sandbox_env.is_transient_acquire_error(error), transient
        )

  async def _cancel_start_during_claim(
      self, late_outcome: Any, release_error: Exception | None = None
  ) -> tuple[_FakeFleet, mock.Mock, asyncio.Event, asyncio.Event]:
    """Cancels start() while the claim's worker thread runs, then finishes it.

    The fake claims like agent-sandbox-rl's AsyncSandboxFleet: in a thread
    that cancelling the awaiting task does not stop.

    Args:
      late_outcome: What the claim returns (or raises) after the cancel.
      release_error: Raised by fleet.release, if set.

    Returns:
      The fleet, the `note_released` mock, an event set when the abandoned
      claim finished, and one set on fleet.release.
    """
    env = self.make_env("task-late")
    await fleet_lib.get_fleet(env._fleet_settings)  # pylint: disable=protected-access
    fleet = self.only_fleet()
    started, finish = threading.Event(), threading.Event()
    claim_done, released = asyncio.Event(), asyncio.Event()

    def blocking_claim() -> _FakeHandle:
      started.set()
      finish.wait(30)
      if isinstance(late_outcome, BaseException):
        raise late_outcome
      return late_outcome

    async def acquire(task: dict[str, Any]) -> _FakeHandle:
      del task
      loop = asyncio.get_running_loop()
      return await loop.run_in_executor(None, blocking_claim)

    async def release(handle: _FakeHandle) -> None:
      fleet.released.append(handle)
      released.set()
      if release_error is not None:
        raise release_error

    real_callback = agent_sandbox_env._release_late_claim  # pylint: disable=protected-access

    def callback(*args: Any) -> None:
      real_callback(*args)
      claim_done.set()

    self.enterContext(mock.patch.object(fleet, "acquire", acquire))
    self.enterContext(mock.patch.object(fleet, "release", release))
    self.enterContext(
        mock.patch.object(agent_sandbox_env, "_release_late_claim", callback)
    )
    note_released = self.enterContext(
        mock.patch.object(fleet_lib, "note_released")
    )
    start = asyncio.ensure_future(env.start(force_build=False))
    self.assertTrue(await asyncio.to_thread(started.wait, 30))
    start.cancel()
    with self.assertRaises(asyncio.CancelledError):
      await start
    self.assertEqual(note_released.call_count, 1)
    self.assertEqual(fleet.released, [])
    self.assertIsNone(env.claim_name)
    finish.set()
    await asyncio.wait_for(claim_done.wait(), 30)
    return fleet, note_released, claim_done, released

  async def test_sandbox_claimed_after_cancel_is_released(self):
    """A trial that stops waiting does not leak the claim made afterwards."""
    late = _FakeHandle(pod_name="sandbox-pod-late", claim_name="claim-late")
    with self.assertLogs(level="WARNING") as logs:
      fleet, note_released, _, released = await self._cancel_start_during_claim(
          late
      )
      await asyncio.wait_for(released.wait(), 30)
      # fleet.release has started; let the release task finish and leave
      # _LATE_RELEASES, which later tests expect to be empty.
      await asyncio.gather(*agent_sandbox_env._LATE_RELEASES)  # pylint: disable=protected-access
    self.assertEqual(fleet.released, [late])
    self.assertEqual(note_released.call_count, 1)  # Counted once, at cancel.
    self.assertIn("claim-late", "\n".join(logs.output))

  async def test_sandbox_claimed_as_the_wait_is_cancelled_is_released(self):
    """A claim that finishes just as its wait is cancelled is not leaked."""
    env = self.make_env("task-race")
    await fleet_lib.get_fleet(env._fleet_settings)  # pylint: disable=protected-access
    fleet = self.only_fleet()
    claimed = asyncio.get_running_loop().create_future()

    async def acquire(task: dict[str, Any]) -> _FakeHandle:
      del task
      return await claimed

    async def release(handle: _FakeHandle) -> None:
      fleet.released.append(handle)

    self.enterContext(mock.patch.object(fleet, "acquire", acquire))
    self.enterContext(mock.patch.object(fleet, "release", release))
    late = _FakeHandle(pod_name="sandbox-pod-race", claim_name="claim-race")
    waiting = asyncio.ensure_future(env._acquire(fleet, {"id": "task-race"}))  # pylint: disable=protected-access
    await asyncio.sleep(0)  # `waiting` awaits the shielded claim.
    await asyncio.sleep(0)  # The claim awaits `claimed`.
    # The claim finishes and the wait is cancelled before `waiting` resumes,
    # so the claim is already done when the CancelledError arrives.
    claimed.set_result(late)
    waiting.cancel()
    with self.assertLogs(level="WARNING") as logs:
      with self.assertRaises(asyncio.CancelledError):
        await waiting
      await asyncio.gather(*agent_sandbox_env._LATE_RELEASES)  # pylint: disable=protected-access
    self.assertEqual(fleet.released, [late])
    self.assertIn("claim-race", "\n".join(logs.output))

  async def test_failed_late_release_is_logged_not_raised(self):
    late = _FakeHandle(pod_name="sandbox-pod-late", claim_name="claim-late")
    with self.assertLogs(level="WARNING") as logs:
      fleet, _, _, released = await self._cancel_start_during_claim(
          late, release_error=RuntimeError("api server unavailable")
      )
      await asyncio.wait_for(released.wait(), 30)
      await asyncio.gather(*agent_sandbox_env._LATE_RELEASES)  # pylint: disable=protected-access
    self.assertEqual(fleet.released, [late])
    self.assertIn("api server unavailable", "\n".join(logs.output))

  async def test_failed_claim_after_cancel_releases_nothing(self):
    """A claim that fails after the cancel has nothing to release."""
    fleet, _, _, released = await self._cancel_start_during_claim(
        RuntimeError("quota")
    )
    self.assertFalse(agent_sandbox_env._LATE_RELEASES)  # pylint: disable=protected-access
    self.assertFalse(released.is_set())
    self.assertEqual(fleet.released, [])

  async def test_cancelled_release_still_reports_to_the_window(self):
    """A cancelled release still decrements the window count."""
    env = self.make_env("task-c")
    await env.start(force_build=False)
    fleet = self.only_fleet()
    with mock.patch.object(
        fleet, "release", mock.AsyncMock(side_effect=asyncio.CancelledError)
    ), mock.patch.object(fleet_lib, "note_released") as released:
      with self.assertRaises(asyncio.CancelledError):
        await env.stop(delete=True)
    released.assert_called_once()

  def test_malformed_manifest_raises(self):
    for content in ('["reg/img:1"]', '{"task-a": ""}', '{"task-a": 3}'):
      with self.subTest(content=content):
        manifest = self.tmp / "bad.json"
        manifest.write_text(content)
        with self.assertRaisesRegex(ValueError, "task id -> image"):
          fleet_lib.load_task_manifest(manifest)

  def test_settings_validation(self):
    with self.assertRaisesRegex(ValueError, "namespace"):
      fleet_lib.FleetSettings(namespace="")
    with self.assertRaisesRegex(ValueError, "max_concurrent"):
      fleet_lib.FleetSettings(namespace="ns", max_concurrent=0)
    with self.assertRaisesRegex(ValueError, "max_warmpool_size"):
      fleet_lib.FleetSettings(namespace="ns", max_warmpool_size=0)
    with self.assertRaisesRegex(ValueError, "warm_window"):
      fleet_lib.FleetSettings(namespace="ns", warm_window=-1)
    with self.assertRaisesRegex(ValueError, "termination_grace_seconds"):
      fleet_lib.FleetSettings(namespace="ns", termination_grace_seconds=-1)
    for empty in ({"cpu_request": ""}, {"memory_request": ""}):
      with self.assertRaisesRegex(ValueError, "must be non-empty"):
        fleet_lib.FleetSettings(namespace="ns", **empty)

  def test_settings_reject_empty_created_by(self):
    with self.assertRaisesRegex(ValueError, "created_by"):
      fleet_lib.FleetSettings(namespace="ns", created_by="")

  def test_settings_copy_node_selector(self):
    selector = {"pool": "sandbox"}
    settings = fleet_lib.FleetSettings(namespace="ns", node_selector=selector)
    selector["pool"] = "changed"
    self.assertEqual(settings.node_selector, {"pool": "sandbox"})

  def test_settings_copy_tolerations(self):
    toleration = {"key": "workload", "operator": "Exists"}
    settings = fleet_lib.FleetSettings(namespace="ns", tolerations=[toleration])
    toleration["key"] = "changed"
    self.assertEqual(
        settings.tolerations, ({"key": "workload", "operator": "Exists"},)
    )

  def test_settings_validates_tolerations(self):
    """Direct FleetSettings construction validates toleration entries."""
    valid = fleet_lib.FleetSettings(
        namespace="ns",
        tolerations=[
            {"operator": "Exists"},
            {
                "key": "gpu",
                "operator": "Equal",
                "value": "true",
                "effect": "NoExecute",
                "tolerationSeconds": 300,
            },
            {
                "key": "cpu",
                "operator": "Exists",
                "value": "",
                "tolerationSeconds": None,
            },
        ],
    )
    self.assertEqual(len(valid.tolerations), 3)
    for bad in (
        [1],
        [{1: "a"}],
        [{"key": 123, "operator": "Exists"}],
        [{"key": "gpu", "operator": "Equals"}],
        [{"key": "gpu", "operator": "Exists", "value": "true"}],
        [{"key": "gpu", "effect": "bad"}],
        [{"key": "gpu", "tolerationSeconds": "300"}],
        [{"key": "gpu", "tolerationSeconds": True}],
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          fleet_lib.FleetSettings(namespace="ns", tolerations=bad)


class AgentSandboxEnvironmentTest(_FleetTestCase):
  """Tests for AgentSandboxEnvironment's claim lifecycle and options."""

  async def test_start_claims_a_sandbox_for_the_task_image(self):
    """start() claims the task image's sandbox and targets its pod."""
    env = self.make_env()
    await env.start(force_build=False)

    fleet = self.only_fleet()
    ((task, handle),) = fleet.acquired
    self.assertEqual(task["id"], "swebench__django-1")
    self.assertEqual(task["image"], env._get_image_url())
    self.assertEqual(
        task["metadata"], {"session_id": "swebench__django-1__abc123"}
    )
    # GKEEnvironment's exec / upload / download now address the claimed pod.
    self.assertEqual(env.pod_name, handle.pod_name)
    self.assertEqual(env.namespace, "harbor-env")
    self.assertEqual(env.claim_name, handle.claim_name)
    env._build_and_push_image.assert_not_awaited()
    env._wait_for_container_exec_ready.assert_awaited_once()
    env.ensure_dirs.assert_awaited_once()
    env._upload_environment_dir_after_start.assert_awaited_once()

  async def test_start_records_warm_and_cold_claims(self):
    """The claim log says whether the claimed pod predates the request."""
    long_ago = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    future = datetime.datetime(2100, 1, 1, tzinfo=datetime.timezone.utc)
    for name, created, warm in (
        ("task-warm", long_ago, True),
        ("task-cold", future, False),
    ):
      with self.subTest(warm=warm):
        env = self.make_env(name)
        env._core_api = mock.Mock()
        env._core_api.read_namespaced_pod.return_value.metadata.creation_timestamp = (
            created
        )
        await env.start(force_build=False)
        (entry,) = claim_stats.load([env.trial_paths.trial_dir])
        self.assertIs(entry["warm"], warm)
        self.assertEqual(entry["environment"], name)
        self.assertEqual(entry["claim"], env.claim_name)
        self.assertFalse(entry["planned"])
        self.assertGreaterEqual(entry["acquire_s"], 0)

  async def test_pod_created_in_the_request_second_is_cold(self):
    """creationTimestamp has whole seconds; a later pod in that second is cold."""
    requested = datetime.datetime(
        2026, 11, 2, 1, 3, 22, 400000, tzinfo=datetime.timezone.utc
    )
    created = requested.replace(microsecond=0)  # A pod made at 01:03:22.700.
    env = self.make_env("task-same-second")
    env._core_api = mock.Mock()
    env._core_api.read_namespaced_pod.return_value.metadata.creation_timestamp = (
        created
    )
    clock = self.enterContext(
        mock.patch.object(agent_sandbox_env.datetime, "datetime", wraps=None)
    )
    clock.now.return_value = requested
    await env.start(force_build=False)
    (entry,) = claim_stats.load([env.trial_paths.trial_dir])
    self.assertIs(entry["warm"], False)
    self.assertEqual(entry["requested_at"], requested.isoformat())

  async def test_driver_pod_owns_claims_and_the_run_once(self):
    """Each claim is owned; the run's pools/templates once per process."""
    agent_sandbox_env._OWNED_RUNS.clear()
    self.addCleanup(agent_sandbox_env._OWNED_RUNS.clear)
    manifest = self.tmp / "owned.json"
    probe = self.make_env("task-own-1")
    manifest.write_text(json.dumps({"task-own-1": probe._get_image_url()}))
    fleet_lib._load_task_manifest_cached.cache_clear()
    api = mock.Mock()
    api.list_namespaced_custom_object.return_value = {"items": []}
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"resourceVersion": "1"}
    }
    for name in ("task-own-1", "task-own-1b"):
      env = self.make_env(
          name if name != "task-own-1" else "task-own-1x",
          owner_pod="driver-0:uid-9",
          task_manifest=str(manifest),
      )
      env._custom_objects_api = mock.Mock(return_value=api)
      await env.start(force_build=False)
    claims = [
        c.args[4]
        for c in api.patch_namespaced_custom_object.call_args_list
        if c.args[3] == "sandboxclaims"
    ]
    self.assertEqual(claims, ["claim-0", "claim-1"])
    # Images not in the manifest create on-demand pools, so the run is
    # re-scanned after those claims.
    self.assertEqual(api.list_namespaced_custom_object.call_count, 4)

  async def test_ownership_failure_does_not_fail_the_trial(self):
    agent_sandbox_env._OWNED_RUNS.clear()
    self.addCleanup(agent_sandbox_env._OWNED_RUNS.clear)
    env = self.make_env("task-own-err", owner_pod="driver-0:uid-9")
    env._custom_objects_api = mock.Mock(side_effect=RuntimeError("403"))
    await env.start(force_build=False)
    self.assertIsNotNone(env.claim_name)

  async def test_claim_ownership_failure_still_owns_run_pools(self):
    """A 403 on patching a SandboxClaim does not skip owning warm pools."""
    agent_sandbox_env._OWNED_RUNS.clear()
    self.addCleanup(agent_sandbox_env._OWNED_RUNS.clear)
    api = mock.Mock()
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"resourceVersion": "1"}
    }
    api.list_namespaced_custom_object.side_effect = [
        {"items": [{"metadata": {"name": "wp-1"}}]},
        {"items": []},
    ]

    def patch_custom_object(group, version, ns, plural, name, body, **kwargs):
      del group, version, ns, name, body, kwargs
      if plural == "sandboxclaims":
        raise RuntimeError("403 Forbidden")

    api.patch_namespaced_custom_object.side_effect = patch_custom_object
    env = self.make_env("task-own-claim-403", owner_pod="driver-0:uid-9")
    env._custom_objects_api = mock.Mock(return_value=api)
    await env.start(force_build=False)
    patched = [
        (c.args[3], c.args[4])
        for c in api.patch_namespaced_custom_object.call_args_list
    ]
    self.assertIn(("sandboxwarmpools", "wp-1"), patched)

  async def test_manifest_lookup_failure_in_own_fleet_resources_is_nonfatal(
      self,
  ):
    """A manifest read error during run ownership logs a warning, not raises."""
    agent_sandbox_env._OWNED_RUNS.clear()
    self.addCleanup(agent_sandbox_env._OWNED_RUNS.clear)
    api = mock.Mock()
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"resourceVersion": "1"}
    }
    env = self.make_env(
        "task-own-manifest-err",
        docker_image="registry/img:1",
        owner_pod="driver-0:uid-9",
    )
    env._custom_objects_api = mock.Mock(return_value=api)
    with mock.patch.object(
        fleet_lib,
        "manifest_images",
        side_effect=OSError("unreadable manifest"),
    ):
      await env._own_fleet_resources(_FakeHandle("sandbox-pod-0", "claim-0"))
    self.assertNotIn(("harbor-env", "run-1"), agent_sandbox_env._OWNED_RUNS)

  async def test_cancelled_own_run_discards_owned_run_key(self):
    """Cancellation during own_run discards key so later trials retry."""
    agent_sandbox_env._OWNED_RUNS.clear()
    self.addCleanup(agent_sandbox_env._OWNED_RUNS.clear)
    api = mock.Mock()
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"resourceVersion": "1"}
    }
    api.list_namespaced_custom_object.return_value = {"items": []}
    env1 = self.make_env("task-own-cancel-1", owner_pod="driver-0:uid-9")
    env1._custom_objects_api = mock.Mock(return_value=api)
    env2 = self.make_env("task-own-cancel-2", owner_pod="driver-0:uid-9")
    env2._custom_objects_api = mock.Mock(return_value=api)
    entered = asyncio.Event()
    release = threading.Event()
    self.addCleanup(release.set)
    loop = asyncio.get_running_loop()

    def slow_own_run(*args, **kwargs):
      del args, kwargs
      loop.call_soon_threadsafe(entered.set)
      release.wait(timeout=5)

    with mock.patch.object(
        fleet_lib,
        "manifest_images",
        return_value=frozenset({env1._get_image_url(), env2._get_image_url()}),
    ):
      with mock.patch.object(ownership, "own_run", side_effect=slow_own_run):
        task = asyncio.create_task(env1.start(force_build=False))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await task
      self.assertNotIn(("harbor-env", "run-1"), agent_sandbox_env._OWNED_RUNS)
      with mock.patch.object(ownership, "own_run") as retry_own_run:
        await env2.start(force_build=False)
      retry_own_run.assert_called_once()
      self.assertIn(("harbor-env", "run-1"), agent_sandbox_env._OWNED_RUNS)

  def test_owner_pod_is_validated(self):
    with self.assertRaisesRegex(ValueError, "name:uid"):
      self.make_env("task-bad-owner", owner_pod="no-uid")

  async def test_unreadable_pod_records_unknown_and_still_starts(self):
    env = self.make_env("task-unknown")
    env._core_api = mock.Mock()
    env._core_api.read_namespaced_pod.side_effect = RuntimeError("403")
    await env.start(force_build=False)
    self.assertIsNotNone(env.claim_name)
    (entry,) = claim_stats.load([env.trial_paths.trial_dir])
    self.assertIsNone(entry["warm"])

  async def test_start_builds_image_when_missing_or_forced(self):
    missing = self.make_env("task-missing")
    missing._image_exists.return_value = False
    await missing.start(force_build=False)
    missing._build_and_push_image.assert_awaited_once()

    forced = self.make_env("task-forced")
    await forced.start(force_build=True)
    forced._build_and_push_image.assert_awaited_once()
    forced._image_exists.assert_not_awaited()

  async def test_prebuilt_docker_image_is_claimed_without_a_build(self):
    """A task's docker_image is used as-is, even with a Dockerfile present."""
    image = "europe-west4-docker.pkg.dev/p/r/sweb@sha256:" + "a" * 64
    for dockerfile in (False, True):
      with self.subTest(dockerfile=dockerfile):
        env = self.make_env(
            f"task-prebuilt-{dockerfile}",
            docker_image=image,
            dockerfile=dockerfile,
        )
        self.assertEqual(env._get_image_url(), image)
        await env.start(force_build=False)
        task, _ = _FakeFleet.instances[0].acquired[-1]
        self.assertEqual(task["image"], image)
        env._image_exists.assert_not_awaited()
        env._build_and_push_image.assert_not_awaited()

  async def test_prebuilt_image_runs_its_manifest_copy(self):
    """A mirrored manifest's copy of a prebuilt image is claimed (warm hit)."""
    hub = "docker.io/swerebenchv2/takluyver-flit:210-6c6f05a"
    copy = (
        "us-central1-docker.pkg.dev/p/trellis/swerebenchv2/"
        "takluyver-flit:210-6c6f05a"
    )
    manifest = self.tmp / "mirrored.json"
    manifest.write_text(
        json.dumps({"trellis/task-mir": "reg/unrelated:9", "task-mir": copy})
    )
    fleet_lib._load_task_manifest_cached.cache_clear()
    env = self.make_env(
        "trellis/task-mir",
        docker_image=hub,
        dockerfile=False,
        task_manifest=str(manifest),
    )
    self.assertEqual(env._get_image_url(), copy)
    self.assertTrue(env._image_listed_in_manifest())
    await env.start(force_build=False)
    task, _ = self.only_fleet().acquired[-1]
    self.assertEqual(task["image"], copy)
    env._build_and_push_image.assert_not_awaited()

  def test_prebuilt_image_manifest_copy_matching_rules(self):
    """Matches own keys by exact full repo path and case-sensitive tag/digest."""
    hub = "docker.io/org/app:1"
    ar_prefix = "us-central1-docker.pkg.dev/p/r"
    digest = "@sha256:" + "b" * 64
    cases = (
        # (manifest, docker_image, expected image)
        # External -> AR and custom mirror matches.
        ({"task-m": f"{ar_prefix}/org/app:1"}, hub, f"{ar_prefix}/org/app:1"),
        ({"task-m": "reg/org/app:1"}, hub, "reg/org/app:1"),
        (
            {"task-m__x__verifier": f"{ar_prefix}/org/app:1"},
            hub,
            f"{ar_prefix}/org/app:1",
        ),
        # Exact match on own key stays unchanged.
        ({"task-m": hub, "other": f"{ar_prefix}/org/app:1"}, hub, hub),
        # Another task listing the unmirrored image does not block our mirror.
        (
            {"other-task": hub, "task-m": f"{ar_prefix}/org/app:1"},
            hub,
            f"{ar_prefix}/org/app:1",
        ),
        # Different org under the same task's keys (agent vs separate verifier)
        # must not cross-match even with identical final segment and tag.
        (
            {
                "task-m": f"{ar_prefix}/org1/app:1",
                "task-m__v__verifier": f"{ar_prefix}/org2/app:1",
            },
            "docker.io/org2/app:1",
            f"{ar_prefix}/org2/app:1",
        ),
        # Different registry (gcr.io vs ghcr.io) must not match.
        (
            {"task-m": f"{ar_prefix}/gcr.io/org/app:1"},
            "ghcr.io/org/app:1",
            "ghcr.io/org/app:1",
        ),
        # Stale manifest entry from another org must not match.
        (
            {"task-m": f"{ar_prefix}/oldorg/app:1"},
            "docker.io/neworg/app:1",
            "docker.io/neworg/app:1",
        ),
        # OCI tags are case-sensitive.
        (
            {"task-m": f"{ar_prefix}/org/app:v1"},
            "docker.io/org/app:V1",
            "docker.io/org/app:V1",
        ),
        (
            {"task-m": f"{ar_prefix}/org/app:V1"},
            "docker.io/org/app:V1",
            f"{ar_prefix}/org/app:V1",
        ),
        # Bare official image matches `library/<name>` mirror only.
        (
            {"task-m": f"{ar_prefix}/library/alpine:3.19"},
            "alpine:3.19",
            f"{ar_prefix}/library/alpine:3.19",
        ),
        (
            {"task-m": f"{ar_prefix}/other/alpine:3.19"},
            "alpine:3.19",
            "alpine:3.19",
        ),
        # AR-to-AR region mirror matches same project/repo/path only.
        (
            {"task-m": "us-central1-docker.pkg.dev/p/r/org/app:1"},
            "europe-west4-docker.pkg.dev/p/r/org/app:1",
            "us-central1-docker.pkg.dev/p/r/org/app:1",
        ),
        (
            {"task-m": "us-central1-docker.pkg.dev/other-p/r/org/app:1"},
            "europe-west4-docker.pkg.dev/p/r/org/app:1",
            "europe-west4-docker.pkg.dev/p/r/org/app:1",
        ),
        # Other tag, other name, other task must not match.
        ({"task-m": f"{ar_prefix}/org/app:2"}, hub, hub),
        ({"task-m": f"{ar_prefix}/org/other:1"}, hub, hub),
        ({"task-mm": f"{ar_prefix}/org/app:1"}, hub, hub),
        # Digest matches normalized non-Hub host + path (dropping source tag).
        (
            {"task-m": f"{ar_prefix}/ghcr.io/o/app{digest}"},
            f"ghcr.io/O/App:v{digest}",
            f"{ar_prefix}/ghcr.io/o/app{digest}",
        ),
        (
            {"task-m": f"{ar_prefix}/other/app{digest}"},
            f"ghcr.io/O/App:v{digest}",
            f"ghcr.io/O/App:v{digest}",
        ),
    )
    for i, (entries, image, expected) in enumerate(cases):
      with self.subTest(case=i):
        manifest = self.tmp / f"rules{i}.json"
        manifest.write_text(json.dumps(entries))
        fleet_lib._load_task_manifest_cached.cache_clear()
        env = self.make_env(
            f"rules{i}/task-m",
            docker_image=image,
            dockerfile=False,
            task_manifest=str(manifest),
        )
        self.assertEqual(env._get_image_url(), expected)
    no_manifest = self.make_env(
        "task-nomanifest", docker_image=hub, dockerfile=False
    )
    self.assertEqual(no_manifest._get_image_url(), hub)

  async def test_prebuilt_image_gets_its_workdir_created(self):
    """A prebuilt image need not contain the task's workdir (no WORKDIR)."""
    env = self.make_env(
        "task-prebuilt-workdir",
        docker_image="registry/prebuilt:1",
        dockerfile=False,
        workdir="/app",
    )
    env.exec = mock.AsyncMock(
        return_value=mock.Mock(return_code=0, stdout="", stderr="")
    )
    await env.start(force_build=False)
    env.exec.assert_awaited_once_with(
        agent_sandbox_env._ensure_workdir_command("/app"),
        cwd=".",
        user="root",
    )

    built = self.make_env("task-built-workdir", workdir="/app")
    built.exec = mock.AsyncMock()
    await built.start(force_build=False)
    built.exec.assert_not_awaited()

  async def test_force_build_builds_the_dockerfile_over_docker_image(self):
    env = self.make_env("task-both", docker_image="registry/prebuilt:1")
    await env.start(force_build=True)
    env._build_and_push_image.assert_awaited_once()
    task, _ = self.only_fleet().acquired[0]
    self.assertNotEqual(task["image"], "registry/prebuilt:1")
    self.assertIn("/trellis-tasks/task-both:", task["image"])

  async def test_force_build_keeps_docker_image_without_a_dockerfile(self):
    env = self.make_env(
        "task-image-only", docker_image="registry/prebuilt:1", dockerfile=False
    )
    await env.start(force_build=True)
    env._build_and_push_image.assert_not_awaited()
    task, _ = self.only_fleet().acquired[0]
    self.assertEqual(task["image"], "registry/prebuilt:1")

  async def test_failed_post_claim_setup_releases_the_claim(self):
    env = self.make_env()
    env.ensure_dirs.return_value = mock.Mock(
        return_code=1, stdout="", stderr="read-only file system"
    )
    with self.assertRaisesRegex(RuntimeError, "read-only file system"):
      await env.start(force_build=False)
    fleet = self.only_fleet()
    self.assertEqual(fleet.released, [fleet.acquired[0][1]])
    self.assertIsNone(env.claim_name)

  async def test_exec_never_ready_releases_the_claim(self):
    env = self.make_env()
    env._wait_for_container_exec_ready.side_effect = RuntimeError("not ready")
    with self.assertRaisesRegex(RuntimeError, "not ready"):
      await env.start(force_build=False)
    self.assertEqual(len(_FakeFleet.instances[0].released), 1)

  async def test_stop_releases_claim_and_client_once(self):
    """stop() releases the claim and client once, even if called twice."""
    env = self.make_env()
    await env.start(force_build=False)
    client_manager = mock.Mock(release_client=mock.AsyncMock())
    env._client_manager = client_manager
    env._core_api = mock.Mock()

    await env.stop(delete=True)
    await env.stop(delete=True)

    fleet = self.only_fleet()
    self.assertEqual(fleet.released, [fleet.acquired[0][1]])
    client_manager.release_client.assert_awaited_once()
    self.assertIsNone(env._client_manager)
    self.assertIsNone(env._core_api)

  async def test_stop_without_start_is_a_no_op(self):
    env = self.make_env()
    await env.stop(delete=False)
    self.assertEqual(_FakeFleet.instances, [])

  async def test_release_failure_is_logged_not_raised(self):
    env = self.make_env()
    await env.start(force_build=False)
    _FakeFleet.instances[0].fail_release = True
    with self.assertLogs(level="WARNING") as logs:
      await env.stop(delete=True)
    self.assertIn("claim-0", "\n".join(logs.output))

  async def test_trials_share_one_fleet(self):
    envs = [self.make_env(f"task-{i}") for i in range(3)]
    for env in envs:
      await env.start(force_build=False)
    fleet = self.only_fleet()
    self.assertEqual(fleet.setup_calls, 1)
    self.assertEqual(
        [env.pod_name for env in envs],
        ["sandbox-pod-0", "sandbox-pod-1", "sandbox-pod-2"],
    )

  async def test_compose_tasks_are_rejected(self):
    with self.assertRaises(ValueError):
      env = self.make_env(compose=True)
      await env.start(force_build=False)
    self.assertEqual(_FakeFleet.instances, [])

  def test_no_network_tasks_need_enforced_egress(self):
    no_network = task_config.NetworkPolicy(
        network_mode=task_config.NetworkMode.NO_NETWORK
    )
    with self.assertRaisesRegex(ValueError, "no-network"):
      self.make_env("task-open", network_policy=no_network)
    env = self.make_env(
        "task-enforced",
        network_policy=no_network,
        egress_enforced="true",
        metadata_guard_image="registry/iptables:1",
    )
    self.assertTrue(env.capabilities.disable_internet)

  async def test_only_admitted_tasks_start(self):
    """admitted_tasks fails closed: other tasks never build or claim."""
    path = self.tmp / "quarantine.json"
    path.write_text(
        json.dumps({
            "admitted": ["org/task-ok"],
            "quarantined": {"task-bad": {"reason": "nop_pass"}},
        })
    )
    for name in ("task-bad", "task-unjudged"):
      env = self.make_env(name, admitted_tasks=str(path))
      with self.assertRaises(agent_sandbox_env.TaskNotAdmittedError):
        await env.start(force_build=False)
      env._build_and_push_image.assert_not_awaited()
    self.assertEqual(_FakeFleet.instances, [])
    ok = self.make_env("task-ok", admitted_tasks=str(path))
    await ok.start(force_build=False)
    listed = self.make_env("task-listed", admitted_tasks=["task-listed"])
    await listed.start(force_build=False)
    self.assertEqual(len(self.only_fleet().acquired), 2)

  def test_capabilities(self):
    caps = self.make_env().capabilities
    self.assertFalse(caps.disable_internet)
    self.assertFalse(caps.gpus)
    self.assertFalse(caps.tpus)
    self.assertFalse(caps.docker_compose)

  def test_missing_namespace_raises(self):
    with self.assertRaisesRegex(ValueError, "namespace"):
      self.make_env(namespace="")

  def test_empty_sandbox_request_is_rejected_and_empty_limit_unsets(self):
    with self.assertRaisesRegex(ValueError, "must be non-empty"):
      self.make_env("task-empty-request", sandbox_cpu_request="")
    env = self.make_env("task-no-limit", sandbox_memory_limit="")
    self.assertIsNone(env.fleet_settings.memory_limit)
    self.assertEqual(env.fleet_settings.memory_request, "1Gi")

  def test_preflight_skips_gcloud_checks_in_pod(self):
    """In a pod, preflight needs neither gcloud nor a kubeconfig file."""
    env = {"KUBERNETES_SERVICE_HOST": "10.0.0.1", "KUBECONFIG": "/nonexistent"}
    with mock.patch.dict(os.environ, env), mock.patch(
        "shutil.which", return_value=None
    ):
      agent_sandbox_env.AgentSandboxEnvironment.preflight()

  def test_preflight_outside_pod_runs_gke_checks(self):
    """Outside a pod, GKEEnvironment's checks still apply."""
    with mock.patch.dict(os.environ, {"KUBECONFIG": "/nonexistent"}):
      os.environ.pop("KUBERNETES_SERVICE_HOST", None)
      with mock.patch("shutil.which", return_value=None):
        with self.assertRaisesRegex(SystemExit, "gcloud"):
          agent_sandbox_env.AgentSandboxEnvironment.preflight()

  def test_fleet_kwargs_are_parsed_and_not_passed_to_gke(self):
    """Fleet kwargs become FleetSettings and are not passed to GKE."""
    env = self.make_env(
        node_selector="cloud.google.com/gke-nodepool=sandbox,tier=cpu",
        in_cluster="true",
        max_concurrent="128",
        max_warmpool_size=4,
        ready_timeout_s="300",
        sandbox_cpu_request="1",
        sandbox_memory_limit="8Gi",
        task_manifest="/tmp/manifest.json",
        kube_context="gke_proj_region_cluster",
    )
    self.assertEqual(
        env.fleet_settings,
        fleet_lib.FleetSettings(
            namespace="harbor-env",
            run_id="run-1",
            node_selector={
                "cloud.google.com/gke-nodepool": "sandbox",
                "tier": "cpu",
            },
            kube_context="gke_proj_region_cluster",
            in_cluster=True,
            max_concurrent=128,
            max_warmpool_size=4,
            ready_timeout_s=300,
            cpu_request="1",
            memory_limit="8Gi",
            task_manifest="/tmp/manifest.json",
        ),
    )
    self.assertNotIn("max_concurrent", env._kwargs)
    self.assertNotIn("node_selector", env._kwargs)

  def test_image_project_splits_builds_from_cluster(self):
    """Images use image_project_id; cluster credentials keep project_id."""
    env = self.make_env(
        project_id="cluster-project",
        image_project_id="image-project",
        registry_name="trellis",
    )
    self.assertEqual(env.project_id, "image-project")
    self.assertEqual(env.cluster_project_id, "cluster-project")
    self.assertTrue(
        env._get_image_url().startswith(
            "us-central1-docker.pkg.dev/image-project/trellis/"
        )
    )
    self.assertNotIn("image_project_id", env._kwargs)

  async def test_ensure_client_uses_the_cluster_project(self):
    """Cluster credentials are fetched for project_id, not the image one."""
    env = self.make_env(
        project_id="cluster-project",
        image_project_id="image-project",
    )
    manager = mock.Mock(get_client=mock.AsyncMock(return_value="core-api"))
    with mock.patch.object(
        gke.KubernetesClientManager,
        "get_instance",
        mock.AsyncMock(return_value=manager),
    ):
      await agent_sandbox_env.AgentSandboxEnvironment._ensure_client(env)
    manager.get_client.assert_awaited_once_with(
        "sandbox-cluster", "us-central1", "cluster-project"
    )
    self.assertEqual(env._core_api, "core-api")

  def test_image_project_defaults_to_cluster_project(self):
    """Without image_project_id, one project serves cluster and images."""
    env = self.make_env()
    self.assertEqual(env.project_id, "test-project")
    self.assertEqual(env.cluster_project_id, "test-project")

  def test_tolerations_and_created_by_reach_fleet_settings(self):
    """node_tolerations and created_by become FleetSettings fields."""
    env = self.make_env(
        node_tolerations="workload=sandbox:NoSchedule,dedicated:NoExecute",
        created_by="eval-runner-eval",
    )
    self.assertEqual(
        env.fleet_settings.tolerations,
        (
            {
                "key": "workload",
                "operator": "Equal",
                "value": "sandbox",
                "effect": "NoSchedule",
            },
            {"key": "dedicated", "operator": "Exists", "effect": "NoExecute"},
        ),
    )
    self.assertEqual(env.fleet_settings.created_by, "eval-runner-eval")
    self.assertNotIn("node_tolerations", env._kwargs)
    self.assertNotIn("created_by", env._kwargs)

  def test_sandbox_identity_settings_reach_fleet_settings(self):
    env = self.make_env(
        sandbox_service_account="trellis-sandbox",
        metadata_guard_image="registry/guard:1",
    )
    self.assertEqual(env.fleet_settings.service_account, "trellis-sandbox")
    self.assertEqual(
        env.fleet_settings.metadata_guard_image, "registry/guard:1"
    )
    self.assertNotIn("sandbox_service_account", env._kwargs)
    self.assertNotIn("metadata_guard_image", env._kwargs)
    self.assertIsNone(
        self.make_env(
            "task-2", sandbox_service_account=""
        ).fleet_settings.service_account
    )

  def test_termination_grace_reaches_fleet_settings(self):
    """Sandbox pods get 1 s to stop unless the run asks for another grace."""
    self.assertEqual(
        self.make_env().fleet_settings.termination_grace_seconds, 1
    )
    env = self.make_env("task-2", sandbox_termination_grace_seconds="30")
    self.assertEqual(env.fleet_settings.termination_grace_seconds, 30)
    self.assertNotIn("sandbox_termination_grace_seconds", env._kwargs)

  def test_toleration_forms(self):
    """Tolerations parse from mappings, JSON, and the key=value:Effect form."""
    parse = agent_sandbox_env._parse_tolerations
    self.assertIs(parse, fleet_lib.parse_tolerations)
    self.assertEqual(parse(None), ())
    self.assertEqual(parse(""), ())
    self.assertEqual(
        parse([{"key": "a", "operator": "Exists"}]),
        ({"key": "a", "operator": "Exists"},),
    )
    self.assertEqual(
        parse(
            '[{"key": "gpu", "operator": "Equal", "value": "true",'
            ' "effect": "NoExecute", "tolerationSeconds": 300}]'
        ),
        (
            {
                "key": "gpu",
                "operator": "Equal",
                "value": "true",
                "effect": "NoExecute",
                "tolerationSeconds": 300,
            },
        ),
    )
    self.assertEqual(
        parse(" k = a:b : NoSchedule "),
        (
            {
                "key": "k",
                "operator": "Equal",
                "value": "a:b",
                "effect": "NoSchedule",
            },
        ),
    )
    self.assertEqual(
        parse([
            {"operator": "Exists"},
            {
                "key": "a",
                "operator": "Exists",
                "value": "",
                "tolerationSeconds": None,
            },
        ]),
        (
            {"operator": "Exists"},
            {
                "key": "a",
                "operator": "Exists",
                "value": "",
                "tolerationSeconds": None,
            },
        ),
    )
    for bad in (
        "no-effect",
        "=v:NoSchedule",
        "k=v:",
        "   ",
        ",,,",
        "k=v:NoSchedule,",
        "k=v:noschedule",
        "k=a:b",
        [1],
        [{1: "a"}],
        [{"key": 123, "operator": "Exists"}],
        [{"key": "gpu", "operator": "Equals"}],
        [{"key": "gpu", "operator": "Exists", "value": "true"}],
        [{"key": "gpu", "effect": "bad"}],
        [{"key": "gpu", "tolerationSeconds": "300"}],
        [{"key": "gpu", "tolerationSeconds": True}],
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          parse(bad)

  async def test_in_cluster_client_uses_the_pod_service_account(self):
    """in_cluster=true builds Harbor's client from the pod's credentials."""
    env = self.make_env(in_cluster="true")
    load = mock.Mock()
    core_api_cls = mock.Mock(return_value="in-cluster-core-api")
    with mock.patch.object(
        agent_sandbox_env, "_in_cluster_config_loaded", False
    ), mock.patch("kubernetes.config.load_incluster_config", load), mock.patch(
        "kubernetes.client.CoreV1Api", core_api_cls
    ), mock.patch(
        "kubernetes.client.ApiClient"
    ), mock.patch.object(
        gke.KubernetesClientManager, "get_instance"
    ) as gi:
      await agent_sandbox_env.AgentSandboxEnvironment._ensure_client(env)
      await agent_sandbox_env.AgentSandboxEnvironment._ensure_client(env)
    load.assert_called_once()
    core_api_cls.assert_called_once()
    gi.assert_not_called()
    self.assertEqual(env._core_api, "in-cluster-core-api")
    self.assertIsNone(env._client_manager)
    await env.stop(delete=True)  # No client manager to release.

  async def test_manifest_listed_image_skips_registry_lookup(self):
    """A manifest entry equal to the content-hash URL is trusted as built."""
    manifest = self.tmp / "manifest.json"
    probe = self.make_env("task-probe")
    manifest.write_text(json.dumps({"task-probe": probe._get_image_url()}))
    env = self.make_env("task-probe-2", task_manifest=str(manifest))
    # Same environment definition, different task name: not listed.
    await env.start(force_build=False)
    env._image_exists.assert_awaited_once()

    listed = self.make_env("task-listed", task_manifest=str(manifest))
    manifest.write_text(json.dumps({"task-listed": listed._get_image_url()}))
    fleet_lib._load_task_manifest_cached.cache_clear()
    await listed.start(force_build=False)
    listed._image_exists.assert_not_awaited()
    listed._build_and_push_image.assert_not_awaited()

  async def test_manifest_image_under_another_key_is_trusted(self):
    """A separate verifier env shares the task's name but has its own image."""
    manifest = self.tmp / "verifier.json"
    verifier = self.make_env("task-v", task_manifest=str(manifest))
    manifest.write_text(
        json.dumps({
            "task-v": "registry/agent-image:1",
            "task-v__verifier": verifier._get_image_url(),
        })
    )
    fleet_lib._load_task_manifest_cached.cache_clear()
    await verifier.start(force_build=False)
    verifier._image_exists.assert_not_awaited()
    verifier._build_and_push_image.assert_not_awaited()

  async def test_stale_manifest_image_falls_back_to_lookup(self):
    manifest = self.tmp / "stale.json"
    manifest.write_text(json.dumps({"task-stale": "reg/old:deadbeef"}))
    env = self.make_env("task-stale", task_manifest=str(manifest))
    env._image_exists.return_value = False
    await env.start(force_build=False)
    env._image_exists.assert_awaited_once()
    env._build_and_push_image.assert_awaited_once()

  async def test_force_build_ignores_manifest(self):
    manifest = self.tmp / "forced.json"
    env = self.make_env("task-forced2", task_manifest=str(manifest))
    manifest.write_text(json.dumps({"task-forced2": env._get_image_url()}))
    await env.start(force_build=True)
    env._build_and_push_image.assert_awaited_once()

  def test_node_selector_forms(self):
    parse = agent_sandbox_env._parse_node_selector
    self.assertIsNone(parse(None))
    self.assertIsNone(parse(""))
    self.assertEqual(parse({"a": 1}), {"a": "1"})
    self.assertEqual(parse('{"a": "b"}'), {"a": "b"})
    self.assertEqual(parse("a=b,c=d=e"), {"a": "b", "c": "d=e"})
    with self.assertRaisesRegex(ValueError, "node_selector"):
      parse("no-equals-sign")


class NoNetworkTest(_FleetTestCase):
  """`egress_enforced`: the guard init container blocks all pod traffic."""

  _GUARD = "registry/iptables@sha256:" + "b" * 64

  def test_needs_the_guard_image(self):
    with self.assertRaisesRegex(ValueError, "metadata_guard_image"):
      self.make_env("task-noguard", egress_enforced="true")
    env = self.make_env(
        "task-nonet", egress_enforced="true", metadata_guard_image=self._GUARD
    )
    self.assertTrue(env._fleet_settings.no_network)
    self.assertTrue(env.capabilities.disable_internet)
    open_env = self.make_env("task-open", metadata_guard_image=self._GUARD)
    self.assertFalse(open_env._fleet_settings.no_network)

  def test_guard_rules_reject_everything_but_loopback(self):
    """Runs the guard's shell command against recording fake iptables."""
    bin_dir = self.tmp / "bin"
    bin_dir.mkdir()
    log = self.tmp / "calls.txt"

    def fake(tool, code):
      path = bin_dir / tool
      path.write_text(f'#!/bin/sh\necho "{tool} $*" >> {log}\nexit {code}\n')
      path.chmod(0o755)

    loopback_only = [
        "-A OUTPUT -o lo -j ACCEPT",
        "-A OUTPUT -j REJECT",
        "-A INPUT -i lo -j ACCEPT",
        "-A INPUT -j DROP",
    ]

    def run(no_network, path):
      log.write_text("")
      container = fleet_lib._metadata_guard_container(self._GUARD, no_network)
      self.assertEqual(container["command"][:2], ["sh", "-c"])
      return subprocess.run(
          ["/bin/sh", "-c", container["command"][2]],
          env={"PATH": path},
          capture_output=True,
          text=True,
          check=False,
      )

    fake("iptables", 0)
    fake("ip6tables", 0)
    full_path = f"{bin_dir}:/usr/bin:/bin"
    for no_network, expected in (
        (
            True,
            [f"iptables {r}" for r in loopback_only]
            + [f"ip6tables {r}" for r in loopback_only],
        ),
        (
            False,
            [
                "iptables -I OUTPUT -d 169.254.169.254/32 -j REJECT",
                "iptables -I OUTPUT -d 169.254.169.252/32 -j REJECT",
            ],
        ),
    ):
      with self.subTest(no_network=no_network):
        result = run(no_network, full_path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(log.read_text().splitlines(), expected)

    # ip6tables fails on a host with IPv6 addresses: the guard must fail, also
    # when grep is missing from the guard image (it used to pass then).
    try:
      inet6 = pathlib.Path("/proc/net/if_inet6").read_text()
    except OSError:
      inet6 = ""
    if not any(not line.endswith(" lo") for line in inet6.splitlines()):
      self.skipTest("host has no non-loopback IPv6 address")
    fake("ip6tables", 1)
    with self.subTest("ip6tables fails, grep present"):
      self.assertEqual(run(True, full_path).returncode, 1)
    with self.subTest("ip6tables fails, grep missing"):
      self.assertNotEqual(run(True, str(bin_dir)).returncode, 0)


class DynamicNetworkTest(_FleetTestCase):
  """`dynamic_network_policy`: per-phase egress switching by a guard sidecar."""

  _GUARD = "registry/iptables@sha256:" + "c" * 64

  def _fake_iptables(self, current_chain: str = "TRELLIS-EGRESS-A"):
    """Installs recording fake iptables/ip6tables; returns (PATH, log)."""
    bin_dir = self.tmp / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = self.tmp / "calls.txt"
    log.write_text("")
    for tool in ("iptables", "ip6tables"):
      path = bin_dir / tool
      # `-C TRELLIS-EGRESS -j <chain>` succeeds only for the current chain.
      path.write_text(
          "#!/bin/sh\n"
          f'echo "{tool} $*" >> {log}\n'
          'if [ "$1" = "-C" ]; then\n'
          f'  [ "$4" = "{current_chain}" ] && exit 0 || exit 1\n'
          "fi\n"
          "exit 0\n"
      )
      path.chmod(0o755)
    return f"{bin_dir}:/usr/bin:/bin", log

  def _run(self, script: str, path: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/sh", "-c", script],
        env={"PATH": path},
        capture_output=True,
        text=True,
        check=False,
    )

  def test_off_by_default_and_needs_the_guard(self):
    plain = self.make_env("task-plain", metadata_guard_image=self._GUARD)
    self.assertFalse(plain._fleet_settings.dynamic_network)
    self.assertFalse(plain.capabilities.dynamic_network_policy)
    self.assertFalse(plain.capabilities.network_allowlist)
    with self.assertRaisesRegex(ValueError, "metadata_guard_image"):
      self.make_env("task-noguard", dynamic_network_policy="true")
    with self.assertRaisesRegex(ValueError, "exclusive"):
      self.make_env(
          "task-both",
          dynamic_network_policy="true",
          egress_enforced="true",
          metadata_guard_image=self._GUARD,
      )
    env = self.make_env(
        "task-dyn",
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    self.assertTrue(env._fleet_settings.dynamic_network)
    caps = env.capabilities
    self.assertTrue(caps.dynamic_network_policy)
    self.assertTrue(caps.disable_internet)
    self.assertTrue(caps.network_allowlist)
    self.assertTrue(caps.network_allowlist_hostnames)
    self.assertTrue(caps.network_allowlist_ipv4_addresses)
    self.assertTrue(caps.network_allowlist_ipv4_cidrs)
    self.assertFalse(caps.network_allowlist_ipv6_addresses)
    self.assertFalse(caps.network_allowlist_wildcard_hostnames)

  def test_harbor_accepts_switching_phases_only_when_enabled(self):
    """A no-network baseline with an allowlist phase, as DeepSWE asks."""
    none = task_config.NetworkPolicy(
        network_mode=task_config.NetworkMode.NO_NETWORK
    )
    allow = task_config.NetworkPolicy(
        network_mode=task_config.NetworkMode.ALLOWLIST,
        allowed_hosts=["model.example.com"],
    )
    env = self.make_env(
        "task-phases",
        network_policy=none,
        phase_network_policies=[allow],
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    env.validate_network_policy_support(allow)
    with self.assertRaisesRegex(ValueError, "allowlist"):
      self.make_env(
          "task-phases-off",
          phase_network_policies=[allow],
          metadata_guard_image=self._GUARD,
      )

  def test_guard_prepares_swappable_chains_after_the_metadata_rules(self):
    path, log = self._fake_iptables()
    container = fleet_lib._metadata_guard_container(
        self._GUARD, dynamic_network=True
    )
    result = self._run(container["command"][2], path)
    self.assertEqual(result.returncode, 0, result.stderr)
    chains = [
        "-N TRELLIS-EGRESS",
        "-N TRELLIS-EGRESS-A",
        "-N TRELLIS-EGRESS-B",
        "-A TRELLIS-EGRESS -j TRELLIS-EGRESS-A",
        "-A OUTPUT -j TRELLIS-EGRESS",
    ]
    self.assertEqual(
        log.read_text().splitlines(),
        [
            "iptables -I OUTPUT -d 169.254.169.254/32 -j REJECT",
            "iptables -I OUTPUT -d 169.254.169.252/32 -j REJECT",
            *(f"iptables {c}" for c in chains),
            *(f"ip6tables {c}" for c in chains),
        ],
    )

  def test_policy_scripts_swap_chains_for_each_mode(self):
    loopback = ["-A {nxt} -o lo -j ACCEPT"]
    cases = {
        fleet_lib.NETWORK_PUBLIC: ([], [], ()),
        fleet_lib.NETWORK_NONE: (
            [*loopback, "-A {nxt} -j REJECT"],
            [*loopback, "-A {nxt} -j REJECT"],
            (),
        ),
        fleet_lib.NETWORK_ALLOWLIST: (
            [
                *loopback,
                "-A {nxt} -d 10.1.2.3 -j ACCEPT",
                "-A {nxt} -d 192.168.0.0/16 -j ACCEPT",
                "-A {nxt} -j REJECT",
            ],
            [*loopback, "-A {nxt} -j REJECT"],
            ("10.1.2.3", "192.168.0.0/16"),
        ),
    }
    for current, nxt in (
        ("TRELLIS-EGRESS-A", "TRELLIS-EGRESS-B"),
        ("TRELLIS-EGRESS-B", "TRELLIS-EGRESS-A"),
    ):
      for mode, (v4, v6, allow) in cases.items():
        with self.subTest(mode=mode, current=current):
          path, log = self._fake_iptables(current)
          result = self._run(fleet_lib.network_policy_script(mode, allow), path)
          self.assertEqual(result.returncode, 0, result.stderr)
          # DNS rules depend on the host's resolv.conf; they only open port 53.
          calls = log.read_text().splitlines()
          dns = [c for c in calls if "--dport 53" in c]
          for call in dns:
            self.assertEqual(mode, fleet_lib.NETWORK_ALLOWLIST)
            self.assertRegex(
                call,
                rf"^iptables -A {nxt} -d [0-9.]+ -p (udp|tcp) --dport 53"
                " -j ACCEPT$",
            )
          calls = [c for c in calls if c not in dns]

          def swap(tool, rules):
            return [
                f"{tool} -C TRELLIS-EGRESS -j TRELLIS-EGRESS-A",
                f"{tool} -F {nxt}",
                *(f"{tool} {r.format(nxt=nxt)}" for r in rules),
                f"{tool} -R TRELLIS-EGRESS 1 -j {nxt}",
                f"{tool} -F {current}",
            ]

          self.assertEqual(
              calls,
              swap("iptables", v4)
              + ["ip6tables -n -L TRELLIS-EGRESS"]
              + swap("ip6tables", v6),
          )

  def test_policy_script_rejects_bad_input_and_fails_closed(self):
    with self.assertRaisesRegex(ValueError, "mode"):
      fleet_lib.network_policy_script("open")
    with self.assertRaisesRegex(ValueError, "allowlist"):
      fleet_lib.network_policy_script(fleet_lib.NETWORK_NONE, ["1.2.3.4"])
    with self.assertRaises(ValueError):
      fleet_lib.network_policy_script(fleet_lib.NETWORK_ALLOWLIST, ["::1"])
    with self.assertRaises(ValueError):
      fleet_lib.network_policy_script(
          fleet_lib.NETWORK_ALLOWLIST, ["1.2.3.4; reboot"]
      )
    # A failing iptables call stops the script with a non-zero exit.
    path, _ = self._fake_iptables()
    (self.tmp / "bin" / "iptables").write_text("#!/bin/sh\nexit 3\n")
    result = self._run(
        fleet_lib.network_policy_script(fleet_lib.NETWORK_NONE), path
    )
    self.assertNotEqual(result.returncode, 0)

  async def test_apply_runs_the_script_in_the_guard_sidecar(self):
    env = self.make_env(
        "task-apply",
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    env.pod_name = "sandbox-pod-0"
    calls = []

    async def fake_transfer(
        argv, *, what, stdin=None, container="agent-runtime"
    ):
      del what, stdin
      calls.append((argv, container))
      return pod_io.StreamResult(stdout=b"", stderr=b"", return_code=0)

    env._run_transfer = fake_transfer
    infos = [(None, None, None, "", ("10.9.8.7", 0))]
    with mock.patch.object(
        agent_sandbox_env.socket, "getaddrinfo", return_value=infos
    ) as getaddrinfo:
      await env._apply_network_policy(
          task_config.NetworkPolicy(
              network_mode=task_config.NetworkMode.ALLOWLIST,
              allowed_hosts=["model.svc.example", "172.16.0.0/12", "1.2.3.4"],
          )
      )
    getaddrinfo.assert_called_once()
    ((argv, container),) = calls
    self.assertEqual(container, fleet_lib.NETWORK_GUARD_CONTAINER)
    self.assertEqual(argv[:2], ["sh", "-c"])
    self.assertEqual(
        argv[2],
        fleet_lib.network_policy_script(
            fleet_lib.NETWORK_ALLOWLIST,
            ["10.9.8.7", "172.16.0.0/12", "1.2.3.4/32"],
        ),
    )
    for policy in (
        task_config.NetworkPolicy(network_mode=task_config.NetworkMode.PUBLIC),
        task_config.NetworkPolicy(
            network_mode=task_config.NetworkMode.NO_NETWORK
        ),
    ):
      calls.clear()
      await env._apply_network_policy(policy)
      self.assertEqual(
          calls[0][0][2],
          fleet_lib.network_policy_script(policy.network_mode.value),
      )

  async def test_apply_fails_closed(self):
    env = self.make_env(
        "task-fail",
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    env.pod_name = "sandbox-pod-0"
    env._run_transfer = mock.AsyncMock(
        return_value=pod_io.StreamResult(
            stdout=b"", stderr=b"iptables: Permission denied", return_code=1
        )
    )
    with self.assertRaisesRegex(RuntimeError, "Permission denied"):
      await env._apply_network_policy(
          task_config.NetworkPolicy(
              network_mode=task_config.NetworkMode.NO_NETWORK
          )
      )
    for host in ("2001:db8::1", "*.example.com"):
      with self.assertRaisesRegex(ValueError, "not supported"):
        await env._resolve_allowlist([host])
    with mock.patch.object(
        agent_sandbox_env.socket, "getaddrinfo", return_value=[]
    ):
      with self.assertRaisesRegex(ValueError, "no IPv4"):
        await env._resolve_allowlist(["nowhere.example"])
    plain = self.make_env("task-plain2", metadata_guard_image=self._GUARD)
    with self.assertRaisesRegex(RuntimeError, "dynamic_network_policy"):
      await plain._apply_network_policy(
          task_config.NetworkPolicy(
              network_mode=task_config.NetworkMode.NO_NETWORK
          )
      )

  async def test_start_applies_a_non_public_baseline_before_setup(self):
    order = []
    env = self.make_env(
        "task-start",
        network_policy=task_config.NetworkPolicy(
            network_mode=task_config.NetworkMode.NO_NETWORK
        ),
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    env._apply_network_policy = mock.AsyncMock(
        side_effect=lambda p: order.append(("policy", p.network_mode))
    )
    env.ensure_dirs = mock.AsyncMock(
        side_effect=lambda *a: order.append(("dirs",))
    )
    await env.start(force_build=False)
    self.assertEqual(
        order,
        [("policy", task_config.NetworkMode.NO_NETWORK), ("dirs",)],
    )
    public = self.make_env(
        "task-start-public",
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    public._apply_network_policy = mock.AsyncMock()
    await public.start(force_build=False)
    public._apply_network_policy.assert_not_awaited()

  async def test_exec_readiness_probes_runtime_and_guard_sidecar(self):
    """Dynamic-network readiness waits for both containers before returning."""
    env = self.make_env(
        "task-ready",
        dynamic_network_policy="true",
        metadata_guard_image=self._GUARD,
    )
    env.pod_name = "sandbox-pod-0"
    env._check_pod_terminated = mock.AsyncMock()
    probed = []
    guard_attempts = 0

    async def fake_probe(container: str) -> pod_io.StreamResult:
      nonlocal guard_attempts
      probed.append(container)
      if container == fleet_lib.NETWORK_GUARD_CONTAINER:
        guard_attempts += 1
        if guard_attempts == 1:
          raise pod_io.SandboxInfraError(
              "guard container not yet accepting exec"
          )
      return pod_io.StreamResult(stdout=b"", stderr=b"", return_code=0)

    env._probe_exec_ready = fake_probe
    with mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep:
      await agent_sandbox_env.AgentSandboxEnvironment._wait_for_container_exec_ready(  # pylint: disable=protected-access
          env, max_attempts=3
      )
    sleep.assert_awaited_once_with(3)
    self.assertEqual(
        probed,
        [
            agent_sandbox_env.RUNTIME_CONTAINER,
            fleet_lib.NETWORK_GUARD_CONTAINER,
            fleet_lib.NETWORK_GUARD_CONTAINER,
        ],
    )

  async def test_exec_readiness_retries_websocket_500_without_dynamic_network(
      self,
  ):
    """Readiness retries WebSocket HTTP 500 (status=0) without guard sidecar."""
    env = self.make_env("task-ready-plain")
    env._core_api = mock.Mock()
    env._core_api.read_namespaced_pod.return_value = _pod()
    env.pod_name = "sandbox-pod-0"
    env._check_pod_terminated = mock.AsyncMock()
    responses = [
        gke.ApiException(
            status=0,
            reason=(
                "Handshake status 500 Internal Server Error -+-+- "
                '{"status":"Failure","message":"error dialing backend: '
                'dial timeout, backstop","code":500}'
            ),
        ),
        _FakeStream(b"", rc=0),
    ]
    calls = []
    read_timeouts = []
    real_read_stream = pod_io.read_stream

    async def spy_read_stream(*args, **kwargs):
      read_timeouts.append(kwargs.get("timeout_sec"))
      return await real_read_stream(*args, **kwargs)

    def fake_stream(*args, **kwargs):
      del args
      calls.append(kwargs)
      resp = responses.pop(0)
      if isinstance(resp, Exception):
        raise resp
      resp.bind(kwargs["command"])
      return resp

    with (
        mock.patch.object(gke, "stream", fake_stream),
        mock.patch.object(pod_io, "read_stream", spy_read_stream),
        mock.patch.object(
            gke.GKEEnvironment,
            "_wait_for_container_exec_ready",
            mock.AsyncMock(side_effect=AssertionError("must not call super")),
        ),
        mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep,
    ):
      await agent_sandbox_env.AgentSandboxEnvironment._wait_for_container_exec_ready(  # pylint: disable=protected-access
          env, max_attempts=3
      )
    self.assertEqual(len(calls), 2)
    self.assertEqual(calls[0]["container"], agent_sandbox_env.RUNTIME_CONTAINER)
    self.assertEqual(calls[1]["container"], agent_sandbox_env.RUNTIME_CONTAINER)
    self.assertEqual(
        read_timeouts, [agent_sandbox_env._EXEC_READY_PROBE_TIMEOUT_SEC]
    )
    sleep.assert_awaited_once_with(3)

  async def test_exec_readiness_does_not_compound_open_retries(self):
    """Persistent WebSocket 500s perform exactly `max_attempts` stream opens."""
    env = self.make_env("task-ready-exhaust")
    env._core_api = mock.Mock()
    env._core_api.read_namespaced_pod.return_value = _pod()
    env.pod_name = "sandbox-pod-0"
    env._check_pod_terminated = mock.AsyncMock()
    calls = []

    def always_ws_500(*args, **kwargs):
      del args
      calls.append(kwargs)
      raise gke.ApiException(
          status=0,
          reason=(
              "Handshake status 500 Internal Server Error -+-+- "
              '{"status":"Failure","message":"error dialing backend: '
              'dial timeout, backstop","code":500}'
          ),
      )

    with (
        mock.patch.object(gke, "stream", always_ws_500),
        mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep,
    ):
      with self.assertRaises(pod_io.SandboxInfraError):
        await agent_sandbox_env.AgentSandboxEnvironment._wait_for_container_exec_ready(  # pylint: disable=protected-access
            env, max_attempts=3
        )
    self.assertEqual(len(calls), 3)
    self.assertEqual(env._check_pod_terminated.await_count, 3)
    self.assertEqual([c.args[0] for c in sleep.await_args_list], [3, 3])


class OfflineGraderDepsTest(_FleetTestCase):
  """`offline_grader_deps`: images with the verifier's downloads staged."""

  def make_offline(self, name: str, **kwargs: Any):
    tests = self.tmp / name / "tests"
    tests.mkdir(parents=True)
    (tests / "test.sh").write_text("uvx -w pytest==8.4.1 pytest /tests\n")
    return self.make_env(name, offline_grader_deps=True, **kwargs)

  async def build(self, env) -> list[tuple[str, str, list[str]]]:
    """Runs the real `_build_and_push_image`; returns each Cloud Build call."""
    calls = []

    async def fake_build(self_):
      context = pathlib.Path(self_.environment_dir)
      files = sorted(
          p.relative_to(context).as_posix()
          for p in context.rglob("*")
          if p.is_file()
      )
      calls.append((
          self_._get_image_url(),
          (context / "Dockerfile").read_text(),
          files,
      ))

    with mock.patch.object(
        gke.GKEEnvironment, "_build_and_push_image", fake_build
    ):
      await agent_sandbox_env.AgentSandboxEnvironment._build_and_push_image(env)
    return calls

  async def test_built_task_gets_a_grading_image_on_its_image(self):
    env = self.make_offline("task-built")
    environment_dir = env.environment_dir
    url = env._get_image_url()
    self.assertRegex(url, r"/trellis-tasks/task-built:og-[0-9a-f]{32}$")
    env._image_exists = mock.AsyncMock(return_value=False)
    base, grader = await self.build(env)
    self.assertNotIn(":og-", base[0])
    self.assertEqual(base[1], "FROM python:3.12-slim\n")
    self.assertEqual(grader[0], url)
    self.assertTrue(grader[1].startswith(f"FROM {base[0]} AS trellis_task\n"))
    self.assertEqual(
        grader[2],
        [
            ".trellis_grader/tests/test.sh",
            ".trellis_grader/warm.sh",
            "Dockerfile",
        ],
    )
    # The final stage takes only the caches, never the tests.
    final = grader[1].rsplit("\nFROM trellis_task\n", 1)[1]
    self.assertNotIn(".trellis_grader", final)
    self.assertIn(
        "COPY --from=trellis_grader_warm /trellis_grader_bundle/ /", final
    )
    self.assertIn("ENV UV_OFFLINE=1", final)
    self.assertEqual(env.environment_dir, environment_dir)

    env._image_exists = mock.AsyncMock(return_value=True)
    (only,) = await self.build(env)  # The task image exists: one build.
    self.assertEqual(only[0], url)

  async def test_prebuilt_task_is_built_on_its_docker_image(self):
    image = "docker.io/alexgshaw/task:20251031"
    env = self.make_offline(
        "task-prebuilt", docker_image=image, dockerfile=False, workdir="/app"
    )
    self.assertFalse(env.select_image(force_build=False))
    url = env._get_image_url()
    self.assertRegex(url, r"/trellis-tasks/task-prebuilt:og-[0-9a-f]{32}$")
    (grader,) = await self.build(env)
    self.assertEqual(grader[0], url)
    self.assertTrue(grader[1].startswith(f"FROM {image} AS trellis_task\n"))

    env.exec = mock.AsyncMock(
        return_value=mock.Mock(return_code=0, stdout="", stderr="")
    )
    await env.start(force_build=False)
    task, _ = self.only_fleet().acquired[0]
    self.assertEqual(task["image"], url)
    env._build_and_push_image.assert_not_awaited()  # Listed as existing.
    env.exec.assert_awaited_once_with(
        agent_sandbox_env._ensure_workdir_command("/app"),
        cwd=".",
        user="root",
    )

  def test_tag_is_independent_of_registry_location_and_project(self):
    """Mirroring across regions or registries preserves the og-* tag."""
    env_a = self.make_offline(
        "task-region",
        registry_location="europe-west4",
        image_project_id="proj-a",
        registry_name="repo-a",
    )
    env_b = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=env_a.environment_dir,
        environment_name="task-region",
        session_id="task-region__b",
        trial_paths=env_a.trial_paths,
        task_env_config=env_a.task_env_config,
        cluster_name="sandbox-cluster",
        region="us-central1",
        namespace="harbor-env",
        registry_location="us-central1",
        registry_name="repo-b",
        project_id="test-project",
        image_project_id="proj-b",
        run_id="run-1",
        offline_grader_deps=True,
    )
    url_a = env_a._get_image_url()
    url_b = env_b._get_image_url()
    self.assertEqual(url_a.rsplit(":", 1)[1], url_b.rsplit(":", 1)[1])
    self.assertTrue(
        url_a.startswith("europe-west4-docker.pkg.dev/proj-a/repo-a/")
    )
    self.assertTrue(
        url_b.startswith("us-central1-docker.pkg.dev/proj-b/repo-b/")
    )
    # Changing the Dockerfile still changes the tag.
    (env_a.environment_dir / "Dockerfile").write_text("FROM python:3.13-slim\n")
    env_changed = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=env_a.environment_dir,
        environment_name="task-region",
        session_id="task-region__c",
        trial_paths=env_a.trial_paths,
        task_env_config=env_a.task_env_config,
        cluster_name="sandbox-cluster",
        region="us-central1",
        namespace="harbor-env",
        registry_location="us-central1",
        registry_name="repo-b",
        project_id="test-project",
        image_project_id="proj-b",
        run_id="run-1",
        offline_grader_deps=True,
    )
    self.assertNotEqual(
        env_changed._get_image_url().rsplit(":", 1)[1],
        url_b.rsplit(":", 1)[1],
    )

  async def test_legacy_region_tag_in_manifest_still_matches(self):
    """Existing manifests with region-coupled og-* tags still match."""
    probe = self.make_offline(
        "task-legacy",
        registry_location="europe-west4",
    )
    tests = probe.environment_dir.parent / "tests"
    repo = probe._task_image_url().rsplit(":", 1)[0]
    legacy_tag = grader_deps.image_tag(probe._task_image_url(), tests)
    legacy_url = f"{repo}:{legacy_tag}"
    manifest = self.tmp / "legacy-manifest.json"
    manifest.write_text(json.dumps({"task-legacy": legacy_url}))

    env = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=probe.environment_dir,
        environment_name="task-legacy",
        session_id="task-legacy__m",
        trial_paths=probe.trial_paths,
        task_env_config=probe.task_env_config,
        cluster_name="sandbox-cluster",
        region="europe-west4",
        namespace="harbor-env",
        registry_location="europe-west4",
        registry_name="trellis-tasks",
        project_id="test-project",
        run_id="run-1",
        offline_grader_deps=True,
        task_manifest=str(manifest),
    )
    env._ensure_client = mock.AsyncMock()
    env._image_exists = mock.AsyncMock(return_value=False)
    env._build_and_push_image = mock.AsyncMock()
    env._wait_for_container_exec_ready = mock.AsyncMock()
    env.ensure_dirs = mock.AsyncMock(return_value=None)
    env._upload_environment_dir_after_start = mock.AsyncMock()
    self.assertEqual(env._get_image_url(), legacy_url)
    self.assertTrue(env._image_listed_in_manifest())
    await env.start(force_build=False)
    env._build_and_push_image.assert_not_awaited()
    task, _ = self.only_fleet().acquired[0]
    self.assertEqual(task["image"], legacy_url)

    stale_manifest = self.tmp / "stale-manifest.json"
    stale_manifest.write_text(json.dumps({"task-legacy": f"{repo}:og-0000"}))
    stale_env = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=probe.environment_dir,
        environment_name="task-legacy",
        session_id="task-legacy__s",
        trial_paths=probe.trial_paths,
        task_env_config=probe.task_env_config,
        cluster_name="sandbox-cluster",
        region="europe-west4",
        namespace="harbor-env",
        registry_location="europe-west4",
        registry_name="trellis-tasks",
        project_id="test-project",
        run_id="run-1",
        offline_grader_deps=True,
        task_manifest=str(stale_manifest),
    )
    self.assertFalse(stale_env._image_listed_in_manifest())

  def test_tag_follows_the_image_and_the_tests(self):
    tests = self.tmp / "t" / "tests"
    tests.mkdir(parents=True)
    (tests / "test.sh").write_text("a\n")
    tag = grader_deps.image_tag("img:1", tests)
    self.assertEqual(grader_deps.image_tag("img:1", tests), tag)
    self.assertNotEqual(grader_deps.image_tag("img:2", tests), tag)
    (tests / "test.sh").write_text("b\n")
    self.assertNotEqual(grader_deps.image_tag("img:1", tests), tag)

  def test_off_by_default_and_not_for_verifier_images(self):
    tests = self.tmp / "plain" / "tests"
    tests.mkdir(parents=True)
    (tests / "test.sh").write_text("x\n")
    self.assertNotIn(":og-", self.make_env("plain")._get_image_url())
    # A separate verifier image is built from tests/ itself.
    self.assertIsNone(grader_deps.tests_dir_for(tests))

  def test_warm_script_is_valid_sh(self):
    context = grader_deps.write_build_context(
        self.tmp / "ctx",
        tests_dir=self.make_offline("task-sh").environment_dir.parent / "tests",
        base_image="img:1",
    )
    result = subprocess.run(
        ["sh", "-n", str(context / ".trellis_grader" / "warm.sh")],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(result.returncode, 0, result.stderr)

  def test_warm_script_neutralizes_docker_clean_in_the_final_image(self):
    """Runs warm.sh in a fake root: the bundle gets an empty docker-clean."""
    root = self.tmp / "root"
    (root / "etc/apt/apt.conf.d").mkdir(parents=True)
    (root / "etc/apt/apt.conf.d/docker-clean").write_text(
        'DPkg::Post-Invoke { "rm -f /var/cache/apt/archives/*.deb"; };\n'
    )
    (root / "tests").mkdir()
    (root / "tests/test.sh").write_text("exit 1\n")
    # The script's absolute paths, moved under the fake root.
    script = grader_deps._WARM_SCRIPT  # pylint: disable=protected-access
    for path in (
        "/etc/apt",
        "/trellis_grader_bundle",
        "/logs",
        "/tests",
        "/var/",
    ):
      script = re.sub(rf"(?<![\w/]){path}", f"{root}{path}", script)
    result = subprocess.run(
        ["sh", "-c", script],
        env={"PATH": "/usr/bin:/bin", "HOME": str(root / "home")},
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(result.returncode, 0, result.stderr)
    bundled = root / "trellis_grader_bundle/etc/apt/apt.conf.d/docker-clean"
    self.assertEqual(bundled.read_text(), "")
    self.assertFalse((root / "etc/apt/apt.conf.d/docker-clean").exists())


class _FakeStream:
  """Scripted kubernetes exec stream: yields output chunks, then an exit code."""

  def __init__(
      self,
      stdout: bytes = b"",
      stderr: bytes = b"",
      rc: int = 0,
      *,
      status_line: bool = True,
      status: int | None = None,
  ) -> None:
    """Scripts one command.

    Args:
      stdout: Output, delivered in 5-byte frames.
      stderr: Error output.
      rc: Exit status on the wire.
      status_line: Append the status line `pod_io.guarded` makes the command
        print, with the command's token (see `bind`); False simulates a stream
        lost before the command finished.
      status: Status in that line, when it differs from `rc`.
    """
    self._out = [stdout[i : i + 5] for i in range(0, len(stdout), 5)]
    self._err = [stderr] if stderr else []
    self._status_line = status_line
    self._status = rc if status is None else status
    self.rc = rc
    self.stdin = bytearray()
    self.sock = mock.Mock()

  def bind(self, command: list[str]) -> None:
    """Adds the status line with the token `pod_io.guarded` put in `command`."""
    match = re.search(r"__trellis_exit_status_([0-9a-f]+)=", " ".join(command))
    if match and self._status_line:
      self._err.append(
          f"\n{pod_io._STATUS_MARKER}{match.group(1)}={self._status}\n".encode()
      )

  def write_stdin(self, data: bytes) -> None:
    self.stdin += data

  def is_open(self) -> bool:
    return bool(self._out or self._err)

  def update(self, timeout: float = 0) -> None:
    del timeout

  def run_forever(self, timeout: float | None = None) -> None:
    del timeout

  def peek_stdout(self) -> bool:
    return bool(self._out)

  def read_stdout(self) -> bytes:
    return self._out.pop(0)

  def peek_stderr(self) -> bool:
    return bool(self._err)

  def read_stderr(self) -> bytes:
    return self._err.pop(0)

  @property
  def returncode(self) -> int | None:
    return None if self.is_open() else self.rc

  def close(self) -> None:
    pass


def _tar_of(files: Mapping[str, bytes]) -> bytes:
  buffer = io.BytesIO()
  with tarfile.open(fileobj=buffer, mode="w") as tar:
    for name, data in files.items():
      info = tarfile.TarInfo(name)
      info.size = len(data)
      tar.addfile(info, io.BytesIO(data))
  return buffer.getvalue()


# Every byte value, so any text decoding of the stream corrupts it.
_BINARY = bytes(range(256)) * 64


class PodIoTest(_FleetTestCase):
  """Exec and file transfer over binary, exit-code-checked exec streams."""

  def setUp(self):
    super().setUp()
    self.env = self.make_env()
    self.env._core_api = mock.Mock()
    self.env._core_api.read_namespaced_pod.return_value = _pod()
    self.env.pod_name = "sandbox-pod-0"
    self.env._wait_for_container_exec_ready = mock.AsyncMock()
    self.calls: list[dict[str, Any]] = []
    self.responses: list[Any] = []
    self.enterContext(mock.patch.object(gke, "stream", self._stream))
    self.enterContext(mock.patch.object(asyncio, "sleep", mock.AsyncMock()))

  def _stream(self, *args: Any, **kwargs: Any) -> Any:
    del args
    self.calls.append(kwargs)
    response = self.responses.pop(0)
    if isinstance(response, Exception):
      raise response
    if hasattr(response, "bind"):
      response.bind(kwargs["command"])
    return response

  async def test_download_file_is_byte_exact(self):
    self.responses = [_FakeStream(_tar_of({"out.bin": _BINARY}))]
    target = self.tmp / "dl" / "out.bin"
    await self.env.download_file("/app/out.bin", target)
    self.assertEqual(target.read_bytes(), _BINARY)
    self.assertTrue(self.calls[0]["binary"])
    command = self.calls[0]["command"]
    self.assertEqual(command[:2], ["sh", "-c"])
    self.assertIn(
        shlex.join(["tar", "cf", "-", "-C", "/app", "out.bin"]), command[2]
    )

  async def test_download_of_a_missing_path_raises(self):
    missing = b"tar: x.bin: Cannot stat: No such file or directory\n"
    self.responses = [
        _FakeStream(stderr=missing, rc=2),
        _FakeStream(stderr=b"sh: cd: can't cd to /nope\n", rc=2),
        # Where /bin/sh is bash (e.g. RHEL images), a failed cd exits 1.
        _FakeStream(
            stderr=b"sh: line 1: cd: /nope: No such file or directory\n",
            rc=1,
        ),
    ]
    with self.assertRaises(FileNotFoundError):
      await self.env.download_file("/app/x.bin", self.tmp / "x.bin")
    with self.assertRaises(FileNotFoundError):
      await self.env.download_dir("/nope", self.tmp / "nope")
    with self.assertRaises(FileNotFoundError):
      await self.env.download_dir("/nope", self.tmp / "nope")

  async def test_download_accepts_files_changed_while_read(self):
    """GNU tar exits 1 with a whole archive if files change while it reads."""
    # Warnings as printed by GNU tar 1.35 for `tar cf - .`.
    for stderr in (
        b"tar: ./terminus_2.pane: file changed as we read it\n",
        b"tar: .: file changed as we read it\n",
        (
            b"tar: ./big: File shrank by 49929344 bytes; padding with zeros\n"
            b"tar: ./gone: File removed before we read it\n"
        ),
    ):
      with self.subTest(stderr=stderr):
        self.responses = [_FakeStream(_tar_of({"./a.bin": _BINARY}), stderr, 1)]
        target = self.tmp / f"v{len(self.calls)}"
        with self.assertLogs(self.env.logger, "WARNING") as logs:
          await self.env.download_dir("/logs/agent", target)
        self.assertEqual((target / "a.bin").read_bytes(), _BINARY)
        self.assertIn(stderr.decode().splitlines()[0], logs.output[0])

    self.responses = [
        _FakeStream(
            _tar_of({"out.bin": _BINARY}),
            b"tar: ./out.bin: file changed as we read it\n",
            1,
        )
    ]
    await self.env.download_file("/app/out.bin", self.tmp / "out.bin")
    self.assertEqual((self.tmp / "out.bin").read_bytes(), _BINARY)

  async def test_download_rejects_other_tar_exit_1(self):
    """Exit 1 without, or with more than, change warnings is an error."""
    for stderr in (
        b"",
        b"tar: write error\n",  # BusyBox tar exits 1 on real errors.
        b"tar: ./a: file changed as we read it\ntar: ./b: Read error\n",
    ):
      with self.subTest(stderr=stderr):
        self.responses = [_FakeStream(_tar_of({"./a.bin": b"x"}), stderr, 1)]
        with self.assertRaisesRegex(RuntimeError, "tar exited 1"):
          await self.env.download_dir("/logs/agent", self.tmp / "bad")

  async def test_download_dir_is_byte_exact(self):
    self.responses = [
        _FakeStream(_tar_of({"./a.bin": _BINARY, "./sub/b.bin": _BINARY[:7]}))
    ]
    await self.env.download_dir("/logs/verifier", self.tmp / "v")
    self.assertEqual((self.tmp / "v" / "a.bin").read_bytes(), _BINARY)
    self.assertEqual(
        (self.tmp / "v" / "sub" / "b.bin").read_bytes(), _BINARY[:7]
    )
    self.assertTrue(self.calls[0]["binary"])

  async def test_download_retries_a_broken_stream(self):
    broken = _FakeStream(b"partial")
    broken.read_stdout = mock.Mock(side_effect=OSError("connection lost"))
    self.responses = [broken, _FakeStream(_tar_of({"o.bin": b"\xff"}))]
    await self.env.download_file("/o.bin", self.tmp / "o.bin")
    self.assertEqual((self.tmp / "o.bin").read_bytes(), b"\xff")
    self.assertEqual(len(self.calls), 2)

  async def test_upload_dir_sends_the_archive_and_checks_tar(self):
    src = self.tmp / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "big.bin").write_bytes(_BINARY * 100)
    upload = _FakeStream()
    self.env.exec = mock.AsyncMock(return_value=gke.ExecResult(return_code=0))
    self.responses = [upload]
    await self.env.upload_dir(src, "/tests")
    self.assertIn(
        shlex.join([
            "sh",
            "-c",
            f"head -c {len(upload.stdin)} | tar xf - -C '/tests'",
        ]),
        self.calls[0]["command"][2],
    )
    self.assertTrue(self.calls[0]["stdin"] and self.calls[0]["binary"])
    with tarfile.open(fileobj=io.BytesIO(bytes(upload.stdin))) as tar:
      member = tar.extractfile("./sub/big.bin")
      self.assertEqual(member.read(), _BINARY * 100)

    self.responses = [_FakeStream(stderr=b"tar: write error\n", rc=2)]
    with self.assertRaisesRegex(RuntimeError, "tar exited 2"):
      await self.env.upload_dir(src, "/tests")

  async def test_exec_returns_the_exit_code(self):
    self.responses = [_FakeStream(b"hi\n", rc=3)]
    result = await self.env.exec("echo hi; exit 3")
    self.assertEqual(
        (result.stdout, result.stderr, result.return_code), ("hi\n", "", 3)
    )
    self.assertTrue(self.calls[0]["binary"])
    self.assertFalse(self.calls[0]["stdin"])

  async def test_exec_sends_long_commands_on_stdin(self):
    """Long commands would make the handshake URL too long (HTTP 431)."""
    command = "cat > big.py <<'EOF'\n" + "x = 'é' * 80\n" * 2000 + "EOF\n"
    stream = _FakeStream(b"done\n", rc=4)
    self.responses = [stream]
    result = await self.env.exec(command, user="root", timeout_sec=30)
    self.assertEqual((result.stdout, result.return_code), ("done\n", 4))
    self.assertTrue(self.calls[0]["stdin"])
    self.assertEqual(bytes(stream.stdin), command.encode())
    url_args = " ".join(self.calls[0]["command"])
    self.assertLess(len(url_args), 2000)
    self.assertIn(f"head -c {len(stream.stdin)} >", url_args)
    self.assertIn("bash /tmp/.trellis_exec_", url_args)
    self.assertIn("timeout -k 5 30", url_args)

  async def test_exec_retries_a_transient_open_failure(self):
    self.responses = [
        gke.ApiException(status=503, reason="Service Unavailable"),
        _FakeStream(b"ok", rc=0),
    ]
    result = await self.env.exec("true")
    self.assertEqual(result.return_code, 0)
    self.assertEqual(len(self.calls), 2)

  async def test_exec_api_failure_raises_instead_of_exit_code_1(self):
    self.responses = [
        gke.ApiException(status=503, reason="Service Unavailable")
    ] * 8
    with mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep:
      with self.assertRaises(pod_io.SandboxInfraError):
        await self.env.exec("bash /tests/test.sh")
    self.assertEqual(
        [call.args[0] for call in sleep.await_args_list],
        [1.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0],
    )
    self.responses = [
        gke.ApiException(status=0, reason="Handshake status 404 Not Found")
    ]
    with self.assertRaises(pod_io.PodNotFoundError):
      await self.env.exec("true")
    self.responses = [gke.ApiException(status=403, reason="Forbidden")]
    with self.assertRaises(pod_io.SandboxInfraError):
      await self.env.exec("true")
    self.assertEqual(len(self.calls), 10)  # Only the 503s are retried.

  async def test_run_transfer_does_not_compound_open_stream_retries(self):
    """`_run_transfer` does not re-wrap `_open_stream` failures."""
    self.responses = [
        gke.ApiException(
            status=0,
            reason=(
                "Handshake status 500 Internal Server Error -+-+- "
                '{"message":"error dialing backend: dial timeout, backstop"}'
            ),
        )
    ] * 24
    with mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep:
      with self.assertRaises(pod_io.SandboxInfraError):
        await self.env._run_transfer(["true"], what="transfer transient")
    self.assertEqual(len(self.calls), 8)
    self.assertEqual(
        [call.args[0] for call in sleep.await_args_list],
        [1.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0],
    )

    self.calls.clear()
    self.responses = [gke.ApiException(status=403, reason="Forbidden")] * 5
    with mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep:
      with self.assertRaises(pod_io.SandboxInfraError):
        await self.env._run_transfer(["true"], what="transfer forbidden")
    self.assertEqual(len(self.calls), 1)
    sleep.assert_not_awaited()

  async def test_run_transfer_retries_mid_stream_read_faults(self):
    """`_run_transfer` still retries mid-stream `read_stream` infra faults."""
    self.responses = [_FakeStream(b"ok", rc=0)] * 3
    attempts = 0
    real_read_stream = pod_io.read_stream

    async def flaky_read_stream(*args, **kwargs):
      nonlocal attempts
      attempts += 1
      if attempts < 3:
        raise pod_io.SandboxInfraError("stream reset mid-transfer")
      return await real_read_stream(*args, **kwargs)

    with (
        mock.patch.object(pod_io, "read_stream", flaky_read_stream),
        mock.patch.object(asyncio, "sleep", mock.AsyncMock()) as sleep,
    ):
      result = await self.env._run_transfer(["true"], what="transfer flaky")
    self.assertEqual(result.stdout, b"ok")
    self.assertEqual(result.return_code, 0)
    self.assertEqual(len(self.calls), 3)
    self.assertEqual([call.args[0] for call in sleep.await_args_list], [2, 4])

  async def test_exec_timeout_returns_124(self):
    """The client gives up when `timeout` did not stop the command."""
    stuck = _FakeStream()
    stuck.is_open = lambda: True
    self.responses = [stuck]
    self.enterContext(
        mock.patch.object(agent_sandbox_env, "_KILL_GRACE_SEC", 0)
    )
    self.enterContext(
        mock.patch.object(agent_sandbox_env, "_EXEC_HEADROOM_SEC", 0)
    )
    result = await self.env.exec("sleep 100", timeout_sec=0.1)
    self.assertEqual(result.return_code, 124)

  async def test_exec_stops_timed_out_commands_in_the_sandbox(self):
    self.responses = [_FakeStream(b"partial\n", b"", 124)]
    clock = self.enterContext(mock.patch.object(agent_sandbox_env, "time"))
    clock.monotonic.side_effect = [0.0, 31.0]
    result = await self.env.exec("make test", timeout_sec=30)
    script = self.calls[0]["command"][2]
    self.assertIn("timeout -k 5 30 sh -c", script)
    self.assertEqual((result.stdout, result.return_code), ("partial\n", 124))
    self.assertIn("timed out after 30 seconds", result.stderr)

  async def test_exec_own_exit_124_is_not_a_timeout(self):
    self.responses = [_FakeStream(b"", b"", 124)]
    clock = self.enterContext(mock.patch.object(agent_sandbox_env, "time"))
    clock.monotonic.side_effect = [0.0, 1.0]
    result = await self.env.exec("exit 124", timeout_sec=30)
    self.assertEqual((result.stderr, result.return_code), ("", 124))

  async def test_exec_without_timeout_has_no_timeout_wrapper(self):
    self.responses = [_FakeStream(b"ok")]
    await self.env.exec("true")
    self.assertNotIn("timeout -k", self.calls[0]["command"][2])

  async def test_lost_stream_with_exit_0_is_an_infra_error(self):
    """kube-apiserver reports exit 0 when its kubelet stream ends early."""
    self.responses = [_FakeStream(b"half", status_line=False)]
    with self.assertRaisesRegex(pod_io.SandboxInfraError, "status line"):
      await self.env.exec("bash /tests/test.sh")
    # Transfers are retried as a whole, then raise.
    self.responses = [
        _FakeStream(b"x", status_line=False),
        _FakeStream(_tar_of({"o.bin": b"\x01"})),
    ]
    await self.env.download_file("/o.bin", self.tmp / "o.bin")
    self.assertEqual((self.tmp / "o.bin").read_bytes(), b"\x01")

  async def test_wire_failure_status_without_status_line_is_kept(self):
    """A nonzero wire status (e.g. the container was killed) is real."""
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    result = await self.env.exec("sleep 100")
    self.assertEqual(result.return_code, 137)

  async def test_status_line_wins_and_is_removed_from_stderr(self):
    self.responses = [_FakeStream(b"out", b"warn\n", 0, status=2)]
    result = await self.env.exec("false")
    self.assertEqual((result.stderr, result.return_code), ("warn\n", 2))

  async def test_stderr_after_the_status_line_is_kept(self):
    """A leftover process (e.g. a resource tracker) may write after it."""
    stream = _FakeStream(b"", b"", 0)
    self.responses = [stream]
    stream.bind = lambda command, s=stream: (
        _FakeStream.bind(s, command),
        s._err.append(b"UserWarning: leaked semaphore\n"),
    )
    result = await self.env.exec("pytest")
    self.assertEqual(
        (result.stderr, result.return_code),
        ("UserWarning: leaked semaphore\n", 0),
    )

  async def test_stream_closing_after_the_last_frames_is_not_a_failure(self):
    """A read or ping error after the output and exit status arrived."""
    stream = _FakeStream(b"done", b"", 0)
    stream.sock.ping.side_effect = OSError("socket closed")
    reads = iter([None, OSError("Connection to remote host was lost")])

    def update(timeout: float = 0) -> None:
      del timeout
      error = next(reads, None)
      if error is not None:
        stream._out.clear()  # already buffered below
        raise error

    stream.update = update
    self.enterContext(mock.patch.object(pod_io, "_PING_INTERVAL_SEC", 0))
    self.responses = [stream]
    result = await self.env.exec("make")
    self.assertEqual(result.return_code, 0)

  async def test_stream_failure_without_exit_status_still_raises(self):
    class _NoStatus(_FakeStream):
      returncode = None

    stuck = _NoStatus(b"x", b"", 0)
    stuck.is_open = lambda: True
    stuck.update = mock.Mock(side_effect=OSError("reset"))
    self.responses = [stuck]
    with self.assertRaisesRegex(pod_io.SandboxInfraError, "reset"):
      await self.env.exec("make")

  async def test_exec_output_is_capped_but_keeps_the_end(self):
    """Output over the cap keeps its start, its end and a dropped-bytes note."""
    env = self.make_env("capped", max_exec_output_bytes=100)
    env._core_api = mock.Mock()
    env.pod_name = "sandbox-pod-1"
    self.responses = [_FakeStream(b"a" * 30 + b"b" * 1000 + b"END", b"", 0)]
    self.enterContext(mock.patch.object(pod_io, "_TAIL_BYTES", 60))
    result = await env.exec("cat big")
    self.assertTrue(result.stdout.startswith("a" * 30 + "b" * 10))
    self.assertTrue(result.stdout.endswith("b" * 57 + "END"))
    self.assertIn("[harbor_env: 933 bytes of output dropped]", result.stdout)
    self.assertEqual(result.return_code, 0)
    unlimited = self.make_env("unlimited", max_exec_output_bytes=0)
    self.assertIsNone(unlimited._max_exec_output_bytes)

  def test_shell_command_skips_su_for_the_session_user(self):
    root = self.env._shell_command("id", "/", None, "root")
    self.assertIn('__target="$(id -u root 2>/dev/null)"', root)
    self.assertIn('[ -n "$__uid" ] && [ "$__uid" = "$__target" ]', root)
    self.assertIn("else su root -s /bin/bash -c", root)
    by_uid = self.env._shell_command("id", "/", None, 0)
    self.assertIn('__target="0"', by_uid)

  def test_timeout_runs_inside_the_user_switch(self):
    script = self.env._shell_command("make", "/", None, "agent", 30)
    then = script.index("then")
    self.assertGreater(script.index("timeout -k 5 30"), then)
    self.assertIn("timeout -k", script[script.index("su agent") :])

  async def test_timeout_rounds_up_and_ignores_nonpositive(self):
    self.assertEqual(
        [agent_sandbox_env._timeout_arg(s) for s in (0.1, 1, 2.5)], [1, 1, 3]
    )
    for timeout in (0, -5):
      self.responses = [_FakeStream(b"ok")]
      await self.env.exec("true", timeout_sec=timeout)
      self.assertNotIn("timeout -k", self.calls[-1]["command"][2])

  async def test_busybox_timeout_exit_143_is_a_timeout(self):
    self.responses = [_FakeStream(b"", b"", 143)]
    clock = self.enterContext(mock.patch.object(agent_sandbox_env, "time"))
    clock.monotonic.side_effect = [0.0, 31.0]
    result = await self.env.exec("make test", timeout_sec=30)
    self.assertEqual(result.return_code, 124)

class GuardCreatesTest(unittest.TestCase):
  """Creation-time ownership and the stop switch (no agent_sandbox_rl)."""

  def setUp(self):
    super().setUp()
    # pylint: disable=protected-access
    fleet_lib._STOPPING.clear()
    self.addCleanup(fleet_lib._STOPPING.clear)
    previous = signal.getsignal(signal.SIGTERM)
    self.addCleanup(
        signal.signal,
        signal.SIGTERM,
        signal.SIG_DFL if previous is None else previous,
    )
    prev_installed = fleet_lib._sigterm_installed
    fleet_lib._sigterm_installed = False
    self.addCleanup(setattr, fleet_lib, "_sigterm_installed", prev_installed)
    prev_skip_logged = fleet_lib._sigterm_skip_logged
    fleet_lib._sigterm_skip_logged = False
    self.addCleanup(
        setattr, fleet_lib, "_sigterm_skip_logged", prev_skip_logged
    )
    # pylint: enable=protected-access
    self.resources = types.SimpleNamespace(
        _template_manifest=lambda image, name: {
            "metadata": {"name": name, "labels": {"l": "1"}},
            "spec": {"image": image},
        },
        _warmpool_manifest=lambda name, template, replicas: {
            "metadata": {"name": name},
            "spec": {"replicas": replicas},
        },
    )
    self.created_objects = []
    self.custom_api = types.SimpleNamespace(
        create_namespaced_custom_object=lambda *args, **kwargs: (
            self.created_objects.append((args, kwargs)) or kwargs.get("body")
        )
    )
    self.fleet = types.SimpleNamespace(
        registry=[
            types.SimpleNamespace(
                resources=self.resources, custom_api=self.custom_api
            )
        ]
    )

  def test_templates_pools_and_claims_are_owned_from_creation(self):
    """Templates, warm pools, and claims receive ownerReferences at create."""
    owner = ownership.OwnerPod("driver-0", "uid-1")
    fleet_lib._guard_creates(self.fleet, owner)  # pylint: disable=protected-access
    template = self.resources._template_manifest("img", "t")  # pylint: disable=protected-access
    pool = self.resources._warmpool_manifest("p", "t", 2)  # pylint: disable=protected-access
    for body in (template, pool):
      self.assertEqual(body["metadata"]["ownerReferences"], [owner.reference()])
    self.assertEqual(template["metadata"]["labels"], {"l": "1"})
    self.assertEqual(pool["spec"], {"replicas": 2})

    # Keyword-arg claim create (as K8sHelper.create_sandbox_claim calls it).
    claim_body = {"metadata": {"name": "claim-kw"}, "spec": {}}
    self.custom_api.create_namespaced_custom_object(
        group=ownership.GROUP,
        version=ownership.VERSION,
        namespace="ns",
        plural=ownership.CLAIMS,
        body=claim_body,
    )
    # Positional-arg claim create.
    pos_body = {"metadata": {"name": "claim-pos"}, "spec": {}}
    self.custom_api.create_namespaced_custom_object(
        ownership.GROUP, ownership.VERSION, "ns", ownership.CLAIMS, pos_body
    )
    # Non-claim creates pass through without adding duplicate ownerReferences.
    other_body = {"metadata": {"name": "tpl-1"}}
    self.custom_api.create_namespaced_custom_object(
        group=ownership.GROUP,
        version=ownership.VERSION,
        namespace="ns",
        plural=ownership.TEMPLATES,
        body=other_body,
    )
    self.assertEqual(
        self.created_objects[0][1]["body"]["metadata"]["ownerReferences"],
        [owner.reference()],
    )
    self.assertEqual(
        self.created_objects[1][0][4]["metadata"]["ownerReferences"],
        [owner.reference()],
    )
    # Caller dicts are not mutated in place.
    self.assertNotIn("ownerReferences", claim_body["metadata"])
    self.assertNotIn("ownerReferences", pos_body["metadata"])
    self.assertNotIn(
        "ownerReferences",
        self.created_objects[2][1]["body"]["metadata"],
    )

  def test_without_an_owner_bodies_are_unchanged(self):
    """Without owner_pod, manifests and claim bodies are passed through."""
    fleet_lib._guard_creates(self.fleet, None)  # pylint: disable=protected-access
    self.assertEqual(
        self.resources._warmpool_manifest("p", "t", 1),  # pylint: disable=protected-access
        {"metadata": {"name": "p"}, "spec": {"replicas": 1}},
    )
    body = {"metadata": {"name": "claim-1"}}
    self.custom_api.create_namespaced_custom_object(
        group=ownership.GROUP,
        version=ownership.VERSION,
        namespace="ns",
        plural=ownership.CLAIMS,
        body=body,
    )
    self.assertEqual(self.created_objects[0][1]["body"], body)

  def test_nothing_is_created_once_stopping(self):
    """Once stopping, templates, warm pools, and claims all raise."""
    fleet_lib._guard_creates(self.fleet, None)  # pylint: disable=protected-access
    fleet_lib.stop_creating()
    self.assertTrue(fleet_lib.stopping())
    with self.assertRaises(fleet_lib.FleetStoppingError):
      self.resources._template_manifest("img", "t")  # pylint: disable=protected-access
    with self.assertRaises(fleet_lib.FleetStoppingError):
      self.resources._warmpool_manifest("p", "t", 1)  # pylint: disable=protected-access
    with self.assertRaises(fleet_lib.FleetStoppingError):
      self.custom_api.create_namespaced_custom_object(
          group=ownership.GROUP,
          version=ownership.VERSION,
          namespace="ns",
          plural=ownership.CLAIMS,
          body={"metadata": {"name": "claim-1"}},
      )

  def test_sigterm_stops_creating_and_calls_the_previous_handler(self):
    """As with Harbor, whose own SIGTERM handler raises KeyboardInterrupt."""

    def harbor_handler(signum, frame):
      del signum, frame
      raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, harbor_handler)
    fleet_lib.stop_creating_on_sigterm()
    fleet_lib.stop_creating_on_sigterm()  # Installs once.
    with self.assertRaises(KeyboardInterrupt):
      os.kill(os.getpid(), signal.SIGTERM)
      time.sleep(1)  # The handler runs at the next bytecode boundary.
    self.assertTrue(fleet_lib.stopping())

  def test_sigterm_hook_needs_the_main_thread(self):
    with self.assertLogs(fleet_lib.__name__, "INFO") as logs:
      for _ in range(2):
        thread = threading.Thread(
            target=fleet_lib.stop_creating_on_sigterm, name="bg-loop"
        )
        thread.start()
        thread.join()
    self.assertFalse(fleet_lib._sigterm_installed)  # pylint: disable=protected-access
    self.assertEqual(len(logs.output), 1)
    self.assertIn("bg-loop", logs.output[0])

  def test_sigterm_hook_skips_sig_ign(self):
    """If SIGTERM is ignored, installing a hook would trip stopping() early."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    fleet_lib.stop_creating_on_sigterm()
    self.assertFalse(fleet_lib._sigterm_installed)  # pylint: disable=protected-access
    self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
    os.kill(os.getpid(), signal.SIGTERM)
    self.assertFalse(fleet_lib.stopping())

  def test_sigterm_hook_falls_back_to_sig_dfl_when_previous_is_none(self):
    """A native handler (getsignal() -> None) falls back to SIG_DFL."""
    installed = []

    def fake_signal(sig, handler):
      installed.append((sig, handler))

    with (
        mock.patch.object(signal, "getsignal", return_value=None),
        mock.patch.object(signal, "signal", side_effect=fake_signal),
        mock.patch.object(os, "kill") as kill_mock,
    ):
      fleet_lib.stop_creating_on_sigterm()
      self.assertEqual(len(installed), 1)
      sig, handler = installed[0]
      self.assertEqual(sig, signal.SIGTERM)
      handler(signal.SIGTERM, None)
    self.assertTrue(fleet_lib.stopping())
    self.assertEqual(installed[-1], (signal.SIGTERM, signal.SIG_DFL))
    kill_mock.assert_called_once_with(os.getpid(), signal.SIGTERM)


class _RunningStream(_FakeStream):
  """A command that runs for `seconds` (forever if None) and then exits 0."""

  def __init__(self, seconds: float | None) -> None:
    super().__init__(b"done")
    self._end = None if seconds is None else time.monotonic() + seconds
    self.closed = False  # Closed before the command finished.

  def is_open(self) -> bool:
    if self.closed:
      return False
    return self._end is None or time.monotonic() < self._end

  def update(self, timeout: float = 0) -> None:
    del timeout
    time.sleep(0.005)  # A real stream blocks up to `timeout` here.

  @property
  def returncode(self) -> int | None:
    return None if self.closed or self.is_open() else self.rc

  def close(self) -> None:
    self.closed = self.closed or self.is_open()


def _pod(
    phase: str = "Running",
    *,
    deleting: bool = False,
    terminated: Any = None,
    last_terminated: Any = None,
    restart_count: int | None = None,
    container: str = agent_sandbox_env.RUNTIME_CONTAINER,
    memory_limit: str | None = "16Gi",
    reason: str | None = None,
    disruption: str | None = None,
    uid: str = "uid-0",
) -> Any:
  """A V1Pod-like sandbox pod."""
  conditions = []
  if disruption is not None:
    conditions.append(
        types.SimpleNamespace(
            type="DisruptionTarget",
            status="True",
            reason=disruption,
            message="test",
        )
    )
  limits = {"memory": memory_limit} if memory_limit else {}
  return types.SimpleNamespace(
      metadata=types.SimpleNamespace(
          creation_timestamp=None,
          deletion_timestamp="2026-11-24T00:00:00Z" if deleting else None,
          uid=uid,
      ),
      spec=types.SimpleNamespace(
          containers=[
              types.SimpleNamespace(
                  name=container,
                  resources=types.SimpleNamespace(limits=limits),
              )
          ]
      ),
      status=types.SimpleNamespace(
          phase=phase,
          reason=reason,
          message="test",
          conditions=conditions,
          container_statuses=[
              types.SimpleNamespace(
                  name=container,
                  state=types.SimpleNamespace(terminated=terminated),
                  last_state=types.SimpleNamespace(terminated=last_terminated),
                  restart_count=(
                      restart_count
                      if restart_count is not None
                      else (1 if last_terminated else 0)
                  ),
              )
          ],
      ),
  )


class PodLivenessTest(_FleetTestCase):
  """The pod check while a command or transfer runs."""

  _INTERVAL = 0.05

  def setUp(self):
    super().setUp()
    self.env = self.make_env(exec_liveness_interval_sec=self._INTERVAL)
    self.env._core_api = mock.Mock()
    self.env.pod_name = "sandbox-pod-0"
    self.responses: list[Any] = []
    self.enterContext(mock.patch.object(gke, "stream", self._stream))
    self.enterContext(mock.patch.object(pod_io, "_KILLED_CHECK_DELAY_SEC", 0))

  def _stream(self, *args: Any, **kwargs: Any) -> Any:
    del args
    response = self.responses.pop(0)
    if isinstance(response, Exception):
      raise response
    response.bind(kwargs["command"])
    return response

  async def test_pod_deleted_mid_exec_fails_within_two_intervals(self):
    """A pod deleted while a command runs is an infra fault, found quickly."""
    stream = _RunningStream(None)
    self.responses = [stream]
    deleted_at: list[float] = []

    def read_pod(name: str, namespace: str) -> Any:
      del name, namespace
      if not deleted_at:  # The first check sees the pod; then it is deleted.
        deleted_at.append(time.monotonic())
        return _pod()
      raise gke.ApiException(status=404, reason="Not Found")

    self.env._core_api.read_namespaced_pod.side_effect = read_pod
    with self.assertRaisesRegex(pod_io.PodNotFoundError, "no longer exists"):
      await self.env.exec("sleep 3600", timeout_sec=3600)
    self.assertLess(time.monotonic() - deleted_at[0], 2 * self._INTERVAL + 1)
    self.assertTrue(stream.closed)

  async def test_abort_wakes_blocked_socket_without_concurrent_close(self):
    """Lost pod and cancellation abort the raw socket without calling close."""
    loop_thread = threading.current_thread()

    class _BlockedSocketStream(_FakeStream):
      """Blocks in socket.recv() under a lock that close() also acquires."""

      def __init__(self, sock: socket.socket, *, abort_raises: bool = False):
        super().__init__()
        self._lock = threading.Lock()
        self.in_recv = threading.Event()
        self.closed_event = threading.Event()
        self.close_threads: list[threading.Thread] = []
        self.abort_calls = 0
        self._open = True

        def abort() -> None:
          self.abort_calls += 1
          if abort_raises:
            raise RuntimeError("abort failed")
          sock.shutdown(socket.SHUT_RDWR)

        self.sock = types.SimpleNamespace(
            sock=sock, abort=abort, ping=lambda: None
        )

      def is_open(self) -> bool:
        return self._open

      def update(self, timeout: float = 0) -> None:
        del timeout
        with self._lock:
          self.in_recv.set()
          data = self.sock.sock.recv(1)
          if not data:
            self._open = False

      def close(self) -> None:
        # Acquiring _lock would deadlock if called concurrently with update().
        with self._lock:
          self._open = False
          self.close_threads.append(threading.current_thread())
          self.closed_event.set()

    for mode, abort_raises in (("pod_lost", False), ("cancel", True)):
      with self.subTest(mode=mode):
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(peer.close)
        stream = _BlockedSocketStream(client, abort_raises=abort_raises)
        if mode == "pod_lost":

          async def lost(s: Any = stream) -> pod_io.PodEnd | None:
            if s.in_recv.is_set():
              return pod_io.PodEnd("not_found", "pod gone")
            return None

          with self.assertRaisesRegex(pod_io.PodNotFoundError, "pod gone"):
            await pod_io.read_stream(
                stream, pod_lost=lost, liveness_interval_sec=0.01
            )
        else:
          task = asyncio.create_task(
              pod_io.read_stream(stream, liveness_interval_sec=0)
          )
          self.assertTrue(await asyncio.to_thread(stream.in_recv.wait, 5.0))
          task.cancel()
          with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(stream.abort_calls, 1)
        self.assertTrue(await asyncio.to_thread(stream.closed_event.wait, 5.0))
        # Only the worker thread closed the stream, never the event loop.
        self.assertTrue(stream.close_threads)
        self.assertNotIn(loop_thread, stream.close_threads)

  async def test_healthy_long_command_is_unaffected(self):
    self.responses = [_RunningStream(10 * self._INTERVAL)]
    self.env._core_api.read_namespaced_pod.return_value = _pod()
    result = await self.env.exec("make test")
    self.assertEqual((result.stdout, result.return_code), ("done", 0))
    self.assertGreaterEqual(
        self.env._core_api.read_namespaced_pod.call_count, 3
    )

  async def test_transient_api_errors_do_not_fail_the_command(self):
    self.responses = [_RunningStream(6 * self._INTERVAL)]
    self.env._core_api.read_namespaced_pod.side_effect = gke.ApiException(
        status=500, reason="Internal Server Error"
    )
    result = await self.env.exec("make test")
    self.assertEqual(result.return_code, 0)

  async def test_lost_pod_ends_a_transfer_without_retries(self):
    stream = _RunningStream(None)
    self.responses = [stream]
    self.env._core_api.read_namespaced_pod.return_value = _pod(deleting=True)
    with self.assertRaisesRegex(pod_io.PodNotFoundError, "being deleted"):
      await self.env.download_dir("/logs/verifier", self.tmp / "v")
    self.assertTrue(stream.closed)
    self.assertEqual(len(self.responses), 0)

  async def test_command_killed_by_pod_deletion_is_infra(self):
    """A deleted pod's commands are killed (exit 137) when its grace ends."""
    self.env._core_api.read_namespaced_pod.return_value = _pod(deleting=True)
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    with self.assertRaisesRegex(
        pod_io.PodNotFoundError, "killed \\(exit 137\\).*being deleted"
    ):
      await self.env.exec("bash /tests/test.sh")
    # Killed while the pod lives on (e.g. by the OOM killer): the exit status.
    self.env._core_api.read_namespaced_pod.return_value = _pod()
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    result = await self.env.exec("bash /tests/test.sh")
    self.assertEqual(result.return_code, 137)
    # A command's own exit 137 never triggers a check.
    self.env._core_api.read_namespaced_pod.reset_mock()
    self.responses = [_FakeStream(b"", b"", 0, status=137)]
    result = await self.env.exec("exit 137")
    self.assertEqual(result.return_code, 137)
    self.env._core_api.read_namespaced_pod.assert_not_called()

  async def test_check_can_be_disabled(self):
    """exec_liveness_interval_sec=0 turns every pod check off."""
    env = self.make_env("unchecked", exec_liveness_interval_sec=0)
    env._core_api = mock.Mock()
    env.pod_name = "sandbox-pod-1"
    self.responses = [_RunningStream(3 * self._INTERVAL)]
    result = await env.exec("make test")
    self.assertEqual(result.return_code, 0)
    # Without the check, a deleted pod's kill reads as the command's exit.
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    result = await env.exec("bash /tests/test.sh")
    self.assertEqual(result.return_code, 137)
    env._core_api.read_namespaced_pod.assert_not_called()
    self.assertEqual(
        self.make_env("default")._liveness_interval_sec,
        pod_io.POD_LIVENESS_INTERVAL_SEC,
    )

  def test_classify_pod_end(self):
    """Only definitive signals end a pod; only an OOM at its limit is agent's."""
    error = types.SimpleNamespace(reason="Error", exit_code=137)
    oom = types.SimpleNamespace(reason="OOMKilled", exit_code=137)
    runtime = agent_sandbox_env.RUNTIME_CONTAINER
    cases = [
        (_pod(), None),
        (_pod("Pending"), None),
        (_pod(terminated=oom), "oom_killed"),
        (_pod(last_terminated=oom), "oom_killed"),  # restarted after the kill
        (_pod(terminated=oom, memory_limit=None), "node_oom"),
        # Disruption or eviction is infra even if the container saw an OOM.
        (_pod(terminated=oom, disruption="TerminationByKubelet"), "evicted"),
        (_pod("Failed", terminated=oom, reason="Evicted"), "evicted"),
        (_pod(deleting=True, disruption="PreemptionByScheduler"), "preempted"),
        (_pod(deleting=True, disruption="EvictionByEvictionAPI"), "evicted"),
        (_pod(deleting=True, disruption="DeletionByTaintManager"), "node_lost"),
        (_pod(deleting=True, disruption="SomethingNew"), "deleted"),
        (_pod("Failed", reason="NodeLost"), "node_lost"),
        (_pod(deleting=True), "deleted"),
        (_pod("Failed"), "failed"),
        (_pod("Succeeded"), "failed"),
        (_pod(terminated=error), "container_terminated"),
        (_pod(last_terminated=error), "container_restarted"),
        (_pod(restart_count=1), "container_restarted"),
        # Only the sandbox container counts (e.g. not the network guard).
        (_pod(terminated=oom, container="trellis-network-guard"), None),
    ]
    for pod, expected in cases:
      with self.subTest(expected=expected, pod=pod):
        end = agent_sandbox_env.classify_pod_end(pod)
        self.assertEqual(end.reason if end else None, expected)
        if end is not None:
          self.assertEqual(end.agent_fault, expected == "oom_killed")
    end = agent_sandbox_env.classify_pod_end(_pod(terminated=oom))
    self.assertIn(
        f"{runtime} OOMKilled (exit 137), memory limit 16Gi", end.detail
    )

  async def test_pod_end_reads_the_pod(self):
    """404 ends the pod; other API errors never do; the first end is kept."""
    api = self.env._core_api.read_namespaced_pod
    for side_effect in (
        gke.ApiException(status=500, reason="Internal"),
        OSError("connection reset"),
    ):
      api.side_effect = side_effect
      self.assertIsNone(await self.env._pod_end())
    self.assertIsNone(self.env.pod_end)
    api.side_effect = gke.ApiException(status=404, reason="Not Found")
    self.assertEqual((await self.env._pod_end()).reason, "not_found")
    api.side_effect = None
    api.return_value = _pod(deleting=True)
    self.assertEqual((await self.env._pod_end()).reason, "deleted")
    self.assertEqual(self.env.pod_end.reason, "not_found")

  async def test_oom_kill_is_the_agents_fault(self):
    """A command killed with its container's OOM raises SandboxOOMError."""
    oom = types.SimpleNamespace(reason="OOMKilled", exit_code=137)
    self.env._core_api.read_namespaced_pod.return_value = _pod(
        last_terminated=oom
    )
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    with self.assertRaises(pod_io.SandboxOOMError) as raised:
      await self.env.exec("python -c 'x = bytearray(1 << 40)'")
    self.assertNotIsInstance(raised.exception, pod_io.SandboxInfraError)
    self.assertEqual(raised.exception.end.reason, "oom_killed")
    self.assertEqual(self.env.pod_end.reason, "oom_killed")

  async def test_kill_is_checked_until_the_status_shows_it(self):
    """The kubelet reports an OOM restart seconds after the kill."""
    oom = types.SimpleNamespace(reason="OOMKilled", exit_code=137)
    self.env._core_api.read_namespaced_pod.side_effect = [
        _pod(),
        _pod(),
        _pod(last_terminated=oom),
    ]
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    with self.assertRaises(pod_io.SandboxOOMError):
      await self.env.exec("python hog.py")
    self.assertEqual(self.env._core_api.read_namespaced_pod.call_count, 3)

  async def test_check_pod_before_grading(self):
    """check_pod finds a restart that no command saw; off with interval 0."""
    oom = types.SimpleNamespace(reason="Error", exit_code=137)
    self.env._core_api.read_namespaced_pod.return_value = _pod(
        last_terminated=oom
    )
    self.assertIsNone(await self.env.check_pod())  # No claim yet.
    self.env._handle = _FakeHandle("sandbox-pod-0", "claim-0")
    end = await self.env.check_pod()
    self.assertEqual(end.reason, "container_restarted")
    # Once a pod end is recorded, check_pod() returns it without re-polling.
    self.assertEqual(await self.env.check_pod(), end)
    self.assertEqual(self.env._core_api.read_namespaced_pod.call_count, 1)
    off = self.make_env("off", exec_liveness_interval_sec=0)
    off._core_api = mock.Mock()
    off._handle = _FakeHandle("sandbox-pod-1", "claim-1")
    self.assertIsNone(await off.check_pod())
    off._core_api.read_namespaced_pod.assert_not_called()

  async def test_pod_recreated_under_the_same_name_is_replaced(self):
    """The controller recreates a deleted pod; its new UID ends the sandbox."""
    handle = _FakeHandle("sandbox-pod-0", "claim-0")
    self.env._handle = handle
    api = self.env._core_api.read_namespaced_pod
    now = datetime.datetime(2026, 11, 24, tzinfo=datetime.timezone.utc)
    # Non-string UID (e.g. a Mock) is ignored by _record_claim().
    api.return_value = _pod(uid=mock.Mock())
    await self.env._record_claim(handle, now, 0.01)
    self.assertIsNone(self.env._pod_uid)
    # String UID is captured by _record_claim() and checked on later probes.
    api.return_value = _pod(uid="uid-0")
    await self.env._record_claim(handle, now, 0.01)
    self.assertEqual(self.env._pod_uid, "uid-0")
    self.assertIsNone(await self.env.check_pod())
    api.return_value = _pod(uid="uid-1")
    end = await self.env.check_pod()
    self.assertEqual(end.reason, "replaced")
    self.assertFalse(end.agent_fault)
    self.assertIn("uid uid-0 -> uid-1", end.detail)
    self.assertEqual(self.env.pod_end.reason, "replaced")

  async def test_stream_open_404_records_why_the_pod_ended(self):
    """A command that cannot open a stream on a gone pod records pod_end."""
    api = self.env._core_api.read_namespaced_pod
    api.return_value = _pod(deleting=True)
    self.responses = [
        gke.ApiException(status=0, reason="Handshake status 404 Not Found")
    ]
    with self.assertRaises(pod_io.PodNotFoundError) as raised:
      await self.env.exec("true")
    self.assertEqual(raised.exception.end.reason, "deleted")
    self.assertEqual(self.env.pod_end.reason, "deleted")
    # A pod read that fails for another reason still records not_found.
    other = self.make_env("open-404")
    other._core_api = mock.Mock()
    other._core_api.read_namespaced_pod.side_effect = OSError("reset")
    other.pod_name = "sandbox-pod-1"
    self.responses = [
        gke.ApiException(status=0, reason="Handshake status 404 Not Found")
    ]
    with self.assertRaises(pod_io.PodNotFoundError):
      await other.exec("true")
    self.assertEqual(other.pod_end.reason, "not_found")
    # A 404 on an OOM-killed container raises SandboxOOMError (agent fault).
    oom_env = self.make_env("open-404-oom")
    oom_env._core_api = mock.Mock()
    oom = types.SimpleNamespace(reason="OOMKilled", exit_code=137)
    oom_env._core_api.read_namespaced_pod.return_value = _pod(
        last_terminated=oom
    )
    oom_env.pod_name = "sandbox-pod-2"
    self.responses = [
        gke.ApiException(status=0, reason="Handshake status 404 Not Found")
    ]
    with self.assertRaises(pod_io.SandboxOOMError) as oom_raised:
      await oom_env.exec("true")
    self.assertNotIsInstance(oom_raised.exception, pod_io.SandboxInfraError)
    self.assertEqual(oom_raised.exception.end.reason, "oom_killed")
    self.assertEqual(oom_env.pod_end.reason, "oom_killed")

  async def test_evicted_pod_is_infra(self):
    self.env._core_api.read_namespaced_pod.return_value = _pod(
        "Failed", reason="Evicted"
    )
    self.responses = [_FakeStream(b"", b"", 137, status_line=False)]
    with self.assertRaises(pod_io.PodNotFoundError) as raised:
      await self.env.exec("make test")
    self.assertEqual(raised.exception.end.reason, "evicted")
    self.assertEqual(self.env.pod_end.reason, "evicted")


class ShellWrapperTest(unittest.TestCase):
  """Runs the generated shell lines with the local /bin/sh."""

  def _run(self, script: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["sh", "-c", script], capture_output=True, timeout=30, check=False
    )

  def test_guarded_prints_the_status_line(self):
    token = pod_io.new_status_token()
    argv = pod_io.guarded(
        ["sh", "-c", "echo out; printf err >&2; exit 3"], token
    )
    proc = subprocess.run(argv, capture_output=True, timeout=30, check=False)
    self.assertEqual(proc.returncode, 3)
    self.assertEqual(pod_io._split_status(proc.stderr, token), (b"err", 3))
    self.assertEqual(proc.stdout, b"out\n")

  def test_status_line_found_before_late_stderr_and_not_spoofable(self):
    token = pod_io.new_status_token()
    argv = pod_io.guarded(
        ["sh", "-c", "(sleep 0.3; echo late >&2) & exit 0"], token
    )
    proc = subprocess.run(argv, capture_output=True, timeout=30, check=False)
    self.assertEqual(pod_io._split_status(proc.stderr, token), (b"late\n", 0))
    fake = f"{pod_io._STATUS_MARKER}{pod_io.new_status_token()}=0\n".encode()
    self.assertEqual(pod_io._split_status(fake, token), (fake, None))

  def test_failing_id_falls_back_to_su(self):
    """If `id` fails, the command must not run as the session user."""
    env = mock.Mock(task_env_config=mock.Mock(workdir=None))
    script = agent_sandbox_env.AgentSandboxEnvironment._shell_command(
        env, "echo ran-directly", "/", None, getpass.getuser()
    )
    proc = self._run("id() { return 1; }; su() { echo su-called; }; " + script)
    self.assertEqual(proc.stdout, b"su-called\n")

  def test_timeout_kills_a_command_that_ignores_sigterm(self):
    env = mock.Mock(task_env_config=mock.Mock(workdir=None))
    script = agent_sandbox_env.AgentSandboxEnvironment._shell_command(
        env, "trap '' TERM; sleep 10", "/", None, getpass.getuser(), 1
    )
    start = time.monotonic()
    proc = self._run(script)
    self.assertIn(proc.returncode, (124, 137))
    self.assertLess(time.monotonic() - start, 20)

  def test_session_user_runs_without_su(self):
    env = mock.Mock(task_env_config=mock.Mock(workdir=None))
    script = agent_sandbox_env.AgentSandboxEnvironment._shell_command(
        env, "echo hi $0", "/", None, getpass.getuser()
    )
    proc = self._run(script)
    self.assertEqual((proc.returncode, proc.stdout), (0, b"hi bash\n"))
    script = agent_sandbox_env.AgentSandboxEnvironment._shell_command(
        env, "echo hi", "/", None, os.getuid()
    )
    self.assertEqual(self._run(script).stdout, b"hi\n")

  def test_timeout_stops_the_command(self):
    start = time.monotonic()
    proc = self._run(agent_sandbox_env._with_timeout("echo s; sleep 30", 1))
    self.assertEqual((proc.returncode, proc.stdout), (124, b"s\n"))
    self.assertLess(time.monotonic() - start, 10)

  def test_stdin_command_runs_with_dev_null_as_stdin(self):
    """A command over the 128 KiB argument limit runs from its file."""
    path = f"/tmp/.trellis_exec_{pod_io.new_status_token()}.sh"
    command = (
        "echo start $0; cat; echo after-cat\n"
        + "true\n" * 40000
        + "printf 'é\\n'; exit 7\n"
    ).encode()
    self.assertGreater(len(command), 128 << 10)
    env = mock.Mock(task_env_config=mock.Mock(workdir=None))
    script = agent_sandbox_env.AgentSandboxEnvironment._shell_command(
        env, "unused", "/", None, getpass.getuser(), 30, command_file=path
    )
    # Extra stdin after the command must not reach the command.
    proc = subprocess.run(
        pod_io.stdin_script_command(len(command), path, script),
        input=command + b"echo not-run\n",
        capture_output=True,
        timeout=30,
        check=False,
    )
    self.assertEqual(proc.returncode, 7, proc.stderr)
    self.assertEqual(proc.stdout, f"start {path}\nafter-cat\né\n".encode())
    self.assertFalse(os.path.exists(path))

  def _run_ensure_workdir(
      self, workdir: str, initial_cwd: pathlib.Path | str
  ) -> subprocess.CompletedProcess[bytes]:
    """Runs `_ensure_workdir_command` from `initial_cwd`."""
    env = mock.Mock(task_env_config=mock.Mock(workdir=workdir))
    script = agent_sandbox_env.AgentSandboxEnvironment._shell_command(
        env,
        agent_sandbox_env._ensure_workdir_command(workdir),
        ".",
        None,
        getpass.getuser(),
    )
    return subprocess.run(
        ["sh", "-c", script],
        cwd=str(initial_cwd),
        capture_output=True,
        timeout=30,
        check=False,
    )

  def test_ensure_workdir_symlinks_git_image_workdir(self):
    """A prebuilt image's git WORKDIR is symlinked to a missing task workdir."""
    with tempfile.TemporaryDirectory() as tmp_str:
      tmp = pathlib.Path(tmp_str).resolve()
      repo = tmp / "flit"
      (repo / ".git").mkdir(parents=True)
      (repo / "README.md").write_text("hi\n")

      # Missing workdir (including trailing slash and missing parent dir).
      target = tmp / "nested" / "testbed"
      proc = self._run_ensure_workdir(f"{target}/", repo)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue(target.is_symlink())
      self.assertEqual(pathlib.Path(os.readlink(target)), repo)
      self.assertEqual((target / "README.md").read_text(), "hi\n")

  def test_ensure_workdir_falls_back_to_mkdir_without_git_or_at_root(self):
    """Non-git WORKDIR, root WORKDIR, or child workdir uses `mkdir -p`."""
    with tempfile.TemporaryDirectory() as tmp_str:
      tmp = pathlib.Path(tmp_str).resolve()
      non_git = tmp / "plain"
      non_git.mkdir()
      target_non_git = tmp / "testbed_plain"
      proc = self._run_ensure_workdir(str(target_non_git), non_git)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue(target_non_git.is_dir())
      self.assertFalse(target_non_git.is_symlink())

      target_from_root = tmp / "testbed_root"
      proc = self._run_ensure_workdir(str(target_from_root), "/")
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue(target_from_root.is_dir())
      self.assertFalse(target_from_root.is_symlink())

      # Subdirectory inside the git WORKDIR must not create a symlink loop,
      # including when posixpath.normpath preserves a leading double slash.
      repo = tmp / "repo"
      (repo / ".git").mkdir(parents=True)
      child = repo / "sub"
      proc = self._run_ensure_workdir(str(child), repo)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue(child.is_dir())
      self.assertFalse(child.is_symlink())

      child_double_slash = repo / "sub_double"
      proc = self._run_ensure_workdir(f"/{child_double_slash}", repo)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue(child_double_slash.is_dir())
      self.assertFalse(child_double_slash.is_symlink())

  def test_ensure_workdir_symlinks_git_file_worktree(self):
    """A prebuilt image's git worktree/submodule (`.git` file) is symlinked."""
    with tempfile.TemporaryDirectory() as tmp_str:
      tmp = pathlib.Path(tmp_str).resolve()
      repo = tmp / "worktree"
      repo.mkdir()
      (repo / ".git").write_text("gitdir: /somewhere/.git/worktrees/wt\n")
      target = tmp / "testbed"
      proc = self._run_ensure_workdir(str(target), repo)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue(target.is_symlink())
      self.assertEqual(pathlib.Path(os.readlink(target)), repo)

  def test_ensure_workdir_leaves_existing_workdir_untouched(self):
    """An already-existing workdir is kept as-is even from a git WORKDIR."""
    with tempfile.TemporaryDirectory() as tmp_str:
      tmp = pathlib.Path(tmp_str).resolve()
      repo = tmp / "repo"
      (repo / ".git").mkdir(parents=True)
      existing = tmp / "testbed"
      existing.mkdir()
      marker = existing / "keep.txt"
      marker.write_text("keep\n")

      proc = self._run_ensure_workdir(str(existing), repo)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertFalse(existing.is_symlink())
      self.assertEqual(marker.read_text(), "keep\n")

  def test_shell_command_quotes_cwd_and_validates_env_keys(self):
    env = agent_sandbox_env.AgentSandboxEnvironment.__new__(
        agent_sandbox_env.AgentSandboxEnvironment
    )
    env.task_env_config = mock.Mock(workdir="/default dir")
    cmd = env._shell_command(
        "echo hi", cwd="/my dir; id", env={"FOO_1": "a b"}, user=None
    )
    self.assertIn("cd -- '/my dir; id'", cmd)
    self.assertIn("FOO_1='a b'", cmd)

    for bad_key in ("BAD=KEY", "FOO\n"):
      with self.assertRaisesRegex(ValueError, "Invalid environment variable"):
        env._shell_command("echo hi", cwd=None, env={bad_key: "1"}, user=None)

    for bad_user in ("", "-"):
      with self.assertRaisesRegex(ValueError, "Invalid user"):
        env._shell_command("echo hi", cwd=None, env=None, user=bad_user)

  def test_shell_command_numeric_user_fails_closed_without_getent(self):
    env = agent_sandbox_env.AgentSandboxEnvironment.__new__(
        agent_sandbox_env.AgentSandboxEnvironment
    )
    env.task_env_config = mock.Mock(workdir=None)
    cmd = env._shell_command("id", cwd=None, env=None, user=1000)
    self.assertIn('__target_user="$(getent passwd 1000', cmd)
    self.assertIn('if [ -z "$__target_user" ]; then', cmd)
    self.assertIn('su "$__target_user" -s /bin/bash -c', cmd)

    with tempfile.TemporaryDirectory() as tmp:
      bin_dir = pathlib.Path(tmp)
      (bin_dir / "id").write_text("#!/bin/sh\necho 0\n")
      (bin_dir / "id").chmod(0o755)
      (bin_dir / "getent").write_text("#!/bin/sh\nexit 2\n")
      (bin_dir / "getent").chmod(0o755)
      proc = subprocess.run(
          ["sh", "-c", cmd],
          env={"PATH": f"{bin_dir}:/bin:/usr/bin"},
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertNotEqual(proc.returncode, 0)
      self.assertIn("unknown uid 1000", proc.stderr)


if __name__ == "__main__":
  unittest.main()
