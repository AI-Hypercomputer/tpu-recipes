"""Tests for harbor_env.adapters.tunix_train.

Pure Python: Tunix is not imported. Snapshots for `stage_tasks` live on
fsspec's in-memory filesystem (see test_datasets.py).
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import types
from typing import Any
import unittest
from unittest import mock
import uuid

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
import fsspec
from harbor_env.adapters import tunix_train
from harbor_env.harbor import datasets

# pylint: enable=g-import-not-at-top


def _mixture(**overrides: Any) -> tunix_train.Mixture:
  """A three-source mixture (weights 3/3/2), with overrides."""
  data = {
      "sources": [
          {
              "name": "swe",
              "dataset_uri": "gs://bucket/swe",
              "manifest": "gs://bucket/swe.json",
              "task_ids": [f"swe-{i}" for i in range(5)],
              "harness": "openhands_tunix",
              "harness_options": {"k": 1},
              "weight": 3,
          },
          {
              "name": "term",
              "dataset_uri": "gs://bucket/term",
              "manifest": "gs://bucket/term.json",
              "task_ids": [f"term-{i}" for i in range(4)],
              "harness": "terminus2",
              "weight": 3,
          },
          {
              "name": "smith",
              "dataset_uri": "gs://bucket/smith",
              "manifest": "gs://bucket/smith.json",
              "task_ids": ["smith-0", "smith-1"],
              "harness": "mini_swe_agent",
              "weight": 2,
          },
      ],
      "environment_kwargs": {"namespace": "ns", "run_id": "run"},
      "env_config": {"verify_timeout_sec": 600},
  }
  data.update(overrides)
  return tunix_train.parse_mixture(data)


def _items(mixture=None, *, num_prompts: int = 40) -> list[dict[str, Any]]:
  mix = mixture or _mixture()
  pairs = [
      (source.name, task_id)
      for source in mix.sources
      for task_id in source.task_ids
  ]
  return [
      {
          "prompt": task_id,
          "metadata": {
              tunix_train.SOURCE_KEY: source_name,
              "instance_id": task_id,
          },
      }
      for source_name, task_id in (
          pairs[i % len(pairs)] for i in range(num_prompts)
      )
  ]


class ParseMixtureTest(unittest.TestCase):
  """Mixture file checks."""

  def test_task_ids_default_to_the_snapshots_tasks(self):
    data = {
        "sources": [{
            "name": "a",
            "dataset_uri": "mem://a",
            "manifest": "m.json",
            "harness": "terminus2",
        }]
    }
    mixture = tunix_train.parse_mixture(data, lambda uri: ["t2", "t1"])
    self.assertEqual(mixture.sources[0].task_ids, ("t2", "t1"))
    self.assertEqual(mixture.sources[0].weight, 1.0)

  def test_source_exclude_task_ids_and_env_config(self):
    """A source can drop tasks and override mixture env_config fields."""
    data = {
        "sources": [
            {
                "name": "swe",
                "dataset_uri": "mem://swe",
                "manifest": "swe.json",
                "harness": "openhands_tunix",
                "exclude_task_ids": ["t2", "not-present"],
                "env_config": {"verify_timeout_sec": 300},
                "weight": 1,
            },
            {
                "name": "smith",
                "dataset_uri": "mem://smith",
                "manifest": "smith.json",
                "task_ids": ["s1", "s2", "s3"],
                "exclude_task_ids": ["s2"],
                "harness": "mini_swe_agent",
                "weight": 1,
            },
        ],
        "env_config": {"verify_timeout_sec": 900, "step_timeout_sec": 600},
    }
    mixture = tunix_train.parse_mixture(data, lambda uri: ["t1", "t2", "t3"])
    self.assertEqual(mixture.sources[0].task_ids, ("t1", "t3"))
    self.assertEqual(mixture.sources[1].task_ids, ("s1", "s3"))
    swe_cfg = tunix_train.request_env_config(mixture, mixture.sources[0], "t1")
    smith_cfg = tunix_train.request_env_config(
        mixture, mixture.sources[1], "s1"
    )
    self.assertEqual(swe_cfg["verify_timeout_sec"], 300)
    self.assertEqual(swe_cfg["step_timeout_sec"], 600)
    self.assertEqual(smith_cfg["verify_timeout_sec"], 900)
    self.assertEqual(
        swe_cfg["task_dir"], f"{tunix_train.STAGE_ROOT}/tasks/swe/t1"
    )
    self.assertEqual(swe_cfg["harness"], "openhands_tunix")
    self.assertEqual(
        swe_cfg["environment_kwargs"]["task_manifest"],
        f"{tunix_train.STAGE_ROOT}/manifest.json",
    )

  def test_rejects_malformed_mixtures(self):
    """Each malformed mixture fails with its own message."""
    base = _mixture()
    sources = [dataclasses.asdict(s) for s in base.sources]
    for source in sources:
      source["task_ids"] = list(source["task_ids"])
    cases = {
        "unique names": {"sources": [sources[0], sources[0]]},
        "manifest": {"sources": [dict(sources[0], manifest="")]},
        "weight": {"sources": [dict(sources[0], weight=0)]},
        "nonempty and unique": {
            "sources": [dict(sources[0], task_ids=["a", "a"])]
        },
        "no task_ids left": {
            "sources": [
                dict(sources[0], task_ids=["a"], exclude_task_ids=["a"])
            ]
        },
        "exclude_task_ids must be a list": {
            "sources": [dict(sources[0], exclude_task_ids="a")]
        },
        "must match": {"sources": [dict(sources[0], name="a/b")]},
        "cannot set": {"sources": sources, "env_config": {"harness": "x"}},
        "Source swe: env_config cannot set": {
            "sources": [dict(sources[0], env_config={"task_dir": "/x"})]
        },
        "Unknown mixture": {"sources": sources, "extra": 1},
        "Unknown source": {"sources": [dict(sources[0], typo=1)]},
    }
    for message, data in cases.items():
      with self.subTest(message), self.assertRaisesRegex(ValueError, message):
        tunix_train.parse_mixture(data, lambda uri: ["t"])

  def test_load_mixture_reads_a_file(self):
    """load_mixture reads a local JSON file."""
    with tempfile.TemporaryDirectory() as tmp:
      path = pathlib.Path(tmp, "mixture.json")
      path.write_text(
          json.dumps({
              "sources": [{
                  "name": "a",
                  "dataset_uri": "gs://b/a",
                  "manifest": "gs://b/a.json",
                  "task_ids": ["t"],
                  "harness": "terminus2",
                  "weight": 8,
              }]
          })
      )
      mixture = tunix_train.load_mixture(str(path))
    self.assertEqual(mixture.sources[0].task_ids, ("t",))


def _write_task(root: pathlib.Path, name: str) -> pathlib.Path:
  """A minimal Harbor task directory (as in test_datasets.py)."""
  task = root / name
  (task / "environment").mkdir(parents=True)
  (task / "tests").mkdir()
  (task / "task.toml").write_text('schema_version = "1.4"\n')
  (task / "instruction.md").write_text(f"Do {name}.\n")
  (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
  (task / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
  return task


def _pod(
    name: str,
    hostname: str | None,
    uid: str,
    *,
    node: str = "node-1",
    host_network: bool = False,
    phase: str = "Running",
    deletion_timestamp: Any = None,
    labels: dict[str, str] | None = None,
) -> Any:
  return types.SimpleNamespace(
      metadata=types.SimpleNamespace(
          name=name,
          uid=uid,
          deletion_timestamp=deletion_timestamp,
          labels=labels,
      ),
      spec=types.SimpleNamespace(
          hostname=hostname, node_name=node, host_network=host_network
      ),
      status=types.SimpleNamespace(phase=phase),
  )


class OwnerPodTest(unittest.TestCase):
  """find_pod / worker_owner_pod: the rollout pod that owns its sandboxes."""

  def _api(self, pods: list[Any]) -> Any:
    api = mock.Mock()
    api.list_namespaced_pod.return_value = types.SimpleNamespace(items=pods)
    return api

  def test_finds_a_jobset_pod_by_ip_and_hostname(self):
    """JobSet sets spec.hostname; the pod name has a random suffix."""
    api = self._api([
        _pod("run-roll-0-rollout-0-0-abcde", "run-roll-0-rollout-0-0", "u1"),
        _pod("other", None, "u2"),
    ])
    self.assertEqual(
        tunix_train.find_pod(api, "ns", "run-roll-0-rollout-0-0", "10.0.0.5"),
        "run-roll-0-rollout-0-0-abcde:u1",
    )
    api.list_namespaced_pod.assert_called_once_with(
        "ns", field_selector="status.podIP=10.0.0.5"
    )
    self.assertEqual(
        tunix_train.find_pod(
            self._api([_pod("p", None, "u")]), "ns", "p", "ip"
        ),
        "p:u",
    )

  def test_finds_a_host_network_pod_by_its_node_name(self):
    """Tunix's TPU pods use the host network: they see the node's hostname."""
    api = self._api([
        _pod(
            "run-roll-0-proc-0-0-x",
            "run-roll-0-proc-0-0",
            "u1",
            node="gke-tpu-1",
            host_network=True,
        ),
    ])
    self.assertEqual(
        tunix_train.find_pod(api, "ns", "gke-tpu-1", "10.164.1.23"),
        "run-roll-0-proc-0-0-x:u1",
    )
    # A pod on the pod network is not matched by its node's name.
    api = self._api([_pod("p", None, "u", node="gke-tpu-1")])
    with self.assertRaises(LookupError):
      tunix_train.find_pod(api, "ns", "gke-tpu-1", "ip")

  def test_rejects_no_or_several_matches(self):
    for pods in ([], [_pod("h", None, "u1"), _pod("x", "h", "u2")]):
      with self.subTest(pods=len(pods)):
        with self.assertRaises(LookupError):
          tunix_train.find_pod(self._api(pods), "ns", "h", "ip")

  def test_no_owner_outside_a_pod_or_in_another_namespace(self):
    with mock.patch.dict(os.environ, clear=True):
      self.assertIsNone(tunix_train.worker_owner_pod(_mixture()))
    ns_file = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    ns_file = ns_file / "namespace"
    ns_file.write_text("other\n")
    self.enterContext(
        mock.patch.object(tunix_train, "_POD_NAMESPACE_FILE", str(ns_file))
    )
    with mock.patch.dict(os.environ, {"KUBERNETES_SERVICE_HOST": "10.0.0.1"}):
      self.assertIsNone(tunix_train.worker_owner_pod(_mixture()))

  def test_ignores_inactive_and_terminating_host_network_pods(self):
    pods = [
        _pod(
            "old-done",
            None,
            "u1",
            node="cpu-1",
            host_network=True,
            phase="Succeeded",
        ),
        _pod(
            "old-fail",
            None,
            "u2",
            node="cpu-1",
            host_network=True,
            phase="Failed",
        ),
        _pod(
            "dying",
            None,
            "u3",
            node="cpu-1",
            host_network=True,
            deletion_timestamp="2026-01-01T00:00:00Z",
        ),
        _pod(
            "starting",
            None,
            "u4",
            node="cpu-1",
            host_network=True,
            phase="Pending",
        ),
        _pod("live", None, "u5", node="cpu-1", host_network=True),
    ]
    self.assertEqual(
        tunix_train.find_pod(self._api(pods), "ns", "cpu-1", "10.0.0.1"),
        "live:u5",
    )

  def test_narrows_concurrent_host_network_pods_by_jobset_labels(self):
    other = _pod(
        "other-head-0-0-a",
        "other-head-0-0",
        "u-other",
        node="cpu-1",
        host_network=True,
        labels={
            "jobset.sigs.k8s.io/jobset-name": "other",
            "jobset.sigs.k8s.io/replicatedjob-name": "head",
            "jobset.sigs.k8s.io/job-index": "0",
            "batch.kubernetes.io/job-completion-index": "0",
        },
    )
    orch = _pod(
        "run-orch-proc-0-0-b",
        "run-orch-proc-0-0",
        "u-orch",
        node="cpu-1",
        host_network=True,
        labels={
            "jobset.sigs.k8s.io/jobset-name": "run-orch",
            "jobset.sigs.k8s.io/replicatedjob-name": "proc",
            "jobset.sigs.k8s.io/job-index": "0",
            "batch.kubernetes.io/job-completion-index": "0",
        },
    )
    peer_index = _pod(
        "run-orch-proc-0-1-c",
        "run-orch-proc-0-1",
        "u-peer",
        node="cpu-1",
        host_network=True,
        labels={
            "jobset.sigs.k8s.io/jobset-name": "run-orch",
            "jobset.sigs.k8s.io/replicatedjob-name": "proc",
            "jobset.sigs.k8s.io/job-index": "0",
            "batch.kubernetes.io/job-completion-index": "1",
        },
    )
    api = self._api([other, orch, peer_index])
    with self.assertRaisesRegex(LookupError, "3 running pods"):
      tunix_train.find_pod(api, "ns", "cpu-1", "10.0.0.1")
    self.assertEqual(
        tunix_train.find_pod(
            api,
            "ns",
            "cpu-1",
            "10.0.0.1",
            env={
                "JOBSET_NAME": "run-orch",
                "REPLICATED_JOB_NAME": "proc",
                "JOB_INDEX": "0",
                "POD_INDEX": "0",
            },
        ),
        "run-orch-proc-0-0-b:u-orch",
    )
    self.assertEqual(
        tunix_train.find_pod(
            api,
            "ns",
            "cpu-1",
            "10.0.0.1",
            env={"JOBSET_NAME": "run-orch", "JOB_COMPLETION_INDEX": "1"},
        ),
        "run-orch-proc-0-1-c:u-peer",
    )

  def test_narrows_by_pod_name_and_uid(self):
    pods = [
        _pod("pod-a", None, "uid-a", node="cpu-1", host_network=True),
        _pod("pod-b", None, "uid-b", node="cpu-1", host_network=True),
    ]
    api = self._api(pods)
    self.assertEqual(
        tunix_train.find_pod(
            api, "ns", "cpu-1", "10.0.0.1", env={"POD_NAME": "pod-b"}
        ),
        "pod-b:uid-b",
    )
    with self.assertRaisesRegex(
        LookupError,
        r"0 running pods.*matching POD_NAME=pod-b, POD_UID=uid-wrong$",
    ):
      tunix_train.find_pod(
          api,
          "ns",
          "cpu-1",
          "10.0.0.1",
          env={
              "POD_NAME": "pod-b",
              "POD_UID": "uid-wrong",
              "SECRET_TOKEN": "do-not-log",
          },
      )

  def test_ignores_orchestrator_id_so_rollout_never_matches_wrong_pod(self):
    orch = _pod(
        "run-orch-proc-0-0-a",
        "run-orch-proc-0-0",
        "u-orch",
        node="cpu-1",
        host_network=True,
        labels={"jobset.sigs.k8s.io/jobset-name": "run-orch"},
    )
    roll = _pod(
        "run-roll-0-proc-0-0-b",
        "run-roll-0-proc-0-0",
        "u-roll",
        node="cpu-1",
        host_network=True,
        labels={"jobset.sigs.k8s.io/jobset-name": "run-roll-0"},
    )
    # Without JOBSET_NAME, ORCHESTRATOR_ID alone must not pick the orchestrator.
    with self.assertRaisesRegex(
        LookupError, r"2 running pods.*hostname cpu-1$"
    ):
      tunix_train.find_pod(
          self._api([orch, roll]),
          "ns",
          "cpu-1",
          "10.0.0.1",
          env={"ORCHESTRATOR_ID": "run-orch"},
      )
    # With a non-matching JOBSET_NAME, never fall back to another running pod.
    with self.assertRaisesRegex(
        LookupError, r"0 running pods.*matching JOBSET_NAME=run-roll-0$"
    ):
      tunix_train.find_pod(
          self._api([orch]),
          "ns",
          "cpu-1",
          "10.0.0.1",
          env={"ORCHESTRATOR_ID": "run-orch", "JOBSET_NAME": "run-roll-0"},
      )

  def test_worker_owner_pod_passes_environ_and_fails_open(self):
    ns_file = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    ns_file = ns_file / "namespace"
    ns_file.write_text("ns\n")
    self.enterContext(
        mock.patch.object(tunix_train, "_POD_NAMESPACE_FILE", str(ns_file))
    )
    self.enterContext(
        mock.patch.object(tunix_train.socket, "gethostname", return_value="n1")
    )
    self.enterContext(
        mock.patch.object(
            tunix_train.socket,
            "getaddrinfo",
            return_value=[(0, 0, 0, "", ("10.0.0.1", 0))],
        )
    )
    fake_k8s = types.ModuleType("kubernetes")
    fake_client = types.ModuleType("kubernetes.client")
    fake_client.CoreV1Api = mock.Mock(return_value="core-api")
    fake_config = types.ModuleType("kubernetes.config")
    fake_config.load_incluster_config = mock.Mock()
    fake_k8s.client = fake_client
    fake_k8s.config = fake_config
    with (
        mock.patch.dict(
            sys.modules,
            {
                "kubernetes": fake_k8s,
                "kubernetes.client": fake_client,
                "kubernetes.config": fake_config,
            },
        ),
        mock.patch.dict(
            os.environ,
            {"KUBERNETES_SERVICE_HOST": "10.0.0.9", "JOBSET_NAME": "run-orch"},
            clear=True,
        ),
        mock.patch.object(
            tunix_train, "find_pod", return_value="p:u1"
        ) as find_mock,
    ):
      self.assertEqual(tunix_train.worker_owner_pod(_mixture()), "p:u1")
      find_mock.assert_called_once_with(
          "core-api", "ns", "n1", "10.0.0.1", env=os.environ
      )
    with (
        mock.patch.dict(
            sys.modules,
            {
                "kubernetes": fake_k8s,
                "kubernetes.client": fake_client,
                "kubernetes.config": fake_config,
            },
        ),
        mock.patch.dict(
            os.environ, {"KUBERNETES_SERVICE_HOST": "10.0.0.9"}, clear=True
        ),
        mock.patch.object(
            tunix_train, "find_pod", side_effect=LookupError("ambiguous")
        ),
        self.assertLogs(level="ERROR") as logs,
    ):
      self.assertIsNone(tunix_train.worker_owner_pod(_mixture()))
    self.assertIn("ambiguous", "\n".join(logs.output))


class StageTasksTest(unittest.TestCase):
  """stage_tasks against in-memory snapshots."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    mem = fsspec.filesystem("memory")
    self.sources = []
    for name, tasks in (("a", ["a1", "a2", "a3"]), ("b", ["b1"])):
      src = self.tmp / "src" / name
      snapshot = f"memory:///bucket-{uuid.uuid4().hex}/{name}"
      datasets.stage([_write_task(src, t) for t in tasks], snapshot)
      images = {t: f"img/{t}" for t in tasks}
      images[f"{tasks[0]}__1__verifier"] = f"img/{tasks[0]}-verifier"
      manifest = f"{snapshot}-images.json"
      with mem.open(manifest.removeprefix("memory://"), "w") as f:
        f.write(json.dumps(images))
      self.sources.append({
          "name": name,
          "dataset_uri": snapshot,
          "manifest": manifest,
          "harness": "terminus2",
      })

  def _stage(self, sources, root):
    mixture = tunix_train.parse_mixture({"sources": sources})
    return tunix_train.stage_tasks(mixture, str(root), lambda p: p.name)

  def test_copies_the_tasks_and_merges_their_images(self):
    """Copies the selected tasks and merges only their images."""
    root = self.tmp / "stage"
    (root / "stale").mkdir(parents=True)
    sources = [dict(self.sources[0], task_ids=["a1", "a3"]), self.sources[1]]
    merged = self._stage(sources, root)
    self.assertEqual(
        merged,
        {
            "a1": "img/a1",
            "a1__1__verifier": "img/a1-verifier",
            "a3": "img/a3",
            "b1": "img/b1",
            "b1__1__verifier": "img/b1-verifier",
        },
    )
    self.assertEqual(json.loads((root / "manifest.json").read_text()), merged)
    for source, task in (("a", "a1"), ("a", "a3"), ("b", "b1")):
      self.assertTrue(
          pathlib.Path(tunix_train.task_dir(source, task, str(root)))
          .joinpath("task.toml")
          .exists()
      )
    self.assertFalse((root / "tasks" / "a" / "a2").exists())
    self.assertFalse((root / "stale").exists())

  def test_fails_without_an_image(self):
    mem = fsspec.filesystem("memory")
    path = self.sources[1]["manifest"].removeprefix("memory://")
    with mem.open(path, "w") as f:
      f.write(json.dumps({"other": "img"}))
    with self.assertRaisesRegex(ValueError, "no image for b1"):
      self._stage(self.sources, self.tmp / "stage")


class _Status(enum.Enum):
  SUCCEEDED = 1
  TIMEOUT = 2
  ENV_TIMEOUT = 3
  FAILED = 4
  MAX_STEPS_REACHED = 5


@dataclasses.dataclass
class _Item:
  """A scored rollout as source_metrics reads it."""

  source: str
  status: _Status
  is_valid: bool = True
  turns: int = 2

  @property
  def metadata(self):
    return {tunix_train.SOURCE_KEY: self.source}

  @property
  def traj(self):
    messages = [{"role": "user"}] + [{"role": "assistant"}] * self.turns
    return {"status": self.status, "conversation_text": messages}


_STEP = [
    _Item("a", _Status.SUCCEEDED, turns=2),
    _Item("a", _Status.MAX_STEPS_REACHED, turns=4),
    _Item("a", _Status.FAILED, is_valid=False, turns=0),
    _Item("b", _Status.TIMEOUT, turns=6),
    _Item("b", _Status.ENV_TIMEOUT, turns=2),
]
_REWARDS = [1.0, 0.0, 0.0, 0.0, 1.0]


class MetricsTest(unittest.TestCase):
  """Per-source step metrics."""

  def test_source_metrics(self):
    self.assertEqual(
        tunix_train.source_metrics(_STEP, _REWARDS),
        {
            "sources/a/num_rollouts": 3.0,
            "sources/a/reward_mean": 0.5,
            "sources/a/resolved_rate": 1 / 3,
            "sources/a/num_turns_mean": 2.0,
            "sources/a/timeout_count": 0.0,
            "sources/a/error_count": 1.0,
            "sources/b/num_rollouts": 2.0,
            "sources/b/reward_mean": 0.5,
            "sources/b/resolved_rate": 0.5,
            "sources/b/num_turns_mean": 4.0,
            "sources/b/timeout_count": 2.0,
            "sources/b/error_count": 0.0,
        },
    )

  def test_source_metrics_handles_string_status_and_text_conversation(self):
    """Non-Enum status values and string conversation_text do not crash."""
    items = [
        types.SimpleNamespace(
            metadata={tunix_train.SOURCE_KEY: "a"},
            is_valid=True,
            traj={"status": "TIMEOUT", "conversation_text": "raw text"},
        ),
        types.SimpleNamespace(
            metadata={tunix_train.SOURCE_KEY: "a"},
            is_valid=False,
            traj={"status": "FAILED", "conversation_text": None},
        ),
        types.SimpleNamespace(
            metadata={tunix_train.SOURCE_KEY: "a"},
            is_valid=True,
            traj={"status": None},
        ),
    ]
    self.assertEqual(
        tunix_train.source_metrics(items, [1.0, 0.0, 0.0]),
        {
            "sources/a/num_rollouts": 3.0,
            "sources/a/reward_mean": 0.5,
            "sources/a/resolved_rate": 1 / 3,
            "sources/a/timeout_count": 1.0,
            "sources/a/error_count": 1.0,
        },
    )

  def test_log_step_source_metrics_logs_with_step_rewards(self):
    """Logs per-source step metrics through the program's `_log_metric`."""

    class FakeProgram:

      def __init__(self):
        self.logged = {}

      def _log_metric(self, name, value, step):
        self.logged[name] = (value, step)

    program = FakeProgram()
    tunix_train.log_step_source_metrics(
        program,
        dict(
            all_step_items=_STEP,
            step_rewards=_REWARDS,
            log_step=3,
            num_rollouts=5,
        ),
    )
    self.assertEqual(program.logged["sources/b/timeout_count"], (2.0, 3))
    self.assertEqual(len(program.logged), 12)

  def test_log_step_source_metrics_reads_rewards_from_items_on_tunix_head(self):
    """Without step_rewards (Tunix head) rewards come from each item's traj."""

    class FakeProgram:

      def __init__(self):
        self.logged = {}

      def _log_metric(self, name, value, step):
        self.logged[name] = (value, step)

    class RewardItem(_Item):

      def __init__(self, item, reward):
        super().__init__(item.source, item.status, item.is_valid, item.turns)
        self.reward = reward

      @property
      def traj(self):
        return {**super().traj, "trajectory_reward": self.reward}

    items = [RewardItem(i, r) for i, r in zip(_STEP, _REWARDS, strict=True)]
    program = FakeProgram()
    tunix_train.log_step_source_metrics(
        program, dict(all_step_items=items, log_step=4, num_rollouts=5)
    )
    expected = tunix_train.source_metrics(_STEP, _REWARDS)
    self.assertEqual({k: v for k, (v, _) in program.logged.items()}, expected)

  def test_log_step_source_metrics_survives_bad_items(self):
    """A metrics failure is logged, not raised."""
    calls: list[tuple[str, Any, Any]] = []

    class FakeProgram:

      def _log_metric(self, name, value, step):
        calls.append((name, value, step))

    program = FakeProgram()
    with self.assertLogs(level="ERROR") as logs:
      tunix_train.log_step_source_metrics(
          program, dict(all_step_items=[object()], log_step=1, num_rollouts=1)
      )
    self.assertEqual(calls, [])
    self.assertTrue(logs.output)

  def test_dropped_tied_groups_report_unfiltered_and_drop_bias_metrics(self):
    """Tracks 0/G vs G/G drops across kept and 100%-dropped sources."""

    class FakeProgram:
      """Minimal stand-in with `_log_metric`."""

      def __init__(self):
        self.logged = {}

      def _log_metric(self, name, value, step):
        self.logged[name] = (value, step)

    def make_item(source, task_id, reward, *, is_valid=True):
      return types.SimpleNamespace(
          prompt_id=f"p_{task_id}",
          is_valid=is_valid,
          metadata={tunix_train.SOURCE_KEY: source, "instance_id": task_id},
          traj={
              "status": _Status.SUCCEEDED,
              "conversation_text": [{"role": "assistant"}],
              "trajectory_reward": reward,
          },
      )

    with tempfile.TemporaryDirectory() as tmp:
      log_file = os.path.join(tmp, "pass_rates.jsonl")
      program = FakeProgram()
      # Source "a": 1 kept mixed group (1/2) + 1 dropped all-fail group (0/2,
      # 1-arg Tunix head signature) + 1 dropped all-pass group (2/2, 2-arg
      # scalar-summary signature).
      kept_a = [make_item("a", "a1", 1.0), make_item("a", "a1", 0.0)]
      drop_fail_a = [make_item("a", "a2", 0.0), make_item("a", "a2", 0.0)]
      drop_pass_a = [make_item("a", "a3", 1.0), make_item("a", "a3", 1.0)]
      # Source "c": 100% dropped (never appears in all_step_items).
      drop_fail_c = [make_item("c", "c1", 0.0), make_item("c", "c1", 0.0)]

      tunix_train.record_dropped_tied_group(
          program, drop_fail_a, None, record_pass_rates=True
      )
      dropped_summary = types.SimpleNamespace(
          valid_reward_sum=2.0, valid_reward_count=2, is_all_correct=True
      )
      tunix_train.record_dropped_tied_group(
          program, drop_pass_a, dropped_summary, record_pass_rates=True
      )
      tunix_train.record_dropped_tied_group(
          program, drop_fail_c, None, record_pass_rates=True
      )

      tunix_train.log_step_source_metrics(
          program,
          dict(all_step_items=kept_a, log_step=7, num_rollouts=2),
          pass_rate_log_path=log_file,
      )
      logged = {k: v for k, (v, _) in program.logged.items()}
      # Kept metrics for "a" stay unchanged (1/2 = 0.5).
      self.assertAlmostEqual(logged["sources/a/reward_mean"], 0.5)
      self.assertAlmostEqual(logged["sources/a/num_rollouts"], 2.0)
      # Unfiltered "a": (1 + 0 + 2) / 6 = 0.5; yield 2/6, fail 2/6, pass 2/6.
      self.assertAlmostEqual(logged["sources/a/unfiltered_reward_mean"], 0.5)
      self.assertAlmostEqual(logged["sources/a/unfiltered_resolved_rate"], 0.5)
      self.assertAlmostEqual(logged["sources/a/kept_yield"], 2 / 6)
      self.assertEqual(logged["sources/a/dropped_all_fail_groups"], 1.0)
      self.assertEqual(logged["sources/a/dropped_all_pass_groups"], 1.0)
      self.assertAlmostEqual(logged["sources/a/dropped_all_fail_frac"], 2 / 6)
      self.assertAlmostEqual(logged["sources/a/dropped_all_pass_frac"], 2 / 6)
      # 100%-dropped source "c" stays visible with 0 yield and 1.0 fail frac.
      self.assertEqual(logged["sources/c/num_rollouts"], 0.0)
      self.assertAlmostEqual(logged["sources/c/unfiltered_reward_mean"], 0.0)
      self.assertAlmostEqual(logged["sources/c/kept_yield"], 0.0)
      self.assertEqual(logged["sources/c/dropped_all_fail_groups"], 1.0)
      self.assertAlmostEqual(logged["sources/c/dropped_all_fail_frac"], 1.0)
      self.assertAlmostEqual(logged["sources/c/dropped_all_pass_frac"], 0.0)

      # Next step with no drops clears pending state and emits only base keys.
      program.logged.clear()
      tunix_train.log_step_source_metrics(
          program,
          dict(all_step_items=kept_a, log_step=8, num_rollouts=2),
          pass_rate_log_path=log_file,
      )
      self.assertNotIn("sources/a/kept_yield", program.logged)
      self.assertNotIn("sources/c/num_rollouts", program.logged)

      # Verify JSONL pass-rate rows appended across steps 7 and 8.
      rows = [
          json.loads(line)
          for line in (
              pathlib.Path(log_file).read_text(encoding="utf-8").splitlines()
          )
      ]
      step7 = [r for r in rows if r["step"] == 7]
      step8 = [r for r in rows if r["step"] == 8]
      self.assertEqual(len(step7), 4)
      self.assertEqual(len(step8), 1)
      by_task = {r["instance_id"]: r for r in step7}
      self.assertTrue(by_task["a1"]["kept"])
      self.assertIsNone(by_task["a1"]["drop_reason"])
      self.assertAlmostEqual(by_task["a1"]["pass_rate"], 0.5)
      self.assertFalse(by_task["a2"]["kept"])
      self.assertEqual(by_task["a2"]["drop_reason"], "all_fail")
      self.assertEqual(by_task["a3"]["drop_reason"], "all_pass")
      self.assertEqual(by_task["c1"]["drop_reason"], "all_fail")

  def test_write_step_pass_rates_writes_per_step_shards_for_dirs_and_uris(self):
    """Directory paths and fsspec URIs write `step_XXXXXX.jsonl` shards."""
    item = types.SimpleNamespace(
        prompt_id="p1",
        is_valid=True,
        metadata={tunix_train.SOURCE_KEY: "swe", "instance_id": "t1"},
        traj={"trajectory_reward": 1.0},
    )
    with tempfile.TemporaryDirectory() as tmp:
      n_local = tunix_train.write_step_pass_rates(tmp, 3, [item], [1.0])
      self.assertEqual(n_local, 1)
      shard = pathlib.Path(tmp, "step_000003.jsonl")
      self.assertTrue(shard.exists())
      row = json.loads(shard.read_text(encoding="utf-8").strip())
      self.assertEqual(
          (row["step"], row["instance_id"], row["passed"]), (3, "t1", 1)
      )

    uri_dir = f"memory:///passrates-{uuid.uuid4().hex}"
    n_remote = tunix_train.write_step_pass_rates(uri_dir, 4, [item], [1.0])
    self.assertEqual(n_remote, 1)
    mem = fsspec.filesystem("memory")
    remote_shard = f"{uri_dir.removeprefix('memory://')}/step_000004.jsonl"
    self.assertTrue(mem.exists(remote_shard))


def _ok() -> Any:
  return types.SimpleNamespace(errors={})


class DispatchWarmerTest(unittest.TestCase):
  """DispatchWarmer: pools follow the dispatch stream (fake warmer)."""

  def _warming(self, images, **kwargs: Any) -> tunix_train.DispatchWarmer:
    self.warmer = mock.Mock()
    self.warmer.add.return_value = _ok()
    args = dict(batch_size=2, num_generations=8, max_staleness=0, cap=16)
    args.update(kwargs)
    warming = tunix_train.DispatchWarmer(self.warmer, images, **args)
    self.addCleanup(warming._executor.shutdown)  # pylint: disable=protected-access
    return warming

  def _windows(self, warming) -> list[dict[str, int]]:
    """The windows sent to the warmer so far (after queued updates)."""
    warming._executor.submit(lambda: None).result()  # pylint: disable=protected-access
    out = [c.args[1] for c in self.warmer.add.call_args_list]
    for c in self.warmer.add.call_args_list:
      self.assertEqual(c.args[0], "dispatch-window")
    self.warmer.add.reset_mock()
    return out

  def test_start_warms_the_first_two_batches_with_groups_times_g(self):
    # Batches of 2 groups: [a, a], [b, c], [d, e].
    warming = self._warming(list("aabcde"))
    warming.start()
    self.assertEqual(self._windows(warming), [{"a": 16, "b": 8, "c": 8}])

  def test_replicas_per_image_are_capped(self):
    warming = self._warming(list("aabc"), cap=10)
    self.assertEqual(warming.window(0), {"a": 10, "b": 8, "c": 8})
    warming = self._warming(list("aaaa"), num_generations=4, cap=6)
    self.assertEqual(warming.window(0), {"a": 6})

  def test_keeps_staleness_plus_two_batches_and_drops_older_ones(self):
    """At batch b: batches b-staleness-2 .. b+1; older images lose pools."""
    images = [f"img-{i}" for i in range(16)]  # One image per group.
    warming = self._warming(images, max_staleness=1)  # Keeps 3 batches.
    self.assertEqual(set(warming.window(5)), {f"img-{i}" for i in range(4, 14)})
    self.assertEqual(set(warming.window(1)), {f"img-{i}" for i in range(6)})
    self.assertEqual(set(warming.window(7)), {f"img-{i}" for i in range(8, 16)})

  def test_wrap_yields_the_items_and_moves_the_window_per_batch(self):
    items = [{"i": i} for i in range(6)]
    warming = self._warming(list("abcdef"))
    warming.start()
    self._windows(warming)
    out = []
    for item in warming.wrap(items):
      out.append(item)
      warming._executor.submit(lambda: None).result()  # pylint: disable=protected-access
    self.assertEqual(out, items)
    # Batch 0 was warmed by start(); batches 1 and 2 move the window.
    self.assertEqual(
        self._windows(warming),
        [
            {"a": 8, "b": 8, "c": 8, "d": 8, "e": 8, "f": 8},
            {"a": 8, "b": 8, "c": 8, "d": 8, "e": 8, "f": 8},
        ],
    )

  def test_only_the_latest_batch_is_applied(self):
    """A fast skip (checkpoint resume) jumps to the last batch."""
    warming = self._warming([f"img-{i}" for i in range(20)])
    blocked = threading.Event()
    warming._executor.submit(blocked.wait)  # pylint: disable=protected-access
    for batch in range(1, 6):
      warming.advance(batch)
    blocked.set()
    self.assertEqual(self._windows(warming), [warming.window(5)])

  def test_repeated_tasks_keep_warming_on_later_passes(self):
    """With tasks repeating, every batch's images are warm when it comes."""
    items = _items(num_prompts=40)  # 5 steps of 8 over 11 tasks.
    images = [f"img/{item['prompt']}" for item in items]
    warming = self._warming(images, batch_size=8, num_generations=8)
    warming.start()
    self._windows(warming)
    for batch in range(5):
      window = warming.window(batch)
      groups = collections.Counter(images[batch * 8 : (batch + 2) * 8])
      for image, n in groups.items():
        self.assertGreaterEqual(window[image], min(16, 8 * n), (batch, image))
    # The last pass still warms (unlike a manifest walked once).
    for _ in warming.wrap(items):
      warming._executor.submit(lambda: None).result()  # pylint: disable=protected-access
    windows = self._windows(warming)
    self.assertEqual(len(windows), 4)
    self.assertLessEqual(set(images[32:40]), set(windows[-1]))

  def test_the_window_stops_moving_once_stopped(self):
    """After SIGTERM (fleet.stopping), no pool is created or resized."""
    stopped = threading.Event()
    warming = self._warming(list("abcdef"), stopped=stopped.is_set)
    warming.start()
    self._windows(warming)
    stopped.set()
    warming.advance(1)
    warming.advance(2)
    self.assertEqual(self._windows(warming), [])

  def test_start_fails_on_warm_errors(self):
    """A pool that cannot be created fails the run at start."""
    warming = self._warming(list("ab"))
    self.warmer.add.return_value = types.SimpleNamespace(errors={"a": "403"})
    with self.assertRaisesRegex(RuntimeError, "Could not warm.*403"):
      warming.start()

  def test_later_errors_are_logged(self):
    """After start, failures are logged and training goes on."""
    warming = self._warming(list("abcdef"))
    warming.start()
    self.warmer.add.return_value = types.SimpleNamespace(errors={"c": "x"})
    with self.assertLogs(level="WARNING") as logs:
      warming.advance(1)
      self._windows(warming)
    self.assertIn("could not warm", "\n".join(logs.output))
    self.warmer.add.side_effect = RuntimeError("down")
    with self.assertLogs(level="ERROR"):
      warming.advance(2)
      self._windows(warming)

  def test_close_deletes_the_pools_and_stops_updates(self):
    warming = self._warming(list("abcd"))
    warming.start()
    warming.close()
    self.warmer.close.assert_called_once_with()
    self.warmer.add.reset_mock()
    warming.advance(1)  # E.g. the dataset thread, after the run.
    self.warmer.add.assert_not_called()

  def test_lazy_task_images_slide_past_any_fixed_prefix(self):
    """Endless indexable prompt streams stay warm and cache overlapping lookups."""
    base = [
        {"metadata": {tunix_train.SOURCE_KEY: "s", "instance_id": f"t{i}"}}
        for i in range(4)
    ]
    lookups = 0

    class _Endless:

      def __getitem__(self, idx):
        nonlocal lookups
        lookups += 1
        return base[idx % len(base)]

    by_task = {("s", f"t{i}"): f"img-{i}" for i in range(4)}
    lazy_images = tunix_train._LazyTaskImages(_Endless(), by_task)  # pylint: disable=protected-access
    warming = self._warming(lazy_images, max_staleness=1)
    self.assertEqual(set(warming.window(100)), {f"img-{i}" for i in range(4)})
    # Batch 100 covers batches 97..101 (5 batches * batch_size 2 = 10 items).
    self.assertEqual(lookups, 10)
    # Batch 101 overlaps batches 98..101 and only resolves the 2 new items.
    self.assertEqual(set(warming.window(101)), {f"img-{i}" for i in range(4)})
    self.assertEqual(lookups, 12)

  def test_max_dispatch_ahead_batches_caps_trailing_window(self):
    """`max_dispatch_ahead_batches` bounds trailing retention below max_staleness."""
    images = [f"img-{i}" for i in range(24)]
    # max_staleness=4 would keep 6 batches; max_dispatch_ahead_batches=1
    # keeps 3.
    warming = self._warming(
        images, max_staleness=4, max_dispatch_ahead_batches=1
    )
    # Batch 6: lookahead batches 6..7 (12..15) + 3 trailing batches 3..5
    # (6..11).
    self.assertEqual(set(warming.window(6)), {f"img-{i}" for i in range(6, 16)})
    with self.assertRaisesRegex(ValueError, "max_dispatch_ahead_batches"):
      self._warming(images, max_staleness=2, max_dispatch_ahead_batches=-1)
    with self.assertRaisesRegex(ValueError, "max_dispatch_ahead_batches"):
      self._warming(images, max_staleness=2, max_dispatch_ahead_batches=True)

  def test_active_item_tracking_retains_stragglers_and_drops_released(self):
    """Low keep rate keeps unreleased stragglers warm while dropping finished."""
    images = [f"img-{i}" for i in range(30)]
    items = [{"i": i} for i in range(30)]
    warming = self._warming(
        images,
        batch_size=2,
        num_generations=4,
        max_staleness=1,
        cap=8,
        track_active_items=True,
    )
    wrapped = warming.wrap(items)
    # Non-closing wrapper implements `release_item` without exposing `close`.
    self.assertFalse(hasattr(wrapped, "close"))
    it = iter(wrapped)
    # Consume batches 0..10 (22 items); item 0 is a straggler, items 1..21 drop.
    for idx in range(22):
      next(it)
      if idx != 0:
        self.assertTrue(wrapped.release_item(idx))
    # Releasing an already-released index returns False.
    self.assertFalse(wrapped.release_item(1))
    # At batch 11, lookahead is batches 11..12 (22..25) plus straggler img-0;
    # dropped items 1..21 are NOT kept warm.
    self.assertEqual(
        warming.window(11),
        {"img-0": 4, "img-22": 4, "img-23": 4, "img-24": 4, "img-25": 4},
    )
    # Releasing the straggler drops img-0 on the next window check.
    self.assertTrue(wrapped.release_item(0))
    self.assertEqual(
        warming.window(11),
        {"img-22": 4, "img-23": 4, "img-24": 4, "img-25": 4},
    )

  def test_active_item_tracking_falls_back_before_first_release(self):
    """Without `release_item` calls (older Tunix), uses bounded sliding window."""
    images = [f"img-{i}" for i in range(30)]
    warming = self._warming(
        images,
        batch_size=2,
        num_generations=4,
        max_staleness=1,
        cap=8,
        track_active_items=True,
    )
    it = iter(warming.wrap([{"i": i} for i in range(20)]))
    for _ in range(16):
      next(it)
    # No release_item called -> falls back to default trailing window (1 + 2 = 3):
    # batch 8 keeps batches 5..9 (indices 10..19), not batch 0.
    self.assertEqual(
        set(warming.window(8)), {f"img-{i}" for i in range(10, 20)}
    )

  def test_max_total_replicas_prioritizes_lookahead_over_trailing(self):
    """Global replica cap keeps upcoming batches ahead of older trailing items."""
    images = [f"img-{i}" for i in range(16)]
    warming = self._warming(
        images,
        batch_size=2,
        num_generations=8,
        max_staleness=1,
        cap=16,
        max_total_replicas=40,
    )
    # Batch 4 lookahead is indices 8, 9, 10, 11 (32 replicas); trailing is
    # 7, 6, ... -> only newest trailing item img-7 (8 replicas) fits in 40.
    win = warming.window(4)
    self.assertEqual(sum(win.values()), 40)
    self.assertEqual(
        win,
        {"img-8": 8, "img-9": 8, "img-10": 8, "img-11": 8, "img-7": 8},
    )
    # Repeated image hitting per-image `cap` still leaves global budget for
    # later images.
    repeated = ["dup", "dup", "dup", "other"]
    capped = self._warming(
        repeated,
        batch_size=2,
        num_generations=4,
        max_staleness=0,
        cap=4,
        max_total_replicas=8,
    )
    self.assertEqual(capped.window(0), {"dup": 4, "other": 4})
    with self.assertRaisesRegex(ValueError, "max_total_replicas"):
      self._warming(images, max_total_replicas=0)
    with self.assertRaisesRegex(ValueError, "max_total_replicas"):
      self._warming(images, max_total_replicas=False)

  def test_active_item_tracking_resume_skip_and_fallback_cap(self):
    """ReleasableDataset skip releases prefix items; fallback bounds memory."""
    images = [f"img-{i}" for i in range(20)]
    items = [{"i": i} for i in range(20)]
    warming = self._warming(
        images,
        batch_size=2,
        num_generations=4,
        max_staleness=1,
        cap=8,
        track_active_items=True,
    )
    wrapped = warming.wrap(items)
    # Calling next() directly without iter() initializes lazily.
    # Simulate ReleasableDataset `_skip_prefix` releasing skipped items 0..5.
    for idx in range(6):
      next(wrapped)
      self.assertTrue(wrapped.release_item(idx))
    # Keep resumed item 6 as an unreleased straggler; release items 7..15.
    next(wrapped)  # idx 6 (straggler)
    for idx in range(7, 16):
      next(wrapped)
      self.assertTrue(wrapped.release_item(idx))
    # At batch 8, lookahead is 16..19 plus straggler img-6; skipped 0..5 gone.
    self.assertEqual(
        warming.window(8),
        {"img-6": 4, "img-16": 4, "img-17": 4, "img-18": 4, "img-19": 4},
    )
    # When track_active_items is False, release_item is a False no-op.
    untracked = self._warming(images, batch_size=2, num_generations=4, cap=8)
    self.assertFalse(untracked.release_item(0))
    # Without release_item calls, _active_items trims oldest past fallback cap.
    bounded = self._warming(
        images,
        batch_size=2,
        num_generations=4,
        cap=8,
        track_active_items=True,
    )
    bounded._max_unreleased_fallback = 3  # pylint: disable=protected-access
    for idx in range(6):
      bounded.record_item(idx)
    self.assertEqual(
        list(bounded._active_items), [3, 4, 5]  # pylint: disable=protected-access
    )

  def test_defer_start_coalesces_resume_skip_without_batch_zero_churn(self):
    """`initial_settle_s` coalesces skip-loop advances onto the resumed batch."""
    images = [f"img-{i}" for i in range(24)]
    items = [{"i": i} for i in range(24)]
    updated = threading.Event()
    warming = self._warming(
        images,
        batch_size=2,
        num_generations=4,
        cap=8,
        initial_settle_s=0.05,
    )

    def _record_add(*_args, **_kwargs):
      updated.set()
      return _ok()

    self.warmer.add.side_effect = _record_add
    # Without start(), nothing has been added yet.
    self.assertEqual(self._windows(warming), [])
    it = iter(warming.wrap(items))
    # Unblocked fast skip of batches 0..4 (10 items), then batch 5 first item.
    for _ in range(11):
      next(it)
    self.assertTrue(updated.wait(timeout=5.0))
    # Only the resumed batch (5) is applied, never batch 0 or intermediates.
    self.assertEqual(self._windows(warming), [warming.window(5)])

  def test_defer_start_close_interrupts_pending_settle_immediately(self):
    """`close()` wakes a waiting settle timer without warming skipped pools."""
    images = [f"img-{i}" for i in range(8)]
    warmer = mock.Mock()
    warmer.add.return_value = _ok()
    warming = tunix_train.DispatchWarmer(
        warmer,
        images,
        batch_size=2,
        num_generations=4,
        max_staleness=1,
        cap=8,
        initial_settle_s=10.0,
    )
    warming.advance(0)
    warming.close()
    warmer.add.assert_not_called()
    with self.assertRaisesRegex(ValueError, "initial_settle_s"):
      self._warming(images, initial_settle_s=-0.1)
    with self.assertRaisesRegex(ValueError, "initial_settle_s"):
      self._warming(images, initial_settle_s=True)


class TaskImagesTest(StageTasksTest):
  """task_images: each task's image, from the staged tasks."""

  def test_maps_each_source_task_to_its_image(self):
    mixture = tunix_train.parse_mixture({"sources": self.sources})
    images = tunix_train.task_images(
        mixture, str(self.tmp / "stage"), lambda p: p.name
    )
    self.assertEqual(
        images,
        {
            ("a", "a1"): "img/a1",
            ("a", "a2"): "img/a2",
            ("a", "a3"): "img/a3",
            ("b", "b1"): "img/b1",
        },
    )


class StartDispatchWarmingTest(unittest.TestCase):
  """start_dispatch_warming: on with claim_only, with the workers' settings."""

  def setUp(self):
    super().setUp()
    # Harbor's GKE backend needs a kubernetes module at import.
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    if tests_dir not in sys.path:
      sys.path.append(tests_dir)
    import fake_kubernetes  # pylint: disable=g-import-not-at-top

    fake_kubernetes.install()
    # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import agent_sandbox_env
    from harbor_env.harbor import fleet
    # pylint: enable=g-import-not-at-top

    self.agent_sandbox_env = agent_sandbox_env
    self.fleet = fleet

  def _start(self, mixture, items):
    return tunix_train.start_dispatch_warming(
        mixture, items, batch_size=8, num_generations=8, max_staleness=1
    )

  def test_off_unless_claim_only(self):
    with mock.patch.object(self.fleet, "start_warmer") as start_warmer:
      self.assertIsNone(self._start(_mixture(), _items()))
    start_warmer.assert_not_called()

  def test_warms_the_items_images_with_the_workers_settings(self):
    """Each item's image, with the workers' settings and min(G, cap)."""
    ek = {
        "namespace": "ns",
        "run_id": "run",
        "claim_only": True,
        "max_warmpool_size": 4,
        "metadata_guard_image": "guard",
        "egress_enforced": True,
    }
    mixture = _mixture(environment_kwargs=ek)
    items = _items(mixture)
    warmer = mock.Mock()
    warmer.add.return_value = _ok()
    by_task = {}
    for source in mixture.sources:
      for task_id in source.task_ids:
        by_task[(source.name, task_id)] = f"img/{task_id}"
    with mock.patch.object(
        tunix_train, "task_images", return_value=by_task
    ), mock.patch.object(
        tunix_train, "worker_owner_pod", return_value=None
    ), mock.patch.object(
        self.fleet, "start_warmer", return_value=warmer
    ) as start_warmer:
      warming = self._start(mixture, items)
    self.addCleanup(warming.close)
    settings = self.agent_sandbox_env.environment_fleet_settings(ek)
    self.assertTrue(settings.claim_only)
    self.assertTrue(settings.no_network)
    start_warmer.assert_called_once_with(settings, 4)  # min(G=8, 4)
    first = warmer.add.call_args.args[1]
    self.assertEqual(
        set(first), {f"img/{item['prompt']}" for item in items[:16]}
    )
    self.assertEqual(set(first.values()), {4})

  def test_lazy_warming_uses_endless_stream(self):
    """Lazy warming resolves batches past any fixed prefix without truncating."""
    ek = {"namespace": "ns", "run_id": "run", "claim_only": True}
    mixture = _mixture(environment_kwargs=ek)
    base = _items(mixture)

    class _Endless:

      def __getitem__(self, idx):
        return base[idx % len(base)]

    warmer = mock.Mock()
    warmer.add.return_value = _ok()
    by_task = {}
    for source in mixture.sources:
      for task_id in source.task_ids:
        by_task[(source.name, task_id)] = f"img/{task_id}"
    with mock.patch.object(
        tunix_train, "task_images", return_value=by_task
    ), mock.patch.object(
        tunix_train, "worker_owner_pod", return_value=None
    ), mock.patch.object(
        self.fleet, "start_warmer", return_value=warmer
    ):
      warming = tunix_train.start_dispatch_warming(
          mixture,
          _Endless(),
          batch_size=8,
          num_generations=8,
          max_staleness=1,
          lazy=True,
      )
    self.addCleanup(warming.close)
    # Batch 200 (far past len(base)) still yields warm pools without truncating.
    self.assertTrue(warming.window(200))
    self.assertEqual(
        set(warming.window(200)),
        set(by_task.values()),
    )

  def test_pools_are_owned_by_this_pod_from_creation(self):
    """The orchestrator pod owns its pools from creation (same pool names)."""
    ek = {"namespace": "ns", "run_id": "run", "claim_only": True}
    mixture = _mixture(environment_kwargs=ek)
    items = _items(mixture)
    warmer = mock.Mock()
    warmer.add.return_value = _ok()
    by_task = {}
    for source in mixture.sources:
      for task_id in source.task_ids:
        by_task[(source.name, task_id)] = f"img/{task_id}"
    with mock.patch.object(
        tunix_train, "task_images", return_value=by_task
    ), mock.patch.object(
        tunix_train, "worker_owner_pod", return_value="orch-0:uid-9"
    ), mock.patch.object(
        self.fleet, "start_warmer", return_value=warmer
    ) as start_warmer:
      warming = self._start(mixture, items)
    self.addCleanup(warming.close)
    settings = start_warmer.call_args.args[0]
    self.assertEqual(settings.owner_pod, "orch-0:uid-9")
    self.assertEqual(
        dataclasses.replace(settings, owner_pod=None),
        self.agent_sandbox_env.environment_fleet_settings(ek),
    )

  def test_clears_stale_owner_pod_when_orchestrator_cannot_own(self):
    """Unverified owner_pod in environment_kwargs is cleared when owner is None."""
    ek = {
        "namespace": "ns",
        "run_id": "run",
        "claim_only": True,
        "owner_pod": "stale-pod:uid-0",
    }
    mixture = _mixture(environment_kwargs=ek)
    items = _items(mixture)
    warmer = mock.Mock()
    warmer.add.return_value = _ok()
    by_task = {}
    for source in mixture.sources:
      for task_id in source.task_ids:
        by_task[(source.name, task_id)] = f"img/{task_id}"
    with mock.patch.object(
        tunix_train, "task_images", return_value=by_task
    ), mock.patch.object(
        tunix_train, "worker_owner_pod", return_value=None
    ), mock.patch.object(
        self.fleet, "start_warmer", return_value=warmer
    ) as start_warmer:
      warming = self._start(mixture, items)
    self.addCleanup(warming.close)
    self.assertIsNone(start_warmer.call_args.args[0].owner_pod)

  def test_defer_start_skips_sync_start_and_enables_initial_settle(self):
    """`defer_start=True` skips synchronous batch-0 add and enables settle."""
    ek = {"namespace": "ns", "run_id": "run", "claim_only": True}
    mixture = _mixture(environment_kwargs=ek)
    items = _items(mixture)
    warmer = mock.Mock()
    warmer.add.return_value = _ok()
    by_task = {}
    for source in mixture.sources:
      for task_id in source.task_ids:
        by_task[(source.name, task_id)] = f"img/{task_id}"
    with mock.patch.object(
        tunix_train, "task_images", return_value=by_task
    ), mock.patch.object(
        tunix_train, "worker_owner_pod", return_value=None
    ), mock.patch.object(
        self.fleet, "start_warmer", return_value=warmer
    ):
      warming = tunix_train.start_dispatch_warming(
          mixture,
          items,
          batch_size=8,
          num_generations=8,
          max_staleness=1,
          defer_start=True,
      )
    self.addCleanup(warming.close)
    warmer.add.assert_not_called()
    # pylint: disable-next=protected-access
    self.assertGreater(warming._initial_settle_s, 0.0)


if __name__ == "__main__":
  unittest.main()
