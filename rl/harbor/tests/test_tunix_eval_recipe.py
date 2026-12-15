"""Tests for harbor_env.adapters.tunix_eval_recipe (pure 3P, no Tunix dep)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import importlib
import importlib.util
import json
import os
import pathlib
import pickle
import sys
import tempfile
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

# pylint: disable=g-import-not-at-top
from harbor_env.adapters import tunix_eval
from harbor_env.adapters import tunix_eval_recipe
from harbor_env.adapters import tunix_maxtext
from harbor_env.adapters import tunix_train

# pylint: enable=g-import-not-at-top

_HAS_GRAIN = importlib.util.find_spec("grain") is not None


class _FakeRole(enum.Enum):
  ACTOR = "actor"
  ROLLOUT = "rollout"
  REFERENCE = "reference"


class _FakeAdmissionStatus(enum.Enum):
  REGISTERED = "registered"
  ACTIVE = "active"


class _FakeWeightSyncMode(enum.Enum):
  NONE = "none"
  RAIDEN = "raiden"


@dataclasses.dataclass
class _FakeRolloutRequest:
  request_id: str
  prompt: Any = ""
  prompt_id: str = ""
  group_index: int = 0
  max_turns: int = 10
  max_response_length: int | None = None
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _FakeExecResponse:
  request_id: str
  result: Any = None
  error_message: str | None = None
  error_type: str | None = None
  traceback: str | None = None
  retryable: bool = False

  def unwrap(self) -> Any:
    if self.error_message is not None:
      raise RuntimeError(f"{self.error_type}: {self.error_message}")
    return self.result


@dataclasses.dataclass
class _FakeHp:
  """Minimal `DistHyperParameters` stand-in."""

  config: dict[str, Any]
  rollout_mesh_axes: dict[str, int] = dataclasses.field(
      default_factory=lambda: {"fsdp": 1, "dp": 1, "tp": 1, "expert": 1}
  )

  def config_mapping(self, key: str) -> dict[str, Any]:
    return self.config[key]

  def mesh_axes(self, key: str) -> dict[str, int]:
    del key
    return dict(self.rollout_mesh_axes)


def _mixture_file(tmp: pathlib.Path, **overrides: Any) -> str:
  """Writes a temporary two-source mixture JSON file."""
  data = {
      "sources": [
          {
              "name": "swe",
              "dataset_uri": "gs://bucket/swe",
              "manifest": "gs://bucket/swe.json",
              "task_ids": ["swe-0", "swe-1"],
              "harness": "openhands_tunix",
              "harness_options": {"k": 1},
              "weight": 3,
          },
          {
              "name": "term",
              "dataset_uri": "gs://bucket/term",
              "manifest": "gs://bucket/term.json",
              "task_ids": ["term-0"],
              "harness": "terminus2",
              "weight": 1,
          },
      ],
      "environment_kwargs": {"namespace": "ns", "run_id": "eval-run"},
      "env_config": {"verify_timeout_sec": 600},
  }
  data.update(overrides)
  path = tmp / "mixture.json"
  path.write_text(json.dumps(data), encoding="utf-8")
  return str(path)


def _jsonl_file(tmp: pathlib.Path, ids: tuple[str, ...] = ("a", "b")) -> str:
  """Writes a temporary JSONL dataset file."""
  path = tmp / "dataset.jsonl"
  lines = [
      json.dumps({
          "instance_id": iid,
          "env_config": {
              "task_dir": f"/tasks/{iid}",
              "harness": "terminus2",
              "environment_kwargs": {"namespace": "ns"},
          },
      })
      for iid in ids
  ]
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return str(path)


def _hp(
    *,
    mixture: str | None = "gs://b/mix.json",
    dataset: str | None = None,
    output_dir: str = "/tmp/eval-out",
    rollout_mixture: str | None = "gs://b/mix.json",
    data_extra: dict[str, Any] | None = None,
    cluster_extra: dict[str, Any] | None = None,
    rollout_model_extra: dict[str, Any] | None = None,
    actor_model_extra: dict[str, Any] | None = None,
    rollout_engine: str = "inprocess_vllm",
    rollout_mesh_axes: dict[str, int] | None = None,
    maxtext_extra_config: dict[str, Any] | None = None,
) -> _FakeHp:
  """Builds a `_FakeHp` instance for eval recipe tests."""
  data_config: dict[str, Any] = {"output_dir": output_dir}
  if mixture is not None:
    data_config["mixture"] = mixture
  if dataset is not None:
    data_config["dataset"] = dataset
  if data_extra:
    data_config.update(data_extra)

  rollout_env = (
      {tunix_train.MIXTURE_ENV: rollout_mixture}
      if rollout_mixture is not None
      else {}
  )
  cluster: dict[str, Any] = {
      "debug": False,
      "rollout_replicas": 2,
      "min_rollout_replicas": None,
      "init_timeout_s": 30,
      "stop_workers_on_exit": True,
      "fault_tolerance": {
          "enabled": True,
          "max_task_retries": 1,
          "poll_retry_budget_s": None,
          "min_active_rollout_ratio": 0.5,
          "min_active_rollout_grace_s": 0.5,
      },
      "roles": {"rollout": {"env": rollout_env}},
  }
  if cluster_extra:
    cluster.update(cluster_extra)

  rollout_model = {
      "model_source": "maxtext",
      "kwargs": {"maxtext_model_name": "qwen3.5-35b-a3b"},
  }
  if rollout_model_extra:
    rollout_model.update(rollout_model_extra)

  actor_model = {
      "model_source": "maxtext",
      "model_path": "/ckpt/0/items",
      "kwargs": {"maxtext_model_name": "qwen3.5-35b-a3b"},
  }
  if actor_model_extra:
    actor_model.update(actor_model_extra)

  cfg: dict[str, Any] = {
      "rollout_engine": rollout_engine,
      "env_class_path": "harbor_env",
      "agent_class_path": "harbor_agent",
      "env_kwargs": {"max_steps": 30},
      "agent_kwargs": {},
      "data_config": data_config,
      "agentic_grpo_config": {"max_turns": 25, "max_concurrency": 4},
      "rollout_config": {"total_generation_steps": 8192},
      "cluster_config": cluster,
      "rollout_model_config": rollout_model,
      "actor_model_config": actor_model,
      "dist_training_config": {
          "maxtext_extra_config": dict(maxtext_extra_config or {})
      },
  }
  return _FakeHp(
      config=cfg,
      rollout_mesh_axes=rollout_mesh_axes
      or {"fsdp": 1, "dp": 1, "tp": 1, "expert": 4},
  )


def _ok_rollout_response(reward: float = 1.0, status: str = "COMPLETED") -> Any:
  traj = {
      "trajectory_reward": reward,
      "status": status,
      "steps": [{"action": "ls"}],
      "prompt_tokens": [1, 2, 3],
      "conversation_tokens": [1, 2, 3, 4, 5],
  }
  return types.SimpleNamespace(
      status="COMPLETED",
      error=None,
      payload=types.SimpleNamespace(traj=traj),
  )


class _FakeActorHandle:
  """In-memory async ActorHandle test double."""

  def __init__(
      self,
      worker_id: str,
      handler: Any,
      *,
      fail_dispatch: BaseException | None = None,
      fail_poll_after: int | None = None,
      poll_error: BaseException | None = None,
  ):
    self.worker_id = worker_id
    self._handler = handler
    self._fail_dispatch = fail_dispatch
    self._fail_poll_after = fail_poll_after
    self._poll_error = poll_error or ConnectionError("worker died")
    self._queue: asyncio.Queue[_FakeExecResponse] = asyncio.Queue()
    self._polls_served = 0
    self.is_closed = False
    self.dispatched: list[tuple[str, str, Any]] = []
    self.in_flight_now = 0
    self.max_in_flight_seen = 0
    self._tasks: set[asyncio.Task[None]] = set()

  async def dispatch_task(
      self,
      request_id: str,
      method_name: str,
      *args: Any,
      **kwargs: Any,
  ) -> str:
    """Schedules the fake handler and records in-flight concurrency."""
    del args
    if self._fail_dispatch is not None:
      raise self._fail_dispatch
    requests = kwargs["requests"]
    self.dispatched.append((request_id, method_name, requests))
    self.in_flight_now += 1
    self.max_in_flight_seen = max(self.max_in_flight_seen, self.in_flight_now)

    async def _run() -> None:
      try:
        res = await self._handler(self.worker_id, request_id, requests)
      finally:
        self.in_flight_now -= 1
      await self._queue.put(res)

    task = asyncio.create_task(_run())
    self._tasks.add(task)
    task.add_done_callback(self._tasks.discard)
    return request_id

  async def poll_responses(
      self, timeout_s: float = 5.0
  ) -> _FakeExecResponse | None:
    """Returns the next queued response or raises the injected poll error."""
    if (
        self._fail_poll_after is not None
        and self._polls_served >= self._fail_poll_after
    ):
      raise self._poll_error
    try:
      resp = await asyncio.wait_for(
          self._queue.get(), timeout=min(timeout_s, 0.05)
      )
      self._polls_served += 1
      return resp
    except asyncio.TimeoutError:
      return None

  def sync_close(self) -> None:
    self.is_closed = True


class _FakeRegistry:
  """Minimal `WorkerRegistry` stand-in."""

  def __init__(self):
    self._entries: dict[str, tuple[Any, Any, _FakeAdmissionStatus]] = {}
    self.unregistered: list[Any] = []

  def add(
      self,
      worker_id: str,
      handle: Any,
      status: _FakeAdmissionStatus = _FakeAdmissionStatus.ACTIVE,
  ) -> None:
    info = types.SimpleNamespace(
        worker_id=worker_id, roles=frozenset({"rollout"})
    )
    self._entries[worker_id] = (info, handle, status)

  def targets(self, role: Any, *, statuses: Any) -> list[tuple[Any, Any]]:
    del role
    allowed = set(statuses)
    return [
        (info, handle)
        for _, (info, handle, status) in sorted(self._entries.items())
        if status in allowed
    ]

  def unregister_handle(self, handle: Any) -> str | None:
    self.unregistered.append(handle)
    for wid, (_, h, _) in list(self._entries.items()):
      if h is handle:
        self._entries.pop(wid)
        handle.sync_close()
        return wid
    return None


class EvalDatasetAndSettingsTest(unittest.TestCase):
  """Tests `load_eval_rows`, `create_dataset`, and `eval_settings`."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def test_mixture_loads_single_unshuffled_pass_with_env_defaults(self):
    """Loads one unshuffled pass from a mixture with launcher env defaults."""
    path = _mixture_file(self.tmp)
    rows, resolved = tunix_eval_recipe.load_eval_rows(
        mixture=path,
        environment_kwargs={"max_concurrent": 8},
        environ={
            "NODE_SELECTOR_KEY": "pool",
            "NODE_SELECTOR_VAL": "sandbox",
            "ORCHESTRATOR_ID": "eval-orch",
            "KUBERNETES_SERVICE_HOST": "10.0.0.1",
        },
    )
    self.assertIsNotNone(resolved)
    self.assertEqual(
        [r["instance_id"] for r in rows], ["swe-0", "swe-1", "term-0"]
    )
    self.assertEqual([r["task_name"] for r in rows], ["swe", "swe", "term"])
    ek = rows[0]["env_config"]["environment_kwargs"]
    self.assertEqual(ek["namespace"], "ns")
    self.assertEqual(ek["run_id"], "eval-run")
    self.assertEqual(ek["created_by"], "eval-orch")
    self.assertEqual(ek["node_selector"], {"pool": "sandbox"})
    self.assertEqual(ek["max_concurrent"], 8)
    self.assertTrue(ek["in_cluster"])
    self.assertTrue(ek["claim_only"])

  def test_mixture_tasks_limit_and_duplicate_id_rejection(self):
    """Enforces `tasks_limit` and rejects duplicate task IDs across sources."""
    path = _mixture_file(self.tmp)
    rows, _ = tunix_eval_recipe.load_eval_rows(mixture=path, tasks_limit=2)
    self.assertEqual([r["instance_id"] for r in rows], ["swe-0", "swe-1"])

    dup = _mixture_file(
        self.tmp,
        sources=[
            {
                "name": "s1",
                "dataset_uri": "gs://b/s1",
                "manifest": "gs://b/s1.json",
                "task_ids": ["same"],
                "harness": "terminus2",
            },
            {
                "name": "s2",
                "dataset_uri": "gs://b/s2",
                "manifest": "gs://b/s2.json",
                "task_ids": ["same"],
                "harness": "terminus2",
            },
        ],
    )
    with self.assertRaisesRegex(ValueError, "Duplicate task_id"):
      tunix_eval_recipe.load_eval_rows(mixture=dup)

  def test_jsonl_dataset_defaults_claim_only_false_unless_explicit(self):
    """Defaults `claim_only` to False for JSONL unless explicitly overridden."""
    jsonl = _jsonl_file(self.tmp)
    rows, resolved = tunix_eval_recipe.load_eval_rows(
        dataset=jsonl,
        environment_kwargs={"max_concurrent": 6},
        environ={"ORCHESTRATOR_ID": "eval-orch"},
    )
    self.assertIsNone(resolved)
    self.assertEqual([r["instance_id"] for r in rows], ["a", "b"])
    ek = rows[0]["env_config"]["environment_kwargs"]
    self.assertFalse(ek["claim_only"])
    self.assertEqual(ek["max_concurrent"], 6)
    self.assertEqual(ek["run_id"], "eval-orch")

    explicit_rows, _ = tunix_eval_recipe.load_eval_rows(
        dataset=jsonl, environment_kwargs={"claim_only": True}
    )
    self.assertTrue(
        explicit_rows[0]["env_config"]["environment_kwargs"]["claim_only"]
    )

  def test_requires_exactly_one_of_mixture_or_dataset_and_forbids_namespace(
      self,
  ):
    """Rejects missing/ambiguous inputs and forbidden namespace overrides."""
    with self.assertRaisesRegex(ValueError, "exactly one"):
      tunix_eval_recipe.load_eval_rows()
    with self.assertRaisesRegex(ValueError, "exactly one"):
      tunix_eval_recipe.load_eval_rows(mixture="a.json", dataset="b.jsonl")
    with self.assertRaisesRegex(ValueError, "namespace"):
      tunix_eval_recipe.load_eval_rows(
          mixture=_mixture_file(self.tmp),
          environment_kwargs={"namespace": "other"},
      )

  @unittest.skipUnless(_HAS_GRAIN, "grain not installed")
  def test_create_dataset_returns_grain_map_dataset(self):
    """Returns a `grain.MapDataset` without run-wide metadata keys."""
    import grain  # pylint: disable=g-import-not-at-top

    ds = tunix_eval_recipe.create_dataset(
        mixture=_mixture_file(self.tmp),
        output_dir=str(self.tmp / "out"),
        attempts=2,
        shuffle=False,
    )
    self.assertIsInstance(ds, grain.MapDataset)
    self.assertEqual(len(ds), 3)
    self.assertEqual(ds[0]["prompt"], "swe-0")
    self.assertEqual(ds[0]["task_name"], "swe")
    self.assertNotIn("episode_timeout", ds[0]["metadata"])
    self.assertNotIn("overlong_filter", ds[0]["metadata"])

  def test_eval_settings_validation(self):
    """Validates mixture matching, required `output_dir`, and JSONL inputs."""
    hp = _hp(
        data_extra={"attempts": 3, "tasks_limit": 5},
        cluster_extra={"rollout_replicas": 4, "min_rollout_replicas": 2},
    )
    settings = tunix_eval_recipe.eval_settings(hp)
    self.assertEqual(settings.attempts, 3)
    self.assertEqual(settings.tasks_limit, 5)
    self.assertEqual(settings.min_rollouts, 2)
    self.assertEqual(settings.rollout_replicas, 4)
    self.assertEqual(settings.max_task_retries, 1)

    with self.assertRaisesRegex(ValueError, "TRELLIS_MIXTURE"):
      tunix_eval_recipe.eval_settings(_hp(rollout_mixture="gs://b/other.json"))
    with self.assertRaisesRegex(ValueError, "output_dir"):
      tunix_eval_recipe.eval_settings(_hp(output_dir=""))
    # JSONL does not require TRELLIS_MIXTURE on rollout workers.
    jsonl_settings = tunix_eval_recipe.eval_settings(
        _hp(mixture=None, dataset="/tmp/d.jsonl", rollout_mixture=None)
    )
    self.assertEqual(jsonl_settings.dataset, "/tmp/d.jsonl")
    self.assertEqual(jsonl_settings.rollout_replicas, 2)
    self.assertEqual(jsonl_settings.min_rollouts, 2)
    self.assertFalse(jsonl_settings.strip_think_blocks)

    thinking_hp = _hp()
    thinking_hp.config["chat_parser_config"] = {"enable_thinking": True}
    self.assertTrue(
        tunix_eval_recipe.eval_settings(thinking_hp).strip_think_blocks
    )


class DispatchAndResumeTest(unittest.TestCase):
  """Tests resume-skip, async dispatch, retries, late workers, and warming."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def _settings(self, **overrides: Any) -> tunix_eval_recipe.EvalSettings:
    """Returns default `EvalSettings` with optional field overrides."""
    base = dict(
        mixture="gs://b/mix.json",
        dataset=None,
        output_dir=str(self.tmp / "out"),
        attempts=1,
        tasks_limit=0,
        max_turns=10,
        max_response_length=4096,
        max_concurrency=2,
        min_rollouts=1,
        max_task_retries=1,
        min_active_rollout_grace_s=0.3,
        environment_kwargs={},
    )
    base.update(overrides)
    return tunix_eval_recipe.EvalSettings(**base)

  def _rows(self, names: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        {
            "instance_id": name,
            "task_name": "swe",
            "env_config": {
                "task_dir": f"/tasks/{name}",
                "harness": "openhands_tunix",
                "environment_kwargs": {"namespace": "ns"},
            },
        }
        for name in names
    ]

  def test_build_rollout_request_excludes_run_wide_metadata(self):
    """Omits run-wide `RolloutConfig` keys from `RolloutRequest.metadata`."""
    row = self._rows(("t1",))[0]
    req = tunix_eval_recipe.build_rollout_request(
        row,
        2,
        max_turns=15,
        max_response_length=2048,
        request_cls=_FakeRolloutRequest,
    )
    self.assertEqual(req.request_id, "t1__2")
    self.assertEqual(req.prompt, "t1")
    self.assertEqual(req.prompt_id, "t1")
    self.assertEqual(req.group_index, 2)
    self.assertEqual(req.max_turns, 15)
    self.assertEqual(req.max_response_length, 2048)
    self.assertNotIn("episode_timeout", req.metadata)
    self.assertNotIn("overlong_filter", req.metadata)
    self.assertEqual(req.metadata["env_config"]["max_steps"], 15)
    self.assertNotIn("strip_think_blocks", req.metadata["env_config"])

  def test_build_rollout_request_stamps_strip_think_blocks_without_override(
      self,
  ):
    """Defaults strip_think_blocks=True when enabled without overriding False."""
    row = self._rows(("t1",))[0]
    req = tunix_eval_recipe.build_rollout_request(
        row,
        0,
        max_turns=15,
        max_response_length=2048,
        request_cls=_FakeRolloutRequest,
        strip_think_blocks=True,
    )
    self.assertIs(req.metadata["env_config"]["strip_think_blocks"], True)
    # Does not mutate the source row.
    self.assertNotIn("strip_think_blocks", row["env_config"])

    row_explicit_false = {
        **row,
        "env_config": {**row["env_config"], "strip_think_blocks": False},
    }
    req_false = tunix_eval_recipe.build_rollout_request(
        row_explicit_false,
        0,
        max_turns=15,
        max_response_length=2048,
        request_cls=_FakeRolloutRequest,
        strip_think_blocks=True,
    )
    self.assertIs(req_false.metadata["env_config"]["strip_think_blocks"], False)

  def test_build_rollout_request_defaults_openhands_enable_think_false(self):
    """Thinking recipes default `enable_think=False` only for openhands_tunix."""
    row = self._rows(("t1",))[0]
    row["env_config"]["harness_options"] = {"k": 1}

    # Non-thinking recipe defaults enable_task_tracker=False for openhands_tunix
    # without injecting enable_think.
    non_thinking = tunix_eval_recipe.build_rollout_request(
        row,
        0,
        max_turns=15,
        max_response_length=2048,
        request_cls=_FakeRolloutRequest,
        strip_think_blocks=False,
    )
    self.assertEqual(
        non_thinking.metadata["env_config"]["harness_options"],
        {"k": 1, "enable_task_tracker": False},
    )

    # Thinking recipe defaults both enable_think=False and
    # enable_task_tracker=False for openhands_tunix without mutating the row.
    thinking = tunix_eval_recipe.build_rollout_request(
        row,
        0,
        max_turns=15,
        max_response_length=2048,
        request_cls=_FakeRolloutRequest,
        strip_think_blocks=True,
    )
    self.assertEqual(
        thinking.metadata["env_config"]["harness_options"],
        {"k": 1, "enable_think": False, "enable_task_tracker": False},
    )
    self.assertIs(
        thinking.metadata["env_config"]["harness_options"]["enable_think"],
        False,
    )
    self.assertIs(
        thinking.metadata["env_config"]["harness_options"][
            "enable_task_tracker"
        ],
        False,
    )
    self.assertEqual(row["env_config"]["harness_options"], {"k": 1})

    # Explicit enable_think=True on the row is preserved.
    explicit_true = {
        **row,
        "env_config": {
            **row["env_config"],
            "harness_options": {"k": 1, "enable_think": True},
        },
    }
    req_explicit = tunix_eval_recipe.build_rollout_request(
        explicit_true,
        0,
        max_turns=15,
        max_response_length=2048,
        request_cls=_FakeRolloutRequest,
        strip_think_blocks=True,
    )
    self.assertIs(
        req_explicit.metadata["env_config"]["harness_options"]["enable_think"],
        True,
    )

    # Non-openhands_tunix harnesses are untouched.
    for other_harness in ("terminus2", "mini_swe_agent"):
      other_row = {
          **row,
          "env_config": {
              **row["env_config"],
              "harness": other_harness,
              "harness_options": {"k": 1},
          },
      }
      req_other = tunix_eval_recipe.build_rollout_request(
          other_row,
          0,
          max_turns=15,
          max_response_length=2048,
          request_cls=_FakeRolloutRequest,
          strip_think_blocks=True,
      )
      self.assertEqual(
          req_other.metadata["env_config"]["harness_options"], {"k": 1}
      )

  def test_dispatch_eval_jobs_propagates_strip_think_blocks(self):
    """Dispatched eval RolloutRequests receive settings.strip_think_blocks."""
    rows = self._rows(("t0",))
    settings = self._settings(strip_think_blocks=True)
    registry = _FakeRegistry()
    seen_env_configs: list[dict[str, Any]] = []

    async def handle_req(wid, req_id, requests):
      del wid
      seen_env_configs.append(dict(requests[0].metadata["env_config"]))
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    registry.add("roll-0", _FakeActorHandle("roll-0", handle_req))
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}
    errors = asyncio.run(
        tunix_eval_recipe.dispatch_eval_jobs(
            cluster,
            [(rows[0], 0)],
            settings,
            completed,
            poll_timeout_s=0.05,
            worker_poll_s=0.02,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )
    )
    self.assertEqual(errors, 0)
    self.assertEqual(len(seen_env_configs), 1)
    self.assertIs(seen_env_configs[0]["strip_think_blocks"], True)
    self.assertIs(seen_env_configs[0]["harness_options"]["enable_think"], False)

  def test_resume_skip_and_summary_merge(self):
    """Skips existing attempt files and merges them into `summary.json`."""
    out = self.tmp / "out"
    (out / "attempts").mkdir(parents=True)
    existing_row = {
        "request_id": "t1__0",
        "instance_id": "t1",
        "attempt": 0,
        "resolved": True,
        "reward": 1.0,
        "status": "COMPLETED",
    }
    (out / "attempts" / "t1__0.json").write_text(json.dumps(existing_row))
    rows = self._rows(("t1", "t2"))
    pending, existing = tunix_eval_recipe.partition_pending_jobs(
        rows, str(out), attempts=1
    )
    self.assertEqual(existing, ["t1__0"])
    self.assertEqual([(r["instance_id"], a) for r, a in pending], [("t2", 0)])

    new_row = {
        "request_id": "t2__0",
        "instance_id": "t2",
        "attempt": 0,
        "resolved": False,
        "reward": 0.0,
        "status": "COMPLETED",
    }
    summary = tunix_eval_recipe.write_eval_summary(
        str(out), rows, attempts=1, completed_by_id={"t2__0": new_row}
    )
    self.assertTrue(summary["complete"])
    self.assertEqual(summary["resolved_instances"], 1)
    self.assertAlmostEqual(summary["pass_at_1"], 0.5)
    self.assertTrue((out / "summary.json").exists())
    self.assertTrue((out / "passrates.jsonl").exists())
    passrates = [
        json.loads(line)
        for line in (out / "passrates.jsonl").read_text().splitlines()
    ]
    self.assertEqual([r["instance_id"] for r in passrates], ["t1", "t2"])
    self.assertAlmostEqual(passrates[0]["pass_rate"], 1.0)
    self.assertAlmostEqual(passrates[1]["pass_rate"], 0.0)

  def test_write_eval_summary_multi_attempt_pass_at_k_and_passrates(self):
    """Writes unbiased pass@1/4, means, and passrates.jsonl for multi-attempt."""
    out = self.tmp / "out_multi"
    (out / "attempts").mkdir(parents=True)
    rows = self._rows(("t1", "t2"))
    # Pre-existing attempt on disk for t1__0 (resolved); rest in memory.
    (out / "attempts" / "t1__0.json").write_text(
        json.dumps({
            "request_id": "t1__0",
            "instance_id": "t1",
            "attempt": 0,
            "resolved": True,
            "reward": 1.0,
            "status": "COMPLETED",
            "steps": 6,
            "episode_tokens": 1200,
        })
    )
    completed = {}
    for attempt in range(1, 4):
      completed[f"t1__{attempt}"] = {
          "request_id": f"t1__{attempt}",
          "instance_id": "t1",
          "attempt": attempt,
          "resolved": False,
          "reward": 0.0,
          "status": "COMPLETED",
          "steps": 10,
          "episode_tokens": 2000,
      }
    for attempt in range(4):
      completed[f"t2__{attempt}"] = {
          "request_id": f"t2__{attempt}",
          "instance_id": "t2",
          "attempt": attempt,
          "resolved": False,
          "reward": 0.0,
          "status": "ERROR" if attempt == 3 else "COMPLETED",
          **({} if attempt == 3 else {"steps": 4, "episode_tokens": 800}),
      }
    summary = tunix_eval_recipe.write_eval_summary(
        str(out), rows, attempts=4, completed_by_id=completed
    )
    self.assertTrue(summary["complete"])
    self.assertAlmostEqual(summary["pass_at_1"], 0.125)
    self.assertAlmostEqual(summary["pass_at_4"], 0.5)
    self.assertNotIn("pass_at_8", summary)
    self.assertAlmostEqual(summary["mean_turns"], (6 + 30 + 12) / 7)
    self.assertAlmostEqual(
        summary["mean_episode_tokens"], (1200 + 6000 + 2400) / 7
    )
    passrates = [
        json.loads(line)
        for line in (out / "passrates.jsonl").read_text().splitlines()
    ]
    self.assertEqual([r["instance_id"] for r in passrates], ["t1", "t2"])
    self.assertAlmostEqual(passrates[0]["pass_rate"], 0.25)
    self.assertEqual(passrates[1]["errors"], 1)
    self.assertEqual(passrates[1]["non_error"], 3)
    self.assertAlmostEqual(passrates[1]["mean_turns"], 4.0)

  def test_dispatch_respects_concurrency_unwraps_list_and_advances_warmer(self):
    """Caps per-worker concurrency, unwraps list responses, and warms pools."""
    rows = self._rows(("t0", "t1", "t2", "t3", "t4"))
    settings = self._settings(max_concurrency=2)
    registry = _FakeRegistry()

    async def handle_req(wid, req_id, requests):
      del wid
      self.assertEqual(len(requests), 1)
      await asyncio.sleep(0.02)
      # RolloutWorker.generate returns list[RolloutResponse] for list input.
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    w0 = _FakeActorHandle("roll-0", handle_req)
    w1 = _FakeActorHandle("roll-1", handle_req)
    registry.add("roll-0", w0)
    registry.add("roll-1", w1)
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}
    advanced: list[int] = []
    warmer = types.SimpleNamespace(advance=advanced.append)

    errors = asyncio.run(
        tunix_eval_recipe.dispatch_eval_jobs(
            cluster,
            [(r, 0) for r in rows],
            settings,
            completed,
            warming=warmer,
            warming_batch_size=2,
            task_index_by_id={r["instance_id"]: i for i, r in enumerate(rows)},
            poll_timeout_s=0.05,
            worker_poll_s=0.02,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )
    )
    self.assertEqual(errors, 0)
    self.assertEqual(len(completed), 5)
    self.assertLessEqual(w0.max_in_flight_seen, 2)
    self.assertLessEqual(w1.max_in_flight_seen, 2)
    self.assertEqual(advanced, [0, 1, 2])
    for r in rows:
      path = pathlib.Path(
          tunix_eval_recipe.attempt_path(settings.output_dir, r, 0)
      )
      self.assertTrue(path.exists())
      saved = json.loads(path.read_text())
      self.assertTrue(saved["resolved"])
      self.assertEqual(saved["status"], "COMPLETED")

  def test_worker_disconnect_requeues_onto_healthy_worker(self):
    """Requeues in-flight jobs when a rollout worker disconnects mid-poll."""
    rows = self._rows(("t0", "t1", "t2"))
    settings = self._settings(max_concurrency=1, max_task_retries=2)
    registry = _FakeRegistry()

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      await asyncio.sleep(0.01)
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    # roll-0 fails on its first poll -> its in-flight job must move to roll-1.
    w_bad = _FakeActorHandle("roll-0", ok_handler, fail_poll_after=0)
    w_good = _FakeActorHandle("roll-1", ok_handler)
    registry.add("roll-0", w_bad)
    registry.add("roll-1", w_good)
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}

    errors = asyncio.run(
        tunix_eval_recipe.dispatch_eval_jobs(
            cluster,
            [(r, 0) for r in rows],
            settings,
            completed,
            poll_timeout_s=0.05,
            worker_poll_s=0.02,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )
    )
    self.assertEqual(errors, 0)
    self.assertEqual(set(completed), {"t0__0", "t1__0", "t2__0"})
    self.assertIn(w_bad, registry.unregistered)
    self.assertTrue(w_bad.is_closed)

  def test_late_worker_picked_up_during_grace_window(self):
    """Picks up a late replacement worker that activates within the grace window."""
    rows = self._rows(("t0", "t1"))
    settings = self._settings(
        max_concurrency=2,
        max_task_retries=1,
        min_active_rollout_grace_s=2.0,
    )
    registry = _FakeRegistry()

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    w_dead = _FakeActorHandle(
        "roll-0", ok_handler, fail_dispatch=ConnectionError("preempted")
    )
    registry.add("roll-0", w_dead)
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}

    async def run_with_late_worker() -> int:
      async def add_replacement() -> None:
        await asyncio.sleep(0.05)
        registry.add("roll-1", _FakeActorHandle("roll-1", ok_handler))

      task = asyncio.create_task(add_replacement())
      try:
        return await tunix_eval_recipe.dispatch_eval_jobs(
            cluster,
            [(r, 0) for r in rows],
            settings,
            completed,
            poll_timeout_s=0.05,
            worker_poll_s=0.02,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )
      finally:
        await task

    errors = asyncio.run(run_with_late_worker())
    self.assertEqual(errors, 0)
    self.assertEqual(set(completed), {"t0__0", "t1__0"})

  def test_retry_exhaustion_records_error_row(self):
    """Writes an ERROR attempt row once a job exhausts `max_task_retries`."""
    rows = self._rows(("t0",))
    settings = self._settings(max_concurrency=1, max_task_retries=0)
    registry = _FakeRegistry()

    async def noop_handler(wid, req_id, requests):
      del wid, req_id, requests
      await asyncio.sleep(10)

    registry.add(
        "roll-0",
        _FakeActorHandle(
            "roll-0", noop_handler, fail_dispatch=ConnectionError("boom")
        ),
    )
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}

    errors = asyncio.run(
        tunix_eval_recipe.dispatch_eval_jobs(
            cluster,
            [(r, 0) for r in rows],
            settings,
            completed,
            poll_timeout_s=0.05,
            worker_poll_s=0.02,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )
    )
    self.assertEqual(errors, 1)
    self.assertEqual(completed["t0__0"]["status"], "ERROR")
    self.assertIn("boom", completed["t0__0"]["error"])

  def test_no_active_workers_past_grace_raises(self):
    """Raises when no active rollout workers remain past the grace window."""
    rows = self._rows(("t0",))
    settings = self._settings(min_active_rollout_grace_s=0.04)
    cluster = types.SimpleNamespace(registry=_FakeRegistry())
    with self.assertRaisesRegex(RuntimeError, "No active rollout workers"):
      asyncio.run(
          tunix_eval_recipe.dispatch_eval_jobs(
              cluster,
              [(r, 0) for r in rows],
              settings,
              {},
              poll_timeout_s=0.02,
              worker_poll_s=0.02,
              request_cls=_FakeRolloutRequest,
              active_status=_FakeAdmissionStatus.ACTIVE,
              rollout_role=_FakeRole.ROLLOUT,
          )
      )

  def test_dispatch_waits_for_slow_final_attempt_write(self):
    """Waits for all in-flight attempt JSON writes before returning."""
    rows = self._rows(("t0", "t1"))
    settings = self._settings(max_concurrency=2)
    registry = _FakeRegistry()

    async def fast_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    registry.add("roll-0", _FakeActorHandle("roll-0", fast_handler))
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}
    # pylint: disable-next=protected-access
    real_write_json = tunix_eval_recipe._write_json

    def slow_write_json(path: str, payload: dict[str, Any]) -> None:
      time.sleep(0.08)
      real_write_json(path, payload)

    with mock.patch.object(
        tunix_eval_recipe, "_write_json", side_effect=slow_write_json
    ):
      errors = asyncio.run(
          tunix_eval_recipe.dispatch_eval_jobs(
              cluster,
              [(r, 0) for r in rows],
              settings,
              completed,
              poll_timeout_s=0.02,
              worker_poll_s=0.01,
              request_cls=_FakeRolloutRequest,
              active_status=_FakeAdmissionStatus.ACTIVE,
              rollout_role=_FakeRole.ROLLOUT,
          )
      )
    self.assertEqual(errors, 0)
    self.assertEqual(set(completed), {"t0__0", "t1__0"})
    for row in rows:
      self.assertTrue(
          pathlib.Path(
              tunix_eval_recipe.attempt_path(settings.output_dir, row, 0)
          ).exists()
      )

  def test_dispatch_raises_on_final_attempt_write_failure(self):
    """Propagates `_write_json` failures even on the sole/final pending write."""
    rows = self._rows(("t0",))
    settings = self._settings(max_concurrency=1)
    registry = _FakeRegistry()

    async def fast_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    registry.add("roll-0", _FakeActorHandle("roll-0", fast_handler))
    cluster = types.SimpleNamespace(registry=registry)
    with mock.patch.object(
        tunix_eval_recipe,
        "_write_json",
        side_effect=OSError("disk full"),
    ):
      with self.assertRaisesRegex(OSError, "disk full"):
        asyncio.run(
            tunix_eval_recipe.dispatch_eval_jobs(
                cluster,
                [(r, 0) for r in rows],
                settings,
                {},
                poll_timeout_s=0.02,
                worker_poll_s=0.01,
                request_cls=_FakeRolloutRequest,
                active_status=_FakeAdmissionStatus.ACTIVE,
                rollout_role=_FakeRole.ROLLOUT,
            )
        )

  def test_dispatch_cancelled_on_closed_handle_evicts_and_requeues(self):
    """Treats handle-closed `CancelledError` during dispatch as worker eviction."""
    rows = self._rows(("t0",))
    settings = self._settings(max_concurrency=1, max_task_retries=1)
    registry = _FakeRegistry()

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    class _ClosingDispatchHandle(_FakeActorHandle):
      """Handle that closes and raises `CancelledError` on dispatch."""

      async def dispatch_task(
          self,
          request_id: str,
          method_name: str,
          *args: Any,
          **kwargs: Any,
      ) -> str:
        del request_id, method_name, args, kwargs
        self.is_closed = True
        raise asyncio.CancelledError("grpc channel closed")

    w_bad = _ClosingDispatchHandle("roll-0", ok_handler)
    w_good = _FakeActorHandle("roll-1", ok_handler)
    registry.add("roll-0", w_bad)
    registry.add("roll-1", w_good)
    cluster = types.SimpleNamespace(registry=registry)
    completed: dict[str, dict[str, Any]] = {}

    errors = asyncio.run(
        tunix_eval_recipe.dispatch_eval_jobs(
            cluster,
            [(r, 0) for r in rows],
            settings,
            completed,
            poll_timeout_s=0.02,
            worker_poll_s=0.01,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )
    )
    self.assertEqual(errors, 0)
    self.assertEqual(completed["t0__0"]["status"], "COMPLETED")
    self.assertIn(w_bad, registry.unregistered)

  def test_dispatch_non_transport_error_after_settlement_skips_overwrite(self):
    """Does not overwrite an already-settled attempt on late dispatch error."""
    rows = self._rows(("t0",))
    settings = self._settings(max_concurrency=1, max_task_retries=1)
    registry = _FakeRegistry()
    # pylint: disable-next=protected-access
    real_write_json = tunix_eval_recipe._write_json
    write_calls: list[dict[str, Any]] = []
    completed: dict[str, dict[str, Any]] = {}

    async def run() -> int:
      loop = asyncio.get_running_loop()
      settled = asyncio.Event()

      class _SettleThenFailHandle(_FakeActorHandle):
        """Handle that delivers a response before failing `dispatch_task`."""

        async def dispatch_task(
            self,
            request_id: str,
            method_name: str,
            *args: Any,
            **kwargs: Any,
        ) -> str:
          del method_name, args, kwargs
          await self._queue.put(
              _FakeExecResponse(
                  request_id=request_id,
                  result=[_ok_rollout_response(reward=1.0)],
              )
          )
          await settled.wait()
          raise RuntimeError("late non-transport dispatch error")

      def tracking_write(path: str, payload: dict[str, Any]) -> None:
        write_calls.append(dict(payload))
        real_write_json(path, payload)
        loop.call_soon_threadsafe(settled.set)

      registry.add("roll-0", _SettleThenFailHandle("roll-0", None))
      with mock.patch.object(
          tunix_eval_recipe, "_write_json", side_effect=tracking_write
      ):
        return await tunix_eval_recipe.dispatch_eval_jobs(
            types.SimpleNamespace(registry=registry),
            [(r, 0) for r in rows],
            settings,
            completed,
            poll_timeout_s=0.02,
            worker_poll_s=0.01,
            request_cls=_FakeRolloutRequest,
            active_status=_FakeAdmissionStatus.ACTIVE,
            rollout_role=_FakeRole.ROLLOUT,
        )

    errors = asyncio.run(run())
    self.assertEqual(errors, 0)
    self.assertEqual(completed["t0__0"]["status"], "COMPLETED")
    self.assertEqual(len(write_calls), 1)


class OrchestratorMainTest(unittest.TestCase):
  """Tests `main()` wiring: CPU pin, resume-skip, rollout-only wait, warming."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def _install_fake_tunix_orchestrator(
      self,
      hp: _FakeHp,
      *,
      config_sha: str = "sha-ok",
      register_workers: list[tuple[str, int, bytes]] | None = None,
      active_handles: list[tuple[str, Any]] | None = None,
      layout: str = "legacy",
  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Installs minimal fake Tunix orchestrator modules into `sys.modules`."""
    state: dict[str, Any] = {
        "jax_platforms_set": None,
        "cluster_kwargs": None,
        "wait_min_workers": None,
        "brought_up_with": None,
        "teardown_stop_workers": None,
        "registered_hostnames": [],
    }

    fake_jax = types.ModuleType("jax")
    fake_jax.config = types.SimpleNamespace(
        jax_platforms="",
        update=lambda k, v: state.__setitem__("jax_platforms_set", (k, v)),
    )

    datatypes_mod = types.ModuleType("tunix.dist_rl.common.datatypes")
    datatypes_mod.Role = _FakeRole
    datatypes_mod.RolloutRequest = _FakeRolloutRequest
    datatypes_mod.FaultToleranceConfig = types.SimpleNamespace

    resolve_mod = types.ModuleType("tunix.dist_rl.launch.common.resolve_config")
    resolve_mod.initialize = lambda argv: hp
    resolve_mod.validate_task = lambda h: None

    node_utils_mod = types.ModuleType("tunix.dist_rl.launch.nodes.node_utils")
    node_utils_mod.require_discovery_context = lambda ctx: ctx
    node_utils_mod.log_resolved_config = lambda h, role: config_sha
    node_utils_mod.setup_otel_metrics = (
        lambda h, role, worker_id_str=None: False
    )
    node_utils_mod.trajectory_store_config = lambda h: None

    orch_node_mod = types.ModuleType("tunix.dist_rl.launch.nodes.orchestrator")

    def _check_worker_config(hostname, metadata, expected_sha):
      md = pickle.loads(metadata)  # pylint: disable=g-unsafe-pickle-load
      if md.get("config_sha256") != expected_sha:
        raise ValueError(f"config_sha256 mismatch on {hostname}")

    setattr(orch_node_mod, "_check_worker_config", _check_worker_config)
    orch_node_mod.resolve_weight_sync_timeouts = lambda h: (None, 1800.0)

    wr_mod = types.ModuleType("tunix.dist_rl.orchestrator.worker_registry")
    wr_mod.AdmissionStatus = _FakeAdmissionStatus

    class _FakeClusterRegistry(_FakeRegistry):
      """Cluster-scoped worker registry double recording wait calls."""

      def register_from_hostname(self, hostname, port, metadata, rpc_timeout_s):
        del port, metadata, rpc_timeout_s
        state["registered_hostnames"].append(hostname)

      def wait_for_workers(self, min_workers, timeout=None):
        del timeout
        state["wait_min_workers"] = dict(min_workers)

      def infos(self, role=None):
        del role
        return [info for info, _, _ in self._entries.values()]

    class _FakeClusterOrchestrator:

      def __init__(self, **kwargs):
        state["cluster_kwargs"] = kwargs
        self.registry = _FakeClusterRegistry()
        for wid, handle in active_handles or ():
          self.registry.add(wid, handle)

      def bring_up_workers(self, dummy_data=None):
        state["brought_up_with"] = dummy_data

    @contextlib.contextmanager
    def _managed_teardown(cluster, stop_workers_on_exit=True):
      del cluster
      state["teardown_stop_workers"] = stop_workers_on_exit
      yield

    cluster_orch_mod = types.ModuleType(
        "tunix.dist_rl.orchestrator.orchestrator"
    )
    cluster_orch_mod.ClusterOrchestrator = _FakeClusterOrchestrator
    cluster_orch_mod.managed_cluster_teardown = _managed_teardown

    re_mod = types.ModuleType("tunix.dist_rl.worker.remote_execution")
    re_mod.is_transport_error = lambda exc, *, handle=None: isinstance(
        exc, ConnectionError
    ) or bool(getattr(handle, "is_closed", False))

    if layout == "new":
      modules = {
          "jax": fake_jax,
          "tunix": types.ModuleType("tunix"),
          "tunix.dist_rl": None,
          "tunix.rl": types.ModuleType("tunix.rl"),
          "tunix.rl.common": types.ModuleType("tunix.rl.common"),
          "tunix.rl.common.datatypes": datatypes_mod,
          "tunix.rl.infra": types.ModuleType("tunix.rl.infra"),
          "tunix.rl.infra.orchestrator": types.ModuleType(
              "tunix.rl.infra.orchestrator"
          ),
          "tunix.rl.infra.orchestrator.orchestrator": cluster_orch_mod,
          "tunix.rl.infra.orchestrator.worker_registry": wr_mod,
          "tunix.rl.infra.worker": types.ModuleType("tunix.rl.infra.worker"),
          "tunix.rl.infra.worker.remote_execution": re_mod,
          "tunix.deployment": types.ModuleType("tunix.deployment"),
          "tunix.deployment.launch": types.ModuleType(
              "tunix.deployment.launch"
          ),
          "tunix.deployment.launch.resolve_config": resolve_mod,
          "tunix.deployment.nodes": types.ModuleType("tunix.deployment.nodes"),
          "tunix.deployment.nodes.node_utils": node_utils_mod,
          "tunix.deployment.nodes.orchestrator": orch_node_mod,
      }
    else:
      modules = {
          "jax": fake_jax,
          "tunix": types.ModuleType("tunix"),
          "tunix.rl": None,
          "tunix.deployment": None,
          "tunix.dist_rl": types.ModuleType("tunix.dist_rl"),
          "tunix.dist_rl.common": types.ModuleType("tunix.dist_rl.common"),
          "tunix.dist_rl.common.datatypes": datatypes_mod,
          "tunix.dist_rl.launch": types.ModuleType("tunix.dist_rl.launch"),
          "tunix.dist_rl.launch.common": types.ModuleType(
              "tunix.dist_rl.launch.common"
          ),
          "tunix.dist_rl.launch.common.resolve_config": resolve_mod,
          "tunix.dist_rl.launch.nodes": types.ModuleType(
              "tunix.dist_rl.launch.nodes"
          ),
          "tunix.dist_rl.launch.nodes.node_utils": node_utils_mod,
          "tunix.dist_rl.launch.nodes.orchestrator": orch_node_mod,
          "tunix.dist_rl.orchestrator": types.ModuleType(
              "tunix.dist_rl.orchestrator"
          ),
          "tunix.dist_rl.orchestrator.orchestrator": cluster_orch_mod,
          "tunix.dist_rl.orchestrator.worker_registry": wr_mod,
          "tunix.dist_rl.worker": types.ModuleType("tunix.dist_rl.worker"),
          "tunix.dist_rl.worker.remote_execution": re_mod,
      }
    discovery = types.SimpleNamespace(
        on_register=lambda fn: [
            fn(host, port, meta) for host, port, meta in register_workers or ()
        ]
    )
    context = types.SimpleNamespace(
        ipc=types.SimpleNamespace(discovery=discovery)
    )
    return modules, {"state": state, "context": context}

  def test_main_early_exit_when_all_attempts_exist(self):
    """Exits cleanly and writes `summary.json` when all attempts already exist."""
    mix = _mixture_file(self.tmp)
    out = self.tmp / "out"
    (out / "attempts").mkdir(parents=True)
    for iid in ("swe-0", "swe-1", "term-0"):
      (out / "attempts" / f"{iid}__0.json").write_text(
          json.dumps({
              "request_id": f"{iid}__0",
              "instance_id": iid,
              "attempt": 0,
              "resolved": True,
              "reward": 1.0,
              "status": "COMPLETED",
          })
      )
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))
    modules, info = self._install_fake_tunix_orchestrator(hp)
    with mock.patch.dict(sys.modules, modules):
      tunix_eval_recipe.main([], context=info["context"])

    self.assertEqual(
        info["state"]["jax_platforms_set"], ("jax_platforms", "cpu")
    )
    # Never created cluster or waited for workers.
    self.assertIsNone(info["state"]["cluster_kwargs"])
    summary = json.loads((out / "summary.json").read_text())
    self.assertTrue(summary["complete"])
    self.assertEqual(summary["resolved_instances"], 3)

  def test_main_waits_only_for_rollouts_warms_and_writes_summary(self):
    """Waits only for rollout workers, warms pools, and writes summary."""
    mix = _mixture_file(self.tmp)
    out = self.tmp / "out"
    hp = _hp(
        mixture=mix,
        rollout_mixture=mix,
        output_dir=str(out),
        cluster_extra={"rollout_replicas": 4, "min_rollout_replicas": 2},
    )

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
        active_handles=[("roll-0", _FakeActorHandle("roll-0", ok_handler))],
    )
    closed = []
    warmer = types.SimpleNamespace(
        advance=lambda b: None, close=lambda: closed.append(True)
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train, "start_dispatch_warming", return_value=warmer
        ) as start_warm,
    ):
      tunix_eval_recipe.main([], context=info["context"])

    # Weight sync is disabled on ClusterOrchestrator; waited ONLY for ROLLOUT.
    self.assertEqual(
        info["state"]["cluster_kwargs"]["weight_sync_mode"], "none"
    )
    self.assertEqual(info["state"]["wait_min_workers"], {_FakeRole.ROLLOUT: 2})
    self.assertNotIn(_FakeRole.ACTOR, info["state"]["wait_min_workers"])
    self.assertIsNone(info["state"]["brought_up_with"])
    self.assertTrue(info["state"]["teardown_stop_workers"])
    start_warm.assert_called_once()
    self.assertEqual(closed, [True])
    summary = json.loads((out / "summary.json").read_text())
    self.assertTrue(summary["complete"])
    self.assertEqual(summary["resolved_instances"], 3)

  def test_main_supports_reorganized_tunix_layout(self):
    """Runs `main()` against `tunix.rl.*` / `tunix.deployment.*` without `dist_rl`."""
    mix = _mixture_file(self.tmp)
    out = self.tmp / "out"
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
        active_handles=[("roll-0", _FakeActorHandle("roll-0", ok_handler))],
        layout="new",
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train, "start_dispatch_warming", return_value=None
        ),
    ):
      tunix_eval_recipe.main([], context=info["context"])
    summary = json.loads((out / "summary.json").read_text())
    self.assertTrue(summary["complete"])
    self.assertEqual(summary["resolved_instances"], 3)

  @contextlib.contextmanager
  def _isolated_tunix_tree(self, files: dict[str, str]):
    """Mounts a temporary `tunix` tree on `sys.path` with clean `sys.modules`."""
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      for rel_path, content in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
      saved_tunix = {
          k: sys.modules.pop(k)
          for k in list(sys.modules)
          if k == "tunix" or k.startswith("tunix.")
      }
      old_path = list(sys.path)
      sys.path.insert(0, str(root))
      importlib.invalidate_caches()
      try:
        yield root
      finally:
        for k in list(sys.modules):
          if k == "tunix" or k.startswith("tunix."):
            sys.modules.pop(k, None)
        sys.modules.update(saved_tunix)
        sys.path[:] = old_path
        importlib.invalidate_caches()

  def test_import_tunix_skips_non_package_tunix_rl_common_file(self):
    """Skips pre-reorg `tunix/rl/common.py` (which imports flax) on disk."""
    files = {
        "tunix/__init__.py": "",
        "tunix/rl/__init__.py": "",
        "tunix/rl/common.py": (
            "raise ModuleNotFoundError(\"No module named 'flax'\","
            ' name="flax")\n'
        ),
        "tunix/dist_rl/common/datatypes.py": 'SENTINEL = "legacy_datatypes"\n',
    }
    with self._isolated_tunix_tree(files):
      mod = tunix_eval_recipe._import_tunix(  # pylint: disable=protected-access
          "tunix.rl.common.datatypes", "tunix.dist_rl.common.datatypes"
      )
      self.assertEqual(mod.__name__, "tunix.dist_rl.common.datatypes")
      self.assertEqual(mod.SENTINEL, "legacy_datatypes")
      self.assertNotIn("tunix.rl.common", sys.modules)

  def test_import_tunix_propagates_internal_missing_dependency(self):
    """`_import_tunix` does not mask missing internal deps with legacy fallback."""
    files = {
        "tunix/__init__.py": "",
        "tunix/rl/__init__.py": "",
        "tunix/rl/common/__init__.py": "",
        "tunix/rl/common/datatypes.py": (
            "raise ModuleNotFoundError(\"No module named 'internal_dep'\","
            ' name="internal_dep")\n'
        ),
        "tunix/dist_rl/common/datatypes.py": 'SENTINEL = "legacy_datatypes"\n',
    }
    with self._isolated_tunix_tree(files):
      with self.assertRaisesRegex(ModuleNotFoundError, "internal_dep"):
        tunix_eval_recipe._import_tunix(  # pylint: disable=protected-access
            "tunix.rl.common.datatypes", "tunix.dist_rl.common.datatypes"
        )
      self.assertNotIn("tunix.dist_rl.common.datatypes", sys.modules)

  def test_main_sizes_warming_batch_from_full_rollout_replicas(self):
    """Sizes warming batch from rollout_replicas when min_rollouts is lower."""
    mix = _mixture_file(
        self.tmp,
        sources=[{
            "name": "swe",
            "dataset_uri": "gs://bucket/swe",
            "manifest": "gs://bucket/swe.json",
            "task_ids": [f"swe-{i}" for i in range(12)],
            "harness": "openhands_tunix",
            "weight": 1,
        }],
    )
    out = self.tmp / "out"
    # 4 replicas * 4 concurrency = 16 slots -> batch_size = 16 // 2 = 8,
    # even though min_rollout_replicas is 1 (which would only give 2).
    hp = _hp(
        mixture=mix,
        rollout_mixture=mix,
        output_dir=str(out),
        data_extra={"attempts": 2},
        cluster_extra={"rollout_replicas": 4, "min_rollout_replicas": 1},
    )

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
        active_handles=[("roll-0", _FakeActorHandle("roll-0", ok_handler))],
    )
    warmer = types.SimpleNamespace(advance=lambda b: None, close=lambda: None)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train,
            "start_dispatch_warming",
            autospec=True,
            return_value=warmer,
        ) as start_warm,
    ):
      tunix_eval_recipe.main([], context=info["context"])

    self.assertEqual(info["state"]["wait_min_workers"], {_FakeRole.ROLLOUT: 1})
    start_warm.assert_called_once()
    self.assertEqual(start_warm.call_args.kwargs["batch_size"], 8)
    self.assertEqual(start_warm.call_args.kwargs["num_generations"], 2)

  def test_main_rejects_mismatched_worker_config_sha(self):
    """Rejects workers registering with a mismatched `config_sha256`."""
    mix = _mixture_file(self.tmp)
    out = self.tmp / "out"
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))
    bad_meta = pickle.dumps({"config_sha256": "sha-wrong"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.9", 20001, bad_meta)],
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train, "start_dispatch_warming", return_value=None
        ),
        self.assertRaisesRegex(ValueError, "config_sha256 mismatch"),
    ):
      tunix_eval_recipe.main([], context=info["context"])

  def test_main_releases_in_cluster_fleets_after_teardown(self):
    """Sweeps run fleets only after summary, warming close, and teardown."""
    mix = _mixture_file(
        self.tmp,
        environment_kwargs={
            "namespace": "ns",
            "run_id": "eval-run",
            "in_cluster": True,
        },
    )
    out = self.tmp / "out"
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
        active_handles=[("roll-0", _FakeActorHandle("roll-0", ok_handler))],
    )
    events: list[str] = []
    real_teardown = modules[
        "tunix.dist_rl.orchestrator.orchestrator"
    ].managed_cluster_teardown

    @contextlib.contextmanager
    def tracked_teardown(cluster, stop_workers_on_exit=True):
      with real_teardown(cluster, stop_workers_on_exit=stop_workers_on_exit):
        try:
          yield
        finally:
          events.append("teardown_exit")

    modules[
        "tunix.dist_rl.orchestrator.orchestrator"
    ].managed_cluster_teardown = tracked_teardown
    real_write_summary = tunix_eval_recipe.write_eval_summary

    def tracked_summary(*args, **kwargs):
      events.append("summary")
      return real_write_summary(*args, **kwargs)

    warmer = types.SimpleNamespace(
        advance=lambda b: None, close=lambda: events.append("warming_close")
    )
    released: list[set[tuple[str, str]]] = []

    def tracked_release(runs):
      events.append("release_fleets")
      released.append(set(runs))

    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train, "start_dispatch_warming", return_value=warmer
        ),
        mock.patch.object(
            tunix_eval_recipe, "write_eval_summary", side_effect=tracked_summary
        ),
        mock.patch.object(
            tunix_eval_recipe, "_release_fleets", side_effect=tracked_release
        ),
    ):
      tunix_eval_recipe.main([], context=info["context"])

    self.assertEqual(
        events, ["summary", "warming_close", "teardown_exit", "release_fleets"]
    )
    self.assertEqual(released, [{("ns", "eval-run")}])

  def test_main_releases_fleets_on_failure_without_masking_error(self):
    """Still sweeps fleets after teardown when dispatch fails."""
    mix = _mixture_file(
        self.tmp,
        environment_kwargs={
            "namespace": "ns",
            "run_id": "eval-run",
            "in_cluster": True,
        },
    )
    out = self.tmp / "out"
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))
    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train, "start_dispatch_warming", return_value=None
        ),
        mock.patch.object(
            tunix_eval_recipe,
            "dispatch_eval_jobs",
            side_effect=RuntimeError("boom"),
        ),
        mock.patch.object(tunix_eval_recipe, "_release_fleets") as release_mock,
        self.assertRaisesRegex(RuntimeError, "boom"),
    ):
      tunix_eval_recipe.main([], context=info["context"])
    release_mock.assert_called_once_with({("ns", "eval-run")})

  def test_main_ignores_release_fleets_exception(self):
    """Logs and swallows post-run fleet sweep errors."""
    mix = _mixture_file(
        self.tmp,
        environment_kwargs={
            "namespace": "ns",
            "run_id": "eval-run",
            "in_cluster": True,
        },
    )
    out = self.tmp / "out"
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
        active_handles=[("roll-0", _FakeActorHandle("roll-0", ok_handler))],
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(
            tunix_train, "start_dispatch_warming", return_value=None
        ),
        mock.patch.object(
            tunix_eval_recipe,
            "_release_fleets",
            side_effect=ImportError("no agent_sandbox_rl"),
        ),
        # `main()` calls `basicConfig(force=True)`, which drops the handler
        # attached by `assertLogs`.
        mock.patch.object(tunix_eval_recipe.logging, "basicConfig"),
        self.assertLogs(level="ERROR") as logs,
    ):
      tunix_eval_recipe.main([], context=info["context"])
    self.assertIn(
        "Could not release eval sandbox fleets", "\n".join(logs.output)
    )
    summary = json.loads((out / "summary.json").read_text())
    self.assertTrue(summary["complete"])

  def test_main_early_exit_does_not_release_fleets(self):
    """Does not sweep fleets when all attempts are already done."""
    mix = _mixture_file(
        self.tmp,
        environment_kwargs={
            "namespace": "ns",
            "run_id": "eval-run",
            "in_cluster": True,
        },
    )
    out = self.tmp / "out"
    (out / "attempts").mkdir(parents=True)
    for iid in ("swe-0", "swe-1", "term-0"):
      (out / "attempts" / f"{iid}__0.json").write_text(
          json.dumps({
              "request_id": f"{iid}__0",
              "instance_id": iid,
              "attempt": 0,
              "resolved": True,
              "reward": 1.0,
              "status": "COMPLETED",
          })
      )
    hp = _hp(mixture=mix, rollout_mixture=mix, output_dir=str(out))
    modules, info = self._install_fake_tunix_orchestrator(hp)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(tunix_eval_recipe, "_release_fleets") as release_mock,
    ):
      tunix_eval_recipe.main([], context=info["context"])
    release_mock.assert_not_called()

  def test_fleet_runs_selects_in_cluster_rows_with_namespace_and_run_id(self):
    def row(**kwargs):
      return {"env_config": {"environment_kwargs": kwargs}}

    rows = [
        row(in_cluster=True, namespace="ns", run_id="r1"),
        row(in_cluster="true", namespace="ns", run_id="r1"),
        row(in_cluster="1", namespace="ns2", run_id="r2"),
        row(in_cluster=False, namespace="ns", run_id="local"),
        row(in_cluster=True, namespace="ns"),
        row(in_cluster=True, run_id="no-ns"),
        {"env_config": {}},
    ]
    self.assertEqual(
        tunix_eval_recipe._fleet_runs(rows),  # pylint: disable=protected-access
        {("ns", "r1"), ("ns2", "r2")},
    )

  def test_release_fleets_reaps_each_run_and_continues_after_errors(self):
    reaped = []

    def reap(run_id, namespace, in_cluster):
      reaped.append((namespace, run_id, in_cluster))
      if run_id == "bad":
        raise RuntimeError("api down")
      return {"claims": 1}

    reaper = types.ModuleType("agent_sandbox_rl.reaper")
    reaper.reap = reap
    package = types.ModuleType("agent_sandbox_rl")
    package.reaper = reaper
    with (
        mock.patch.dict(
            sys.modules,
            {"agent_sandbox_rl": package, "agent_sandbox_rl.reaper": reaper},
        ),
        self.assertLogs(level="ERROR") as logs,
    ):
      tunix_eval_recipe._release_fleets(  # pylint: disable=protected-access
          {("ns", "bad"), ("ns", "ok")}
      )
    self.assertEqual(reaped, [("ns", "bad", True), ("ns", "ok", True)])
    self.assertIn("Could not release fleet ns/bad", "\n".join(logs.output))

  def test_main_releases_only_pending_job_fleets_on_resume(self):
    """Scopes post-run fleet sweep to pending rows on resumed JSONL evals."""
    jsonl = self.tmp / "resume.jsonl"
    jsonl.write_text(
        "\n".join([
            json.dumps({
                "instance_id": "done-task",
                "env_config": {
                    "task_dir": "/tasks/done-task",
                    "harness": "terminus2",
                    "environment_kwargs": {
                        "namespace": "ns",
                        "run_id": "old-run",
                        "in_cluster": True,
                    },
                },
            }),
            json.dumps({
                "instance_id": "todo-task",
                "env_config": {
                    "task_dir": "/tasks/todo-task",
                    "harness": "terminus2",
                    "environment_kwargs": {
                        "namespace": "ns",
                        "run_id": "new-run",
                        "in_cluster": True,
                    },
                },
            }),
        ])
        + "\n",
        encoding="utf-8",
    )
    out = self.tmp / "out"
    (out / "attempts").mkdir(parents=True)
    (out / "attempts" / "done-task__0.json").write_text(
        json.dumps({
            "request_id": "done-task__0",
            "instance_id": "done-task",
            "attempt": 0,
            "resolved": True,
            "reward": 1.0,
            "status": "COMPLETED",
        })
    )
    hp = _hp(
        mixture=None,
        dataset=str(jsonl),
        rollout_mixture=None,
        output_dir=str(out),
    )

    async def ok_handler(wid, req_id, requests):
      del wid, requests
      return _FakeExecResponse(
          request_id=req_id, result=[_ok_rollout_response(reward=1.0)]
      )

    good_meta = pickle.dumps({"config_sha256": "sha-ok"})
    modules, info = self._install_fake_tunix_orchestrator(
        hp,
        config_sha="sha-ok",
        register_workers=[("10.0.0.2", 20001, good_meta)],
        active_handles=[("roll-0", _FakeActorHandle("roll-0", ok_handler))],
    )
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(tunix_eval_recipe, "_release_fleets") as release_mock,
    ):
      tunix_eval_recipe.main([], context=info["context"])
    release_mock.assert_called_once_with({("ns", "new-run")})


class RolloutMainMaxTextTest(unittest.TestCase):
  """Tests MaxText Orbax checkpoint inspection, mesh, and rollout worker."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def test_parse_scan_layers(self):
    """Parses explicit bool/string values and auto-detects from `_METADATA`."""
    self.assertTrue(tunix_eval_recipe.parse_scan_layers(True))
    self.assertFalse(tunix_eval_recipe.parse_scan_layers(False))
    self.assertTrue(tunix_eval_recipe.parse_scan_layers("true"))
    self.assertFalse(tunix_eval_recipe.parse_scan_layers("false"))
    self.assertTrue(
        tunix_eval_recipe.parse_scan_layers("auto", '{"layers": {"wi": {}}}')
    )
    self.assertFalse(
        tunix_eval_recipe.parse_scan_layers("auto", '{"layers_0": {"wi": {}}}')
    )
    with self.assertRaisesRegex(ValueError, "eval_maxtext_scan_layers"):
      tunix_eval_recipe.parse_scan_layers("maybe")

  def test_inspect_maxtext_checkpoint_reads_metadata(self):
    """Detects OCDBT, Zarr3, prefused MoE, and scan layers from `_METADATA`."""
    ckpt = self.tmp / "ckpt" / "items"
    ckpt.mkdir(parents=True)
    (ckpt / "_METADATA").write_text(
        json.dumps({
            "use_ocdbt": True,
            "use_zarr3": True,
            "item_metadata": {"params": {"decoder": {"layers": {"wi": {}}}}},
        })
    )
    info = tunix_eval_recipe.inspect_maxtext_checkpoint(
        str(self.tmp / "ckpt"), path_cls=pathlib.Path
    )
    self.assertEqual(info.path, str(ckpt))
    self.assertTrue(info.use_ocdbt)
    self.assertTrue(info.use_zarr3)
    self.assertTrue(info.prefuse_moe)
    self.assertTrue(info.scan_layers)

    # Real Orbax `tree_metadata` layout: detects `key_metadata` `wi` and ignores
    # incidental `"wi"` strings in `custom_metadata`.
    ckpt_tm = self.tmp / "ckpt_tm" / "items"
    ckpt_tm.mkdir(parents=True)
    (ckpt_tm / "_METADATA").write_text(
        json.dumps({
            "use_ocdbt": True,
            "use_zarr3": False,
            "custom_metadata": {"note": "wi"},
            "tree_metadata": {
                "('params', 'decoder', 'layers', 'wi_0')": {
                    "key_metadata": [
                        {"key": "params"},
                        {"key": "layers"},
                        {"key": "wi_0"},
                    ]
                }
            },
        })
    )
    info_unfused = tunix_eval_recipe.inspect_maxtext_checkpoint(
        str(self.tmp / "ckpt_tm"), path_cls=pathlib.Path
    )
    self.assertFalse(info_unfused.prefuse_moe)

    (ckpt_tm / "_METADATA").write_text(
        json.dumps({
            "use_ocdbt": True,
            "use_zarr3": False,
            "tree_metadata": {
                "('params', 'decoder', 'layers', 'wi')": {
                    "key_metadata": [
                        {"key": "params"},
                        {"key": "layers"},
                        {"key": "wi"},
                    ]
                }
            },
        })
    )
    info_fused = tunix_eval_recipe.inspect_maxtext_checkpoint(
        str(self.tmp / "ckpt_tm"), path_cls=pathlib.Path
    )
    self.assertTrue(info_fused.prefuse_moe)

  def _base_rollout_config(
      self,
      *,
      fp8_moe: bool,
      enable_dp_attn: bool,
      weight_sync_auto_h2d: bool = True,
      overlong_filter: bool = True,
  ) -> Any:
    """Returns a fake `RolloutConfig` matching head Tunix's MaxText fields."""

    @dataclasses.dataclass
    class _Cfg:
      """Minimal `RolloutConfig` stand-in."""

      weight_sync_mode: Any = _FakeWeightSyncMode.RAIDEN
      weight_sync_auto_h2d: bool = True
      overlong_filter: bool = True
      partial_rollout: bool = True
      tensor_parallel_size: int = 1
      data_parallel_size: int = 1
      expert_parallel_size: int = 1
      rollout_vllm_enable_dp_attention: bool = False
      rollout_vllm_init_with_random_weights: bool = True
      rollout_vllm_additional_config: dict[str, Any] = dataclasses.field(
          default_factory=lambda: {
              "maxtext_config": {
                  "model_name": "qwen3.5-397b-a17b",
                  "scan_layers": False,
                  "weight_dtype": "bfloat16",
                  "float32_gate_logits": True,
                  "float32_logits": True,
              }
          }
      )
      rollout_vllm_kwargs: dict[str, Any] = dataclasses.field(
          default_factory=lambda: {
              "additional_config": {
                  "sharding": {
                      "sharding_strategy": {
                          "expert_parallelism": 8,
                          "enable_dp_attention": enable_dp_attn,
                      }
                  },
                  "maxtext_config": {
                      "use_multimodal": False,
                      "per_device_batch_size": 0.0,
                      "fp8_moe": fp8_moe,
                  },
              }
          }
      )

      def __post_init__(self) -> None:
        if (
            not self.weight_sync_auto_h2d
            and self.weight_sync_mode != _FakeWeightSyncMode.RAIDEN
        ):
          raise ValueError(
              "weight_sync_auto_h2d=False requires weight_sync_mode='raiden',"
              f" got {self.weight_sync_mode!r}."
          )

    return _Cfg(
        weight_sync_auto_h2d=weight_sync_auto_h2d,
        overlong_filter=overlong_filter,
    )

  def test_create_maxtext_eval_worker_scanned_hooks_initialize(self):
    """Hooks `sampler.initialize()` to load/convert scanned MaxText weights."""
    hp = _hp(
        rollout_mesh_axes={"fsdp": 1, "dp": 1, "tp": 2, "expert": 4},
        maxtext_extra_config={
            "checkpoint_storage_concurrent_gb": 64,
            "kv_tp_size": 8,
        },
    )
    hp.config["actor_model_config"]["kwargs"] = {"base_num_kv_heads": 2}
    base_cfg = self._base_rollout_config(fp8_moe=True, enable_dp_attn=False)
    ckpt = tunix_eval_recipe.CheckpointInfo(
        path="/ckpt/0/items",
        use_ocdbt=True,
        use_zarr3=False,
        prefuse_moe=True,
        scan_layers=True,
    )
    events: list[str] = []

    class _FakeSampler:

      def __init__(self, **kwargs):
        self.kwargs = kwargs

      def initialize(self):
        events.append("sampler.initialize")

    class _FakeWorker:

      def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.sampler = kwargs["sampler"]

    rollout_node = types.SimpleNamespace(
        _rollout_config=lambda h, tok, sampler_type: base_cfg,
        _create_chat_parser=lambda h, tok: "chat_parser",
    )
    adapter_reg = mock.Mock()
    ocdbt_reg = mock.Mock()
    worker = tunix_eval_recipe.create_maxtext_eval_worker(
        hp,
        "roll-0",
        tokenizer="tok",
        rollout_node=rollout_node,
        inprocess_vllm_sampler_mod=types.SimpleNamespace(
            InprocessVllmSampler=_FakeSampler
        ),
        rollout_worker_mod=types.SimpleNamespace(RolloutWorker=_FakeWorker),
        tokenizer_adapter_mod=types.SimpleNamespace(
            TokenizerAdapter=lambda t: f"adapted:{t}"
        ),
        weight_sync_lib=types.SimpleNamespace(
            WeightSyncMode=_FakeWeightSyncMode
        ),
        maxtext_vllm_adapter_mod=types.SimpleNamespace(register=adapter_reg),
        inspect_checkpoint_fn=lambda *a, **kw: ckpt,
        register_ocdbt_fn=ocdbt_reg,
    )
    adapter_reg.assert_called_once()
    ocdbt_reg.assert_called_once_with(ckpt, use_ocdbt_with_pathways=True)
    self.assertIsNone(worker.sampler.kwargs["mesh"])
    cfg = worker.kwargs["config"]
    self.assertEqual(cfg.weight_sync_mode, _FakeWeightSyncMode.NONE)
    self.assertFalse(cfg.partial_rollout)
    self.assertFalse(cfg.overlong_filter)
    self.assertFalse(cfg.rollout_vllm_init_with_random_weights)
    self.assertEqual(cfg.expert_parallel_size, 4)
    self.assertEqual(cfg.tensor_parallel_size, 2)
    self.assertFalse(cfg.rollout_vllm_enable_dp_attention)
    self.assertNotIn(
        "load_parameters_path",
        cfg.rollout_vllm_additional_config["maxtext_config"],
    )

    with (
        mock.patch.object(
            tunix_eval,
            "_skip_deleted_source_arrays",
            side_effect=lambda: events.append("skip_deleted"),
        ),
        mock.patch.object(
            tunix_maxtext,
            "load_and_convert_scanned_checkpoint",
            side_effect=lambda **kw: events.append(("load", kw)),
        ),
    ):
      worker.sampler.initialize()
      # Second call is idempotent (no double weight conversion).
      worker.sampler.initialize()

    self.assertEqual(events[0], "sampler.initialize")
    self.assertEqual(events[1], "skip_deleted")
    self.assertEqual(events[2][0], "load")
    load_kw = events[2][1]
    self.assertEqual(load_kw["path"], "/ckpt/0/items")
    self.assertEqual(load_kw["mesh_tp"], 2)
    self.assertTrue(load_kw["ckpt_prefuse_moe"])
    self.assertTrue(load_kw["fp8_moe"])
    # Adapter-only keys like `fp8_moe` must not leak into pyconfig overrides.
    self.assertNotIn("fp8_moe", load_kw["maxtext_config_overrides"])
    self.assertEqual(
        load_kw["maxtext_config_overrides"]["checkpoint_storage_concurrent_gb"],
        64,
    )
    self.assertEqual(load_kw["maxtext_config_overrides"]["kv_tp_size"], 8)
    self.assertEqual(
        load_kw["maxtext_config_overrides"]["base_num_kv_heads"], 2
    )
    self.assertIs(
        load_kw["maxtext_config_overrides"]["override_model_config"], True
    )
    self.assertIs(load_kw["maxtext_config_overrides"]["use_multimodal"], False)
    self.assertEqual(len(events), 4)  # second initialize only called orig_init

  def test_create_maxtext_eval_worker_unscanned_sets_load_parameters_path(self):
    """Injects `load_parameters_path` for unscanned MaxText checkpoints."""
    hp = _hp(rollout_mesh_axes={"fsdp": 1, "dp": 1, "tp": 1, "expert": 4})
    base_cfg = self._base_rollout_config(fp8_moe=False, enable_dp_attn=True)
    ckpt = tunix_eval_recipe.CheckpointInfo(
        path="/ckpt/unscanned/items",
        use_ocdbt=False,
        use_zarr3=True,
        prefuse_moe=False,
        scan_layers=False,
    )
    called_init = []

    class _FakeSampler:

      def __init__(self, **kwargs):
        self.kwargs = kwargs

      def initialize(self):
        called_init.append(True)

    worker = tunix_eval_recipe.create_maxtext_eval_worker(
        hp,
        "roll-0",
        tokenizer="tok",
        rollout_node=types.SimpleNamespace(
            _rollout_config=lambda h, tok, sampler_type: base_cfg,
            _create_chat_parser=lambda h, tok: "chat_parser",
        ),
        inprocess_vllm_sampler_mod=types.SimpleNamespace(
            InprocessVllmSampler=_FakeSampler
        ),
        rollout_worker_mod=types.SimpleNamespace(
            RolloutWorker=lambda **kw: types.SimpleNamespace(
                kwargs=kw, sampler=kw["sampler"]
            )
        ),
        tokenizer_adapter_mod=types.SimpleNamespace(
            TokenizerAdapter=lambda t: t
        ),
        weight_sync_lib=types.SimpleNamespace(
            WeightSyncMode=_FakeWeightSyncMode
        ),
        maxtext_vllm_adapter_mod=types.SimpleNamespace(register=lambda: None),
        inspect_checkpoint_fn=lambda *a, **kw: ckpt,
        register_ocdbt_fn=lambda *a, **kw: None,
    )
    self.assertIsNone(worker.sampler.kwargs["mesh"])
    cfg = worker.kwargs["config"]
    self.assertFalse(cfg.rollout_vllm_init_with_random_weights)
    self.assertTrue(cfg.rollout_vllm_enable_dp_attention)
    mt_cfg = cfg.rollout_vllm_additional_config["maxtext_config"]
    self.assertEqual(mt_cfg["load_parameters_path"], "/ckpt/unscanned/items")
    self.assertTrue(mt_cfg["checkpoint_storage_use_zarr3"])
    self.assertFalse(mt_cfg["scan_layers"])
    with mock.patch.object(
        tunix_maxtext, "load_and_convert_scanned_checkpoint"
    ) as scanned_loader:
      worker.sampler.initialize()
    self.assertEqual(called_init, [True])
    scanned_loader.assert_not_called()

  def test_build_maxtext_eval_rollout_config_overrides_and_validation(self):
    """Covers auto_h2d reset, sentinel kv_heads, dp*fsdp, and unscanned pop."""
    hp = _hp(rollout_mesh_axes={"fsdp": 2, "dp": 2, "tp": 1, "expert": 2})
    hp.config["actor_model_config"]["kwargs"] = {"base_num_kv_heads": 0}
    base_cfg = self._base_rollout_config(
        fp8_moe=False, enable_dp_attn=True, weight_sync_auto_h2d=False
    )
    # Remove `use_multimodal` and inject stale unscanned storage keys in
    # `mt_extra` that must not overwrite the inspected checkpoint flags.
    mt_extra = base_cfg.rollout_vllm_kwargs["additional_config"][
        "maxtext_config"
    ]
    mt_extra.pop("use_multimodal")
    mt_extra["checkpoint_storage_use_ocdbt"] = True
    mt_extra["checkpoint_storage_use_zarr3"] = False
    mt_extra["checkpoint_storage_concurrent_gb"] = 1

    ckpt = tunix_eval_recipe.CheckpointInfo(
        path="/ckpt/unscanned/items",
        use_ocdbt=False,
        use_zarr3=True,
        prefuse_moe=False,
        scan_layers=False,
    )
    updated, scanned_overrides, _ = (
        tunix_eval_recipe.build_maxtext_eval_rollout_config(
            hp,
            base_cfg,
            ckpt,
            weight_sync_none=_FakeWeightSyncMode.NONE,
        )
    )
    self.assertEqual(updated.weight_sync_mode, _FakeWeightSyncMode.NONE)
    self.assertTrue(updated.weight_sync_auto_h2d)
    self.assertFalse(updated.overlong_filter)
    self.assertEqual(updated.data_parallel_size, 4)
    self.assertIs(scanned_overrides["override_model_config"], True)
    self.assertNotIn("base_num_kv_heads", scanned_overrides)
    self.assertNotIn("use_multimodal", scanned_overrides)
    updated_mt_extra = updated.rollout_vllm_kwargs["additional_config"][
        "maxtext_config"
    ]
    for ckpt_key in (
        "checkpoint_storage_use_ocdbt",
        "checkpoint_storage_use_zarr3",
        "checkpoint_storage_concurrent_gb",
    ):
      self.assertNotIn(ckpt_key, updated_mt_extra)

  def test_build_maxtext_eval_rollout_config_tolerates_missing_overlong_filter(
      self,
  ):
    """Works with older RolloutConfig definitions lacking `overlong_filter`."""

    @dataclasses.dataclass
    class _LegacyCfg:
      """Legacy `RolloutConfig` stand-in lacking `overlong_filter`."""

      weight_sync_mode: Any = _FakeWeightSyncMode.RAIDEN
      partial_rollout: bool = True
      tensor_parallel_size: int = 1
      data_parallel_size: int = 1
      expert_parallel_size: int = 1
      rollout_vllm_enable_dp_attention: bool = False
      rollout_vllm_init_with_random_weights: bool = True
      rollout_vllm_additional_config: dict[str, Any] = dataclasses.field(
          default_factory=lambda: {
              "maxtext_config": {"model_name": "qwen3.5-35b-a3b"}
          }
      )
      rollout_vllm_kwargs: dict[str, Any] = dataclasses.field(
          default_factory=dict
      )

    hp = _hp(rollout_mesh_axes={"fsdp": 1, "dp": 1, "tp": 1, "expert": 4})
    ckpt = tunix_eval_recipe.CheckpointInfo(
        path="/ckpt/0/items",
        use_ocdbt=False,
        use_zarr3=False,
        prefuse_moe=True,
        scan_layers=True,
    )
    updated, _, _ = tunix_eval_recipe.build_maxtext_eval_rollout_config(
        hp,
        _LegacyCfg(),
        ckpt,
        weight_sync_none=_FakeWeightSyncMode.NONE,
    )
    self.assertEqual(updated.weight_sync_mode, _FakeWeightSyncMode.NONE)
    self.assertFalse(updated.partial_rollout)


if __name__ == "__main__":
  unittest.main()
