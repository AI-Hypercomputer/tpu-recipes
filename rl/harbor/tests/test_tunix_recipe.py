"""Tests for harbor_env.adapters.tunix_recipe.

Tunix is not imported: the recipe config, the program class and grain (when
it is not installed) are stood in. `_head_prompt_item` copies the record
checks of Tunix's recipe orchestrator (`tunix/dist_rl/launch/nodes/
orchestrator.py`, `load_prompt_items`) at google3 head of Dec 1, 2026.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import importlib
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

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
from harbor_env.adapters import tunix_recipe
from harbor_env.adapters import tunix_train

# pylint: enable=g-import-not-at-top

_MIXTURE = {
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
            "task_ids": ["smith.0", "smith.1"],
            "harness": "mini_swe_agent",
            "weight": 2,
        },
    ],
    "environment_kwargs": {"max_warmpool_size": 16},
    "env_config": {"verify_timeout_sec": 600},
}
_RECORD_KEYS = frozenset({"prompt", "metadata", "task_name"})
_RUN_WIDE_METADATA_KEYS = frozenset({"episode_timeout", "overlong_filter"})


def _head_prompt_item(record: Any, max_turns: int = 30) -> dict[str, Any]:
  """Tunix head's `load_prompt_items.to_prompt_item` checks and output."""
  assert isinstance(record, Mapping), record
  assert not set(record) - _RECORD_KEYS, record
  metadata = record.get("metadata", {})
  assert isinstance(metadata, Mapping)
  assert not _RUN_WIDE_METADATA_KEYS & set(metadata), metadata
  task_name = record["task_name"]
  assert isinstance(task_name, str) and task_name.strip()
  return {
      "prompt": record["prompt"],
      "task_name": task_name,
      "max_turns": max_turns,
      "metadata": dict(metadata),
  }


class _Endless:
  """Tunix's repeated prompt items: index i is record i % len(records)."""

  def __init__(self, records):
    self._records = records

  def __getitem__(self, index):
    return _head_prompt_item(self._records[index % len(self._records)])


def _mixture_file(test: unittest.TestCase, data=None) -> str:
  path = os.path.join(test.create_tempdir_path(), "mixture.json")
  with open(path, "w") as f:
    json.dump(data or _MIXTURE, f)
  return path


class _TestCase(unittest.TestCase):

  def create_tempdir_path(self) -> str:
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    return tmp.name


def _order(data=None, **kwargs):
  mixture = tunix_train.parse_mixture(data or _MIXTURE)
  args = dict(seed=7, shuffle=True, passes=3)
  args.update(kwargs)
  return mixture, tunix_recipe.DispatchOrder(mixture, **args)


class EnvironmentKwargsTest(unittest.TestCase):
  """Sandbox keywords: launcher defaults < mixture < data_config."""

  _ENVIRON = {
      "NAMESPACE": "trellis",
      "ORCHESTRATOR_ID": "gj-x-orch",
      "NODE_SELECTOR_KEY": "cloud.google.com/gke-nodepool",
      "NODE_SELECTOR_VAL": "sandbox-cpu-pool",
  }

  def test_launcher_variables_fill_in_missing_keys(self):
    self.assertEqual(
        tunix_recipe.resolve_environment_kwargs({}, None, self._ENVIRON),
        {
            "claim_only": True,
            "namespace": "trellis",
            "run_id": "gj-x-orch",
            "created_by": "gj-x-orch",
            "node_selector": {
                "cloud.google.com/gke-nodepool": "sandbox-cpu-pool"
            },
        },
    )

  def test_mixture_then_overrides_take_precedence(self):
    """Mixture kwargs beat launcher defaults; data_config beats both."""
    resolved = tunix_recipe.resolve_environment_kwargs(
        {
            "namespace": "ns",
            "run_id": "run",
            "created_by": "mix-owner",
            "max_warmpool_size": 16,
        },
        {
            "max_warmpool_size": 4,
            "claim_only": False,
            "created_by": "override-owner",
        },
        self._ENVIRON,
    )
    self.assertEqual(resolved["namespace"], "ns")
    self.assertEqual(resolved["run_id"], "run")
    self.assertEqual(resolved["created_by"], "override-owner")
    self.assertEqual(resolved["max_warmpool_size"], 4)
    self.assertFalse(resolved["claim_only"])

  def test_orchestrator_id_created_by_overridden_by_mixture(self):
    """Explicit mixture created_by overrides the ORCHESTRATOR_ID default."""
    resolved = tunix_recipe.resolve_environment_kwargs(
        {"created_by": "mix-owner"},
        None,
        {"ORCHESTRATOR_ID": "gj-x-orch"},
    )
    self.assertEqual(resolved["run_id"], "gj-x-orch")
    self.assertEqual(resolved["created_by"], "mix-owner")

  def test_kubernetes_service_host_defaults_in_cluster(self):
    """KUBERNETES_SERVICE_HOST defaults in_cluster=True unless overridden."""
    in_pod = {**self._ENVIRON, "KUBERNETES_SERVICE_HOST": "10.0.0.1"}
    self.assertTrue(
        tunix_recipe.resolve_environment_kwargs({}, None, in_pod)["in_cluster"]
    )
    self.assertNotIn(
        "in_cluster",
        tunix_recipe.resolve_environment_kwargs({}, None, self._ENVIRON),
    )
    self.assertNotIn(
        "in_cluster",
        tunix_recipe.resolve_environment_kwargs(
            {}, None, {"KUBERNETES_SERVICE_HOST": ""}
        ),
    )
    self.assertFalse(
        tunix_recipe.resolve_environment_kwargs(
            {"in_cluster": False}, None, in_pod
        )["in_cluster"]
    )
    self.assertFalse(
        tunix_recipe.resolve_environment_kwargs(
            {"in_cluster": True}, {"in_cluster": False}, in_pod
        )["in_cluster"]
    )

  def test_pod_namespace_file_fallback(self):
    """Inside a pod without NAMESPACE env, falls back to the pod SA file."""
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    ns_file = os.path.join(tmp.name, "namespace")
    with open(ns_file, "w", encoding="utf-8") as f:
      f.write("pod-ns\n")
    in_pod = {
        "KUBERNETES_SERVICE_HOST": "10.0.0.1",
        "ORCHESTRATOR_ID": "run-orch",
    }
    with mock.patch.object(tunix_recipe, "_POD_NAMESPACE_FILE", ns_file):
      # Falls back to the pod namespace file when NAMESPACE is absent.
      resolved = tunix_recipe.resolve_environment_kwargs({}, None, in_pod)
      self.assertEqual(resolved["namespace"], "pod-ns")
      self.assertTrue(resolved["in_cluster"])
      # Ignored outside a Kubernetes pod.
      self.assertNotIn(
          "namespace",
          tunix_recipe.resolve_environment_kwargs({}, None, {}),
      )
      # NAMESPACE env and mixture kwargs both take precedence.
      self.assertEqual(
          tunix_recipe.resolve_environment_kwargs(
              {}, None, {**in_pod, "NAMESPACE": "env-ns"}
          )["namespace"],
          "env-ns",
      )
      self.assertEqual(
          tunix_recipe.resolve_environment_kwargs(
              {"namespace": "mix-ns"}, None, in_pod
          )["namespace"],
          "mix-ns",
      )
    # Missing pod namespace file is ignored cleanly.
    missing = os.path.join(tmp.name, "missing")
    with mock.patch.object(tunix_recipe, "_POD_NAMESPACE_FILE", missing):
      self.assertNotIn(
          "namespace",
          tunix_recipe.resolve_environment_kwargs({}, None, in_pod),
      )

  def test_no_launcher_variables(self):
    self.assertEqual(
        tunix_recipe.resolve_environment_kwargs({"namespace": "ns"}, None, {}),
        {"claim_only": True, "namespace": "ns"},
    )

  def test_rejects_namespace_override(self):
    for value in ("other", None):
      with self.subTest(namespace=value):
        with self.assertRaisesRegex(ValueError, "namespace"):
          tunix_recipe.resolve_environment_kwargs(
              {"namespace": "trellis"},
              {"namespace": value},
              self._ENVIRON,
          )


class DispatchOrderTest(unittest.TestCase):
  """The source and task of each group, by index."""

  def test_integer_weights_give_an_exact_mix_every_period(self):
    _, order = _order()
    self.assertEqual(order.period, 8)
    for start in range(0, len(order), 8):
      names = [order[i][0].name for i in range(start, start + 8)]
      self.assertEqual(names.count("swe"), 3)
      self.assertEqual(names.count("term"), 3)
      self.assertEqual(names.count("smith"), 2)

  def test_every_task_comes_up_once_per_pass_in_order(self):
    """Tasks of a source cycle in passes; each pass is a permutation."""
    _, order = _order()
    swe = [
        t for s, t in (order[i] for i in range(len(order))) if s.name == "swe"
    ]
    for start in range(0, 15, 5):
      self.assertCountEqual(
          swe[start : start + 5], [f"swe-{i}" for i in range(5)]
      )
    unshuffled = _order(shuffle=False)[1]
    swe = [t for s, t in (unshuffled[i] for i in range(16)) if s.name == "swe"]
    self.assertEqual(
        swe, ["swe-0", "swe-1", "swe-2", "swe-3", "swe-4", "swe-0"]
    )

  def test_length_covers_passes_of_the_slowest_source(self):
    # Periods to use every task once: max(ceil(5/3), ceil(4/3), ceil(2/2)) = 2.
    _, order = _order(passes=3)
    self.assertEqual(len(order), 8 * 2 * 3)
    with self.assertRaises(IndexError):
      _ = order[len(order)]

  def test_deterministic_given_the_seed(self):
    _, a = _order(seed=1)
    _, b = _order(seed=1)
    _, c = _order(seed=2)
    seq = lambda o: [o[i][1] for i in range(len(o))]
    self.assertEqual(seq(a), seq(b))
    self.assertNotEqual(seq(a), seq(c))

  def test_other_weights_are_sampled_by_weight(self):
    """Non-integer weights: sources drawn by weight, tasks still cycle."""
    data = json.loads(json.dumps(_MIXTURE))
    data["sources"][0]["weight"] = 0.5
    data["sources"][1]["weight"] = 0.25
    data["sources"][2]["weight"] = 0.25
    _, order = _order(data, passes=100)
    self.assertIsNone(order.period)
    names = [order[i][0].name for i in range(len(order))]
    self.assertAlmostEqual(names.count("swe") / len(names), 0.5, delta=0.1)
    # Each source's tasks still cycle in order of occurrence.
    smith = [
        t for s, t in (order[i] for i in range(len(order))) if s.name == "smith"
    ]
    for start in range(0, len(smith) - 1, 2):
      self.assertCountEqual(smith[start : start + 2], ["smith.0", "smith.1"])

  def test_rejects_non_positive_passes(self):
    with self.assertRaises(ValueError):
      _order(passes=0)


class RecordsTest(unittest.TestCase):
  """Records pass Tunix head's orchestrator checks and carry the env config."""

  def test_records_have_the_head_format_and_env_config(self):
    """Every record passes the checks; env config carries the overrides."""
    mixture, order = _order()
    mixture = tunix_recipe.with_environment_kwargs(
        mixture, {"max_concurrent": 32}, {"NAMESPACE": "trellis"}
    )
    records = tunix_recipe.MixtureRecords(mixture, order)
    for i in range(len(records)):
      _head_prompt_item(records[i])
    record = next(
        records[i] for i in range(8) if records[i]["task_name"] == "swe"
    )
    task_id = record["prompt"]
    self.assertEqual(
        record,
        {
            "prompt": task_id,
            "task_name": "swe",
            "metadata": {
                "instance_id": task_id,
                tunix_train.SOURCE_KEY: "swe",
                "env_config": {
                    "verify_timeout_sec": 600,
                    "task_dir": f"/tmp/trellis_train/tasks/swe/{task_id}",
                    "harness": "openhands_tunix",
                    "harness_options": {"k": 1},
                    "environment_kwargs": {
                        "claim_only": True,
                        "namespace": "trellis",
                        "max_warmpool_size": 16,
                        "max_concurrent": 32,
                        "task_manifest": "/tmp/trellis_train/manifest.json",
                    },
                },
                "agent_config": {},
            },
        },
    )

  def test_create_dataset_returns_a_grain_dataset(self):
    """With the recipe's other data_config keys, which are ignored."""
    try:
      import grain  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
    except ImportError:
      self.skipTest("grain is not installed")
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    path = os.path.join(tmp.name, "mixture.json")
    with open(path, "w") as f:
      json.dump(_MIXTURE, f)
    with self.assertLogs(level="INFO") as logs:
      dataset = tunix_recipe.create_dataset(
          mixture=path,
          split="train",
          shuffle=False,
          seed=42,
          dataset_name="R2E-Gym/R2E-Gym-Subset",
          cache_dir="/tmp/hf",
      )
    self.assertIsInstance(dataset, grain.MapDataset)
    self.assertEqual(len(dataset), 8 * 2 * tunix_recipe.DEFAULT_PASSES)
    self.assertIn("Ignoring data_config keys", "\n".join(logs.output))
    self.assertEqual(dataset[0]["prompt"], "swe-0")
    # As Tunix's orchestrator does: map, check the first record, repeat.
    items = dataset.map(_head_prompt_item).repeat()
    self.assertEqual(items[len(dataset)]["prompt"], "swe-0")


class _Hp:
  """Stands in for Tunix's `DistHyperParameters`."""

  def __init__(self, config):
    self.config = config

  def config_mapping(self, key):
    return json.loads(json.dumps(self.config[key]))


def _hp(mixture="gs://b/m.json", rollout_mixture="gs://b/m.json", **grpo):
  agentic = {
      "num_generations": 4,
      "off_policy_steps": 1,
      "max_turns": 30,
      "max_concurrency": 256,
      "drop_zero_variance_groups": False,
  }
  agentic.update(grpo)
  env = {} if rollout_mixture is None else {"TRELLIS_MIXTURE": rollout_mixture}
  return _Hp({
      "batch_size": 8,
      "data_config": {
          "mixture": mixture,
          "split": "train",
          "environment_kwargs": {"max_warmpool_size": 4},
      },
      "agentic_grpo_config": agentic,
      "rl_training_config": {"max_steps": 3},
      "cluster_config": {
          "rollout_replicas": 2,
          "roles": {"rollout": {"env": env}},
      },
  })


class RunSettingsTest(unittest.TestCase):
  """Settings read from any recipe's resolved config."""

  def test_reads_the_recipe_sizes(self):
    self.assertEqual(
        tunix_recipe.run_settings(_hp()),
        tunix_recipe.RunSettings(
            mixture="gs://b/m.json",
            environment_kwargs={"max_warmpool_size": 4},
            batch_size=8,
            num_generations=4,
            max_staleness=1,
            max_turns=30,
            max_steps=3,
            rollout_replicas=2,
            max_concurrency=256,
        ),
    )

  def test_rollout_mixture_must_match(self):
    for rollout in (None, "gs://b/other.json"):
      with self.subTest(rollout=rollout):
        with self.assertRaisesRegex(ValueError, "same file"):
          tunix_recipe.run_settings(_hp(rollout_mixture=rollout))

  def test_needs_a_mixture(self):
    with self.assertRaisesRegex(ValueError, "data_config.mixture"):
      tunix_recipe.run_settings(_hp(mixture=None))

  def test_reads_drop_zero_variance_groups(self):
    self.assertFalse(tunix_recipe.run_settings(_hp()).drop_zero_variance_groups)
    self.assertFalse(
        tunix_recipe.run_settings(
            _hp(drop_zero_variance_groups="false")
        ).drop_zero_variance_groups
    )
    self.assertTrue(
        tunix_recipe.run_settings(
            _hp(drop_zero_variance_groups=True)
        ).drop_zero_variance_groups
    )

  def test_reads_max_dispatch_ahead_batches_and_max_warm_replicas(self):
    """Reads and validates dispatch-ahead and global warm-replica caps."""
    hp = _hp(off_policy_steps=4, max_dispatch_ahead_batches=1)
    hp.config["data_config"]["max_warm_replicas"] = 1024
    hp.config["data_config"]["pass_rate_log_path"] = "/tmp/pass_rates"
    settings = tunix_recipe.run_settings(hp)
    self.assertEqual(settings.max_dispatch_ahead_batches, 1)
    self.assertEqual(settings.effective_dispatch_ahead, 1)
    self.assertEqual(settings.max_warm_replicas, 1024)
    self.assertEqual(settings.pass_rate_log_path, "/tmp/pass_rates")
    # Null defaults effective_dispatch_ahead to max_staleness.
    hp_null = _hp(off_policy_steps=4, max_dispatch_ahead_batches=None)
    settings_null = tunix_recipe.run_settings(hp_null)
    self.assertIsNone(settings_null.max_dispatch_ahead_batches)
    self.assertEqual(settings_null.effective_dispatch_ahead, 4)
    # Rejects max_dispatch_ahead_batches > off_policy_steps, < 0, or bool.
    for bad in (-1, 5, True):
      with self.subTest(max_dispatch_ahead_batches=bad):
        with self.assertRaisesRegex(ValueError, "max_dispatch_ahead_batches"):
          tunix_recipe.run_settings(
              _hp(off_policy_steps=4, max_dispatch_ahead_batches=bad)
          )
    for bad in (0, -2, False):
      with self.subTest(max_warm_replicas=bad):
        hp_bad = _hp()
        hp_bad.config["data_config"]["max_warm_replicas"] = bad
        with self.assertRaisesRegex(ValueError, "max_warm_replicas"):
          tunix_recipe.run_settings(hp_bad)

  def test_handles_null_rollout_role(self):
    hp = _hp()
    hp.config["cluster_config"]["roles"] = {"rollout": None}
    with self.assertRaisesRegex(ValueError, "same file"):
      tunix_recipe.run_settings(hp)

  def test_rejects_namespace_override_in_data_config(self):
    hp = _hp()
    hp.config["data_config"]["environment_kwargs"]["namespace"] = "other"
    with self.assertRaisesRegex(ValueError, "namespace"):
      tunix_recipe.run_settings(hp)

  def test_enable_thinking_from_hp_and_run_settings_propagation(self):
    """Reads `chat_parser_config.enable_thinking` safely across recipe forms."""
    # Missing section defaults to False without raising KeyError.
    self.assertFalse(tunix_recipe.enable_thinking_from_hp(_hp()))
    self.assertFalse(tunix_recipe.run_settings(_hp()).strip_think_blocks)

    for raw, expected in (
        (None, False),
        ({}, False),
        ({"enable_thinking": False}, False),
        ({"enable_thinking": True}, True),
        ({"enable_thinking": "true"}, True),
        ({"enable_thinking": "false"}, False),
    ):
      with self.subTest(chat_parser_config=raw):
        hp = _hp()
        hp.config["chat_parser_config"] = raw
        self.assertEqual(tunix_recipe.enable_thinking_from_hp(hp), expected)
        self.assertEqual(
            tunix_recipe.run_settings(hp).strip_think_blocks, expected
        )


class _Item:
  """A scored rollout as `tunix_train.source_metrics` reads it."""

  def __init__(self, source, reward):
    self.metadata = {tunix_train.SOURCE_KEY: source}
    self.is_valid = True
    self.traj = {
        "status": types.SimpleNamespace(name="SUCCEEDED"),
        "conversation_text": [{"role": "assistant"}],
        "trajectory_reward": reward,
    }


def _program_class():
  """A class with head's `_collect_and_log_step_metrics` signature."""

  class Program:
    """Logs metrics into `logged`."""

    def __init__(self):
      self.logged = {}

    def _log_metric(self, name, value, step):
      self.logged[name] = (value, step)

    def _collect_and_log_step_metrics(
        self, *, all_step_items, log_step, num_rollouts, **unused
    ):
      del all_step_items, unused
      return {"step": log_step, "num_rollouts": num_rollouts}

  return Program


class SourceMetricsTest(unittest.TestCase):
  """The step-metrics wrapper: feature-detected, scoped, never raising."""

  def test_logs_source_metrics_while_active_then_restores(self):
    """Wrapped inside the context, the original method back after it."""
    program_class = _program_class()
    original = program_class._collect_and_log_step_metrics  # pylint: disable=protected-access
    with tunix_recipe.log_source_metrics(program_class) as active:
      self.assertTrue(active)
      program = program_class()
      summary = program._collect_and_log_step_metrics(  # pylint: disable=protected-access
          all_step_items=[_Item("a", 1.0), _Item("b", 0.0)],
          log_step=5,
          num_rollouts=2,
      )
    self.assertEqual(summary, {"step": 5, "num_rollouts": 2})
    self.assertEqual(program.logged["sources/a/reward_mean"], (1.0, 5))
    self.assertEqual(program.logged["sources/b/reward_mean"], (0.0, 5))
    self.assertIs(program_class._collect_and_log_step_metrics, original)  # pylint: disable=protected-access

  def test_bad_items_do_not_raise_into_tunix(self):
    program_class = _program_class()
    with tunix_recipe.log_source_metrics(program_class):
      summary = program_class()._collect_and_log_step_metrics(  # pylint: disable=protected-access
          all_step_items=[object()], log_step=1, num_rollouts=1
      )
    self.assertEqual(summary, {"step": 1, "num_rollouts": 1})

  def test_changed_signature_warns_and_leaves_tunix_alone(self):
    class Program:

      def _collect_and_log_step_metrics(self, items, step):
        return items, step

    original = Program._collect_and_log_step_metrics  # pylint: disable=protected-access
    with self.assertLogs(level="WARNING") as logs:
      with tunix_recipe.log_source_metrics(Program) as active:
        self.assertFalse(active)
        self.assertIs(Program._collect_and_log_step_metrics, original)  # pylint: disable=protected-access
    self.assertIn("Per-source metrics are not logged", logs.output[0])

  def test_missing_method_warns(self):
    with self.assertLogs(level="WARNING"):
      with tunix_recipe.log_source_metrics(object) as active:
        self.assertFalse(active)

  def test_defaults_to_tunix_standard_rl_program(self):
    """Wraps Tunix's `StandardRLProgram` when `program_class` is omitted."""
    program_class = _program_class()
    original = program_class._collect_and_log_step_metrics  # pylint: disable=protected-access
    rl_program = types.ModuleType("tunix.dist_rl.orchestrator.rl_program")
    rl_program.StandardRLProgram = program_class
    orchestrator = types.ModuleType("tunix.dist_rl.orchestrator")
    orchestrator.rl_program = rl_program
    dist_rl = types.ModuleType("tunix.dist_rl")
    dist_rl.orchestrator = orchestrator
    tunix_pkg = types.ModuleType("tunix")
    tunix_pkg.dist_rl = dist_rl
    # Pre-reorg Tunix has a `tunix.rl` package without `tunix.rl.rl_program`.
    rl_pkg = types.ModuleType("tunix.rl")
    rl_pkg.__path__ = []
    tunix_pkg.rl = rl_pkg
    with mock.patch.dict(
        sys.modules,
        {
            "tunix": tunix_pkg,
            "tunix.rl": rl_pkg,
            "tunix.rl.rl_program": None,
            "tunix.dist_rl": dist_rl,
            "tunix.dist_rl.orchestrator": orchestrator,
            "tunix.dist_rl.orchestrator.rl_program": rl_program,
        },
    ):
      with tunix_recipe.log_source_metrics() as active:
        self.assertTrue(active)
        program = program_class()
        program._collect_and_log_step_metrics(  # pylint: disable=protected-access
            all_step_items=[_Item("a", 1.0)], log_step=2, num_rollouts=1
        )
    self.assertEqual(program.logged["sources/a/reward_mean"], (1.0, 2))
    self.assertIs(program_class._collect_and_log_step_metrics, original)  # pylint: disable=protected-access

  def test_defaults_to_tunix_rl_program_new_layout(self):
    """Prefers `tunix.rl.rl_program.StandardRLProgram` when available."""
    program_class = _program_class()
    original = program_class._collect_and_log_step_metrics  # pylint: disable=protected-access
    rl_program = types.ModuleType("tunix.rl.rl_program")
    rl_program.StandardRLProgram = program_class
    rl_pkg = types.ModuleType("tunix.rl")
    rl_pkg.rl_program = rl_program
    tunix_pkg = types.ModuleType("tunix")
    tunix_pkg.rl = rl_pkg
    with mock.patch.dict(
        sys.modules,
        {
            "tunix": tunix_pkg,
            "tunix.rl": rl_pkg,
            "tunix.rl.rl_program": rl_program,
            "tunix.dist_rl": None,
        },
    ):
      with tunix_recipe.log_source_metrics() as active:
        self.assertTrue(active)
        program = program_class()
        program._collect_and_log_step_metrics(  # pylint: disable=protected-access
            all_step_items=[_Item("a", 1.0)], log_step=3, num_rollouts=1
        )
    self.assertEqual(program.logged["sources/a/reward_mean"], (1.0, 3))
    self.assertIs(program_class._collect_and_log_step_metrics, original)  # pylint: disable=protected-access

  def test_internal_missing_dep_in_rl_program_does_not_fall_back(self):
    """Warns with the real internal missing dependency rather than dist_rl."""
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      (root / "tunix" / "rl").mkdir(parents=True)
      (root / "tunix" / "__init__.py").write_text("", encoding="utf-8")
      (root / "tunix" / "rl" / "__init__.py").write_text("", encoding="utf-8")
      (root / "tunix" / "rl" / "rl_program.py").write_text(
          "raise ModuleNotFoundError(\"No module named 'internal_dep'\","
          ' name="internal_dep")\n',
          encoding="utf-8",
      )
      (root / "tunix" / "dist_rl" / "orchestrator").mkdir(parents=True)
      (
          root / "tunix" / "dist_rl" / "orchestrator" / "rl_program.py"
      ).write_text(
          "class StandardRLProgram:\n"
          "  def _collect_and_log_step_metrics("
          "self, *, all_step_items, log_step):\n"
          "    pass\n",
          encoding="utf-8",
      )
      saved_tunix = {
          k: sys.modules.pop(k)
          for k in list(sys.modules)
          if k == "tunix" or k.startswith("tunix.")
      }
      old_path = list(sys.path)
      sys.path.insert(0, str(root))
      importlib.invalidate_caches()
      try:
        with self.assertLogs(level="WARNING") as logs:
          with tunix_recipe.log_source_metrics() as active:
            self.assertFalse(active)
        self.assertIn("internal_dep", logs.output[0])
        self.assertNotIn("tunix.dist_rl.orchestrator.rl_program", sys.modules)
      finally:
        for k in list(sys.modules):
          if k == "tunix" or k.startswith("tunix."):
            sys.modules.pop(k, None)
        sys.modules.update(saved_tunix)
        sys.path[:] = old_path
        importlib.invalidate_caches()

  def test_wraps_drop_tied_group_and_writes_pass_rates_then_restores(self):
    """Wraps `_drop_tied_group` alongside step metrics and restores both."""

    class DynamicProgram(_program_class()):

      def _drop_tied_group(self, group, *args, **kwargs):
        del group, args, kwargs

    orig_metrics = DynamicProgram._collect_and_log_step_metrics  # pylint: disable=protected-access
    orig_drop = DynamicProgram._drop_tied_group  # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmp:
      log_path = os.path.join(tmp, "pr.jsonl")
      with tunix_recipe.log_source_metrics(
          DynamicProgram, pass_rate_log_path=log_path
      ) as active:
        self.assertTrue(active)
        program = DynamicProgram()
        program._drop_tied_group([_Item("a", 0.0), _Item("a", 0.0)])  # pylint: disable=protected-access
        program._collect_and_log_step_metrics(  # pylint: disable=protected-access
            all_step_items=[_Item("a", 1.0), _Item("a", 0.0)],
            log_step=2,
            num_rollouts=2,
        )
      self.assertIs(
          DynamicProgram._collect_and_log_step_metrics, orig_metrics  # pylint: disable=protected-access
      )
      self.assertIs(DynamicProgram._drop_tied_group, orig_drop)  # pylint: disable=protected-access
      self.assertEqual(program.logged["sources/a/reward_mean"], (0.5, 2))
      self.assertEqual(
          program.logged["sources/a/unfiltered_reward_mean"], (0.25, 2)
      )
      self.assertEqual(program.logged["sources/a/kept_yield"], (0.5, 2))
      self.assertEqual(
          program.logged["sources/a/dropped_all_fail_groups"], (1.0, 2)
      )
      lines = open(log_path, encoding="utf-8").read().splitlines()
      self.assertEqual(len(lines), 2)

  def test_missing_tunix_warns(self):
    """Logs a warning and yields False when Tunix is not importable."""
    with mock.patch.dict(
        sys.modules,
        {
            "tunix": None,
            "tunix.rl": None,
            "tunix.rl.rl_program": None,
            "tunix.dist_rl": None,
            "tunix.dist_rl.orchestrator": None,
            "tunix.dist_rl.orchestrator.rl_program": None,
        },
    ):
      with self.assertLogs(level="WARNING") as logs:
        with tunix_recipe.log_source_metrics() as active:
          self.assertFalse(active)
    self.assertIn("Per-source metrics are not logged", logs.output[0])


class _FakeWarming:
  """Records what `harbor_run` does with the dispatch warmer."""

  def __init__(self, items, batch_size):
    self.items = items
    self.batch_size = batch_size
    self.advanced = []
    self.closed = False

  def window(self, batch):
    return {f"img{batch}": 4, f"img{batch + 1}": 4}

  def wrap(self, items):
    for index, item in enumerate(items):
      if index % self.batch_size == 0:
        self.advanced.append(index // self.batch_size)
      yield item

  def close(self):
    self.closed = True


class HarborRunTest(_TestCase):
  """The prompt items context (fake warmer, real records)."""

  def setUp(self):
    super().setUp()
    # Harbor's GKE backend (sizing reads the fleet settings) needs a
    # kubernetes module at import.
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    if tests_dir not in sys.path:
      sys.path.append(tests_dir)
    import fake_kubernetes  # pylint: disable=g-import-not-at-top

    fake_kubernetes.install()
    self.path = _mixture_file(self)
    mixture = tunix_train.load_mixture(self.path)
    order = tunix_recipe.DispatchOrder(mixture, seed=0, shuffle=False)
    self.items = _Endless(
        tunix_recipe.MixtureRecords(
            tunix_recipe.with_environment_kwargs(mixture, None, {}), order
        )
    )
    self.settings = tunix_recipe.RunSettings(
        mixture=self.path,
        environment_kwargs={"max_warmpool_size": 4},
        batch_size=8,
        num_generations=4,
        max_staleness=1,
        max_turns=30,
        max_steps=3,
        rollout_replicas=2,
        max_concurrency=8,
    )
    self.started = []

  def _start(self, mixture, items, **kwargs):
    self.started.append((mixture, items, kwargs))
    self.warming = _FakeWarming(items, kwargs["batch_size"])
    return self.warming

  def _run(self, **kwargs):
    return tunix_recipe.harbor_run(
        self.items,
        self.settings,
        program_class=_program_class(),
        start_warming=self._start,
        environ={"NAMESPACE": "trellis", "ORCHESTRATOR_ID": "gj-x-orch"},
        **kwargs,
    )

  def test_warms_the_dispatch_order_and_sets_the_turn_limit(self):
    """Warmer gets the run's items; items get the run's turn limit."""
    with self.assertLogs(level="INFO") as logs:
      with self._run() as items:
        it = iter(items)
        first = [next(it) for _ in range(17)]
    mixture, warm_items, kwargs = self.started[0]
    self.assertEqual(
        kwargs,
        {
            "batch_size": 8,
            "num_generations": 4,
            "max_staleness": 1,
            "defer_start": True,
        },
    )
    # Warmed from (max_steps + extra_steps + 2) batches: for max_steps=3,
    # max_staleness=1, extra_steps = max(1 * 4, 6, 3 // 4) = 6.
    self.assertEqual(len(warm_items), (3 + 6 + 2) * 8)
    self.assertEqual(
        [i["prompt"] for i in warm_items[:17]], [i["prompt"] for i in first]
    )
    # The resolved sandbox keywords: launcher defaults, mixture, data_config.
    self.assertEqual(
        mixture.environment_kwargs,
        {
            "claim_only": True,
            "namespace": "trellis",
            "run_id": "gj-x-orch",
            "created_by": "gj-x-orch",
            "max_warmpool_size": 4,
        },
    )
    for item in first:
      self.assertEqual(item["metadata"]["env_config"]["max_steps"], 30)
      self.assertEqual(item["max_turns"], 30)
    self.assertEqual(self.warming.advanced, [0, 1, 2])
    self.assertTrue(self.warming.closed)
    text = "\n".join(logs.output)
    # (1 + 1) x 8 x 4 claims, 32 per worker over max_concurrency 8.
    self.assertIn("up to 64 claimed sandboxes", text)
    self.assertIn("exceed max_concurrency 8", text)

  def test_drop_zero_variance_groups_uses_lazy_active_tracked_warming(self):
    """Dynamic sampling uses lazy active-item tracking sized by dispatch_ahead."""
    self.settings = dataclasses.replace(
        self.settings,
        max_staleness=4,
        max_dispatch_ahead_batches=1,
        max_warm_replicas=512,
        drop_zero_variance_groups=True,
    )
    with self._run() as items:
      it = iter(items)
      # Consume far past (max_steps + extra_steps + 2) batches.
      consumed = [next(it) for _ in range(120)]
    _, warm_items, kwargs = self.started[0]
    self.assertIs(warm_items, self.items)
    self.assertEqual(
        kwargs,
        {
            "batch_size": 8,
            "num_generations": 4,
            "max_staleness": 4,
            "max_dispatch_ahead_batches": 1,
            "lazy": True,
            "track_active_items": True,
            "max_total_replicas": 512,
            "defer_start": True,
        },
    )
    self.assertEqual(len(consumed), 120)
    self.assertEqual(self.warming.advanced, list(range(15)))
    self.assertTrue(self.warming.closed)

  def test_closes_the_warmer_when_the_run_fails(self):
    with self.assertRaises(RuntimeError):
      with self._run():
        raise RuntimeError("run failed")
    self.assertTrue(self.warming.closed)

  def test_closes_the_warmer_when_sizing_fails(self):
    """Warmer is closed if log_sandbox_sizing raises after start_warming."""
    with mock.patch.object(
        tunix_recipe,
        "log_sandbox_sizing",
        autospec=True,
        side_effect=ValueError("bad cpu"),
    ):
      with self.assertRaisesRegex(ValueError, "bad cpu"):
        with self._run():
          pass
    self.assertTrue(self.warming.closed)

  def test_handles_zero_max_steps_without_error(self):
    """max_steps=0 computes peak_warm=0 instead of raising on empty max()."""
    settings = tunix_recipe.RunSettings(
        **{**self.settings.__dict__, "max_steps": 0}
    )
    with tunix_recipe.harbor_run(
        self.items,
        settings,
        program_class=_program_class(),
        start_warming=self._start,
        environ={"NAMESPACE": "trellis"},
    ):
      pass
    self.assertTrue(self.warming.closed)

  def test_without_claim_only_the_items_pass_through(self):
    """Without a warmer (workers warm), items are still stamped."""

    def start(mixture, items, **kwargs):
      del mixture, items, kwargs
      return None

    with tunix_recipe.harbor_run(
        self.items,
        self.settings,
        program_class=_program_class(),
        start_warming=start,
        environ={"NAMESPACE": "trellis"},
    ) as items:
      it = iter(items)
      self.assertEqual(next(it)["metadata"]["env_config"]["max_steps"], 30)

  def test_warns_when_batch_size_is_not_a_multiple_of_the_period(self):
    """Steps would not all have the mixture's exact source mix."""
    settings = tunix_recipe.RunSettings(
        **{**self.settings.__dict__, "batch_size": 6}
    )
    with mock.patch.object(
        tunix_recipe,
        "DispatchOrder",
        autospec=True,
        side_effect=AssertionError("harbor_run must not build DispatchOrder"),
    ):
      with self.assertLogs(level="WARNING") as logs:
        with tunix_recipe.harbor_run(
            self.items,
            settings,
            program_class=_program_class(),
            start_warming=self._start,
            environ={"NAMESPACE": "trellis"},
        ):
          pass
    self.assertIn("not a multiple of the mixture's period 8", logs.output[0])

  def test_non_integer_weights_skip_period_warning_and_dispatch_order(self):
    """Non-integer weights have no period and must not build DispatchOrder."""
    data = {
        **_MIXTURE,
        "sources": [
            {**_MIXTURE["sources"][0], "weight": 2.5},
            {**_MIXTURE["sources"][1], "weight": 1.5},
        ],
    }
    path = _mixture_file(self, data)
    settings = tunix_recipe.RunSettings(
        **{**self.settings.__dict__, "mixture": path, "batch_size": 6}
    )
    with mock.patch.object(
        tunix_recipe,
        "DispatchOrder",
        autospec=True,
        side_effect=AssertionError("harbor_run must not build DispatchOrder"),
    ):
      with self.assertLogs(level="INFO") as logs:
        with tunix_recipe.harbor_run(
            self.items,
            settings,
            program_class=_program_class(),
            start_warming=self._start,
            environ={"NAMESPACE": "trellis"},
        ):
          pass
    self.assertNotIn(
        "not a multiple of the mixture's period", "\n".join(logs.output)
    )

  def test_real_dispatch_warmer_through_start_dispatch_warming(self):
    """tunix_train.start_dispatch_warming with the resolved keywords."""
    # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import fleet
    # pylint: enable=g-import-not-at-top

    added = threading.Event()
    warmer = mock.Mock()

    def _record_add(*args, **kwargs):
      del args, kwargs
      added.set()
      return types.SimpleNamespace(errors={})

    warmer.add.side_effect = _record_add
    by_task = {}
    for source in _MIXTURE["sources"]:
      for task_id in source["task_ids"]:
        by_task[(source["name"], task_id)] = f"img/{task_id}"
    with (
        mock.patch.object(tunix_train, "task_images", return_value=by_task),
        mock.patch.object(tunix_train, "worker_owner_pod", return_value=None),
        mock.patch.object(
            fleet, "start_warmer", return_value=warmer
        ) as start_warmer,
    ):
      with tunix_recipe.harbor_run(
          self.items,
          self.settings,
          program_class=_program_class(),
          environ={
              "NAMESPACE": "trellis",
              "ORCHESTRATOR_ID": "gj-x-orch",
              "KUBERNETES_SERVICE_HOST": "10.0.0.1",
          },
      ) as items:
        # Deferred start creates no pools until the first batch settles.
        self.assertEqual(warmer.add.call_count, 0)
        it = iter(items)
        next(it)
        self.assertTrue(added.wait(timeout=5.0))
    settings = start_warmer.call_args.args[0]
    self.assertEqual(settings.namespace, "trellis")
    self.assertEqual(settings.run_id, "gj-x-orch")
    self.assertEqual(settings.created_by, "gj-x-orch")
    self.assertTrue(settings.in_cluster)
    self.assertTrue(settings.claim_only)
    self.assertEqual(start_warmer.call_args.args[1], 4)  # min(G=4, 4)
    first = warmer.add.call_args_list[0].args[1]
    # Batches 0 and 1 (16 groups) of the unshuffled order.
    expected = {}
    for i in range(16):
      prompt = self.items[i]["prompt"]
      expected[f"img/{prompt}"] = min(4, expected.get(f"img/{prompt}", 0) + 4)
    self.assertEqual(first, expected)
    warmer.close.assert_called_once()

  def test_real_lazy_dispatch_warmer_with_repeated_grain_dataset(self):
    """Dynamic sampling works end-to-end with `grain.MapDataset.repeat()`."""
    if importlib.util.find_spec("grain") is None:
      self.skipTest("grain is not installed")
    # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import fleet
    # pylint: enable=g-import-not-at-top

    dataset = tunix_recipe.create_dataset(
        mixture=self.settings.mixture, passes=1, shuffle=False
    ).repeat()
    added = threading.Event()
    warmer = mock.Mock()

    def _record_add(*args, **kwargs):
      del args, kwargs
      added.set()
      return types.SimpleNamespace(errors={})

    warmer.add.side_effect = _record_add
    by_task = {}
    for source in _MIXTURE["sources"]:
      for task_id in source["task_ids"]:
        by_task[(source["name"], task_id)] = f"img/{task_id}"
    ds_settings = dataclasses.replace(
        self.settings, drop_zero_variance_groups=True
    )
    with (
        mock.patch.object(tunix_train, "task_images", return_value=by_task),
        mock.patch.object(tunix_train, "worker_owner_pod", return_value=None),
        mock.patch.object(fleet, "start_warmer", return_value=warmer),
    ):
      with tunix_recipe.harbor_run(
          dataset,
          ds_settings,
          program_class=_program_class(),
          environ={"NAMESPACE": "trellis", "ORCHESTRATOR_ID": "gj-x-orch"},
      ) as items:
        it = iter(items)
        # Consume well past passes=1 length and any fixed-prefix budget.
        consumed = [next(it) for _ in range(120)]
        self.assertTrue(added.wait(timeout=5.0))
    self.assertEqual(len(consumed), 120)
    self.assertGreaterEqual(warmer.add.call_count, 1)
    warmer.close.assert_called_once_with()

  def test_known_items_sizing_for_on_policy_and_off_policy_runs(self):
    """Covers on-policy and off-policy `extra_steps` headroom plus lookahead."""
    cases = [
        # (max_steps, max_staleness, expected_batches)
        (3, 0, 3 + 0 + 2),
        (10, 4, 10 + 16 + 2),
        (40, 1, 40 + 10 + 2),
    ]
    for max_steps, max_staleness, expected_batches in cases:
      with self.subTest(max_steps=max_steps, max_staleness=max_staleness):
        self.started.clear()
        settings = tunix_recipe.RunSettings(**{
            **self.settings.__dict__,
            "max_steps": max_steps,
            "max_staleness": max_staleness,
        })
        with tunix_recipe.harbor_run(
            self.items,
            settings,
            program_class=_program_class(),
            start_warming=self._start,
            environ={"NAMESPACE": "trellis"},
        ):
          pass
        _, warm_items, _ = self.started[0]
        self.assertEqual(
            len(warm_items), expected_batches * settings.batch_size
        )

  def test_log_sandbox_sizing_uses_max_dispatch_ahead_batches(self):
    """Bounds claimed sandbox sizing with max_dispatch_ahead_batches."""
    settings = dataclasses.replace(
        self.settings,
        max_staleness=4,
        max_dispatch_ahead_batches=1,
        max_warm_replicas=128,
        drop_zero_variance_groups=True,
    )
    with self.assertLogs(level="INFO") as logs:
      sizing = tunix_recipe.log_sandbox_sizing(
          settings,
          {"namespace": "trellis", "sandbox_cpu_request": "2"},
          peak_warm=8,
      )
    # (1 + 1) x 8 x 4 = 64 claims (capped by max_dispatch_ahead_batches=1,
    # not (4 + 1) x 8 x 4 = 160).
    self.assertEqual(sizing["claims"], 64.0)
    self.assertEqual(sizing["sandbox_cpu"], (64 + 8) * 2.0)
    text = "\n".join(logs.output)
    self.assertIn("max_dispatch_ahead_batches=1", text)
    self.assertIn("max_warm_replicas 128", text)
    self.assertIn("drop_zero_variance_groups=true", text)

  def test_log_sandbox_sizing_supports_whole_core_cpu_request(self):
    with self.assertLogs(level="INFO"):
      sizing = tunix_recipe.log_sandbox_sizing(
          self.settings,
          {"namespace": "trellis", "sandbox_cpu_request": "2"},
          peak_warm=8,
      )
    self.assertEqual(sizing["sandbox_cpu"], (64 + 8) * 2.0)

  def test_harbor_run_stamps_strip_think_blocks_without_overriding_mixture(
      self,
  ):
    """Thinking recipes default strip_think_blocks=True without overriding False."""
    # Non-thinking default does not inject strip_think_blocks.
    with self._run() as items:
      self.assertNotIn(
          "strip_think_blocks", next(iter(items))["metadata"]["env_config"]
      )

    # Thinking enabled stamps strip_think_blocks=True when unset in mixture.
    thinking_settings = dataclasses.replace(
        self.settings, strip_think_blocks=True
    )
    with tunix_recipe.harbor_run(
        self.items,
        thinking_settings,
        program_class=_program_class(),
        start_warming=self._start,
        environ={"NAMESPACE": "trellis"},
    ) as items:
      first = next(iter(items))
    self.assertTrue(first["metadata"]["env_config"]["strip_think_blocks"])

    # Explicit strip_think_blocks=False in the mixture is preserved.
    explicit_false_data = {
        **_MIXTURE,
        "env_config": {"verify_timeout_sec": 600, "strip_think_blocks": False},
    }
    explicit_path = _mixture_file(self, explicit_false_data)
    explicit_mix = tunix_train.load_mixture(explicit_path)
    explicit_items = _Endless(
        tunix_recipe.MixtureRecords(
            tunix_recipe.with_environment_kwargs(explicit_mix, None, {}),
            tunix_recipe.DispatchOrder(explicit_mix, seed=0, shuffle=False),
        )
    )
    explicit_settings = dataclasses.replace(
        thinking_settings, mixture=explicit_path
    )
    with tunix_recipe.harbor_run(
        explicit_items,
        explicit_settings,
        program_class=_program_class(),
        start_warming=self._start,
        environ={"NAMESPACE": "trellis"},
    ) as items:
      first_explicit = next(iter(items))
    self.assertIs(
        first_explicit["metadata"]["env_config"]["strip_think_blocks"], False
    )

  def test_harbor_run_defaults_openhands_enable_think_false_when_thinking(self):
    """Thinking recipes default `enable_think=False` only for openhands_tunix."""
    # Non-thinking recipe does not inject enable_think into any harness,
    # while defaulting enable_task_tracker=False for openhands_tunix only.
    with self._run() as items:
      it = iter(items)
      non_thinking = [next(it) for _ in range(8)]
    for item in non_thinking:
      env_cfg = item["metadata"]["env_config"]
      opts = env_cfg.get("harness_options", {})
      self.assertNotIn("enable_think", opts)
      if env_cfg["harness"] == "openhands_tunix":
        self.assertIs(opts.get("enable_task_tracker"), False)
      else:
        self.assertNotIn("enable_task_tracker", opts)

    # Thinking recipe defaults enable_think=False and enable_task_tracker=False
    # for openhands_tunix only, and does not mutate source records.
    # Materialize records once so in-place mutation of `harness_options` is
    # observable (re-indexing `self.items` rebuilds fresh dicts each lookup).
    source_records = [self.items[i] for i in range(8)]
    thinking_settings = dataclasses.replace(
        self.settings, strip_think_blocks=True
    )
    with tunix_recipe.harbor_run(
        source_records * 16,
        thinking_settings,
        program_class=_program_class(),
        start_warming=self._start,
        environ={"NAMESPACE": "trellis"},
    ) as items:
      it = iter(items)
      thinking = [next(it) for _ in range(8)]
    seen_harnesses = set()
    for item in thinking:
      env_cfg = item["metadata"]["env_config"]
      harness = env_cfg["harness"]
      seen_harnesses.add(harness)
      opts = env_cfg.get("harness_options", {})
      if harness == "openhands_tunix":
        self.assertEqual(
            opts, {"k": 1, "enable_think": False, "enable_task_tracker": False}
        )
        self.assertIs(opts["enable_think"], False)
        self.assertIs(opts["enable_task_tracker"], False)
      else:
        self.assertNotIn("enable_think", opts)
        self.assertNotIn("enable_task_tracker", opts)
    self.assertEqual(
        seen_harnesses, {"openhands_tunix", "terminus2", "mini_swe_agent"}
    )
    self.assertEqual(
        source_records[0]["metadata"]["env_config"]["harness_options"], {"k": 1}
    )

    # Explicit enable_think=True in the mixture JSON is preserved.
    explicit_true_data = json.loads(json.dumps(_MIXTURE))
    explicit_true_data["sources"][0]["harness_options"] = {
        "k": 1,
        "enable_think": True,
    }
    explicit_path = _mixture_file(self, explicit_true_data)
    explicit_mix = tunix_train.load_mixture(explicit_path)
    explicit_items = _Endless(
        tunix_recipe.MixtureRecords(
            tunix_recipe.with_environment_kwargs(explicit_mix, None, {}),
            tunix_recipe.DispatchOrder(explicit_mix, seed=0, shuffle=False),
        )
    )
    explicit_settings = dataclasses.replace(
        thinking_settings, mixture=explicit_path
    )
    with tunix_recipe.harbor_run(
        explicit_items,
        explicit_settings,
        program_class=_program_class(),
        start_warming=self._start,
        environ={"NAMESPACE": "trellis"},
    ) as items:
      first_explicit = next(iter(items))
    self.assertEqual(
        first_explicit["metadata"]["env_config"]["harness"], "openhands_tunix"
    )
    self.assertIs(
        first_explicit["metadata"]["env_config"]["harness_options"][
            "enable_think"
        ],
        True,
    )


class RolloutModuleTest(_TestCase):
  """`tunix_train_rollout` startup: resolved mixture, staged tasks, owner_pod."""

  def _import_rollout(self, path, environ, owner_pod):
    """Imports `tunix_train_rollout` with a stubbed `tunix` adapter."""
    fake_tunix = types.SimpleNamespace(
        WORKER_ENVIRONMENT_KWARGS={"owner_pod": "stale:uid"}
    )
    adapters_pkg = sys.modules["harbor_env.adapters"]
    mod_name = "harbor_env.adapters.tunix_train_rollout"
    with (
        mock.patch.dict(
            os.environ, {**environ, tunix_train.MIXTURE_ENV: path}, clear=True
        ),
        mock.patch.dict(
            sys.modules, {"harbor_env.adapters.tunix": fake_tunix}
        ),
        mock.patch.object(adapters_pkg, "tunix", fake_tunix, create=True),
        mock.patch.object(tunix_train, "stage_tasks", autospec=True) as stage,
        mock.patch.object(
            tunix_train,
            "worker_owner_pod",
            autospec=True,
            return_value=owner_pod,
        ) as worker_owner,
    ):
      sys.modules.pop(mod_name, None)
      try:
        __import__(mod_name)
      finally:
        sys.modules.pop(mod_name, None)
        if hasattr(adapters_pkg, "tunix_train_rollout"):
          delattr(adapters_pkg, "tunix_train_rollout")
    return fake_tunix.WORKER_ENVIRONMENT_KWARGS, stage, worker_owner

  def test_sets_owner_pod_and_resolves_launcher_env(self):
    """Resolves launcher env defaults and records this pod as owner."""
    path = _mixture_file(self)
    worker_kwargs, stage, worker_owner = self._import_rollout(
        path,
        {"NAMESPACE": "trellis", "ORCHESTRATOR_ID": "gj-x-orch"},
        "rollout-0:uid-1",
    )
    self.assertEqual(worker_kwargs, {"owner_pod": "rollout-0:uid-1"})
    staged_mixture = stage.call_args.args[0]
    self.assertEqual(staged_mixture.environment_kwargs["namespace"], "trellis")
    self.assertEqual(
        staged_mixture.environment_kwargs["created_by"], "gj-x-orch"
    )
    worker_owner.assert_called_once_with(staged_mixture)

  def test_clears_stale_owner_pod_when_worker_cannot_own(self):
    """Clears `owner_pod` to None so unverified request values cannot pass."""
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    if tests_dir not in sys.path:
      sys.path.append(tests_dir)
    import fake_kubernetes  # pylint: disable=g-import-not-at-top
    from harbor_env.harbor import agent_sandbox_env  # pylint: disable=g-import-not-at-top

    fake_kubernetes.install()
    path = _mixture_file(self)
    worker_kwargs, _, _ = self._import_rollout(
        path, {"NAMESPACE": "trellis"}, None
    )
    self.assertEqual(worker_kwargs, {"owner_pod": None})
    # Merging WORKER_ENVIRONMENT_KWARGS onto a request carrying a stale
    # owner_pod clears it cleanly in FleetSettings.
    merged = {
        "namespace": "trellis",
        "owner_pod": "unverified:uid",
        **worker_kwargs,
    }
    self.assertIsNone(
        agent_sandbox_env.environment_fleet_settings(merged).owner_pod
    )


class PromptItemsContextTest(_TestCase):
  """The orchestrator's entry point checks the config before warming."""

  def test_mismatched_rollout_mixture_fails_before_warming(self):
    with self.assertRaisesRegex(ValueError, "same file"):
      tunix_recipe.prompt_items_context(
          _hp(rollout_mixture="gs://b/other.json"), _Endless([])
      )

  def test_namespace_override_fails_before_warming(self):
    hp = _hp()
    hp.config["data_config"]["environment_kwargs"]["namespace"] = "other"
    with self.assertRaisesRegex(ValueError, "namespace"):
      tunix_recipe.prompt_items_context(hp, _Endless([]))


if __name__ == "__main__":
  unittest.main()
