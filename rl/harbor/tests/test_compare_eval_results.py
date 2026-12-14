"""Tests for scripts/compare_eval_results.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)


def _load_script():
  path = os.path.join(_ENV_ROOT, "scripts", "compare_eval_results.py")
  spec = importlib.util.spec_from_file_location("compare_eval_results", path)
  module = importlib.util.module_from_spec(spec)
  # dataclasses looks the module up in sys.modules.
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


cmp = _load_script()


def _write(path: str, data) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f)


class StatsTest(unittest.TestCase):

  def test_wilson_matches_published_values(self):
    # Newcombe (1998), Table I: 81/263 -> 0.2553..0.3662.
    lo, hi = cmp.wilson(81, 263)
    self.assertAlmostEqual(lo, 0.2553, places=4)
    self.assertAlmostEqual(hi, 0.3662, places=4)

  def test_square_and_add_matches_published_unpaired_example(self):
    # Newcombe's interval squares and adds Wilson half-widths. For two
    # independent samples, 7/34 vs 1/34, Fagerland et al. (2015) give
    # 0.019..0.340.
    p1, p2 = 7 / 34, 1 / 34
    l1, u1 = cmp.wilson(7, 34)
    l2, u2 = cmp.wilson(1, 34)
    self.assertAlmostEqual(
        p1 - p2 - ((p1 - l1) ** 2 + (u2 - p2) ** 2) ** 0.5, 0.019, delta=0.0015
    )
    self.assertAlmostEqual(
        p1 - p2 + ((u1 - p1) ** 2 + (p2 - l2) ** 2) ** 0.5, 0.340, delta=0.0015
    )

  def test_newcombe_paired_without_correlation_is_square_and_add(self):
    # both*neither - a_only*b_only = 1 is within [0, n/2], so phi is 0.
    diff, lo, hi = cmp.newcombe_paired(3, 4, 2, 3)
    p1, p2 = 7 / 12, 5 / 12
    l1, u1 = cmp.wilson(7, 12)
    l2, u2 = cmp.wilson(5, 12)
    self.assertAlmostEqual(diff, p1 - p2)
    self.assertAlmostEqual(lo, diff - ((p1 - l1) ** 2 + (u2 - p2) ** 2) ** 0.5)
    self.assertAlmostEqual(hi, diff + ((u1 - p1) ** 2 + (p2 - l2) ** 2) ** 0.5)

  def test_newcombe_paired_positive_correlation_narrows_interval(self):
    # Same marginals (30/50 vs 20/50); the more the runs agree, the narrower.
    _, lo_ind, hi_ind = cmp.newcombe_paired(12, 18, 8, 12)
    _, lo_cor, hi_cor = cmp.newcombe_paired(20, 10, 0, 20)
    self.assertLess(hi_cor - lo_cor, hi_ind - lo_ind)
    self.assertGreater(lo_cor, 0.0)

  def test_newcombe_paired_identical_runs(self):
    diff, lo, hi = cmp.newcombe_paired(5, 0, 0, 5)
    self.assertEqual(diff, 0.0)
    self.assertLess(lo, 0.0)
    self.assertGreater(hi, 0.0)

  def test_mcnemar_exact(self):
    self.assertEqual(cmp.mcnemar_exact(0, 0), 1.0)
    self.assertEqual(cmp.mcnemar_exact(3, 3), 1.0)
    # 10 discordant, all one way: 2 * 0.5**10.
    self.assertAlmostEqual(cmp.mcnemar_exact(10, 0), 2 / 1024)


class LoadAndCompareTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = tempfile.mkdtemp()

  def test_summary_vs_attempts_vs_job_dir(self):
    summary = os.path.join(self.dir, "summary.json")
    _write(summary, {"trials": [
        {"task": "t1", "reward": 1.0, "status": "solved"},
        {"task": "t2", "reward": 0.0, "status": "failed"},
        {"task": "t3", "reward": None, "status": "model_error"},
        {"task": "t4", "reward": None, "status": "infra_error"},
    ]})  # fmt: skip
    attempts = os.path.join(self.dir, "attempts")
    for task, reward, status in (
        ("t1", 1.0, "SUCCEEDED"),
        ("t2", 1.0, "SUCCEEDED"),
        ("t3", 0.0, "MAX_CONTEXT_LIMIT_REACHED"),
        ("t4", 1.0, "SUCCEEDED"),
        ("t5", 0.0, "ERROR"),
    ):
      _write(
          os.path.join(attempts, f"{task}__0.json"),
          {"instance_id": task, "reward": reward, "status": status},
      )
    job = os.path.join(self.dir, "job")
    for trial, task, reward in (("t1__a", "t1", 1.0), ("t2__b", "t2", 0.0)):
      _write(os.path.join(job, trial, "result.json"),
             {"task_name": task, "verifier_result": {"rewards": {"reward": reward}}})  # fmt: skip
    _write(os.path.join(job, "config.json"), {})

    a = cmp.load_run(summary, "native")
    b = cmp.load_run(attempts, "tunix")
    self.assertFalse(a.solved("t4"))
    c = cmp.compare(a, b)
    self.assertEqual(c["tasks"]["common"], 3)  # t1, t2, t3
    self.assertEqual(c["tasks"]["dropped_infra_a"], ["t4"])
    self.assertEqual(c["tasks"]["dropped_infra_b"], ["t5"])
    self.assertEqual(c["tasks"]["only_in_b"], ["t5"])
    self.assertEqual(
        c["table"], {"both": 1, "a_only": 0, "b_only": 1, "neither": 1}
    )
    self.assertEqual(c["disagreements"]["tunix_only"], ["t2"])
    self.assertAlmostEqual(c["agreement"], 2 / 3, places=4)

    j = cmp.load_run(job, "docker")
    self.assertEqual(j.rewards, {"t1": [1.0], "t2": [0.0]})
    self.assertEqual(cmp.compare(j, j)["agreement"], 1.0)

  def test_job_dir_matches_summary_infra_and_model_error_rules(self):
    """Harbor job dirs classify infra and model errors like summary.py."""
    job = os.path.join(self.dir, "job_errors")
    trials = [
        ("t1__a", "t1", {"rewards": {"reward": 1.0}}, None),
        ("t2__a", "t2", {"rewards": {"reward": 0.0}}, None),
        ("t3__a", "t3", None, "AgentTimeoutError"),
        ("t4__a", "t4", {"rewards": {"reward": 1.0}}, "AgentTimeoutError"),
        ("t5__a", "t5", {"rewards": {"reward": 0.0}}, "SandboxInfraError"),
        ("t6__a", "t6", None, None),
        ("t7__a", "t7", {"rewards": {"pass": 1}}, None),
        ("t8__a", "t8", None, "SandboxOOMError"),
    ]
    for trial, task, verifier_result, exc in trials:
      _write(
          os.path.join(job, trial, "result.json"),
          {
              "task_name": task,
              "verifier_result": verifier_result,
              "exception_info": {"exception_type": exc} if exc else None,
          },
      )
    summary = os.path.join(self.dir, "summary_errors.json")
    _write(
        summary,
        {
            "trials": [
                {"task": "t1", "reward": 1.0, "status": "solved"},
                {"task": "t2", "reward": 0.0, "status": "failed"},
                {"task": "t3", "reward": None, "status": "model_error"},
                {"task": "t4", "reward": 1.0, "status": "solved"},
                {"task": "t5", "reward": 0.0, "status": "infra_error"},
                {"task": "t6", "reward": None, "status": "infra_error"},
                {"task": "t7", "reward": 1.0, "status": "solved"},
                {"task": "t8", "reward": None, "status": "model_error"},
            ]
        },
    )

    from_job = cmp.load_run(job, "job")
    self.assertEqual(
        from_job.rewards,
        {
            "t1": [1.0],
            "t2": [0.0],
            "t3": [0.0],
            "t4": [1.0],
            "t5": [],
            "t6": [],
            "t7": [1.0],
            "t8": [0.0],
        },
    )
    self.assertEqual(from_job.infra, {"t5": 1, "t6": 1})
    self.assertFalse(from_job.solved("t5"))
    self.assertFalse(from_job.solved("t6"))

    c = cmp.compare(from_job, cmp.load_run(summary, "summary"))
    self.assertEqual(c["tasks"]["common"], 6)
    self.assertEqual(c["tasks"]["dropped_infra_a"], ["t5", "t6"])
    self.assertEqual(c["tasks"]["dropped_infra_b"], ["t5", "t6"])
    self.assertEqual(c["agreement"], 1.0)
    self.assertEqual(c["solve_rate"]["job"]["solved"], 3)

  def test_later_source_replaces_task(self):
    first = os.path.join(self.dir, "run")
    rerun = os.path.join(self.dir, "rerun")
    _write(
        os.path.join(first, "t1__0.json"),
        {"instance_id": "t1", "reward": 0.0, "status": "ERROR"},
    )
    _write(
        os.path.join(first, "t2__0.json"),
        {"instance_id": "t2", "reward": 1.0, "status": "SUCCEEDED"},
    )
    _write(
        os.path.join(rerun, "t1__0.json"),
        {"instance_id": "t1", "reward": 1.0, "status": "SUCCEEDED"},
    )
    run = cmp.load_sources([first, rerun], "tunix")
    self.assertEqual(run.rewards, {"t1": [1.0], "t2": [1.0]})
    self.assertEqual(run.infra, {})

  def test_several_trials_per_task_solved_by_majority(self):
    summary = os.path.join(self.dir, "summary.json")
    _write(summary, {"trials": [
        {"task": "t1", "reward": 1.0}, {"task": "t1", "reward": 0.0},
        {"task": "t2", "reward": 1.0}, {"task": "t2", "reward": 0.0},
        {"task": "t2", "reward": 0.0},
    ]})  # fmt: skip
    run = cmp.load_run(summary, "x")
    self.assertTrue(run.solved("t1"))
    self.assertFalse(run.solved("t2"))

  def test_main_prints_report_and_writes_json(self):
    summary = os.path.join(self.dir, "summary.json")
    _write(
        summary,
        {
            "trials": [
                {"task": "t1", "reward": 1.0},
                {"task": "t2", "reward": 0.0},
            ]
        },
    )
    out = os.path.join(self.dir, "out.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      rc = cmp.main(["--a", summary, "--b", summary, "--a-name", "x",
                     "--b-name", "y", "--json", out])  # fmt: skip
    self.assertEqual(rc, 0)
    self.assertIn("Agreement 100.0%", buf.getvalue())
    self.assertIn("x: 1/2 = 50.0%", buf.getvalue())
    with open(out, encoding="utf-8") as f:
      self.assertEqual(json.load(f)["table"]["both"], 1)

  def test_tunix_eval_root_dir_auto_resolves_attempts(self):
    """Tunix eval root with summary.json + attempts/ loads attempts/*.json."""
    eval_root = os.path.join(self.dir, "tunix_eval_out")
    _write(
        os.path.join(eval_root, "summary.json"),
        {
            "instances": 2,
            "resolved_instances": 1,
            "resolved_instance_ids": ["t1"],
        },
    )
    _write(
        os.path.join(eval_root, "attempts", "t1__0.json"),
        {"instance_id": "t1", "reward": 1.0, "status": "COMPLETED"},
    )
    _write(
        os.path.join(eval_root, "attempts", "t2__0.json"),
        {"instance_id": "t2", "reward": 0.0, "status": "ERROR"},
    )
    from_root = cmp.load_run(eval_root, "tunix")
    from_attempts = cmp.load_run(os.path.join(eval_root, "attempts"), "tunix")
    self.assertEqual(from_root.rewards, {"t1": [1.0], "t2": []})
    self.assertEqual(from_root.infra, {"t2": 1})
    self.assertEqual(from_root.rewards, from_attempts.rewards)
    self.assertEqual(from_root.infra, from_attempts.infra)

  def test_tunix_eval_root_with_empty_attempts_dir_raises_value_error(self):
    """Empty attempts/ next to summary.json fails cleanly with ValueError."""
    eval_root = os.path.join(self.dir, "empty_attempts_root")
    _write(os.path.join(eval_root, "summary.json"), {"instances": 0})
    os.makedirs(os.path.join(eval_root, "attempts"), exist_ok=True)
    with self.assertRaises(ValueError):
      cmp.load_run(eval_root, "tunix")

  def test_empty_directory_fails(self):
    with self.assertRaises(ValueError):
      cmp.load_run(self.dir, "x")


if __name__ == "__main__":
  unittest.main()
