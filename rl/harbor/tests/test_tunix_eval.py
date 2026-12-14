"""Tests for harbor_env.adapters.tunix_eval (pure parts; no Tunix or TPU)."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest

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

# pylint: enable=g-import-not-at-top


def _row(i, harness="terminus2"):
  return {
      "instance_id": i,
      "env_config": {"task_dir": f"/t/{i}", "harness": harness},
  }


class TunixEvalTest(unittest.TestCase):
  """Rows, result rows, and the summary."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def _dataset(self, rows):
    path = self.tmp / "dataset.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)

  def test_rows_are_checked(self):
    """Missing fields and duplicate ids fail before any episode runs."""
    for rows in (
        [{"instance_id": "a"}],
        [{"instance_id": "a", "env_config": {"task_dir": "/t"}}],
        [_row("a"), _row("a")],
        [],
    ):
      with self.subTest(rows=rows), self.assertRaises(ValueError):
        tunix_eval.load_rows(self._dataset(rows))
    path = self._dataset([_row("a"), _row("b")])
    self.assertEqual(len(tunix_eval.load_rows(path, tasks_limit=1)), 1)

  def test_result_rows(self):
    """Rewards, ungraded statuses and errors become rows."""
    ok = types.SimpleNamespace(
        error=None,
        payload=types.SimpleNamespace(
            traj={
                "trajectory_reward": 1.0,
                "status": "TrajectoryStatus.SUCCEEDED",
                "prompt_tokens": [1, 2],
                "conversation_tokens": [3, 4, 5],
            }
        ),
    )
    timeout = types.SimpleNamespace(
        error=None,
        payload=types.SimpleNamespace(traj={"status": "ENV_TIMEOUT"}),
    )
    failed = types.SimpleNamespace(
        error=types.SimpleNamespace(message="boom"), payload=None
    )
    r_ok = tunix_eval.result_row(_row("a"), 0, ok, 1.0)
    self.assertEqual(
        (r_ok["reward"], r_ok["resolved"], r_ok["status"]),
        (1.0, True, "SUCCEEDED"),
    )
    self.assertTrue(r_ok["verifier_ran"])
    self.assertEqual((r_ok["prompt_tokens"], r_ok["episode_tokens"]), (2, 3))
    self.assertFalse(
        tunix_eval.result_row(_row("a"), 0, timeout, 1.0)["verifier_ran"]
    )
    r_err = tunix_eval.result_row(_row("a"), 0, failed, 1.0)
    self.assertEqual((r_err["status"], r_err["error"]), ("ERROR", "boom"))
    overflow = types.SimpleNamespace(
        error=types.SimpleNamespace(
            message="prompt plus max_generation_steps exceeds max_model_len"
        ),
        payload=None,
    )
    r_ctx = tunix_eval.result_row(_row("a"), 0, overflow, 1.0)
    self.assertEqual(
        (r_ctx["status"], r_ctx["verifier_ran"]),
        ("MAX_CONTEXT_LIMIT_REACHED", False),
    )
    summary = tunix_eval.summarize([r_err, r_ctx], ["a", "b"], 1)
    self.assertEqual(summary["error_attempts"], 1)

  def test_summary_and_write_pass_rates_count_missing_and_failed_attempts(self):
    """pass@k divides by every expected task; write_pass_rates writes JSONL."""
    out = self.tmp / "out"
    rows = [
        {
            "request_id": "a__0",
            "instance_id": "a",
            "reward": 1.0,
            "resolved": True,
            "status": "SUCCEEDED",
            "error": None,
        },
        {
            "request_id": "b__0",
            "instance_id": "b",
            "reward": 0.0,
            "resolved": False,
            "status": "ERROR",
            "error": "x",
        },
    ]
    summary = tunix_eval.summarize(rows, ["a", "b", "c"], 1)
    tunix_eval.write_pass_rates(str(out), rows, ["a", "b", "c"], 1)
    self.assertEqual(summary["resolved_instance_ids"], ["a"])
    self.assertAlmostEqual(summary["pass_at_1"], 1 / 3)
    self.assertEqual(summary["missing_attempts"], 1)
    self.assertEqual(summary["error_attempts"], 1)
    self.assertFalse(summary["complete"])
    self.assertTrue((out / "passrates.jsonl").exists())
    passrates = [
        json.loads(line)
        for line in (out / "passrates.jsonl").read_text().splitlines()
    ]
    self.assertEqual([r["instance_id"] for r in passrates], ["a", "b", "c"])
    self.assertAlmostEqual(passrates[0]["pass_rate"], 1.0)
    self.assertAlmostEqual(passrates[0]["non_error_pass_rate"], 1.0)
    self.assertEqual(passrates[1]["errors"], 1)
    self.assertEqual(passrates[1]["non_error"], 0)
    self.assertIsNone(passrates[1]["non_error_pass_rate"])
    self.assertEqual(passrates[2]["completed"], 0)
    self.assertIsNone(passrates[2]["non_error_pass_rate"])

  def test_pass_at_k_unbiased_estimator(self):
    """Unbiased pass@k matches closed-form values and handles edge cases."""
    self.assertAlmostEqual(tunix_eval.pass_at_k(8, 0, 1), 0.0)
    self.assertAlmostEqual(tunix_eval.pass_at_k(8, 1, 1), 1 / 8)
    self.assertAlmostEqual(tunix_eval.pass_at_k(8, 1, 4), 0.5)
    self.assertAlmostEqual(tunix_eval.pass_at_k(8, 1, 8), 1.0)
    self.assertAlmostEqual(tunix_eval.pass_at_k(8, 4, 4), 69 / 70)
    self.assertAlmostEqual(tunix_eval.pass_at_k(8, 8, 1), 1.0)
    self.assertEqual(tunix_eval.pass_at_k(0, 0, 1), 0.0)
    self.assertEqual(tunix_eval.pass_at_k(4, 1, 0), 0.0)
    self.assertEqual(tunix_eval.pass_at_k(4, 1, 5), 0.0)
    self.assertEqual(tunix_eval.pass_at_k(4, 9, 1), 1.0)

  def test_summarize_multi_attempt_pass_at_k_and_means(self):
    """Multi-attempt summaries emit unbiased pass@1/4/8 and turn/token means."""
    rows = []
    # Task a: 1/8 resolved, steps=0..7, tokens=100..800.
    for attempt in range(8):
      rows.append({
          "request_id": f"a__{attempt}",
          "instance_id": "a",
          "reward": 1.0 if attempt == 0 else 0.0,
          "resolved": attempt == 0,
          "status": "COMPLETED",
          "steps": attempt,
          "episode_tokens": 100 * (attempt + 1),
      })
    # Task b: 4/8 resolved, steps=10, tokens=1000.
    for attempt in range(8):
      rows.append({
          "request_id": f"b__{attempt}",
          "instance_id": "b",
          "reward": 1.0 if attempt < 4 else 0.0,
          "resolved": attempt < 4,
          "status": "COMPLETED",
          "steps": 10,
          "episode_tokens": 1000,
      })
    # Task c: 6 ungraded/failed + 1 ERROR (no steps/tokens) + 1 missing.
    for attempt in range(6):
      rows.append({
          "request_id": f"c__{attempt}",
          "instance_id": "c",
          "reward": 0.0,
          "resolved": False,
          "status": "TIMEOUT",
          "steps": 20,
          "episode_tokens": 2000,
      })
    rows.append({
        "request_id": "c__6",
        "instance_id": "c",
        "reward": 0.0,
        "resolved": False,
        "status": "ERROR",
    })

    summary = tunix_eval.summarize(rows, ["a", "b", "c"], attempts=8)
    self.assertAlmostEqual(summary["pass_at_1"], (1 / 8 + 4 / 8 + 0.0) / 3)
    self.assertAlmostEqual(summary["pass_at_4"], (0.5 + 69 / 70 + 0.0) / 3)
    self.assertAlmostEqual(summary["pass_at_8"], 2 / 3)
    self.assertAlmostEqual(
        summary["mean_turns"], (sum(range(8)) + 8 * 10 + 6 * 20) / 22
    )
    self.assertAlmostEqual(
        summary["mean_episode_tokens"],
        (sum(100 * (i + 1) for i in range(8)) + 8 * 1000 + 6 * 2000) / 22,
    )

    # attempts=4 emits pass_at_1 and pass_at_4 only.
    summary4 = tunix_eval.summarize(rows[:4], ["a"], attempts=4)
    self.assertIn("pass_at_1", summary4)
    self.assertIn("pass_at_4", summary4)
    self.assertNotIn("pass_at_8", summary4)
    self.assertAlmostEqual(summary4["pass_at_1"], 0.25)
    self.assertAlmostEqual(summary4["pass_at_4"], 1.0)

    # Missing steps/tokens yield None means.
    summary1 = tunix_eval.summarize([rows[-1]], ["c"], attempts=1)
    self.assertIsNone(summary1["mean_turns"])
    self.assertIsNone(summary1["mean_episode_tokens"])
    self.assertNotIn("pass_at_4", summary1)

    per_task = tunix_eval.task_pass_rates(rows, ["a", "b", "c"], attempts=8)
    self.assertEqual([r["instance_id"] for r in per_task], ["a", "b", "c"])
    self.assertAlmostEqual(per_task[0]["pass_rate"], 1 / 8)
    self.assertAlmostEqual(per_task[0]["mean_turns"], 3.5)
    self.assertEqual(per_task[2]["ungraded"], 6)
    self.assertEqual(per_task[2]["errors"], 1)
    self.assertEqual(per_task[2]["non_error"], 6)
    self.assertAlmostEqual(per_task[2]["non_error_pass_rate"], 0.0)


if __name__ == "__main__":
  unittest.main()
