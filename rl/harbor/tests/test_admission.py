"""Tests for harbor_env.harbor.admission (Oracle/Nop admission gate)."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import tempfile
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
from harbor_env.harbor import admission

# pylint: enable=g-import-not-at-top


def _write_job(root: pathlib.Path, trials: list[tuple[str, float | None]]):
  """Writes a Harbor-like job dir with one result.json per (task, reward)."""
  root.mkdir(parents=True)
  for i, (task, reward) in enumerate(trials):
    trial = root / f"{task}__{i}"
    trial.mkdir()
    result = {"task_name": task, "verifier_result": None}
    if reward is not None:
      result["verifier_result"] = {"rewards": {"reward": reward}}
    else:
      result["exception_info"] = {"exception_type": "SandboxInfraError"}
    (trial / "result.json").write_text(json.dumps(result))
  return root


class AdmissionTest(unittest.TestCase):

  def test_classify_reasons(self):
    oracle = {
        "good": [1.0],
        "bad-oracle": [0.0],
        "nop-passes": [1.0],
        "flaky": [1.0, 0.0],
        "infra": [None],
        "retried-infra": [None, 1.0],
        "no-nop": [1.0],
    }
    nop = {
        "good": [0.0],
        "bad-oracle": [0.0],
        "nop-passes": [1.0],
        "flaky": [0.0],
        "infra": [0.0],
        "retried-infra": [0.0],
    }
    result = admission.classify(oracle, nop)
    self.assertEqual(result["admitted"], ["good", "retried-infra"])
    self.assertEqual(
        {t: e["reason"] for t, e in result["quarantined"].items()},
        {
            "bad-oracle": "oracle_fail",
            "nop-passes": "nop_pass",
            "flaky": "flaky",
            "infra": "infra",
            "no-nop": "missing",
        },
    )
    self.assertEqual(result["quarantined"]["flaky"]["oracle"], [1.0, 0.0])

  def test_cli_reads_job_dirs_and_round_trips(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      oracle = _write_job(root / "o", [("a", 1.0), ("b", 0.0), ("c", None)])
      oracle2 = _write_job(root / "o2", [("a", 1.0), ("b", 0.0), ("c", 1.0)])
      nop = _write_job(root / "n", [("a", 0.0), ("b", 0.0), ("c", 0.0)])
      out = root / "quarantine.json"
      code = admission.main([
          "--oracle",
          str(oracle),
          "--oracle",
          str(oracle2),
          "--nop",
          str(nop),
          "--out",
          str(out),
      ])
      self.assertEqual(code, 0)
      data = json.loads(out.read_text())
      self.assertEqual(data["admitted"], ["a", "c"])
      self.assertEqual(admission.load_quarantine(out), {"b": "oracle_fail"})

  def test_load_admitted_strips_org_prefix(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = pathlib.Path(tmp) / "q.json"
      path.write_text(
          json.dumps({
              "admitted": ["swe-bench/swebench-verified__a", "b"],
              "quarantined": {"c": {"reason": "oracle_fail"}},
          })
      )
      self.assertEqual(
          admission.load_admitted(path),
          {"swebench-verified__a", "b"},
      )
    self.assertEqual(admission.load_admitted(["org/x"]), {"x"})

  def test_empty_job_dir_is_an_error(self):
    with tempfile.TemporaryDirectory() as tmp:
      with self.assertRaisesRegex(ValueError, "No trial results"):
        admission.read_rewards([tmp])


if __name__ == "__main__":
  unittest.main()
