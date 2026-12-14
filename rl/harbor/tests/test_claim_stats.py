"""Tests for harbor_env.harbor.claim_stats."""

import contextlib
import importlib.util
import io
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
from harbor_env.harbor import claim_stats

# pylint: enable=g-import-not-at-top


def _entry(warm, acquire_s, planned=True):
  return {"warm": warm, "acquire_s": acquire_s, "planned": planned}


class ClaimStatsTest(unittest.TestCase):
  """Tests for recording, loading and summarizing claim records."""

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def test_record_and_load_across_trials(self):
    claim_stats.record(self.root / "job" / "t1", _entry(True, 1.0))
    claim_stats.record(self.root / "job" / "t1", _entry(False, 30.0))
    claim_stats.record(self.root / "job" / "t2", _entry(None, 2.0))
    entries = claim_stats.load([self.root])
    self.assertEqual(len(entries), 3)
    self.assertEqual(
        len(
            claim_stats.load([self.root / "job" / "t1" / claim_stats.CLAIM_LOG])
        ),
        2,
    )

  def test_summarize(self):
    """Counts, rates over classified claims, and nearest-rank percentiles."""
    entries = [_entry(True, float(s)) for s in range(1, 19)]
    entries += [_entry(False, 60.0), _entry(None, 100.0, planned=False)]
    summary = claim_stats.summarize(entries)
    self.assertEqual(
        (summary.claims, summary.warm, summary.cold, summary.unknown),
        (20, 18, 1, 1),
    )
    self.assertAlmostEqual(summary.warm_hit_rate, 18 / 19)
    self.assertEqual(summary.planned_claims, 19)
    self.assertAlmostEqual(summary.planned_warm_hit_rate, 18 / 19)
    self.assertEqual(summary.acquire_s_p50, 10.0)
    self.assertEqual(summary.acquire_s_p95, 60.0)
    self.assertEqual(summary.acquire_s_max, 100.0)

  def test_empty(self):
    summary = claim_stats.summarize([])
    self.assertIsNone(summary.warm_hit_rate)
    self.assertIsNone(summary.acquire_s_p50)
    self.assertIn("n/a", claim_stats.format_summary(summary))

  def test_main_prints_one_line(self):
    claim_stats.record(self.root / "t", _entry(True, 1.5))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      self.assertEqual(claim_stats.main([str(self.root)]), 0)
    self.assertIn("warm hits 1/1 (100.0%)", out.getvalue())
    self.assertIn("p50 1.5s", out.getvalue())


if __name__ == "__main__":
  unittest.main()
