#!/usr/bin/env python3
"""Standalone pytest summary parser and binary reward scorer for R2E-Gym tasks.

Copied directly to `tests/score.py` inside each converted Harbor task directory
and imported by `harbor_env.converters.r2egym_to_harbor`. Kept compatible with
Python >= 3.7 standard library only because several R2E-Gym task containers run
Python 3.7 inside `/testbed/.venv`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
import re
import sys

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m|\r")
_PYTEST_SUMMARY_HEADER_RE = re.compile(
    r"^=+ short test summary info =+$", re.MULTILINE
)
_PYTEST_SUMMARY_FOOTER_RE = re.compile(r"^=+ .+ =+$")
_PYTEST_SUMMARY_LINE_RE = re.compile(r"^(PASSED|FAILED|ERROR)\s+(.+)$")


def _normalize_test_key(key: str) -> str:
  """Strips ANSI codes, pytest failure suffixes, and outer whitespace."""
  return _ANSI_ESCAPE_RE.sub("", key).split(" - ", 1)[0].strip()


def parse_log_pytest(log: str | None) -> Mapping[str, str]:
  """Parses pytest `short test summary info` output matching R2E-Gym."""
  if not log:
    return {}
  cleaned = _ANSI_ESCAPE_RE.sub("", log)
  headers = list(_PYTEST_SUMMARY_HEADER_RE.finditer(cleaned))
  if not headers:
    return {}
  summary = cleaned[headers[-1].end() :].strip()
  if not summary:
    return {}
  status_map: dict[str, str] = {}
  for raw_line in summary.split("\n"):
    stripped = raw_line.strip()
    if _PYTEST_SUMMARY_FOOTER_RE.match(stripped):
      break
    match = _PYTEST_SUMMARY_LINE_RE.match(stripped)
    if match is None:
      continue
    status, target = match.group(1), match.group(2)
    nodeid = target.split(" - ", 1)[0].strip()
    parts = nodeid.split("::")
    if len(parts) > 1:
      name = ".".join(parts[1:]).strip()
    elif status == "ERROR":
      name = nodeid
    else:
      name = ""
    if name:
      status_map[name] = status
  return status_map


def score_test_output(
    log_text: str, expected_output: Mapping[str, str]
) -> float:
  """Computes R2E-Gym's binary reward (`1.0` or `0.0`) from `pytest` output.

  Parses the `pytest` summary from `log_text` and returns `1.0` when every test
  count and status (`PASSED` or `FAILED`) matches `expected_output`, or `0.0`
  if any test mismatches or is missing.

  Args:
    log_text: Raw stdout/stderr text captured from running `pytest`.
    expected_output: Mapping of test name to expected status (`'PASSED'` or
      `'FAILED'`) from `expected_output_json`.

  Returns:
    `1.0` if all parsed test outcomes match `expected_output`, else `0.0`.
  """
  parsed = parse_log_pytest(log_text)
  parsed_norm = {
      _normalize_test_key(k): parsed[k] for k in sorted(parsed)
  }
  expected_norm = {
      _normalize_test_key(k): expected_output[k]
      for k in sorted(expected_output)
  }
  if not expected_norm or len(parsed_norm) != len(expected_norm):
    return 0.0
  for key, status in parsed_norm.items():
    if not key or key not in expected_norm or status != expected_norm[key]:
      return 0.0
  return 1.0


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point writing `1` or `0` to Harbor's `reward.txt`."""
  args = list(sys.argv if argv is None else argv)
  if len(args) < 3 or len(args) > 4:
    sys.stderr.write(
        "Usage: score.py <test_log> <expected_output.json> [reward.txt]\n"
    )
    return 2
  log_path = args[1]
  expected_path = args[2]
  reward_path = args[3] if len(args) > 3 else "/logs/verifier/reward.txt"

  with open(log_path, "r", encoding="utf-8", errors="replace") as log_file:
    log_text = log_file.read()
  with open(expected_path, "r", encoding="utf-8") as expected_file:
    expected_map = json.load(expected_file)
  if not isinstance(expected_map, Mapping):
    raise ValueError("expected_output.json must contain a JSON object.")

  reward = 1 if score_test_output(log_text, expected_map) == 1.0 else 0
  reward_dir = os.path.dirname(reward_path)
  if reward_dir:
    os.makedirs(reward_dir, exist_ok=True)
  with open(reward_path, "w", encoding="utf-8") as reward_file:
    reward_file.write(f"{reward}\n")
  sys.stdout.write(f"R2E-Gym verifier reward: {reward}\n")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
