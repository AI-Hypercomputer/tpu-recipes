"""Tests for harbor_env.converters.r2egym_to_harbor."""

from __future__ import annotations

import ast
import gzip
import hashlib
import http.client
import importlib.util
import io
import json
import os
import pathlib
import shutil
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request
import urllib.response

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager
from harbor_env.converters import r2egym_score
from harbor_env.converters import r2egym_to_harbor

# pylint: enable=g-import-not-at-top

_PYTHON = sys.executable or shutil.which("python3")


def _make_parsed_commit() -> dict[str, object]:
  """Builds a minimal R2E-Gym `parsed_commit_content` fixing `calc.py`."""
  return {
      "old_commit_hash": "1111111111111111111111111111111111111111",
      "new_commit_hash": "2222222222222222222222222222222222222222",
      "commit_message": "Fix subtract sign bug",
      "commit_date": "2026-01-01T00:00:00+00:00",
      "metadata": {},
      "file_diffs": [
          {
              "old_file_content": (
                  "def add(a, b):\n  return a + b\n\n"
                  "def subtract(a, b):\n  return a + b\n"
              ),
              "new_file_content": (
                  "def add(a, b):\n  return a + b\n\n"
                  "def subtract(a, b):\n  return a - b\n"
              ),
              "header": {"file": {"path": "pkg/calc.py"}, "misc_line": None},
              "index_line": {
                  "old_commit_hash": "aaaaaaa",
                  "new_commit_hash": "bbbbbbb",
                  "mode": "100644",
              },
              "is_binary_file": False,
              "minus_file": {"path": "a/pkg/calc.py"},
              "plus_file": {"path": "b/pkg/calc.py"},
              "hunks": [{
                  "descriptor": {
                      "old_range": {"start": 1, "length": 5},
                      "new_range": {"start": 1, "length": 5},
                      "section": "",
                  },
                  "line_group": {
                      "all_lines": [
                          {"content": "def add(a, b):", "type": "context"},
                          {"content": "  return a + b", "type": "context"},
                          {"content": "", "type": "context"},
                          {"content": "def subtract(a, b):", "type": "context"},
                          {"content": "  return a + b", "type": "deleted"},
                          {"content": "  return a - b", "type": "added"},
                      ]
                  },
              }],
          },
          # Commit test diffs must be excluded from the Oracle gold patch.
          {
              "old_file_content": "",
              "new_file_content": "def test_subtract():\n  assert True\n",
              "header": {
                  "file": {"path": "pkg/tests/test_calc.py"},
                  "misc_line": "new file mode 100644",
              },
              "is_binary_file": False,
              "minus_file": {"path": "/dev/null"},
              "plus_file": {"path": "b/pkg/tests/test_calc.py"},
              "hunks": [{
                  "descriptor": {
                      "old_range": {"start": 0, "length": 0},
                      "new_range": {"start": 1, "length": 2},
                      "section": "",
                  },
                  "line_group": {
                      "all_lines": [
                          {"content": "def test_subtract():", "type": "added"},
                          {"content": "  assert True", "type": "added"},
                      ]
                  },
              }],
          },
      ],
  }


def _make_sample_row() -> dict[str, object]:
  """Builds a realistic R2E-Gym dataset row for unit testing."""
  test_code = "\n".join([
      "import unittest",
      "from pkg.calc import add, subtract",
      "",
      "class TestCalc(unittest.TestCase):",
      "  def test_add(self):",
      "    self.assertEqual(add(2, 3), 5)",
      "",
      "  def test_subtract(self):",
      "    self.assertEqual(subtract(5, 3), 2)",
      "",
  ])
  return {
      "repo_name": "demo_repo",
      "commit_hash": "2222222222222222222222222222222222222222",
      "docker_image": (
          "namanjain12/demo_repo_final:2222222222222222222222222222222222222222"
      ),
      "problem_statement": (
          "[ISSUE]\n**Title:** `subtract` adds instead of subtracting\n\n"
          "Calling `subtract(5, 3)` returns `8` instead of `2`.\n[/ISSUE]"
      ),
      "parsed_commit_content": json.dumps(_make_parsed_commit()),
      "expected_output_json": json.dumps({
          "TestCalc.test_add": "PASSED",
          "TestCalc.test_subtract": "PASSED",
      }),
      "execution_result_content": json.dumps({
          "repo_name": "demo_repo",
          "new_commit_hash": "2222222222222222222222222222222222222222",
          "test_file_names": ["test_1.py"],
          "test_file_codes": [test_code],
          "run_tests_sh": "pytest -rA r2e_tests\n",
      }),
      "modified_files": ["pkg/calc.py", "pkg/tests/test_calc.py"],
      "relevant_files": ["pkg/calc.py"],
      "num_non_test_files": 1,
      "num_non_test_func_methods": 1,
      "num_non_test_lines": 2,
  }


def _gzipped_tar(entries: dict[str, bytes]) -> bytes:
  """Packs `entries` (`arcname -> payload`) into a `.tar.gz` byte string."""
  tar_buf = io.BytesIO()
  with tarfile.open(fileobj=tar_buf, mode="w") as archive:
    for arcname, payload in entries.items():
      info = tarfile.TarInfo(name=arcname)
      info.size = len(payload)
      archive.addfile(info, io.BytesIO(payload))
  return gzip.compress(tar_buf.getvalue())


# pylint: disable=missing-function-docstring


class _FakeArray:
  """Mimics numpy/pyarrow `.tolist()` wrappers found in Parquet row columns."""

  def __init__(self, values: object):
    self._values = values

  def tolist(self) -> object:
    return self._values


class R2EGymToHarborTest(unittest.TestCase):
  """Unit tests for single-row R2E-Gym -> Harbor task conversion."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def _load_generated_score_module(self, score_py_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(
        "generated_score", score_py_path
    )
    self.assertIsNotNone(spec)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

  def test_extracts_instance_id_instruction_and_solution_diff(self):
    row = _make_sample_row()
    self.assertEqual(
        r2egym_to_harbor.task_instance_id(row),
        "demo_repo__2222222222222222222222222222222222222222",
    )
    self.assertEqual(
        r2egym_to_harbor.task_instance_id(
            {"repo_name": "org/pkg", "commit_hash": "abc123"}
        ),
        "org__pkg__abc123",
    )
    self.assertEqual(
        r2egym_to_harbor.task_instance_id({"instance_id": "._-@org/pkg:v1"}),
        "org_pkg_v1",
    )
    self.assertEqual(
        r2egym_to_harbor.task_instance_id({"instance_id": "-task_1"}),
        "task_1",
    )
    self.assertEqual(
        r2egym_to_harbor.task_instance_id({
            "instance_id": None,
            "repo_name": _FakeArray([]),
            "repo": "sympy",
            "commit_hash": None,
            "base_commit": "deadbeef",
        }),
        "sympy__deadbeef",
    )
    with self.assertRaisesRegex(ValueError, "must provide 'instance_id'"):
      r2egym_to_harbor.task_instance_id({})
    for invalid_id in ("...", "bad..id", "../secret", "/", "___", "---"):
      with self.subTest(invalid_id=invalid_id):
        with self.assertRaisesRegex(
            ValueError, "Cannot derive valid Harbor task name"
        ):
          r2egym_to_harbor.task_instance_id({"instance_id": invalid_id})

    instruction = r2egym_to_harbor.extract_instruction(
        str(row["problem_statement"])
    )
    self.assertNotIn("[ISSUE]", instruction)
    self.assertIn("`subtract` adds instead of subtracting", instruction)

    plain_inst = r2egym_to_harbor.extract_instruction("Raw body")
    self.assertEqual(plain_inst, "Raw body\n")
    self.assertEqual(
        r2egym_to_harbor.extract_instruction("[ISSUE]   [/ISSUE]"), ""
    )

    solution_diff = r2egym_to_harbor.extract_solution_diff(
        str(row["parsed_commit_content"])
    )
    self.assertIn("diff --git a/pkg/calc.py b/pkg/calc.py", solution_diff)
    self.assertIn("-  return a + b\n+  return a - b\n", solution_diff)
    self.assertNotIn("test_calc.py", solution_diff)

  def test_extract_row_test_assets_requires_explicit_run_tests_sh(self):
    row = _make_sample_row()
    assets = r2egym_to_harbor.extract_row_test_assets(row)
    self.assertEqual(
        sorted(assets.r2e_tests_files), ["__init__.py", "test_1.py"]
    )
    self.assertEqual(assets.run_tests_sh, "pytest -rA r2e_tests\n")

    custom_assets = r2egym_to_harbor.extract_row_test_assets({
        "repo_name": _FakeArray([b"demo_repo"]),
        "execution_result_content": {
            "test_file_names": _FakeArray(
                [b"/r2e_tests/sub/test_2.py", b"test_3.py"]
            ),
            "test_file_codes": _FakeArray(
                [b"def test_two():\n  pass", b"def test_three():\n  pass\n"]
            ),
            "run_tests_sh": "pytest -q r2e_tests",
        },
    })
    self.assertEqual(
        sorted(custom_assets.r2e_tests_files),
        ["__init__.py", "sub/test_2.py", "test_3.py"],
    )
    self.assertEqual(
        custom_assets.r2e_tests_files["sub/test_2.py"],
        b"def test_two():\n  pass\n",
    )
    self.assertEqual(custom_assets.run_tests_sh, "pytest -q r2e_tests\n")

    plain_str_assets = r2egym_to_harbor.extract_row_test_assets({
        "execution_result_content": _FakeArray([
            json.dumps({
                "test_file_names": "single_test.py",
                "test_file_codes": "def test_single():\n  pass",
                "run_tests_sh": "pytest r2e_tests",
            }).encode("utf-8")
        ]),
    })
    self.assertIn("single_test.py", plain_str_assets.r2e_tests_files)
    self.assertEqual(
        r2egym_to_harbor.task_instance_id({
            "repo_name": _FakeArray(b"orange3"),
            "commit_hash": _FakeArray(b"abc123"),
        }),
        "orange3__abc123",
    )

    scalar_bytes_assets = r2egym_to_harbor.extract_row_test_assets({
        "repo_name": _FakeArray(b"orange3"),
        "execution_result_content": _FakeArray(
            json.dumps({
                "test_file_names": ["test_1.py"],
                "test_file_codes": ["def test_ok():\n  pass\n"],
                "run_tests_sh": "xvfb-run pytest -rA r2e_tests",
            }).encode("utf-8")
        ),
    })
    self.assertEqual(
        scalar_bytes_assets.run_tests_sh, "xvfb-run pytest -rA r2e_tests\n"
    )

    one_elem_array_assets = r2egym_to_harbor.extract_row_test_assets({
        "execution_result_content": {
            "test_file_names": _FakeArray(["indented_test.py"]),
            "test_file_codes": _FakeArray(
                ["  # keep leading spaces\ndef test_indented():\n  pass\n"]
            ),
            "run_tests_sh": _FakeArray([b"pytest r2e_tests\n"]),
        },
    })
    self.assertEqual(
        one_elem_array_assets.r2e_tests_files["indented_test.py"],
        b"  # keep leading spaces\ndef test_indented():\n  pass\n",
    )

    single_empty_and_json = r2egym_to_harbor.extract_row_test_assets({
        "execution_result_content": {
            "test_file_names": _FakeArray(["empty_test.py"]),
            "test_file_codes": _FakeArray([""]),
            "run_tests_sh": "pytest r2e_tests",
        },
    })
    self.assertEqual(
        single_empty_and_json.r2e_tests_files["empty_test.py"], b"\n"
    )
    json_literal_code = r2egym_to_harbor.extract_row_test_assets({
        "execution_result_content": {
            "test_file_names": _FakeArray(["fixture.json"]),
            "test_file_codes": _FakeArray(['["a", "b"]']),
            "run_tests_sh": "pytest r2e_tests",
        },
    })
    self.assertEqual(
        json_literal_code.r2e_tests_files["fixture.json"], b'["a", "b"]\n'
    )

    for missing_run_sh in (None, "", "   \n", _FakeArray([])):
      with self.subTest(missing_run_sh=missing_run_sh):
        exec_payload = {
            "test_file_names": ["test_1.py"],
            "test_file_codes": ["def test_ok():\n  pass\n"],
        }
        if missing_run_sh is not None:
          exec_payload["run_tests_sh"] = missing_run_sh
        with self.assertRaisesRegex(ValueError, "has no 'run_tests_sh'"):
          r2egym_to_harbor.extract_row_test_assets(
              {"execution_result_content": exec_payload}
          )

    for bad_exec in (
        {"test_file_names": [], "test_file_codes": []},
        {"test_file_names": ["a.py", "b.py"], "test_file_codes": ["pass"]},
    ):
      with self.subTest(bad_exec=bad_exec):
        with self.assertRaisesRegex(ValueError, "matching non-empty"):
          r2egym_to_harbor.extract_row_test_assets(
              {"execution_result_content": bad_exec}
          )

  def test_extract_solution_diff_supports_mode_changes_crlf_and_options(self):
    commit = {
        "file_diffs": [
            {
                "header": {
                    "file": {"path": "pkg/script.py"},
                    "misc_line": "old mode 100644\nnew mode 100755",
                },
                "index_line": {
                    "old_commit_hash": "1111111",
                    "new_commit_hash": "2222222",
                    "mode": "",
                },
                "is_binary_file": False,
                "minus_file": {"path": "a/pkg/script.py\r"},
                "plus_file": {"path": "b/pkg/script.py\r"},
                "hunks": [{
                    "descriptor": {
                        "old_range": {"start": 1, "length": 1},
                        "new_range": {"start": 1, "length": 1},
                        "section": "def run():\r",
                    },
                    "line_group": {
                        "all_lines": [
                            {"content": "  return 0\r", "type": "deleted"},
                            {"content": "  return 1\r", "type": "added"},
                            {
                                "content": "No newline at end of file",
                                "type": "note",
                            },
                        ]
                    },
                }],
            },
            {
                "header": {
                    "file": {"path": "pkg/setup.cfg"},
                    "misc_line": "new file mode 100644",
                },
                "is_binary_file": False,
                "minus_file": {"path": "/dev/null"},
                "plus_file": {"path": "b/pkg/setup.cfg"},
                "hunks": [{
                    "descriptor": {
                        "old_range": {"start": 0, "length": 0},
                        "new_range": {"start": 1, "length": 1},
                        "section": "",
                    },
                    "line_group": {
                        "all_lines": [
                            {"content": "[metadata]", "type": "added"}
                        ]
                    },
                }],
            },
            {
                "header": {"file": {"path": "pkg/logo.png"}, "misc_line": None},
                "is_binary_file": True,
                "hunks": [],
            },
            {
                "header": {
                    "file": {"path": "CHANGES/4321.bugfix.rst"},
                    "misc_line": "new file mode 120000",
                },
                "index_line": {
                    "old_commit_hash": "0000000",
                    "new_commit_hash": "3333333",
                    "mode": "",
                },
                "is_binary_file": False,
                "minus_file": {"path": "/dev/null"},
                "plus_file": {"path": "b/CHANGES/4321.bugfix.rst"},
                "hunks": [{
                    "descriptor": {
                        "old_range": {"start": 0, "length": 0},
                        "new_range": {"start": 1, "length": 1},
                        "section": "",
                    },
                    "line_group": {
                        "all_lines": [
                            {"content": "4321.feature.rst", "type": "added"}
                        ]
                    },
                }],
            },
            {
                "header": {
                    "file": {"path": "CHANGES/linked.rst"},
                    "misc_line": None,
                },
                "index_line": {
                    "old_commit_hash": "1111111",
                    "new_commit_hash": "2222222",
                    "mode": "120000",
                },
                "is_binary_file": False,
                "minus_file": {"path": "a/CHANGES/linked.rst"},
                "plus_file": {"path": "b/CHANGES/linked.rst"},
                "hunks": [],
            },
        ]
    }
    full_diff = r2egym_to_harbor.extract_solution_diff(commit)
    self.assertIn("old mode 100644\nnew mode 100755\n", full_diff)
    self.assertIn("@@ -1,1 +1,1 @@ def run():\n", full_diff)
    self.assertIn("-  return 0\r\n+  return 1\r\n", full_diff)
    self.assertIn("\\ No newline at end of file\n", full_diff)
    self.assertIn("--- /dev/null\n+++ b/pkg/setup.cfg\n", full_diff)
    self.assertNotIn("logo.png", full_diff)
    self.assertNotIn("4321.bugfix.rst", full_diff)
    self.assertNotIn("linked.rst", full_diff)

    py_only_diff = r2egym_to_harbor.extract_solution_diff(
        commit, only_python=True
    )
    self.assertIn("pkg/script.py", py_only_diff)
    self.assertNotIn("setup.cfg", py_only_diff)

  def test_extract_solution_diff_rejects_unsafe_paths_and_newline_injection(
      self,
  ):
    sneaky_test_rename = _make_parsed_commit()
    file_diffs = sneaky_test_rename["file_diffs"]
    assert isinstance(file_diffs, list)
    first_diff = file_diffs[0]
    assert isinstance(first_diff, dict)
    first_diff["plus_file"] = {"path": "b/pkg/tests/test_sneaky.py"}
    self.assertEqual(
        r2egym_to_harbor.extract_solution_diff(sneaky_test_rename), ""
    )

    sneaky_minus_test = _make_parsed_commit()
    minus_diffs = sneaky_minus_test["file_diffs"]
    assert isinstance(minus_diffs, list) and isinstance(minus_diffs[0], dict)
    minus_diffs[0]["minus_file"] = {"path": "a/pkg/tests/test_old.py"}
    self.assertEqual(
        r2egym_to_harbor.extract_solution_diff(sneaky_minus_test), ""
    )

    header_traversal = _make_parsed_commit()
    header_diffs = header_traversal["file_diffs"]
    assert isinstance(header_diffs, list) and isinstance(header_diffs[0], dict)
    header_diffs[0]["header"] = {
        "file": {"path": "../outside.py"},
        "misc_line": None,
    }
    with self.assertRaisesRegex(ValueError, "Unsafe repository path"):
      r2egym_to_harbor.extract_solution_diff(header_traversal)

    traversal_commit = _make_parsed_commit()
    traversal_diffs = traversal_commit["file_diffs"]
    assert isinstance(traversal_diffs, list)
    assert isinstance(traversal_diffs[0], dict)
    traversal_diffs[0]["plus_file"] = {"path": "b/../../etc/passwd"}
    with self.assertRaisesRegex(ValueError, "Unsafe repository path"):
      r2egym_to_harbor.extract_solution_diff(traversal_commit)

    for bad_misc in (
        "new file mode 100644\n+++ b/pkg/tests/test_injected.py",
        "rename to pkg/tests/test_evil.py",
        "new file mode 100999",
    ):
      with self.subTest(bad_misc=bad_misc):
        injected_commit = _make_parsed_commit()
        injected_diffs = injected_commit["file_diffs"]
        assert isinstance(injected_diffs, list)
        assert isinstance(injected_diffs[0], dict)
        injected_diffs[0]["header"] = {
            "file": {"path": "pkg/calc.py"},
            "misc_line": bad_misc,
        }
        with self.assertRaisesRegex(ValueError, "Unsupported git mode header"):
          r2egym_to_harbor.extract_solution_diff(injected_commit)

    bad_content_commit = _make_parsed_commit()
    bad_content_diffs = bad_content_commit["file_diffs"]
    assert isinstance(bad_content_diffs, list)
    assert isinstance(bad_content_diffs[0], dict)
    hunks = bad_content_diffs[0]["hunks"]
    assert isinstance(hunks, list) and isinstance(hunks[0], dict)
    line_group = hunks[0]["line_group"]
    assert isinstance(line_group, dict)
    line_group["all_lines"] = [
        {"content": "x = 1\n+++ b/pkg/tests/test_evil.py", "type": "added"}
    ]
    with self.assertRaisesRegex(ValueError, "Control character in diff field"):
      r2egym_to_harbor.extract_solution_diff(bad_content_commit)

    midline_cr_commit = _make_parsed_commit()
    midline_cr_diffs = midline_cr_commit["file_diffs"]
    assert isinstance(midline_cr_diffs, list)
    assert isinstance(midline_cr_diffs[0], dict)
    cr_hunks = midline_cr_diffs[0]["hunks"]
    assert isinstance(cr_hunks, list) and isinstance(cr_hunks[0], dict)
    cr_line_group = cr_hunks[0]["line_group"]
    assert isinstance(cr_line_group, dict)
    cr_line_group["all_lines"] = [
        {"content": "x = 1\r+++ b/pkg/tests/test_evil.py", "type": "added"}
    ]
    with self.assertRaisesRegex(ValueError, "Control character in diff field"):
      r2egym_to_harbor.extract_solution_diff(midline_cr_commit)

    bad_index_mode_commit = _make_parsed_commit()
    bad_index_diffs = bad_index_mode_commit["file_diffs"]
    assert isinstance(bad_index_diffs, list)
    assert isinstance(bad_index_diffs[0], dict)
    bad_index_diffs[0]["index_line"] = {
        "old_commit_hash": "aaaaaaa",
        "new_commit_hash": "bbbbbbb",
        "mode": "100999",
    }
    with self.assertRaisesRegex(
        ValueError, "Unsupported git file mode in index_line"
    ):
      r2egym_to_harbor.extract_solution_diff(bad_index_mode_commit)

    bad_index_hash_commit = _make_parsed_commit()
    bad_hash_diffs = bad_index_hash_commit["file_diffs"]
    assert isinstance(bad_hash_diffs, list)
    assert isinstance(bad_hash_diffs[0], dict)
    bad_hash_diffs[0]["index_line"] = {
        "old_commit_hash": "aaaaaaa",
        "new_commit_hash": "bbbbbbb 120000",
        "mode": "",
    }
    with self.assertRaisesRegex(
        ValueError, "Invalid git commit hash in index_line"
    ):
      r2egym_to_harbor.extract_solution_diff(bad_index_hash_commit)

  def test_extract_row_test_assets_rejects_dot_and_traversal_filenames(self):
    row = _make_sample_row()
    bad_names = (
        "",
        ".",
        "/",
        "/.",
        "a/..",
        "r2e_tests/..",
        "r2e_tests",
        "r2e_tests/../evil.py",
        "sub\\test_1.py",
        "test_1.py\x00",
    )
    for bad_name in bad_names:
      with self.subTest(bad_name=bad_name):
        bad_row = {
            **row,
            "execution_result_content": json.dumps({
                "test_file_names": [bad_name],
                "test_file_codes": ["def test_ok():\n  assert True\n"],
                "run_tests_sh": "pytest r2e_tests\n",
            }),
        }
        with self.assertRaisesRegex(ValueError, "Unsafe test_file_name"):
          r2egym_to_harbor.extract_row_test_assets(bad_row)

  def test_parse_and_score_resist_summary_spoofing_and_empty_key_bypasses(self):
    failed_with_passed_msg = "\n".join([
        "==================== short test summary info ====================",
        (
            "FAILED r2e_tests/test_1.py::TestSuite::test_ok"
            " - AssertionError: 'FAILED' != 'PASSED'"
        ),
        "========================= 1 failed in 0.05s =========================",
        "PASSED r2e_tests/test_1.py::TestSuite::test_ok",
    ])
    self.assertEqual(
        r2egym_score.parse_log_pytest(failed_with_passed_msg),
        {"TestSuite.test_ok": "FAILED"},
    )
    self.assertEqual(
        r2egym_score.score_test_output(
            failed_with_passed_msg, {"TestSuite.test_ok": "PASSED"}
        ),
        0.0,
    )

    error_summary = "\n".join([
        "==================== short test summary info ====================",
        "ERROR r2e_tests/test_1.py::TestSuite::test_setup - RuntimeError: boom",
        "ERROR r2e_tests/test_2.py - SyntaxError: invalid syntax",
        "========================= 2 errors in 0.03s =========================",
    ])
    self.assertEqual(
        r2egym_score.parse_log_pytest(error_summary),
        {
            "TestSuite.test_setup": "ERROR",
            "r2e_tests/test_2.py": "ERROR",
        },
    )
    self.assertEqual(
        r2egym_score.score_test_output(
            error_summary,
            {"TestSuite.test_setup": "PASSED", "TestSuite.test_2": "PASSED"},
        ),
        0.0,
    )

    no_header_log = "collected 1 item\nr2e_tests/test_1.py .\n1 passed in 0.1s"
    self.assertEqual(r2egym_score.parse_log_pytest(no_header_log), {})
    self.assertEqual(
        r2egym_score.score_test_output(
            no_header_log, {"TestSuite.test_ok": "PASSED"}
        ),
        0.0,
    )

    spoofed_early_banner = "\n".join([
        "==================== short test summary info ====================",
        "PASSED r2e_tests/test_1.py::TestSuite::test_ok",
        "==================== short test summary info ====================",
        "FAILED r2e_tests/test_1.py::TestSuite::test_ok - AssertionError",
    ])
    self.assertEqual(
        r2egym_score.score_test_output(
            spoofed_early_banner, {"TestSuite.test_ok": "PASSED"}
        ),
        0.0,
    )

    malformed_summary = "\n".join([
        "==================== short test summary info ====================",
        "PASSED without_double_colon",
        "PASSED r2e_tests/test_1.py::",
    ])
    self.assertEqual(r2egym_score.parse_log_pytest(malformed_summary), {})
    self.assertEqual(
        r2egym_score.score_test_output(
            malformed_summary, {"TestSuite.test_ok": "PASSED"}
        ),
        0.0,
    )
    self.assertEqual(r2egym_score.score_test_output("", {}), 0.0)

    param_and_ansi_log = "\n".join([
        "==================== short test summary info ====================",
        (
            "\x1b[1;32mPASSED\x1b[0m"
            " r2e_tests/test_1.py::TestSuite::test_sep[::::]"
        ),
        "\x1b[1;31mFAILED\x1b[0m r2e_tests/test_1.py::TestSuite::test_xf - err",
    ])
    self.assertEqual(
        r2egym_score.score_test_output(
            param_and_ansi_log,
            {
                "TestSuite.test_sep[..]": "PASSED",
                "TestSuite.test_xf": "FAILED",
            },
        ),
        1.0,
    )
    self.assertEqual(
        r2egym_score.score_test_output(
            param_and_ansi_log,
            {"": "PASSED", "TestSuite.test_xf": "FAILED"},
        ),
        0.0,
    )

  def test_score_test_output_handles_ansi_codes_and_xfail_expectations(self):
    log = "\n".join([
        "==================== test session starts ====================",
        "==================== short test summary info ====================",
        "\x1b[32mPASSED\x1b[0m r2e_tests/test_1.py::TestSuite::test_ok\r",
        (
            "\x1b[31mFAILED\x1b[0m r2e_tests/test_1.py::TestSuite::test_xfail"
            " - AssertionError: expected xfail\r"
        ),
        "================ 1 failed, 1 passed in 0.12s ================",
    ])
    expected = {
        "\x1b[32mTestSuite.test_ok": "PASSED",
        "TestSuite.test_xfail - AssertionError": "FAILED",
    }
    self.assertEqual(r2egym_score.score_test_output(log, expected), 1.0)
    self.assertEqual(
        r2egym_score.score_test_output(log, {"TestSuite.test_ok": "PASSED"}),
        0.0,
    )

    spacing_param_log = "\n".join([
        "==================== short test summary info ====================",
        (
            "PASSED r2e_tests/test_1.py::"
            "test_info_verbose_with_counts_spacing[-----  - 0]"
        ),
    ])
    self.assertEqual(
        r2egym_score.score_test_output(
            spacing_param_log,
            {"test_info_verbose_with_counts_spacing[-----  - 0]": "PASSED"},
        ),
        1.0,
    )

  def test_standalone_r2egym_score_cli_and_python37_syntax(self):
    score_file = pathlib.Path(r2egym_score.__file__)
    ast.parse(score_file.read_text(encoding="utf-8"), feature_version=(3, 7))

    with tempfile.TemporaryDirectory() as tmp_str:
      tmp = pathlib.Path(tmp_str)
      expected_path = tmp / "expected_output.json"
      expected_path.write_text(
          json.dumps({
              "TestCalc.test_add": "PASSED",
              "TestCalc.test_sub": "PASSED",
          }),
          encoding="utf-8",
      )
      log_path = tmp / "pytest.log"
      reward_path = tmp / "verifier" / "reward.txt"

      log_path.write_text(
          "=== short test summary info ===\n"
          "PASSED r2e_tests/test_1.py::TestCalc::test_add\n"
          "FAILED r2e_tests/test_1.py::TestCalc::test_sub - AssertionError\n",
          encoding="utf-8",
      )
      self.assertEqual(
          r2egym_score.main([
              "score.py",
              str(log_path),
              str(expected_path),
              str(reward_path),
          ]),
          0,
      )
      self.assertEqual(reward_path.read_text(encoding="utf-8"), "0\n")

      log_path.write_text(
          "=== short test summary info ===\n"
          "PASSED r2e_tests/test_1.py::TestCalc::test_add\n"
          "PASSED r2e_tests/test_1.py::TestCalc::test_sub\n",
          encoding="utf-8",
      )
      self.assertEqual(
          r2egym_score.main([
              "score.py",
              str(log_path),
              str(expected_path),
              str(reward_path),
          ]),
          0,
      )
      self.assertEqual(reward_path.read_text(encoding="utf-8"), "1\n")
      self.assertEqual(r2egym_score.main(["score.py"]), 2)

  def test_converts_row_into_valid_harbor_task_directory(self):
    row = _make_sample_row()
    offline_opts = r2egym_to_harbor.ConversionOptions(fetch_from_registry=False)
    task_dir = r2egym_to_harbor.convert_task(
        row, self.tmp / "out", options=offline_opts
    )

    self.assertEqual(
        task_dir.name,
        "demo_repo__2222222222222222222222222222222222222222",
    )
    harbor_task = Task(task_dir)
    self.assertEqual(
        harbor_task.config.task.name,
        f"r2e-gym/{task_dir.name}",
    )
    self.assertIsNone(harbor_task.config.environment.docker_image)
    self.assertEqual(harbor_task.config.environment.workdir, "/testbed")
    self.assertEqual(
        harbor_task.config.environment.network_mode.value, "no-network"
    )
    self.assertEqual(harbor_task.config.verifier.timeout_sec, 330.0)
    self.assertEqual(
        dict(harbor_task.config.metadata),
        {
            "source_dataset": "r2e-gym",
            "instance_id": task_dir.name,
            "repo_name": "demo_repo",
            "commit_hash": "2222222222222222222222222222222222222222",
            "source_docker_image": row["docker_image"],
            "base_commit": "1111111111111111111111111111111111111111",
        },
    )
    self.assertEqual(
        (task_dir / "tests" / "score.py").read_bytes(),
        pathlib.Path(r2egym_score.__file__).read_bytes(),
    )

    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    self.assertNotIn("[ISSUE]", instruction)
    self.assertIn("`subtract` adds instead of subtracting", instruction)

    solution_diff = (task_dir / "solution" / "solution.diff").read_text(
        encoding="utf-8"
    )
    self.assertIn("diff --git a/pkg/calc.py b/pkg/calc.py", solution_diff)
    self.assertNotIn("test_calc.py", solution_diff)

    dockerfile = (task_dir / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    self.assertIn(f"FROM {row['docker_image']}", dockerfile)
    self.assertIn(
        'ENV PATH="/root/.venv/bin:/testbed/.venv/bin:'
        '/root/.local/bin:/root/.cargo/bin:${PATH}"',
        dockerfile,
    )
    self.assertIn("chardet", dockerfile)
    self.assertIn(
        "&& (find /testbed -name '*.pyc' -delete 2>/dev/null || true)",
        dockerfile,
    )
    self.assertIn(
        "&& (find /testbed -name '__pycache__'"
        " -exec rm -rf {} + 2>/dev/null || true)",
        dockerfile,
    )
    self.assertNotIn("|| true \\", dockerfile)
    self.assertIn("--is-ancestor", dockerfile)
    self.assertIn("/r2e_tests", dockerfile)
    self.assertIn("git -C /testbed gc --prune=now", dockerfile)

    run_lines = [
        line.removeprefix("RUN ").rstrip("\\").strip()
        for line in dockerfile.splitlines()
        if line.startswith("RUN ")
        or (line.startswith(" ") and not line.startswith("ENV "))
    ]
    self.assertEqual(
        subprocess.run(
            ["/bin/sh", "-n", "-c", " ".join(run_lines)], check=False
        ).returncode,
        0,
    )
    find_clauses = [line for line in run_lines if "find /testbed " in line]
    self.assertEqual(len(find_clauses), 2)
    self.assertNotEqual(
        subprocess.run(
            ["/bin/sh", "-c", "false " + " ".join(find_clauses)], check=False
        ).returncode,
        0,
    )

    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    self.assertIn("/tests/score.py", test_sh)
    self.assertIn('timeout -k 10 300 bash "$TESTS_DIR/run_tests.sh"', test_sh)
    self.assertIn(
        'if [ "$run_exit_code" -eq 124 ] || [ "$run_exit_code" -eq 137 ]; then',
        test_sh,
    )
    self.assertEqual(
        subprocess.run(
            ["bash", "-n", str(task_dir / "tests" / "test.sh")], check=False
        ).returncode,
        0,
    )
    self.assertEqual(
        subprocess.run(
            ["bash", "-n", str(task_dir / "solution" / "solve.sh")], check=False
        ).returncode,
        0,
    )
    digest, files = Packager.compute_content_hash(task_dir)
    self.assertTrue(digest)
    self.assertTrue(files)

    with self.assertRaisesRegex(FileExistsError, "already exists"):
      r2egym_to_harbor.convert_task(row, self.tmp / "out", options=offline_opts)

    overwritten = r2egym_to_harbor.convert_task(
        row,
        self.tmp / "out",
        options=r2egym_to_harbor.ConversionOptions(
            fetch_from_registry=False, overwrite=True
        ),
    )
    self.assertEqual(overwritten, task_dir)

    self.assertTrue(r2egym_to_harbor.ConversionOptions().fetch_from_registry)
    with mock.patch.object(
        r2egym_to_harbor,
        "fetch_oci_test_assets",
        autospec=True,
        return_value=r2egym_to_harbor.extract_row_test_assets(row),
    ) as mock_fetch:
      default_dir = r2egym_to_harbor.convert_task(row, self.tmp / "default_out")
      mock_fetch.assert_called_once()
      self.assertEqual(default_dir.name, task_dir.name)

  def _run_testbed_suite_inprocess(
      self, testbed: pathlib.Path, r2e_tests_dir: pathlib.Path
  ) -> str:
    """Runs `r2e_tests` against `testbed` in-process and formats summary log."""
    staged = testbed / "r2e_tests"
    shutil.copytree(r2e_tests_dir, staged)
    shutil.rmtree(testbed / "pkg" / "__pycache__", ignore_errors=True)
    importlib.invalidate_caches()
    for mod_name in list(sys.modules):
      if mod_name in ("pkg", "r2e_tests") or mod_name.startswith(
          ("pkg.", "r2e_tests.")
      ):
        del sys.modules[mod_name]
    sys.path.insert(0, str(testbed))
    try:
      suite = unittest.defaultTestLoader.discover(
          str(staged), top_level_dir=str(testbed)
      )

      class _RecordingResult(unittest.TestResult):
        """Records test outcomes in execution order."""

        def __init__(self) -> None:
          super().__init__()
          self.outcomes: list[tuple[str, str]] = []

        def addSuccess(self, test: unittest.TestCase) -> None:
          super().addSuccess(test)
          self.outcomes.append((".".join(test.id().split(".")[2:]), "PASSED"))

        def addFailure(self, test: unittest.TestCase, err) -> None:
          super().addFailure(test, err)
          self.outcomes.append((".".join(test.id().split(".")[2:]), "FAILED"))

        def addError(self, test: unittest.TestCase, err) -> None:
          super().addError(test, err)
          self.outcomes.append((".".join(test.id().split(".")[2:]), "ERROR"))

      res = _RecordingResult()
      suite.run(res)
      lines = ["=== short test summary info ==="]
      for key, status in res.outcomes:
        lines.append(f"{status} r2e_tests/test_1.py::{key.replace('.', '::')}")
      return "\n".join(lines) + "\n"
    finally:
      sys.path.remove(str(testbed))
      shutil.rmtree(staged, ignore_errors=True)

  def test_solve_sh_and_score_py_match_nop_partial_and_oracle_rewards(self):
    row = _make_sample_row()
    task_dir = r2egym_to_harbor.convert_task(
        row,
        self.tmp / "tasks",
        options=r2egym_to_harbor.ConversionOptions(fetch_from_registry=False),
    )
    score_mod = self._load_generated_score_module(
        task_dir / "tests" / "score.py"
    )

    buggy_calc = (
        "def add(a, b):\n  return a + b\n\n"
        "def subtract(a, b):\n  return a + b\n"
    )
    testbed = self.tmp / "testbed"
    (testbed / "pkg").mkdir(parents=True)
    (testbed / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (testbed / "pkg" / "calc.py").write_text(buggy_calc, encoding="utf-8")

    expected_path = task_dir / "tests" / "expected_output.json"
    reward_path = self.tmp / "verifier" / "reward.txt"
    log_path = self.tmp / "pytest.log"

    # 1. Nop (unmodified buggy repo) -> reward 0.
    log_path.write_text(
        self._run_testbed_suite_inprocess(
            testbed, task_dir / "tests" / "r2e_tests"
        ),
        encoding="utf-8",
    )
    self.assertEqual(
        score_mod.main(
            ["score.py", str(log_path), str(expected_path), str(reward_path)]
        ),
        0,
    )
    self.assertEqual(reward_path.read_text(encoding="utf-8").strip(), "0")

    # 2. Partial-fail patch (fixes subtract, breaks add) -> reward 0.
    (testbed / "pkg" / "calc.py").write_text(
        "def add(a, b):\n  return a - b\n\n"
        "def subtract(a, b):\n  return a - b\n",
        encoding="utf-8",
    )
    log_path.write_text(
        self._run_testbed_suite_inprocess(
            testbed, task_dir / "tests" / "r2e_tests"
        ),
        encoding="utf-8",
    )
    score_mod.main(
        ["score.py", str(log_path), str(expected_path), str(reward_path)]
    )
    self.assertEqual(reward_path.read_text(encoding="utf-8").strip(), "0")

    # 3. Reset to base, run generated Oracle solve.sh -> reward 1.
    (testbed / "pkg" / "calc.py").write_text(buggy_calc, encoding="utf-8")
    subprocess.run(
        ["bash", str(task_dir / "solution" / "solve.sh")],
        env={**os.environ, "HARBOR_TESTBED": str(testbed)},
        check=True,
    )
    log_path.write_text(
        self._run_testbed_suite_inprocess(
            testbed, task_dir / "tests" / "r2e_tests"
        ),
        encoding="utf-8",
    )
    score_mod.main(
        ["score.py", str(log_path), str(expected_path), str(reward_path)]
    )
    self.assertEqual(reward_path.read_text(encoding="utf-8").strip(), "1")

  @unittest.skipUnless(_PYTHON, "needs a standalone Python interpreter path")
  def test_test_sh_end_to_end_when_python_binary_present(self):
    row = _make_sample_row()
    run_tests_sh = "\n".join([
        f"{_PYTHON} - <<'PY'",
        "import sys, unittest",
        "sys.path.insert(0, '.')",
        "suite = unittest.defaultTestLoader.discover('r2e_tests')",
        "class R(unittest.TestResult):",
        "  def __init__(self): super().__init__(); self.o = []",
        "  def addSuccess(self, t): self.o.append((t.id(), 'PASSED'))",
        "  def addFailure(self, t, e): self.o.append((t.id(), 'FAILED'))",
        "  def addError(self, t, e): self.o.append((t.id(), 'ERROR'))",
        "res = R()",
        "suite.run(res)",
        "print('=== short test summary info ===')",
        "for tid, st in res.o:",
        "  key = '.'.join(tid.split('.')[1:])",
        "  print(f'{st} r2e_tests/test_1.py::' + key.replace('.', '::'))",
        "PY",
        "",
    ])
    assets = r2egym_to_harbor.R2ETestAssets(
        run_tests_sh=run_tests_sh,
        r2e_tests_files=r2egym_to_harbor.extract_row_test_assets(
            row
        ).r2e_tests_files,
    )
    task_dir = r2egym_to_harbor.convert_task(
        row, self.tmp / "sh_tasks", test_assets=assets
    )
    testbed = self.tmp / "sh_testbed"
    (testbed / "pkg").mkdir(parents=True)
    (testbed / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (testbed / "pkg" / "calc.py").write_text(
        "def add(a, b):\n  return a + b\n\n"
        "def subtract(a, b):\n  return a + b\n",
        encoding="utf-8",
    )
    verifier_dir = self.tmp / "sh_verifier"
    env = {
        **os.environ,
        "HARBOR_TESTBED": str(testbed),
        "R2E_ALT_ROOT": str(self.tmp / "sh_alt_root"),
        "HARBOR_VERIFIER_DIR": str(verifier_dir),
        "HARBOR_PYTHON_BIN": str(_PYTHON),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    subprocess.run(
        ["bash", str(task_dir / "tests" / "test.sh")],
        env=env,
        check=True,
        capture_output=True,
    )
    self.assertEqual(
        (verifier_dir / "reward.txt").read_text(encoding="utf-8").strip(), "0"
    )
    self.assertFalse((testbed / "r2e_tests").exists())
    subprocess.run(
        ["bash", str(task_dir / "solution" / "solve.sh")],
        env=env,
        check=True,
    )
    subprocess.run(
        ["bash", str(task_dir / "tests" / "test.sh")],
        env=env,
        check=True,
        capture_output=True,
    )
    self.assertEqual(
        (verifier_dir / "reward.txt").read_text(encoding="utf-8").strip(), "1"
    )

  def test_verifier_timeout_headroom_and_timeout_writes_zero_reward(self):
    self.assertIn(
        'timeout -k 10 300 bash "$TESTS_DIR/run_tests.sh"',
        r2egym_to_harbor.render_test_sh(330.0),
    )
    self.assertIn(
        'timeout -k 10 30 bash "$TESTS_DIR/run_tests.sh"',
        r2egym_to_harbor.render_test_sh(60.0),
    )
    self.assertIn(
        'timeout -k 10 1 bash "$TESTS_DIR/run_tests.sh"',
        r2egym_to_harbor.render_test_sh(20.0),
    )

    row = _make_sample_row()
    passing_summary = (
        'echo "=== short test summary info ==="\n'
        'echo "PASSED r2e_tests/test_1.py::TestCalc::test_add"\n'
        'echo "PASSED r2e_tests/test_1.py::TestCalc::test_subtract"\n'
    )
    cases = (
        ("timeout_124", passing_summary + "sleep 30\n"),
        ("sigkill_137", passing_summary + "exit 137\n"),
    )
    for case_name, run_tests_sh in cases:
      with self.subTest(case=case_name):
        assets = r2egym_to_harbor.R2ETestAssets(
            run_tests_sh=run_tests_sh,
            r2e_tests_files=r2egym_to_harbor.extract_row_test_assets(
                row
            ).r2e_tests_files,
        )
        task_dir = r2egym_to_harbor.convert_task(
            row,
            self.tmp / f"{case_name}_tasks",
            options=r2egym_to_harbor.ConversionOptions(
                verifier_timeout_sec=31.0
            ),
            test_assets=assets,
        )
        harbor_task = Task(task_dir)
        self.assertEqual(harbor_task.config.verifier.timeout_sec, 31.0)
        self.assertIn(
            'timeout -k 10 1 bash "$TESTS_DIR/run_tests.sh"',
            (task_dir / "tests" / "test.sh").read_text(encoding="utf-8"),
        )
        testbed = self.tmp / f"{case_name}_testbed"
        testbed.mkdir()
        verifier_dir = self.tmp / f"{case_name}_verifier"
        captured_log = self.tmp / f"{case_name}_captured.log"
        python_shim = self.tmp / f"{case_name}_python_shim.sh"
        python_shim.write_text(
            "#!/bin/bash\n"
            "set -eu\n"
            'cp "$2" "$CAPTURED_TEST_LOG"\n'
            'if [ -n "${REAL_PYTHON:-}" ]; then\n'
            '  exec "$REAL_PYTHON" "$@"\n'
            "fi\n",
            encoding="utf-8",
        )
        python_shim.chmod(0o755)
        env = {
            **os.environ,
            "HARBOR_TESTBED": str(testbed),
            "R2E_ALT_ROOT": str(self.tmp / f"{case_name}_alt_root"),
            "HARBOR_VERIFIER_DIR": str(verifier_dir),
            "HARBOR_PYTHON_BIN": str(python_shim),
            "CAPTURED_TEST_LOG": str(captured_log),
            "REAL_PYTHON": str(_PYTHON) if _PYTHON else "",
        }
        subprocess.run(
            ["bash", str(task_dir / "tests" / "test.sh")],
            env=env,
            check=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(
            captured_log.read_text(encoding="utf-8"),
            "The command took too long to execute (>1s)\n",
        )
        if not _PYTHON:
          score_mod = self._load_generated_score_module(
              task_dir / "tests" / "score.py"
          )
          self.assertEqual(
              score_mod.main([
                  "score.py",
                  str(captured_log),
                  str(task_dir / "tests" / "expected_output.json"),
                  str(verifier_dir / "reward.txt"),
              ]),
              0,
          )
        self.assertEqual(
            (verifier_dir / "reward.txt").read_text(encoding="utf-8").strip(),
            "0",
        )
        self.assertFalse((testbed / "r2e_tests").exists())

  def test_convert_task_validates_before_mutating_output_dir(self):
    row = _make_sample_row()
    valid_assets = r2egym_to_harbor.extract_row_test_assets(row)
    bad_assets = r2egym_to_harbor.R2ETestAssets(
        run_tests_sh="pytest -rA r2e_tests\n",
        r2e_tests_files={"../escape.py": b"bad"},
    )
    fresh_out = self.tmp / "fresh_out"
    with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
      r2egym_to_harbor.convert_task(row, fresh_out, test_assets=bad_assets)
    self.assertFalse(
        (fresh_out / r2egym_to_harbor.task_instance_id(row)).exists()
    )

    existing_dir = r2egym_to_harbor.convert_task(
        row, self.tmp / "existing_out", test_assets=valid_assets
    )
    sentinel = existing_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
      r2egym_to_harbor.convert_task(
          row,
          self.tmp / "existing_out",
          options=r2egym_to_harbor.ConversionOptions(overwrite=True),
          test_assets=bad_assets,
      )
    self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    bad_image_row = dict(row)
    bad_image_row["docker_image"] = "namanjain12/demo:base\nRUN id"
    with self.assertRaisesRegex(ValueError, "Invalid docker_image"):
      r2egym_to_harbor.convert_task(
          bad_image_row,
          self.tmp / "existing_out",
          options=r2egym_to_harbor.ConversionOptions(overwrite=True),
          test_assets=valid_assets,
      )
    self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

  def test_fetch_oci_test_assets_downloads_only_matching_history_layers(self):
    run_sh_layer = _gzipped_tar(
        {"testbed/run_tests.sh": b"pytest -rA r2e_tests\n"}
    )
    r2e_layer = _gzipped_tar({
        "r2e_tests/__init__.py": b"",
        "r2e_tests/test_1.py": b"def test_x():\n  assert 1 == 1\n",
        "r2e_tests/helper.py": b"HELPER = True\n",
    })
    config_payload = json.dumps({
        "history": [
            {"created_by": "ADD base.tar / # buildkit"},
            {"created_by": "WORKDIR /testbed", "empty_layer": True},
            {"created_by": "COPY run_tests.sh /testbed/run_tests.sh"},
            {"created_by": "RUN bash install.sh"},
            {"created_by": "COPY r2e_tests /r2e_tests"},
        ]
    }).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(config_payload).hexdigest()}"
    run_sh_digest = f"sha256:{hashlib.sha256(run_sh_layer).hexdigest()}"
    r2e_digest = f"sha256:{hashlib.sha256(r2e_layer).hexdigest()}"
    huge_base_digest = "sha256:" + "1" * 64
    huge_venv_digest = "sha256:" + "2" * 64
    manifest_payload = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": huge_base_digest, "size": 500_000_000},
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": huge_venv_digest, "size": 350_000_000},
            {"digest": r2e_digest, "size": len(r2e_layer)},
        ],
    }).encode("utf-8")

    requested_urls: list[str] = []

    def fake_urlopen(req, timeout=0):
      del timeout
      url = (
          req.full_url if isinstance(req, urllib.request.Request) else str(req)
      )
      requested_urls.append(url)
      auth = (
          req.headers.get("Authorization")
          if isinstance(req, urllib.request.Request)
          else None
      )
      if url.startswith("https://auth.docker.io/token"):
        body = json.dumps({"token": "tok123"}).encode("utf-8")
      elif auth != "Bearer tok123":
        hdrs = http.client.HTTPMessage()
        hdrs["WWW-Authenticate"] = (
            'Bearer realm="https://auth.docker.io/token",'
            'service="registry.docker.io",'
            'scope="repository:namanjain12/pillow_final:pull"'
        )
        raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs, None)
      elif url.endswith("/manifests/abc123"):
        body = manifest_payload
      elif url.endswith(f"/blobs/{cfg_digest}"):
        body = config_payload
      elif url.endswith(f"/blobs/{run_sh_digest}"):
        body = run_sh_layer
      elif url.endswith(f"/blobs/{r2e_digest}"):
        body = r2e_layer
      else:
        raise AssertionError(f"Unexpected registry URL fetched: {url}")

      resp = io.BytesIO(body)
      resp.status = 200  # type: ignore[attr-defined]
      return resp

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(
            urllib.request.OpenerDirector, "open", side_effect=fake_urlopen
        ),
    ):
      assets = r2egym_to_harbor.fetch_oci_test_assets(
          "namanjain12/pillow_final:abc123"
      )

    self.assertEqual(assets.run_tests_sh, "pytest -rA r2e_tests\n")
    self.assertEqual(
        sorted(assets.r2e_tests_files),
        ["__init__.py", "helper.py", "test_1.py"],
    )
    self.assertFalse(any(huge_base_digest in u for u in requested_urls))
    self.assertFalse(any(huge_venv_digest in u for u in requested_urls))

  def test_cli_converts_jsonl_with_limit_and_overwrite(self):
    jsonl_path = self.tmp / "input.jsonl"
    row_a = _make_sample_row()
    row_b = {**_make_sample_row(), "commit_hash": "3" * 40}
    jsonl_path.write_text(
        json.dumps(row_a) + "\n" + json.dumps(row_b) + "\n",
        encoding="utf-8",
    )
    out_dir = self.tmp / "cli_out"
    rc = r2egym_to_harbor.main([
        "--input",
        str(jsonl_path),
        "--output-dir",
        str(out_dir),
        "--no-fetch-registry",
        "--limit",
        "1",
    ])
    self.assertEqual(rc, 0)
    self.assertEqual(
        [p.name for p in sorted(out_dir.iterdir())],
        ["demo_repo__2222222222222222222222222222222222222222"],
    )

    with self.assertRaises(FileExistsError):
      r2egym_to_harbor.main([
          "--input",
          str(jsonl_path),
          "--output-dir",
          str(out_dir),
          "--no-fetch-registry",
          "--limit",
          "1",
      ])

    self.assertEqual(
        r2egym_to_harbor.main([
            "--input",
            str(jsonl_path),
            "--output-dir",
            str(out_dir),
            "--no-fetch-registry",
            "--overwrite",
        ]),
        0,
    )
    self.assertEqual(
        [p.name for p in sorted(out_dir.iterdir())],
        [
            "demo_repo__2222222222222222222222222222222222222222",
            f"demo_repo__{'3' * 40}",
        ],
    )

  def test_load_rows_supports_hf_save_to_disk_arrow_and_rejects_traversal(self):
    row_a = _make_sample_row()
    row_b = {**_make_sample_row(), "commit_hash": "4" * 40}

    ds_dir = self.tmp / "hf_dataset"
    ds_dir.mkdir()
    (ds_dir / "state.json").write_text(
        json.dumps({
            "_data_files": [
                {"filename": "data-00000-of-00002.arrow"},
                {"filename": "data-00001-of-00002.arrow"},
            ]
        }),
        encoding="utf-8",
    )
    (ds_dir / "data-00000-of-00002.arrow").write_bytes(b"")
    (ds_dir / "data-00001-of-00002.arrow").write_bytes(b"")
    shard_map = {
        ds_dir / "data-00000-of-00002.arrow": [row_a],
        ds_dir / "data-00001-of-00002.arrow": [row_b],
    }
    with mock.patch.object(
        r2egym_to_harbor,
        "_load_arrow_file",
        autospec=True,
        side_effect=lambda p: shard_map[p],
    ):
      loaded = r2egym_to_harbor.load_rows(ds_dir)
    self.assertEqual(len(loaded), 2)
    self.assertEqual(loaded[1]["commit_hash"], "4" * 40)

    dict_dir = self.tmp / "hf_dataset_dict"
    (dict_dir / "train").mkdir(parents=True)
    (dict_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["train"]}), encoding="utf-8"
    )
    (dict_dir / "train" / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": "data-00000.arrow"}]}),
        encoding="utf-8",
    )
    (dict_dir / "train" / "data-00000.arrow").write_bytes(b"")
    with mock.patch.object(
        r2egym_to_harbor,
        "_load_arrow_file",
        autospec=True,
        return_value=[row_a],
    ):
      dict_loaded = r2egym_to_harbor.load_rows(dict_dir)
    self.assertEqual(len(dict_loaded), 1)

    bad_state_dir = self.tmp / "bad_state"
    bad_state_dir.mkdir()
    (bad_state_dir / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": "../escape.arrow"}]}),
        encoding="utf-8",
    )
    with self.assertRaisesRegex(ValueError, "Unsafe repository path"):
      r2egym_to_harbor.load_rows(bad_state_dir)

    if "TEST_SRCDIR" in os.environ:
      self.assertIsNotNone(importlib.util.find_spec("pyarrow"))
    if importlib.util.find_spec("pyarrow") is not None:
      import pyarrow as pa  # pylint: disable=g-import-not-at-top
      import pyarrow.ipc as pa_ipc  # pylint: disable=g-import-not-at-top

      real_arrow_dir = self.tmp / "real_hf_arrow"
      real_arrow_dir.mkdir()
      arrow_path = real_arrow_dir / "data-00000-of-00001.arrow"
      table = pa.Table.from_pylist(
          [{"repo_name": "pillow", "commit_hash": "abcdef123456"}]
      )
      with pa.OSFile(str(arrow_path), "wb") as sink:
        with pa_ipc.new_stream(sink, table.schema) as writer:
          writer.write_table(table)
      (real_arrow_dir / "state.json").write_text(
          json.dumps(
              {"_data_files": [{"filename": "data-00000-of-00001.arrow"}]}
          ),
          encoding="utf-8",
      )
      real_rows = r2egym_to_harbor.load_rows(real_arrow_dir)
      self.assertEqual(
          list(real_rows),
          [{"repo_name": "pillow", "commit_hash": "abcdef123456"}],
      )

  def test_cli_task_id_filters_subset_and_rejects_missing(self):
    row_a = _make_sample_row()
    row_b = {**_make_sample_row(), "commit_hash": "5" * 40}
    jsonl_path = self.tmp / "subset.jsonl"
    jsonl_path.write_text(
        json.dumps(row_a) + "\n" + json.dumps(row_b) + "\n",
        encoding="utf-8",
    )
    out_dir = self.tmp / "subset_out"
    target_id = f"demo_repo__{'5' * 40}"
    rc = r2egym_to_harbor.main([
        "--input",
        str(jsonl_path),
        "--output-dir",
        str(out_dir),
        "--no-fetch-registry",
        "--task-id",
        target_id,
    ])
    self.assertEqual(rc, 0)
    self.assertEqual([p.name for p in sorted(out_dir.iterdir())], [target_id])

    with self.assertRaisesRegex(ValueError, "not found in input"):
      r2egym_to_harbor.main([
          "--input",
          str(jsonl_path),
          "--output-dir",
          str(out_dir),
          "--no-fetch-registry",
          "--overwrite",
          "--task-id",
          "demo_repo__missing",
      ])

  def test_fetch_oci_validates_bearer_realm_and_merges_query_params(self):
    bad_realms = (
        "file:///etc/passwd",
        "http://auth.docker.io/token",
        "ftp://auth.docker.io/token",
        'data:application/json,{"token":"x"}',
        "https://localhost/token",
        "https://127.0.0.1/token",
        "https://[::1]/token",
        "https://[::ffff:169.254.169.254]/token",
        "https://224.0.0.1/token",
        "https://[ff02::1]/token",
        "https://[64:ff9b::169.254.169.254]/token",
        "https://[64:ff9b::127.0.0.1]/token",
        "https://[64:ff9b::224.0.0.1]/token",
        "https://169.254.169.254/computeMetadata/v1/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://10.0.0.1/token",
        "https://user:pass@auth.docker.io/token",
        "https://auth.docker.io/token#frag",
    )

    def make_401_urlopen(realm_value: str, seen: list[str]):
      def _fake_urlopen(req, timeout=0):
        del timeout
        url = req.full_url
        seen.append(url)
        if len(seen) > 1:
          raise AssertionError(f"Should not fetch unsafe realm URL: {url}")
        hdrs = http.client.HTTPMessage()
        hdrs["WWW-Authenticate"] = (
            f'Bearer realm="{realm_value}",service="registry"'
        )
        raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs, None)

      return _fake_urlopen

    for bad_realm in bad_realms:
      with self.subTest(realm=bad_realm):
        seen: list[str] = []
        with (
            mock.patch(
                "socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                side_effect=make_401_urlopen(bad_realm, seen),
            ),
        ):
          with self.assertRaises(ValueError):
            r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
        self.assertEqual(len(seen), 1)

    seen_dns: list[str] = []

    def fake_getaddrinfo(host, port, **kwargs):
      del port, kwargs
      if host == "evil.example":
        return [(2, 1, 6, "", ("169.254.169.254", 443))]
      return [(2, 1, 6, "", ("93.184.216.34", 443))]

    with (
        mock.patch("socket.getaddrinfo", side_effect=fake_getaddrinfo),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            side_effect=make_401_urlopen(
                "https://evil.example/token", seen_dns
            ),
        ),
    ):
      with self.assertRaisesRegex(ValueError, "non-public IP"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
    self.assertEqual(len(seen_dns), 1)

    seen_urls: list[str] = []
    run_sh_layer = _gzipped_tar({"testbed/run_tests.sh": b"pytest -rA\n"})
    r2e_layer = _gzipped_tar({"r2e_tests/test_1.py": b"assert True\n"})
    config_payload = json.dumps({
        "history": [
            {"created_by": "COPY run_tests.sh /testbed/run_tests.sh"},
            {"created_by": "COPY r2e_tests /r2e_tests"},
        ]
    }).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(config_payload).hexdigest()}"
    run_sh_digest = f"sha256:{hashlib.sha256(run_sh_layer).hexdigest()}"
    r2e_digest = f"sha256:{hashlib.sha256(r2e_layer).hexdigest()}"
    manifest_payload = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": r2e_digest, "size": len(r2e_layer)},
        ],
    }).encode("utf-8")

    def fake_merged_urlopen(req, timeout=0):
      del timeout
      url = req.full_url
      seen_urls.append(url)
      if url.startswith("https://auth.example.com/token"):
        body = json.dumps({"token": "tok_merged"}).encode("utf-8")
      elif req.headers.get("Authorization") != "Bearer tok_merged":
        hdrs = http.client.HTTPMessage()
        hdrs["WWW-Authenticate"] = (
            'Bearer realm="https://auth.example.com/token?client=oci",'
            'service="registry.example.com",scope="repository:a/b:pull"'
        )
        raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs, None)
      elif url.endswith("/manifests/abc"):
        body = manifest_payload
      elif url.endswith(f"/blobs/{cfg_digest}"):
        body = config_payload
      elif url.endswith(f"/blobs/{run_sh_digest}"):
        body = run_sh_layer
      elif url.endswith(f"/blobs/{r2e_digest}"):
        body = r2e_layer
      else:
        raise AssertionError(f"Unexpected URL: {url}")
      return io.BytesIO(body)

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            side_effect=fake_merged_urlopen,
        ),
    ):
      assets = r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
    self.assertEqual(assets.run_tests_sh, "pytest -rA\n")
    self.assertIn(
        "https://auth.example.com/token?client=oci"
        "&service=registry.example.com&scope=repository%3Aa%2Fb%3Apull",
        seen_urls,
    )

    # NAT64-wrapped public IPv4 addresses (e.g. IPv6-only corp/cloud hosts)
    # remain allowed after unwrapping the embedded IPv4 address.
    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(
                socket.AF_INET6,
                socket.SOCK_STREAM,
                6,
                "",
                ("64:ff9b::93.184.216.34", 443, 0, 0),
            )],
        ),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            side_effect=fake_merged_urlopen,
        ),
    ):
      nat64_assets = r2egym_to_harbor.fetch_oci_test_assets(
          "namanjain12/demo:abc"
      )
    self.assertEqual(nat64_assets.run_tests_sh, "pytest -rA\n")

  def test_fetch_oci_rejects_unsafe_image_refs_and_malformed_digests(self):
    bad_images = (
        "localhost/repo:tag",
        "localhost:5000/repo:tag",
        "127.0.0.1/repo:tag",
        "169.254.169.254/repo:tag",
        "169.254.169.254?x=/repo:tag",
        "metadata.google.internal/repo:tag",
        "10.0.0.1/repo:tag",
        "user@registry-1.docker.io/repo:tag",
        "registry-1.docker.io/a/../b:tag",
        "registry-1.docker.io/a/b?x=1:tag",
        "registry-1.docker.io/a/b#frag:tag",
        "namanjain12/repo:tag?x=1",
        "namanjain12/repo:../evil",
        "namanjain12/repo@sha256:nothex",
        "namanjain12/repo@sha256:" + "a" * 63,
    )
    with mock.patch.object(
        urllib.request.OpenerDirector,
        "open",
        side_effect=AssertionError("opener should not be called"),
    ):
      for bad_image in bad_images:
        with self.subTest(image=bad_image):
          with self.assertRaises(ValueError):
            r2egym_to_harbor.fetch_oci_test_assets(bad_image)

      with mock.patch(
          "socket.getaddrinfo",
          return_value=[(2, 1, 6, "", ("169.254.169.254", 443))],
      ):
        with self.assertRaisesRegex(ValueError, "non-public IP"):
          r2egym_to_harbor.fetch_oci_test_assets("evil.example/repo:tag")

    valid_cfg = json.dumps({
        "history": [{"created_by": "COPY run_tests.sh /testbed/run_tests.sh"}]
    }).encode("utf-8")
    valid_cfg_digest = f"sha256:{hashlib.sha256(valid_cfg).hexdigest()}"
    bad_manifest_cases = (
        (
            "bad_index_entry_digest",
            {
                "manifests": [{
                    "digest": "../../secret",
                    "platform": {"os": "linux", "architecture": "amd64"},
                }]
            },
        ),
        (
            "bad_config_digest",
            {
                "config": {"digest": "../../config?x=1"},
                "layers": [],
            },
        ),
        (
            "bad_layer_digest",
            {
                "config": {"digest": valid_cfg_digest},
                "layers": [{"digest": "sha256:short", "size": 10}],
            },
        ),
    )
    for case_name, manifest_obj in bad_manifest_cases:
      with self.subTest(case=case_name):
        manifest_bytes = json.dumps(manifest_obj).encode("utf-8")

        def fake_urlopen(req, timeout=0, m_bytes=manifest_bytes):
          del timeout
          url = req.full_url
          if url.endswith("/manifests/abc"):
            return io.BytesIO(m_bytes)
          if url.endswith(f"/blobs/{valid_cfg_digest}"):
            return io.BytesIO(valid_cfg)
          raise AssertionError(f"Should not fetch malformed digest URL: {url}")

        with (
            mock.patch(
                "socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                side_effect=fake_urlopen,
            ),
        ):
          with self.assertRaisesRegex(ValueError, "Invalid OCI"):
            r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

  def test_fetch_oci_safe_redirects_strip_auth_and_block_unsafe_targets(self):
    run_sh_layer = _gzipped_tar({"testbed/run_tests.sh": b"pytest -rA\n"})
    r2e_layer = _gzipped_tar({"r2e_tests/test_1.py": b"assert True\n"})
    config_payload = json.dumps({
        "history": [
            {"created_by": "COPY run_tests.sh /testbed/run_tests.sh"},
            {"created_by": "COPY r2e_tests /r2e_tests"},
        ]
    }).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(config_payload).hexdigest()}"
    run_sh_digest = f"sha256:{hashlib.sha256(run_sh_layer).hexdigest()}"
    r2e_digest = f"sha256:{hashlib.sha256(r2e_layer).hexdigest()}"
    manifest_payload = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": r2e_digest, "size": len(r2e_layer)},
        ],
    }).encode("utf-8")

    same_origin_url = (
        "https://registry-1.docker.io/v2/namanjain12/demo/blobs/"
        f"{cfg_digest}?same=1"
    )

    def make_resp(
        url: str,
        body: bytes,
        status: int = 200,
        loc: str = "",
        www_auth: str = "",
    ):
      hdrs = http.client.HTTPMessage()
      if loc:
        hdrs["Location"] = loc
      if www_auth:
        hdrs["WWW-Authenticate"] = www_auth
      resp = urllib.response.addinfourl(io.BytesIO(body), hdrs, url, status)
      resp.msg = http.client.responses.get(status, "")
      return resp

    seen_auth_by_url: dict[str, str | None] = {}

    def fake_https_open(http_class, req, **kwargs):
      del http_class, kwargs
      url = req.full_url
      auth = req.get_header("Authorization")
      seen_auth_by_url[url] = auth
      if url.startswith("https://auth.docker.io/token"):
        return make_resp(url, json.dumps({"token": "tok_secret"}).encode())
      if url.startswith("https://registry-1.docker.io/") and (
          auth != "Bearer tok_secret"
      ):
        return make_resp(
            url,
            b"",
            status=401,
            www_auth=(
                'Bearer realm="https://auth.docker.io/token",'
                'service="registry.docker.io"'
            ),
        )
      if url.endswith("/manifests/abc"):
        return make_resp(url, manifest_payload)
      if url.endswith(f"/blobs/{cfg_digest}"):
        # Same-origin redirect should preserve Authorization.
        return make_resp(url, b"", status=307, loc=same_origin_url)
      if url == same_origin_url:
        return make_resp(url, config_payload)
      if url.endswith(f"/blobs/{run_sh_digest}"):
        # Cross-origin CDN redirect must strip Authorization.
        return make_resp(
            url,
            b"",
            status=307,
            loc="https://cdn.docker.example/blobs/run_sh?sig=1",
        )
      if url == "https://cdn.docker.example/blobs/run_sh?sig=1":
        return make_resp(url, run_sh_layer)
      if url.endswith(f"/blobs/{r2e_digest}"):
        return make_resp(url, r2e_layer)
      raise AssertionError(f"Unexpected HTTPS URL: {url}")

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(
            urllib.request.HTTPSHandler,
            "do_open",
            side_effect=fake_https_open,
        ),
    ):
      assets = r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

    self.assertEqual(assets.run_tests_sh, "pytest -rA\n")
    self.assertIsNone(
        seen_auth_by_url["https://cdn.docker.example/blobs/run_sh?sig=1"]
    )
    self.assertEqual(seen_auth_by_url[same_origin_url], "Bearer tok_secret")

    bad_redirects = (
        "http://cdn.docker.example/blobs/run_sh",
        "file:///etc/passwd",
        "ftp://cdn.docker.example/blobs/run_sh",
        "data:text/plain,secret",
        "//localhost/secret",
        "https://localhost/secret",
        "https://169.254.169.254/computeMetadata/v1/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://10.0.0.1/internal",
    )

    def make_bad_redirect_open(target: str, seen: list[str]):
      def _open(http_class, req, **kwargs):
        del http_class, kwargs
        seen.append(req.full_url)
        if len(seen) > 1:
          raise AssertionError(
              f"Should not follow unsafe redirect to {req.full_url}"
          )
        return make_resp(req.full_url, b"", status=302, loc=target)

      return _open

    for bad_loc in bad_redirects:
      with self.subTest(redirect=bad_loc):
        calls: list[str] = []
        with (
            mock.patch(
                "socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            mock.patch.object(
                urllib.request.HTTPSHandler,
                "do_open",
                side_effect=make_bad_redirect_open(bad_loc, calls),
            ),
        ):
          with self.assertRaises(ValueError):
            r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
        self.assertEqual(len(calls), 1)

    # Redirect hostname resolving to a private IP must also be rejected.
    dns_calls: list[str] = []

    def dns_redirect_open(http_class, req, **kwargs):
      del http_class, kwargs
      dns_calls.append(req.full_url)
      if len(dns_calls) > 1:
        raise AssertionError(
            f"Should not follow private-IP redirect to {req.full_url}"
        )
      return make_resp(
          req.full_url,
          b"",
          status=307,
          loc="https://rebind.example/blobs/run_sh",
      )

    def rebind_getaddrinfo(host, port, **kwargs):
      del port, kwargs
      if host == "rebind.example":
        return [(2, 1, 6, "", ("127.0.0.1", 443))]
      return [(2, 1, 6, "", ("93.184.216.34", 443))]

    with (
        mock.patch("socket.getaddrinfo", side_effect=rebind_getaddrinfo),
        mock.patch.object(
            urllib.request.HTTPSHandler,
            "do_open",
            side_effect=dns_redirect_open,
        ),
    ):
      with self.assertRaises(ValueError):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
    self.assertEqual(len(dns_calls), 1)

  def test_r2e_test_paths_reject_backslashes_and_control_chars(self):
    def make_tar_gz_with_member(member_name: str) -> bytes:
      raw = io.BytesIO()
      with tarfile.open(
          fileobj=raw, mode="w", format=tarfile.PAX_FORMAT
      ) as archive:
        info = tarfile.TarInfo(name="r2e_tests/placeholder.py")
        info.pax_headers = {"path": member_name}
        payload = b"assert True\n"
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
      return gzip.compress(raw.getvalue())

    run_sh_layer = _gzipped_tar({"testbed/run_tests.sh": b"pytest -rA\n"})
    run_sh_digest = f"sha256:{hashlib.sha256(run_sh_layer).hexdigest()}"
    config_payload = json.dumps({
        "history": [
            {"created_by": "COPY run_tests.sh /testbed/run_tests.sh"},
            {"created_by": "COPY r2e_tests /r2e_tests"},
        ]
    }).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(config_payload).hexdigest()}"

    bad_rel_paths = (
        "sub\\..\\evil.py",
        "test_1.py\x00evil",
        "test_1\n.py",
        "test_1\r.py",
    )

    def make_fake_open(manifest_bytes: bytes, bad_digest: str, bad_blob: bytes):
      def _open(req, timeout=0):
        del timeout
        url = req.full_url
        if url.endswith("/manifests/abc"):
          return io.BytesIO(manifest_bytes)
        if url.endswith(f"/blobs/{cfg_digest}"):
          return io.BytesIO(config_payload)
        if url.endswith(f"/blobs/{run_sh_digest}"):
          return io.BytesIO(run_sh_layer)
        if url.endswith(f"/blobs/{bad_digest}"):
          return io.BytesIO(bad_blob)
        raise AssertionError(f"Unexpected URL: {url}")

      return _open

    for bad_rel in bad_rel_paths:
      with self.subTest(tar_path=bad_rel):
        bad_layer = make_tar_gz_with_member(f"r2e_tests/{bad_rel}")
        bad_digest = f"sha256:{hashlib.sha256(bad_layer).hexdigest()}"
        manifest_bytes = json.dumps({
            "schemaVersion": 2,
            "config": {"digest": cfg_digest},
            "layers": [
                {"digest": run_sh_digest, "size": len(run_sh_layer)},
                {"digest": bad_digest, "size": len(bad_layer)},
            ],
        }).encode("utf-8")
        with (
            mock.patch(
                "socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                side_effect=make_fake_open(
                    manifest_bytes, bad_digest, bad_layer
                ),
            ),
        ):
          with self.assertRaisesRegex(ValueError, "Unsafe tar path"):
            r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

    # convert_task must also reject these before shutil.rmtree(task_dir).
    row = _make_sample_row()
    valid_assets = r2egym_to_harbor.R2ETestAssets(
        run_tests_sh="pytest -rA\n",
        r2e_tests_files={"test_ok.py": b"assert True\n"},
    )
    existing_dir = r2egym_to_harbor.convert_task(
        row, self.tmp / "preserve_out", test_assets=valid_assets
    )
    sentinel = existing_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    for bad_rel in bad_rel_paths:
      with self.subTest(convert_path=bad_rel):
        bad_assets = r2egym_to_harbor.R2ETestAssets(
            run_tests_sh="pytest -rA\n",
            r2e_tests_files={bad_rel: b"assert True\n"},
        )
        with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
          r2egym_to_harbor.convert_task(
              row,
              self.tmp / "preserve_out",
              options=r2egym_to_harbor.ConversionOptions(overwrite=True),
              test_assets=bad_assets,
          )
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

  def test_fetch_oci_verifies_sha256_digests_and_rejects_tampering(self):
    run_sh_layer = _gzipped_tar({"testbed/run_tests.sh": b"pytest -rA\n"})
    r2e_layer = _gzipped_tar({"r2e_tests/test_1.py": b"assert True\n"})
    config_bytes = json.dumps({
        "history": [
            {"created_by": "COPY run_tests.sh /testbed/run_tests.sh"},
            {"created_by": "COPY r2e_tests /r2e_tests"},
        ]
    }).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(config_bytes).hexdigest()}"
    run_sh_digest = f"sha256:{hashlib.sha256(run_sh_layer).hexdigest()}"
    r2e_digest = f"sha256:{hashlib.sha256(r2e_layer).hexdigest()}"

    platform_manifest_bytes = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": r2e_digest, "size": len(r2e_layer)},
        ],
    }).encode("utf-8")
    platform_digest = (
        f"sha256:{hashlib.sha256(platform_manifest_bytes).hexdigest()}"
    )

    index_bytes = json.dumps({
        "manifests": [{
            "digest": platform_digest,
            "platform": {"os": "linux", "architecture": "amd64"},
        }]
    }).encode("utf-8")
    index_digest = f"sha256:{hashlib.sha256(index_bytes).hexdigest()}"
    pinned_image = f"namanjain12/demo@{index_digest}"

    base_responses = {
        f"/manifests/{index_digest}": index_bytes,
        f"/manifests/{platform_digest}": platform_manifest_bytes,
        f"/blobs/{cfg_digest}": config_bytes,
        f"/blobs/{run_sh_digest}": run_sh_layer,
        f"/blobs/{r2e_digest}": r2e_layer,
    }

    def make_open(responses: dict[str, bytes]):
      def _open(req, timeout=0):
        del timeout
        url = req.full_url
        for suffix, payload in responses.items():
          if url.endswith(suffix):
            return io.BytesIO(payload)
        raise AssertionError(f"Unexpected URL: {url}")

      return _open

    # Untampered pinned multi-arch image succeeds.
    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            side_effect=make_open(base_responses),
        ),
    ):
      assets = r2egym_to_harbor.fetch_oci_test_assets(pinned_image)
    self.assertEqual(assets.run_tests_sh, "pytest -rA\n")
    self.assertEqual(assets.r2e_tests_files, {"test_1.py": b"assert True\n"})

    # Flipping/appending even 1 byte in any digest-addressed response must fail.
    tamper_cases = (
        ("manifest", f"/manifests/{index_digest}", index_bytes + b" "),
        (
            "platform manifest",
            f"/manifests/{platform_digest}",
            platform_manifest_bytes + b" ",
        ),
        ("config", f"/blobs/{cfg_digest}", config_bytes + b" "),
        ("layer", f"/blobs/{r2e_digest}", r2e_layer + b"\x00"),
    )
    for label, suffix, tampered_bytes in tamper_cases:
      with self.subTest(tampered=label):
        tampered = dict(base_responses)
        tampered[suffix] = tampered_bytes
        with (
            mock.patch(
                "socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                side_effect=make_open(tampered),
            ),
        ):
          with self.assertRaisesRegex(
              ValueError, f"OCI {label} digest mismatch"
          ):
            r2egym_to_harbor.fetch_oci_test_assets(pinned_image)

  def test_fetch_oci_enforces_http_and_decompression_size_limits(self):
    class _EndlessStream:
      """Simulates an unbounded HTTP body that tracks bytes actually read."""

      def __init__(self):
        self.bytes_read = 0

      def __enter__(self):
        return self

      def __exit__(self, *args):
        return False

      def read(self, size: int = -1) -> bytes:
        n = 65536 if size < 0 else size
        self.bytes_read += n
        return b"A" * n

    # 1. Oversized bearer token response aborts mid-stream at metadata cap.
    token_stream = _EndlessStream()

    def token_bomb_open(req, timeout=0):
      del timeout
      url = req.full_url
      if url.startswith("https://auth.docker.io/token"):
        return token_stream
      hdrs = http.client.HTTPMessage()
      hdrs["WWW-Authenticate"] = (
          'Bearer realm="https://auth.docker.io/token",'
          'service="registry.docker.io"'
      )
      raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs, None)

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(r2egym_to_harbor, "_MAX_OCI_METADATA_BYTES", 512),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            side_effect=token_bomb_open,
        ),
    ):
      with self.assertRaisesRegex(ValueError, "exceeded maximum size"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
    self.assertEqual(token_stream.bytes_read, 513)

    # 2. History-matched layer exceeding cap (declared AND lying size) is
    # rejected even though history matches `r2e_tests`.
    config_bytes = json.dumps({
        "history": [
            {"created_by": "COPY run_tests.sh /testbed/run_tests.sh"},
            {"created_by": "COPY r2e_tests /r2e_tests"},
        ]
    }).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(config_bytes).hexdigest()}"
    run_sh_layer = _gzipped_tar({"testbed/run_tests.sh": b"pytest -rA\n"})
    run_sh_digest = f"sha256:{hashlib.sha256(run_sh_layer).hexdigest()}"
    big_layer_digest = "sha256:" + "a" * 64

    declared_huge_manifest = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": big_layer_digest, "size": 99_999_999},
        ],
    }).encode("utf-8")

    def declared_huge_open(req, timeout=0):
      del timeout
      url = req.full_url
      if url.endswith("/manifests/abc"):
        return io.BytesIO(declared_huge_manifest)
      if url.endswith(f"/blobs/{cfg_digest}"):
        return io.BytesIO(config_bytes)
      if url.endswith(f"/blobs/{run_sh_digest}"):
        return io.BytesIO(run_sh_layer)
      raise AssertionError(f"Should not download oversized layer: {url}")

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(
            urllib.request.OpenerDirector,
            "open",
            side_effect=declared_huge_open,
        ),
    ):
      with self.assertRaisesRegex(ValueError, "declared size"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

    # Manifest lies ("size": 10) while HTTP stream sends unbounded bytes.
    lying_manifest = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": big_layer_digest, "size": 10},
        ],
    }).encode("utf-8")
    layer_stream = _EndlessStream()

    def lying_open(req, timeout=0):
      del timeout
      url = req.full_url
      if url.endswith("/manifests/abc"):
        return io.BytesIO(lying_manifest)
      if url.endswith(f"/blobs/{cfg_digest}"):
        return io.BytesIO(config_bytes)
      if url.endswith(f"/blobs/{run_sh_digest}"):
        return io.BytesIO(run_sh_layer)
      if url.endswith(f"/blobs/{big_layer_digest}"):
        return layer_stream
      raise AssertionError(f"Unexpected URL: {url}")

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(r2egym_to_harbor, "_MAX_OCI_LAYER_BYTES", 1024),
        mock.patch.object(
            urllib.request.OpenerDirector, "open", side_effect=lying_open
        ),
    ):
      with self.assertRaisesRegex(ValueError, "exceeded maximum size"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
    self.assertEqual(layer_stream.bytes_read, 1025)

    # 3. Tiny gzip decompression bomb (< 1 KB compressed -> 256 KB uncompressed)
    # is rejected while streaming before expanding the full archive.
    bomb_layer = _gzipped_tar({"r2e_tests/bomb.py": b"A" * (256 * 1024)})
    self.assertLess(len(bomb_layer), 2048)
    bomb_digest = f"sha256:{hashlib.sha256(bomb_layer).hexdigest()}"
    bomb_manifest = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": bomb_digest, "size": len(bomb_layer)},
        ],
    }).encode("utf-8")

    def bomb_open(req, timeout=0):
      del timeout
      url = req.full_url
      if url.endswith("/manifests/abc"):
        return io.BytesIO(bomb_manifest)
      if url.endswith(f"/blobs/{cfg_digest}"):
        return io.BytesIO(config_bytes)
      if url.endswith(f"/blobs/{run_sh_digest}"):
        return io.BytesIO(run_sh_layer)
      if url.endswith(f"/blobs/{bomb_digest}"):
        return io.BytesIO(bomb_layer)
      raise AssertionError(f"Unexpected URL: {url}")

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(
            r2egym_to_harbor, "_MAX_OCI_UNCOMPRESSED_LAYER_BYTES", 32 * 1024
        ),
        mock.patch.object(
            urllib.request.OpenerDirector, "open", side_effect=bomb_open
        ),
    ):
      with self.assertRaisesRegex(ValueError, "exceeded maximum size"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

    # 4. Cumulative extracted bytes across layers are also capped.
    r2e_small_layer = _gzipped_tar({"r2e_tests/test_1.py": b"x" * 200})
    r2e_small_digest = f"sha256:{hashlib.sha256(r2e_small_layer).hexdigest()}"
    cum_manifest = json.dumps({
        "schemaVersion": 2,
        "config": {"digest": cfg_digest},
        "layers": [
            {"digest": run_sh_digest, "size": len(run_sh_layer)},
            {"digest": r2e_small_digest, "size": len(r2e_small_layer)},
        ],
    }).encode("utf-8")

    def cum_open(req, timeout=0):
      del timeout
      url = req.full_url
      if url.endswith("/manifests/abc"):
        return io.BytesIO(cum_manifest)
      if url.endswith(f"/blobs/{cfg_digest}"):
        return io.BytesIO(config_bytes)
      if url.endswith(f"/blobs/{run_sh_digest}"):
        return io.BytesIO(run_sh_layer)
      if url.endswith(f"/blobs/{r2e_small_digest}"):
        return io.BytesIO(r2e_small_layer)
      raise AssertionError(f"Unexpected URL: {url}")

    with (
        mock.patch(
            "socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
        ),
        mock.patch.object(r2egym_to_harbor, "_MAX_OCI_EXTRACTED_BYTES", 100),
        mock.patch.object(
            urllib.request.OpenerDirector, "open", side_effect=cum_open
        ),
    ):
      with self.assertRaisesRegex(ValueError, "extracted OCI test assets"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

  def test_fetch_oci_handles_whiteouts_and_opaque_directories(self):
    def run_multi_layer(layer_dicts: list[dict[str, bytes]]):
      layer_blobs = [_gzipped_tar(d) for d in layer_dicts]
      layer_digests = [
          f"sha256:{hashlib.sha256(b).hexdigest()}" for b in layer_blobs
      ]
      config_bytes = json.dumps({
          "history": [
              {"created_by": f"RUN update r2e_tests run_tests.sh layer {i}"}
              for i in range(len(layer_blobs))
          ]
      }).encode("utf-8")
      cfg_digest = f"sha256:{hashlib.sha256(config_bytes).hexdigest()}"
      manifest_bytes = json.dumps({
          "schemaVersion": 2,
          "config": {"digest": cfg_digest},
          "layers": [
              {"digest": d, "size": len(b)}
              for d, b in zip(layer_digests, layer_blobs, strict=True)
          ],
      }).encode("utf-8")
      blob_by_digest = dict(zip(layer_digests, layer_blobs, strict=True))

      def fake_open(req, timeout=0):
        del timeout
        url = req.full_url
        if url.endswith("/manifests/abc"):
          return io.BytesIO(manifest_bytes)
        if url.endswith(f"/blobs/{cfg_digest}"):
          return io.BytesIO(config_bytes)
        for digest, blob in blob_by_digest.items():
          if url.endswith(f"/blobs/{digest}"):
            return io.BytesIO(blob)
        raise AssertionError(f"Unexpected URL: {url}")

      with (
          mock.patch(
              "socket.getaddrinfo",
              return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
          ),
          mock.patch.object(
              urllib.request.OpenerDirector, "open", side_effect=fake_open
          ),
      ):
        return r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")

    # 1. File whiteout, subtree whiteout, opaque subdir (even when new file
    # precedes .wh..wh..opq in the tar), AUFS metadata, and run_tests.sh
    # whiteout + replacement across layers.
    assets = run_multi_layer([
        {
            "testbed/run_tests.sh": b"pytest old\n",
            "r2e_tests/old_test.py": b"assert False\n",
            "r2e_tests/keep.py": b"assert True\n",
            "r2e_tests/sub/a.py": b"A = 1\n",
            "r2e_tests/sub/nested/b.py": b"B = 2\n",
            "r2e_tests/sub_keep.py": b"KEEP = 1\n",
            "r2e_tests/dir_opq/old_in_opq.py": b"OLD = 1\n",
        },
        {
            "r2e_tests/.wh.old_test.py": b"",
            "r2e_tests/.wh.sub": b"",
            "r2e_tests/dir_opq/new_in_opq.py": b"NEW = 2\n",
            "r2e_tests/dir_opq/.wh..wh..opq": b"",
            "r2e_tests/.wh..wh.aufs": b"",
            "root/.wh.run_tests.sh": b"",
            "testbed/.wh.run_tests.sh": b"",
            "testbed/run_tests.sh": b"pytest new\n",
        },
    ])
    self.assertEqual(assets.run_tests_sh, "pytest new\n")
    self.assertEqual(
        assets.r2e_tests_files,
        {
            "keep.py": b"assert True\n",
            "sub_keep.py": b"KEEP = 1\n",
            "dir_opq/new_in_opq.py": b"NEW = 2\n",
        },
    )
    self.assertFalse(any(".wh." in k for k in assets.r2e_tests_files))

    # 2. Root opaque whiteout (`r2e_tests/.wh..wh..opq`) clears all prior-layer
    # files while keeping files added in the same layer.
    opaque_assets = run_multi_layer([
        {
            "testbed/run_tests.sh": b"pytest -rA\n",
            "r2e_tests/stale.py": b"STALE = 1\n",
            "r2e_tests/sub/stale2.py": b"STALE = 2\n",
        },
        {
            "r2e_tests/fresh.py": b"FRESH = 1\n",
            "r2e_tests/.wh..wh..opq": b"",
        },
    ])
    self.assertEqual(
        opaque_assets.r2e_tests_files, {"fresh.py": b"FRESH = 1\n"}
    )

    # 3. Deleting the entire r2e_tests directory via `.wh.r2e_tests` clears
    # earlier files (and raises when no files remain).
    with self.assertRaisesRegex(ValueError, "No /r2e_tests files found"):
      run_multi_layer([
          {
              "testbed/run_tests.sh": b"pytest -rA\n",
              "r2e_tests/test_1.py": b"assert True\n",
          },
          {".wh.r2e_tests": b""},
      ])

    # 4. Deleting `testbed/run_tests.sh` via `testbed/.wh.run_tests.sh` clears
    # `run_tests_sh` (while `root/.wh.run_tests.sh` does not clear testbed's).
    with self.assertRaisesRegex(ValueError, "No run_tests.sh found"):
      run_multi_layer([
          {
              "testbed/run_tests.sh": b"pytest -rA\n",
              "r2e_tests/test_1.py": b"assert True\n",
          },
          {"testbed/.wh.run_tests.sh": b""},
      ])

    untouched_run_sh = run_multi_layer([
        {
            "testbed/run_tests.sh": b"pytest -rA\n",
            "r2e_tests/test_1.py": b"assert True\n",
        },
        {"root/.wh.run_tests.sh": b""},
    ])
    self.assertEqual(untouched_run_sh.run_tests_sh, "pytest -rA\n")

  def test_fetch_oci_pins_validated_ip_fails_closed_on_dns_and_ignores_proxy(
      self,
  ):
    # 1. Fail closed when DNS resolution fails (no silent pass-through).
    with (
        mock.patch(
            "socket.getaddrinfo", side_effect=socket.gaierror("DNS down")
        ),
        mock.patch("socket.socket") as mock_sock_cls,
    ):
      with self.assertRaisesRegex(ValueError, "Failed to resolve"):
        r2egym_to_harbor.fetch_oci_test_assets("namanjain12/demo:abc")
      mock_sock_cls.assert_not_called()

    # 2. DNS rebinding between URL validation and TCP connect is blocked inside
    # the pinned HTTPSConnection before opening any socket.
    dns_responses = iter([
        [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 8443))],
        [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("169.254.169.254", 8443),
            )
        ],
    ])
    with (
        mock.patch(
            "socket.getaddrinfo",
            side_effect=lambda *args, **kwargs: next(dns_responses),
        ),
        mock.patch("socket.socket") as mock_sock_cls,
    ):
      with self.assertRaisesRegex(ValueError, "non-public IP"):
        r2egym_to_harbor.fetch_oci_test_assets(
            "registry.example.com:8443/org/demo:abc"
        )
      mock_sock_cls.assert_not_called()

    # 3. Valid public resolution pins the numeric IP directly on TCP connect,
    # uses the actual URL port, preserves TLS SNI (server_hostname), and
    # ignores HTTPS_PROXY from the environment.
    seen_ports: list[int] = []
    connected_addrs: list[tuple[object, ...]] = []
    seen_sni: list[str | None] = []

    def pinned_getaddrinfo(host, port, **kwargs):
      del host, kwargs
      seen_ports.append(int(port))
      return [
          (
              socket.AF_INET,
              socket.SOCK_STREAM,
              6,
              "",
              ("93.184.216.34", int(port)),
          )
      ]

    fake_sock = mock.MagicMock()
    fake_sock.connect.side_effect = connected_addrs.append

    def fake_wrap_socket(self_ctx, sock, server_hostname=None, **kwargs):
      del self_ctx, sock, kwargs
      seen_sni.append(server_hostname)
      raise RuntimeError("tls_handshake_reached")

    with (
        mock.patch.dict(
            os.environ,
            {
                "HTTPS_PROXY": "http://127.0.0.1:8080",
                "https_proxy": "http://127.0.0.1:8080",
            },
        ),
        mock.patch("socket.getaddrinfo", side_effect=pinned_getaddrinfo),
        mock.patch("socket.socket", return_value=fake_sock),
        mock.patch.object(
            ssl.SSLContext,
            "wrap_socket",
            autospec=True,
            side_effect=fake_wrap_socket,
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, "tls_handshake_reached"):
        r2egym_to_harbor.fetch_oci_test_assets(
            "registry.example.com:8443/org/demo:abc"
        )

    self.assertEqual(seen_ports, [8443, 8443])
    self.assertEqual(connected_addrs, [("93.184.216.34", 8443)])
    self.assertEqual(seen_sni, ["registry.example.com"])

  def test_load_rows_rejects_symlink_escapes_and_split_cycles(self):
    outside_dir = self.tmp / "outside"
    outside_dir.mkdir()
    secret_arrow = outside_dir / "secret.arrow"
    secret_arrow.write_bytes(b"not real arrow")

    # 1. Symlinked shard in state.json escaping outside dataset directory.
    escape_shard_dir = self.tmp / "escape_shard"
    escape_shard_dir.mkdir()
    (escape_shard_dir / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": "linked.arrow"}]}),
        encoding="utf-8",
    )
    (escape_shard_dir / "linked.arrow").symlink_to(secret_arrow)
    with self.assertRaisesRegex(ValueError, "outside dataset directory"):
      r2egym_to_harbor.load_rows(escape_shard_dir)

    # 2. Symlinked split in dataset_dict.json escaping outside root directory.
    escape_split_dir = self.tmp / "escape_split"
    escape_split_dir.mkdir()
    (escape_split_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["train"]}), encoding="utf-8"
    )
    (escape_split_dir / "train").symlink_to(outside_dir)
    with self.assertRaisesRegex(ValueError, "outside dataset directory"):
      r2egym_to_harbor.load_rows(escape_split_dir)

    # 3. Symlinked shard matched by *.arrow glob escaping outside directory.
    glob_escape_dir = self.tmp / "glob_escape"
    glob_escape_dir.mkdir()
    (glob_escape_dir / "data-00000.arrow").symlink_to(secret_arrow)
    with self.assertRaisesRegex(ValueError, "outside dataset directory"):
      r2egym_to_harbor.load_rows(glob_escape_dir)

    # 4. Symlink cycle in dataset_dict.json pointing back to ancestor dir.
    cycle_dir = self.tmp / "cycle_ds"
    cycle_dir.mkdir()
    (cycle_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["train"]}), encoding="utf-8"
    )
    (cycle_dir / "train").symlink_to(cycle_dir)
    with self.assertRaisesRegex(ValueError, "Cycle"):
      r2egym_to_harbor.load_rows(cycle_dir)

    # 5. Symlinked top-level dataset path pointing to a valid dir still works.
    valid_dir = self.tmp / "real_valid_ds"
    (valid_dir / "train").mkdir(parents=True)
    (valid_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["train"]}), encoding="utf-8"
    )
    (valid_dir / "train" / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": "data-00000.arrow"}]}),
        encoding="utf-8",
    )
    (valid_dir / "train" / "data-00000.arrow").write_bytes(b"")
    top_link = self.tmp / "top_level_link"
    top_link.symlink_to(valid_dir)
    sample = _make_sample_row()
    with mock.patch.object(
        r2egym_to_harbor,
        "_load_arrow_file",
        autospec=True,
        return_value=[sample],
    ):
      loaded = r2egym_to_harbor.load_rows(top_link)
    self.assertEqual(len(loaded), 1)

  def test_load_rows_rejects_missing_paths_and_non_directory_splits(self):
    # 1. Missing top-level path without extension raises FileNotFoundError.
    with self.assertRaises(FileNotFoundError):
      r2egym_to_harbor.load_rows(self.tmp / "does_not_exist")

    # 2. dataset_dict.json listing a regular JSON file must not load it as rows.
    file_split_dir = self.tmp / "file_split_ds"
    file_split_dir.mkdir()
    (file_split_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["dataset_dict.json"]}), encoding="utf-8"
    )
    with self.assertRaisesRegex(ValueError, "is not a directory"):
      r2egym_to_harbor.load_rows(file_split_dir)

    state_split_dir = self.tmp / "state_split_ds"
    state_split_dir.mkdir()
    (state_split_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["state.json"]}), encoding="utf-8"
    )
    (state_split_dir / "state.json").write_text(
        json.dumps({"_data_files": []}), encoding="utf-8"
    )
    with self.assertRaisesRegex(ValueError, "is not a directory"):
      r2egym_to_harbor.load_rows(state_split_dir)

    # 3. dataset_dict.json listing a missing split raises ValueError, not
    # a misleading "Unsupported input file extension ''" error.
    missing_split_dir = self.tmp / "missing_split_ds"
    missing_split_dir.mkdir()
    (missing_split_dir / "dataset_dict.json").write_text(
        json.dumps({"splits": ["missing_split"]}), encoding="utf-8"
    )
    with self.assertRaisesRegex(ValueError, "is not a directory"):
      r2egym_to_harbor.load_rows(missing_split_dir)

  def test_convert_dataset_validates_limit_and_task_ids_edge_cases(self):
    row_a = _make_sample_row()
    row_b = {**_make_sample_row(), "commit_hash": "6" * 40}
    id_a = r2egym_to_harbor.task_instance_id(row_a)
    id_b = r2egym_to_harbor.task_instance_id(row_b)
    opts = r2egym_to_harbor.ConversionOptions(fetch_from_registry=False)

    # 1. Non-positive limit rejected directly in convert_dataset.
    for bad_limit in (0, -1):
      with self.subTest(limit=bad_limit):
        with self.assertRaisesRegex(ValueError, "limit must be positive"):
          r2egym_to_harbor.convert_dataset(
              [row_a], self.tmp / "bad_limit", options=opts, limit=bad_limit
          )

    # 2. Bare str / bytes task_ids rejected instead of iterating characters.
    for bad_task_ids in (id_a, id_a.encode("utf-8")):
      with self.subTest(task_ids=bad_task_ids):
        with self.assertRaises(TypeError):
          r2egym_to_harbor.convert_dataset(
              [row_a],
              self.tmp / "bad_task_ids",
              options=opts,
              task_ids=bad_task_ids,  # type: ignore[arg-type]
          )

    # 3. Missing task IDs still fail when limit is set but never reached.
    with self.assertRaisesRegex(ValueError, "not found in input"):
      r2egym_to_harbor.convert_dataset(
          [row_a],
          self.tmp / "missing_with_limit_1",
          options=opts,
          limit=1,
          task_ids=["demo_repo__missing"],
      )
    with self.assertRaisesRegex(ValueError, "not found in input"):
      r2egym_to_harbor.convert_dataset(
          [row_a],
          self.tmp / "missing_with_limit_2",
          options=opts,
          limit=2,
          task_ids=[id_a, "demo_repo__missing"],
      )

    # 4. Reaching limit stops immediately without inspecting subsequent rows
    # (even malformed ones) and skips missing-ID check for unreached IDs.
    malformed_row = {"not_a_valid_row": True}
    out_dir = self.tmp / "stop_at_limit"
    written = r2egym_to_harbor.convert_dataset(
        [row_a, malformed_row, row_b],
        out_dir,
        options=opts,
        limit=1,
        task_ids=[id_a, id_b],
    )
    self.assertEqual([p.name for p in written], [id_a])

    # 5. Duplicate task IDs fail loudly even with overwrite=True, preventing
    # silent same-run overwrites and limit double-counting.
    overwrite_opts = r2egym_to_harbor.ConversionOptions(
        fetch_from_registry=False, overwrite=True
    )
    with self.assertRaisesRegex(ValueError, "Duplicate task ID"):
      r2egym_to_harbor.convert_dataset(
          [row_a, row_a],
          self.tmp / "dup_overwrite",
          options=overwrite_opts,
      )
    with self.assertRaisesRegex(ValueError, "Duplicate task ID"):
      r2egym_to_harbor.convert_dataset(
          [row_a, row_a, row_b],
          self.tmp / "dup_with_limit",
          options=overwrite_opts,
          limit=2,
          task_ids=[id_a, id_b],
      )

  def test_load_rows_supports_json_jsonl_unicode_arrow_and_parquet_formats(
      self,
  ):
    # 1. .json single object, list of objects, and unsupported root.
    obj_json = self.tmp / "single.json"
    obj_json.write_text(
        json.dumps({"repo_name": "numpy", "commit_hash": "a" * 40}),
        encoding="utf-8",
    )
    self.assertEqual(
        list(r2egym_to_harbor.load_rows(obj_json)),
        [{"repo_name": "numpy", "commit_hash": "a" * 40}],
    )

    list_json = self.tmp / "many.json"
    list_json.write_text(
        json.dumps([
            {"repo_name": "numpy", "commit_hash": "a" * 40},
            {"repo_name": "pandas", "commit_hash": "b" * 40},
        ]),
        encoding="utf-8",
    )
    self.assertEqual(len(r2egym_to_harbor.load_rows(list_json)), 2)

    bad_json = self.tmp / "scalar.json"
    bad_json.write_text(json.dumps("not_object_or_list"), encoding="utf-8")
    with self.assertRaisesRegex(ValueError, "Unsupported JSON root"):
      r2egym_to_harbor.load_rows(bad_json)

    # 2. .jsonl containing unescaped U+2028 / U+2029 inside JSON strings must
    # not be fractured by str.splitlines(), and errors include line numbers.
    unicode_jsonl = self.tmp / "unicode_sep.jsonl"
    row_with_sep = {
        "repo_name": "demo",
        "problem_statement": "line1\u2028line2\u2029line3",
    }
    unicode_jsonl.write_text(
        json.dumps(row_with_sep, ensure_ascii=False) + "\n\n",
        encoding="utf-8",
    )
    loaded_jsonl = r2egym_to_harbor.load_rows(unicode_jsonl)
    self.assertEqual(list(loaded_jsonl), [row_with_sep])

    bad_jsonl = self.tmp / "bad_line2.jsonl"
    bad_jsonl.write_text(
        json.dumps({"repo_name": "ok"}) + "\n{bad json\n",
        encoding="utf-8",
    )
    with self.assertRaisesRegex(ValueError, r"bad_line2\.jsonl:2"):
      r2egym_to_harbor.load_rows(bad_jsonl)

    # 3. Non-regular shard entries in state.json and *.arrow/ dirs rejected.
    dir_state = self.tmp / "dir_in_state"
    (dir_state / "subdir.arrow").mkdir(parents=True)
    (dir_state / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": "subdir.arrow"}]}),
        encoding="utf-8",
    )
    with self.assertRaisesRegex(ValueError, "not a regular file"):
      r2egym_to_harbor.load_rows(dir_state)

    dir_arrow_glob = self.tmp / "dir_arrow_glob"
    (dir_arrow_glob / "nested.arrow").mkdir(parents=True)
    with self.assertRaisesRegex(ValueError, "not a regular file"):
      r2egym_to_harbor.load_rows(dir_arrow_glob)

    # 4. Real PyArrow coverage (asserted present under Blaze TEST_SRCDIR).
    if "TEST_SRCDIR" in os.environ:
      self.assertIsNotNone(importlib.util.find_spec("pyarrow"))
    if importlib.util.find_spec("pyarrow") is None:
      return

    import pyarrow as pa  # pylint: disable=g-import-not-at-top
    import pyarrow.ipc as pa_ipc  # pylint: disable=g-import-not-at-top
    import pyarrow.parquet as pq  # pylint: disable=g-import-not-at-top

    row1 = {"repo_name": "pillow", "commit_hash": "1" * 12}
    row2 = {"repo_name": "tornado", "commit_hash": "2" * 12}
    table1 = pa.Table.from_pylist([row1])
    table2 = pa.Table.from_pylist([row2])

    # 4a. Standalone .arrow file (IPC stream format).
    stream_arrow = self.tmp / "standalone_stream.arrow"
    with pa.OSFile(str(stream_arrow), "wb") as sink:
      with pa_ipc.new_stream(sink, table1.schema) as writer:
        writer.write_table(table1)
    self.assertEqual(list(r2egym_to_harbor.load_rows(stream_arrow)), [row1])

    # 4b. Standalone .arrow file in IPC file format (open_file fallback).
    file_arrow = self.tmp / "standalone_file.arrow"
    with pa.OSFile(str(file_arrow), "wb") as sink:
      with pa_ipc.new_file(sink, table2.schema) as writer:
        writer.write_table(table2)
    self.assertEqual(list(r2egym_to_harbor.load_rows(file_arrow)), [row2])

    # 4c. *.arrow directory glob happy path (no state.json).
    arrow_glob_dir = self.tmp / "arrow_glob_happy"
    arrow_glob_dir.mkdir()
    for name, tbl in (("shard-0.arrow", table1), ("shard-1.arrow", table2)):
      with pa.OSFile(str(arrow_glob_dir / name), "wb") as sink:
        with pa_ipc.new_stream(sink, tbl.schema) as writer:
          writer.write_table(tbl)
    self.assertEqual(
        list(r2egym_to_harbor.load_rows(arrow_glob_dir)), [row1, row2]
    )

    # 4d. Standalone .parquet file and *.parquet shard directory happy path.
    single_parquet = self.tmp / "single.parquet"
    pq.write_table(table1, single_parquet)
    self.assertEqual(list(r2egym_to_harbor.load_rows(single_parquet)), [row1])

    parquet_dir = self.tmp / "parquet_shards"
    parquet_dir.mkdir()
    pq.write_table(table1, parquet_dir / "part-0.parquet")
    pq.write_table(table2, parquet_dir / "part-1.parquet")
    self.assertEqual(
        list(r2egym_to_harbor.load_rows(parquet_dir)), [row1, row2]
    )

    # 4e. *.parquet/ subdirectory containing an escaping symlink is rejected.
    outside_parquet = self.tmp / "outside_secret.parquet"
    pq.write_table(table1, outside_parquet)
    parquet_dir_attack = self.tmp / "parquet_dir_attack"
    evil_parquet_subdir = parquet_dir_attack / "evil.parquet"
    evil_parquet_subdir.mkdir(parents=True)
    (evil_parquet_subdir / "leak.parquet").symlink_to(outside_parquet)
    with self.assertRaisesRegex(ValueError, "not a regular file"):
      r2egym_to_harbor.load_rows(parquet_dir_attack)


if __name__ == "__main__":
  unittest.main()
