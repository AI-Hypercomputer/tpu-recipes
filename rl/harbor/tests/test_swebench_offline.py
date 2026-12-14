"""Tests for harbor_env.harbor.swebench_offline."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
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
from harbor_env.harbor import swebench_offline

# pylint: enable=g-import-not-at-top

# The shape of Harbor's SWE-bench tests/test.sh around the grader.
_TEST_SH = """#!/bin/bash
cd /testbed
cat > parser.py <<EOF
# /// script
# dependencies = ["swebench==4.0.3"]
# ///
import json
from swebench.harness.test_spec.test_spec import make_test_spec
with open("/tests/config.json", "r") as file:
    datum = json.load(file)

test_spec   = make_test_spec(datum)
print(test_spec.instance_id, "$HOME")
EOF
uv run parser.py
"""


class SwebenchOfflineTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def _task(self, name: str, test_sh: str = _TEST_SH) -> pathlib.Path:
    task = self.root / name
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "tests" / "test.sh").write_text(test_sh)
    return task

  def test_patches_once_before_make_test_spec(self):
    task = self._task("django__django-1")
    self.assertTrue(swebench_offline.patch_task(task))
    text = (task / "tests" / "test.sh").read_text()
    stub = "_swe_py.get_requirements = lambda instance: ''"
    self.assertLess(text.index(stub), text.index("make_test_spec(datum)"))
    self.assertFalse(swebench_offline.patch_task(task))  # Idempotent.
    self.assertEqual((task / "tests" / "test.sh").read_text(), text)

  def test_patched_heredoc_renders_valid_python(self):
    """test.sh still parses; its unquoted heredoc yields compilable Python."""
    task = self._task("t")
    swebench_offline.patch_task(task)
    test_sh = (task / "tests" / "test.sh").read_text()
    check = subprocess.run(
        ["bash", "-n"], input=test_sh, text=True, check=False
    )
    self.assertEqual(check.returncode, 0)
    heredoc = test_sh.split("<<EOF\n", 1)[1].split("\nEOF\n", 1)[0]
    rendered = subprocess.run(
        ["bash", "-c", f"cat <<EOF\n{heredoc}\nEOF"],
        capture_output=True,
        text=True,
        check=True,
        env={"HOME": "/h", "PATH": "/usr/bin:/bin"},
    ).stdout
    compile(rendered, "parser.py", "exec")
    self.assertIn(
        "_swe_py.get_environment_yml = lambda instance, env_name: ''", rendered
    )

  def test_rejects_unexpected_grader(self):
    task = self._task("other", "#!/bin/bash\npytest\n")
    with self.assertRaisesRegex(ValueError, "make_test_spec"):
      swebench_offline.patch_task(task)

  def test_cli_patches_a_dataset_dir(self):
    for name in ("a", "b"):
      self._task(name)
    self.assertEqual(swebench_offline.main([str(self.root)]), 0)
    for name in ("a", "b"):
      self.assertIn(
          "grade offline", (self.root / name / "tests" / "test.sh").read_text()
      )


if __name__ == "__main__":
  unittest.main()
