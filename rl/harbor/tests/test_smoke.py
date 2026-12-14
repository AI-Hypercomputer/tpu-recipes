"""Smoke tests for the harbor_env package."""

import ast
import builtins
from collections.abc import Sequence
import fnmatch
import importlib.util
import os
import pathlib
import symtable
import sys
import tempfile
import tomllib
from typing import Any
import unittest

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

import harbor_env  # pylint: disable=g-import-not-at-top


def _is_pytest_ignored(
    working_dir: str, collection_path: str, ignore_globs: Sequence[str]
) -> bool:
  """Mirrors _pytest.main.pytest_ignore_collect --ignore-glob evaluation."""
  expanded_globs = [
      os.path.normpath(os.path.join(working_dir, glob_pattern))
      for glob_pattern in ignore_globs
  ]
  return any(
      fnmatch.fnmatch(collection_path, expanded_glob)
      for expanded_glob in expanded_globs
  )


# Scans every .py file for undefined global names.


def _find_nested_google_directories(env_root: str) -> list[str]:
  """Returns relative paths of `google/` dirs outside top-level `google/`."""
  norm_env_root = os.path.normpath(env_root)
  nested_google_dirs: list[str] = []
  for root, dirnames, _ in os.walk(env_root):
    if os.path.normpath(root) == norm_env_root:
      dirnames[:] = [d for d in dirnames if d != "google"]
      continue
    for dirname in dirnames:
      if dirname == "google":
        candidate = os.path.normpath(os.path.join(root, dirname))
        nested_google_dirs.append(os.path.relpath(candidate, env_root))
  return sorted(nested_google_dirs)


def _find_undefined_globals(env_root: str) -> list[str]:
  """Names a function reads as globals that the module never defines.

  Such a name raises NameError only when that line runs, which unit tests may
  never reach (e.g. TPU-only code); pylint's undefined-variable, without pylint.

  Args:
    env_root: The `environments/` directory.

  Returns:
    `path:line: function uses undefined name` entries.
  """
  found = []
  for path in sorted(pathlib.Path(env_root, "harbor_env").rglob("*.py")):
    top = symtable.symtable(path.read_text(encoding="utf-8"), str(path), "exec")
    defined = {
        s.get_name()
        for s in top.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }

    def walk(table, path=path, defined=defined):
      for child in table.get_children():
        for sym in child.get_symbols():
          name = sym.get_name()
          if (
              sym.is_referenced()
              and sym.is_global()
              and not sym.is_declared_global()
              and name not in defined
              and not hasattr(builtins, name)
              and name not in ("__file__", "__name__", "__doc__", "__spec__")
          ):
            found.append(
                f"{path}:{child.get_lineno()}: {child.get_name()} uses"
                f" undefined name {name!r}"
            )
        walk(child)

    walk(top)
  return found


class TrellisEnvSmokeTest(unittest.TestCase):
  """Smoke tests for package metadata and 1P/3P pytest ignore globs."""

  def _load_pyproject(self) -> dict[str, Any]:
    pyproject_path = os.path.join(_ENV_ROOT, "pyproject.toml")
    with open(pyproject_path, "rb") as pyproject_file:
      return tomllib.load(pyproject_file)

  def test_package_version(self) -> None:
    pyproject_version = self._load_pyproject()["project"]["version"]
    self.assertTrue(pyproject_version)
    self.assertEqual(harbor_env.__version__, pyproject_version)

  def test_pyproject_pytest_ignore_globs(self) -> None:
    """Verifies pyproject.toml --ignore-glob excludes all 1P google/ paths."""
    pyproject_config = self._load_pyproject()
    addopts = pyproject_config["tool"]["pytest"]["ini_options"]["addopts"]
    ignore_globs = [
        opt.removeprefix("--ignore-glob=")
        for opt in addopts
        if opt.startswith("--ignore-glob=")
    ]

    for working_dir in ("/repo/environments", "/repo"):
      for internal_path in (
          "/repo/environments/google",
          "/repo/environments/google/test_1p.py",
          "/repo/environments/google/internal/test_1p.py",
      ):
        with self.subTest(working_dir=working_dir, path=internal_path):
          self.assertTrue(
              _is_pytest_ignored(working_dir, internal_path, ignore_globs)
          )

      for public_path in (
          "/repo/environments/tests/test_smoke.py",
          "/repo/environments/harbor_env/models/gemini.py",
          "/repo/environments/tests/test_google_style.py",
      ):
        with self.subTest(working_dir=working_dir, path=public_path):
          self.assertFalse(
              _is_pytest_ignored(working_dir, public_path, ignore_globs)
          )

  def test_no_undefined_global_names(self) -> None:
    """Every global a function reads is defined in its module."""
    env_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    self.assertEqual(_find_undefined_globals(env_root), [])

  def test_no_nested_google_directories(self) -> None:
    """Enforces that 1P bindings live only under top-level environments/google."""
    if "TEST_SRCDIR" in os.environ:
      self.assertTrue(os.path.isdir(os.path.join(_ENV_ROOT, "google")))
    self.assertEqual(_find_nested_google_directories(_ENV_ROOT), [])

    with tempfile.TemporaryDirectory() as tmp_dir:
      os.makedirs(os.path.join(tmp_dir, "google", "internal", "google"))
      os.makedirs(os.path.join(tmp_dir, "scripts", "google"))
      os.makedirs(os.path.join(tmp_dir, "harbor_env", "models", "google"))
      os.makedirs(os.path.join(tmp_dir, "tests", "google"))
      self.assertEqual(
          _find_nested_google_directories(tmp_dir),
          [
              os.path.join("harbor_env", "models", "google"),
              os.path.join("scripts", "google"),
              os.path.join("tests", "google"),
          ],
      )

if __name__ == "__main__":
  unittest.main()
