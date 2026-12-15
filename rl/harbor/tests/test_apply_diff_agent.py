"""Grading-equivalence round trip: save a diff, replay it with ApplyDiffAgent.

Runs real `git` and shell: `final_diff_command` on a repo the "agent"
changed, then `ApplyDiffAgent` on a fresh clone at the same base, and checks
the trees match.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import pathlib
import shutil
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
from harbor.environments.base import ExecResult
from harbor_env.harbor import apply_diff_agent
from harbor_env.harbor import sandbox_env

# pylint: enable=g-import-not-at-top


def _git(repo: pathlib.Path, *args: str) -> str:
  return subprocess.run(
      ["git", "-C", str(repo), *args],
      check=True,
      capture_output=True,
      text=True,
  ).stdout


def _tree(repo: pathlib.Path) -> dict[str, bytes]:
  """Every file outside .git, by relative path."""
  return {
      str(p.relative_to(repo)): p.read_bytes()
      for p in sorted(repo.rglob("*"))
      if p.is_file() and ".git" not in p.relative_to(repo).parts
  }


class _ShellEnvironment:
  """Runs `exec` with the local shell; `upload_file` copies the file."""

  def __init__(self, name: str):
    self.environment_name = name

  async def exec(self, command: str, user=None, **kwargs) -> ExecResult:
    del user, kwargs
    proc = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, check=False
    )
    return ExecResult(
        return_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr
    )

  async def upload_file(self, source_path, target_path: str) -> None:
    shutil.copyfile(source_path, target_path)


@unittest.skipIf(shutil.which("git") is None, "needs git")
class FinalDiffRoundTripTest(unittest.TestCase):
  """final_diff_command and ApplyDiffAgent on real git repos."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.origin = self.tmp / "origin"
    self.origin.mkdir()
    _git(self.origin, "init", "-q")
    _git(self.origin, "config", "user.email", "t@example.com")
    _git(self.origin, "config", "user.name", "t")
    (self.origin / "a.py").write_text("x = 1\n")
    (self.origin / "gone.py").write_text("y = 2\n")
    (self.origin / ".gitignore").write_text("*.log\n")
    _git(self.origin, "add", "-A")
    _git(self.origin, "commit", "-qm", "base")
    self.base = _git(self.origin, "rev-parse", "HEAD").strip()

  def _clone(self, name: str) -> pathlib.Path:
    path = self.tmp / name
    _git(self.tmp, "clone", "-q", str(self.origin), str(path))
    return path

  def _start(self, repo: pathlib.Path) -> str:
    """Runs repo_base_command in `repo`; returns the starting tree id."""
    lines = subprocess.run(
        ["sh", "-c", sandbox_env.repo_base_command()],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    self.assertEqual(lines[:2], [str(repo.resolve()), self.base])
    return lines[2]

  def _save_diff(self, repo: pathlib.Path, tree: str) -> str:
    out = self.tmp / "final.diff"
    subprocess.run(
        ["sh", "-c", sandbox_env.final_diff_command(str(repo), tree, str(out))],
        check=True,
    )
    return out.read_text()

  def _replay(self, repo: pathlib.Path, diff: str, base: str | None = None):
    """Applies `diff` to `repo` with ApplyDiffAgent."""
    diff_dir = self.tmp / "diffs"
    diff_dir.mkdir(exist_ok=True)
    (diff_dir / "task-a.json").write_text(
        json.dumps({"repo": str(repo), "base": base or self.base, "diff": diff})
    )
    agent = apply_diff_agent.ApplyDiffAgent(
        self.tmp / "logs", diff_dir=str(diff_dir)
    )
    asyncio.run(agent.run("", _ShellEnvironment("task-a"), None))

  def test_replayed_tree_matches_the_agents(self):
    """Changed, deleted, new and binary files replay exactly."""
    work = self._clone("work")
    tree = self._start(work)
    (work / "a.py").write_text("x = 3\n")  # modified
    (work / "gone.py").unlink()  # deleted
    (work / "new").mkdir()
    (work / "new" / "b.py").write_text("z = 4\n")  # untracked
    (work / "blob.bin").write_bytes(bytes(range(256)))  # binary
    (work / "run.log").write_text("ignored\n")  # .gitignore'd
    _git(work, "add", "a.py")  # staged and unstaged changes alike
    status_before = _git(work, "status", "--porcelain")

    diff = self._save_diff(work, tree)

    self.assertEqual(_git(work, "status", "--porcelain"), status_before)
    fresh = self._clone("fresh")
    self._replay(fresh, diff)
    expected = _tree(work)
    del expected["run.log"]
    self.assertEqual(_tree(fresh), expected)

  def test_untracked_files_the_image_ships_are_not_in_the_diff(self):
    """Files outside git at reset (e.g. build output) are in both sandboxes."""
    work, fresh = self._clone("work"), self._clone("fresh")
    for repo in (work, fresh):
      (repo / "build").mkdir()
      (repo / "build" / "a.py").write_text("x = 1\n")
    tree = self._start(work)
    (work / "a.py").write_text("x = 5\n")
    (work / "build" / "a.py").write_text("x = 6\n")  # agent edits it too
    diff = self._save_diff(work, tree)
    self.assertNotIn("new file mode", diff)
    self._replay(fresh, diff)
    self.assertEqual(_tree(fresh), _tree(work))

  def test_empty_diff_changes_nothing(self):
    """An untouched repo saves an empty diff, which applies as a no-op."""
    work = self._clone("work")
    diff = self._save_diff(work, self._start(work))
    self.assertEqual(diff, "")
    fresh = self._clone("fresh")
    self._replay(fresh, diff)
    self.assertEqual(_tree(fresh), _tree(work))

  def test_wrong_base_or_bad_diff_raises(self):
    """A different base commit or an unapplyable diff fails the trial."""
    fresh = self._clone("fresh")
    with self.assertRaisesRegex(RuntimeError, "not the saved base"):
      self._replay(fresh, "", base="0" * 40)
    with self.assertRaisesRegex(RuntimeError, "git apply failed"):
      self._replay(
          fresh,
          "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
          "@@ -1 +1 @@\n-nope\n+x = 9\n",
      )

  def test_missing_diff_dir_is_rejected(self):
    """diff_dir is required."""
    with self.assertRaisesRegex(ValueError, "diff_dir"):
      apply_diff_agent.ApplyDiffAgent(self.tmp / "logs")


if __name__ == "__main__":
  unittest.main()
