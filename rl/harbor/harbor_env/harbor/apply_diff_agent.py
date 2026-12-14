r"""Harbor agent that applies a saved diff, to re-grade work with stock Harbor.

`HarborSandboxEnv(save_final_diff=True)` saves each episode's changes to the
task's git repo. `ApplyDiffAgent` replays them in a fresh sandbox under stock
`harbor run`, so Harbor's own trial loop and verifier grade the same work, and
the two rewards can be compared (grading equivalence).

The agent reads `<diff_dir>/<task>.json`, an object with `repo` (repo root in
the sandbox), `base` (the commit the episode started from) and `diff`
(`git diff --binary` output, possibly empty). It checks that the repo is at
`base`, applies the diff with `git apply` and stops. Any mismatch raises, so
the trial fails instead of being graded on the wrong tree.

Example:

  harbor run -p TASKS -a harbor_env.harbor.apply_diff_agent:ApplyDiffAgent \
    --ak diff_dir=gs://BUCKET/regrade/RUN ...

`diff_dir` is a local directory or an fsspec URL (`gs://` needs `gcsfs`).
"""

from __future__ import annotations

import json
import pathlib
import shlex
import tempfile
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

_SANDBOX_DIFF = "/tmp/trellis_saved.diff"
_GIT = "git -c safe.directory='*'"


def read_saved_diff(diff_dir: str, task_name: str) -> dict[str, Any]:
  """Reads `<diff_dir>/<task_name>.json` (see the module docstring)."""
  path = f"{diff_dir.rstrip('/')}/{task_name}.json"
  if "://" in diff_dir:
    import fsspec  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    with fsspec.open(path, "r") as f:
      data = json.load(f)
  else:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
  for key in ("repo", "base", "diff"):
    if not isinstance(data.get(key), str):
      raise ValueError(f"{path}: {key!r} must be a string")
  return data


class ApplyDiffAgent(BaseAgent):
  """Applies a saved diff to the task's repo, then stops."""

  def __init__(self, logs_dir: pathlib.Path, *args: Any, **kwargs: Any):
    diff_dir = kwargs.pop("diff_dir", None)
    if not diff_dir:
      raise ValueError("ApplyDiffAgent needs --ak diff_dir=DIR_OR_URL")
    self._diff_dir = str(diff_dir)
    super().__init__(logs_dir, *args, **kwargs)

  @staticmethod
  def name() -> str:
    return "apply-diff"

  def version(self) -> str:
    return "1.0.0"

  async def setup(self, environment: BaseEnvironment) -> None:
    del environment  # Nothing to install.

  async def run(
      self,
      instruction: str,
      environment: BaseEnvironment,
      context: AgentContext,
  ) -> None:
    del instruction, context  # The work is replayed, not redone.
    saved = read_saved_diff(self._diff_dir, environment.environment_name)
    repo, base, diff = saved["repo"], saved["base"], saved["diff"]
    head = await environment.exec(
        f"{_GIT} -C {shlex.quote(repo)} rev-parse HEAD", user="root"
    )
    if head.return_code != 0 or (head.stdout or "").strip() != base:
      raise RuntimeError(
          f"{repo} is at {(head.stdout or '').strip() or head.stderr!r},"
          f" not the saved base {base}"
      )
    if not diff:
      self.logger.info("Saved diff is empty; nothing to apply")
      return
    with tempfile.TemporaryDirectory() as tmp:
      local = pathlib.Path(tmp) / "saved.diff"
      local.write_text(diff, encoding="utf-8")
      await environment.upload_file(local, _SANDBOX_DIFF)
    result = await environment.exec(
        f"{_GIT} -C {shlex.quote(repo)} apply --binary --whitespace=nowarn"
        f" {_SANDBOX_DIFF} && rm -f {_SANDBOX_DIFF}",
        user="root",
    )
    if result.return_code != 0:
      raise RuntimeError(
          f"git apply failed ({result.return_code}): {result.stderr or ''}"
          f" {result.stdout or ''}".strip()
      )
