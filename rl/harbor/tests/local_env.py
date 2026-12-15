"""A Harbor environment that runs commands on this machine, for harness tests.

Stock harness code (e.g. Terminus-2's TmuxSession) only talks to the sandbox
through `BaseEnvironment.exec` and file transfers, so tests can run it against
the host. tmux gets a private socket directory and bash an empty HOME, so runs
do not touch the user's tmux server and see the same shell prompt.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import re
import shutil
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.environments.base import ExecResult
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

# Caller variables that would leak into the test's tmux and shells: TMUX would
# make tmux use (and `tmux kill-server` kill) the caller's own tmux server, and
# prompt hooks would make the screen differ between runs.
_DROPPED_ENV = frozenset(
    {"TMUX", "TMUX_PANE", "PROMPT_COMMAND", "PS1", "BASH_ENV", "ENV"}
)
_PROMPT_WAIT_SEC = 10.0


class LocalEnvironment(BaseEnvironment):
  """Runs commands on this machine in `workdir` (the user is ignored).

  tmux, its config and the shell's home live under `state_dir`, and the login
  shell's prompt is a fixed `$ `, so the screen is the same on every run.
  """

  def __init__(self, workdir: pathlib.Path, state_dir: pathlib.Path, **kwargs):
    self._workdir = workdir
    self._env = {
        "TMUX_TMPDIR": str(state_dir / "tmux"),
        "HOME": str(state_dir / "home"),
        "XDG_CONFIG_HOME": str(state_dir / "xdg"),
    }
    for d in self._env.values():
      pathlib.Path(d).mkdir(parents=True, exist_ok=True)
    # Runs after /etc/profile for `bash --login`, replacing distro prompts.
    (state_dir / "home" / ".bash_profile").write_text(
        "unset PROMPT_COMMAND\nPS1='$ '\n"
    )
    super().__init__(**kwargs)

  @classmethod
  def create(
      cls, workdir: pathlib.Path, state_dir: pathlib.Path
  ) -> LocalEnvironment:
    """Builds one with a fresh trial directory under `state_dir`."""
    trial_paths = TrialPaths(state_dir / "trial")
    trial_paths.mkdir()
    return cls(
        workdir,
        state_dir,
        environment_dir=workdir,
        environment_name="local",
        session_id=f"local__{state_dir.name}",
        trial_paths=trial_paths,
        task_env_config=EnvironmentConfig(),
    )

  @staticmethod
  def type() -> str:
    return "local-test"

  def _validate_definition(self) -> None:
    pass

  async def start(self, force_build: bool) -> None:
    del force_build

  async def stop(self, delete: bool) -> None:
    del delete
    await self.exec("tmux kill-server")

  async def exec(
      self,
      command: str,
      cwd: str | None = None,
      env: dict[str, str] | None = None,
      timeout_sec: int | None = None,
      user: str | int | None = None,
  ) -> ExecResult:
    del user
    base = {k: v for k, v in os.environ.items() if k not in _DROPPED_ENV}
    proc = await asyncio.create_subprocess_exec(
        "bash",
        "-c",
        command,
        cwd=cwd or self._workdir,
        env={**base, **self._env, **(env or {})},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await asyncio.wait_for(proc.communicate(), timeout_sec)
    result = ExecResult(
        stdout=out.decode(), stderr=err.decode(), return_code=proc.returncode
    )
    session = re.search(r"tmux new-session .*?-s (\S+)", command)
    if session and result.return_code == 0:
      # The login shell starts asynchronously; wait for its prompt so the first
      # screen capture and keystrokes never race it.
      await self._wait_for_prompt(session.group(1))
    return result

  async def _wait_for_prompt(self, session: str) -> None:
    deadline = asyncio.get_running_loop().time() + _PROMPT_WAIT_SEC
    while asyncio.get_running_loop().time() < deadline:
      screen = await self.exec(f"tmux capture-pane -p -t {session}")
      if screen.stdout.rstrip().endswith("$"):
        return
      await asyncio.sleep(0.05)
    raise TimeoutError(f"no shell prompt in tmux session {session}")

  async def upload_file(self, source_path: Any, target_path: Any) -> None:
    shutil.copy(source_path, target_path)

  async def upload_dir(self, source_dir: Any, target_dir: Any) -> None:
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

  async def download_file(self, source_path: Any, target_path: Any) -> None:
    shutil.copy(source_path, target_path)

  async def download_dir(self, source_dir: Any, target_dir: Any) -> None:
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
