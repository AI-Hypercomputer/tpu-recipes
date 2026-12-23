"""`AsyncEnv` over one Harbor task: sandbox setup, agent turns, grading.

`HarborSandboxEnv` runs a Harbor task the way a single-step `harbor run` trial
does (start the task environment, let the agent work, upload `tests/` and run
Harbor's own `Verifier`), but driven one model turn at a time by a trainer or
eval runner through a `Harness`. It reuses Harbor's `Task`,
`EnvironmentFactory` and `Verifier`, so any Harbor environment backend works
(`AgentSandboxEnvironment` for GKE warm pools by default).

On top of stock Harbor it hardens the sandbox for training:

- `/tests` and `/solution` are removed at reset. Harbor uploads tests only at
  grading time, but prebuilt task images may contain them.
- `/logs/verifier` is `0700 root:root` while the agent works. Before grading,
  the harness is closed, then `/logs/verifier` and `/tests` are emptied and
  `/logs/verifier` is given only to the grader (mode 700), so a planted
  `reward.json` (which Harbor reads before `reward.txt`) cannot score.
  As in Harbor's trials, processes the agent started keep running while the
  tests run (tests may check a service the agent started);
  `stop_agent_processes=True` kills them before grading.
- The task's network policy is passed to the backend, which rejects
  restricted tasks it cannot enforce (as in `harbor run`).

Limits of shared-mode grading: the tests run in the agent's container, so an
agent that runs as root (SWE-bench sets no `[agent] user`) can still have
changed system tools the grader uses, and a process it left running can
still change files while the tests run. Grading in a clean container closes
that.

Git history beyond the task's base commit (which can reveal the reference fix)
is a property of the task image, so it is checked when a dataset is admitted
and fixed when its images are built, not at every reset.

A sandbox that stopped during the episode (the backend's `pod_end`, e.g.
`AgentSandboxEnvironment`) is graded only when the agent caused it: an
out-of-memory kill at the sandbox's own memory limit ends the episode with
reward 0 (`Fault.AGENT`); eviction, preemption, node loss, deletion or an
unknown end is an infrastructure fault and the result is invalid.

A missing or empty reward file counts as the agent's outcome (reward 0, e.g.
the agent broke the repo so `test.sh` never wrote one) on backends that raise
on exec and transfer failures (`raises_on_infra_errors`, e.g.
`AgentSandboxEnvironment`), so those are not mistaken for it. On other
backends it, and every other grading failure (including a verifier timeout),
is an infrastructure fault and the result is invalid. Backends that mount
log directories from the host are not supported.

The conversation (initial messages, each model reply and the observation that
followed) is kept in `<trial_dir>/agent/transcript.json`, rewritten after
every turn.

Scope: single-step tasks in Harbor's shared verifier mode on Linux (SWE-bench
style and single-container Terminal-Bench tasks). Separate verifier
environments, multi-step tasks and artifact collection are not supported yet.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import contextlib
import json
import logging
import pathlib
import shlex
import time
from typing import Any
import uuid

from harbor.environments.base import BaseEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import TaskOS
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_task_verifier_mode
from harbor.models.task.verifier_mode import VerifierEnvironmentMode
from harbor.models.trial.paths import EnvironmentPaths
from harbor.models.trial.paths import TrialPaths
from harbor.verifier import verifier as verifier_lib
from harbor_env.core import async_env

DEFAULT_ENVIRONMENT = (
    "harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment"
)

# Grading errors that record what the agent did: they score 0.
_AGENT_OUTCOMES = (
    verifier_lib.RewardFileNotFoundError,
    verifier_lib.RewardFileEmptyError,
)
_VERIFIER_RESULTS_FILE = "results.json"


# Kills every process in the sandbox except PID 1 and this shell's ancestors
# (the exec that runs it). POSIX sh only: no awk/ps in minimal images.
STOP_PROCESSES_COMMAND = "\n".join([
    'keep=" 1 "; p=$$',
    'while [ "$p" -gt 1 ]; do',
    '  keep="$keep$p "; next=1',
    "  while read -r key value _; do",
    '    [ "$key" = "PPid:" ] && next=$value',
    '  done < "/proc/$p/status"',
    "  p=$next",
    "done",
    "for d in /proc/[0-9]*; do",
    "  pid=${d#/proc/}",
    '  case "$keep" in *" $pid "*) continue;; esac',
    '  kill -KILL "$pid" 2>/dev/null || true',
    "done",
])


# `save_final_diff`: files kept in `<trial_dir>/agent/`.
FINAL_DIFF_FILE = "final.diff"
FINAL_DIFF_INFO_FILE = "final_diff.json"
_GIT = "git -c safe.directory='*'"


def _snapshot_index_lines(git: str) -> list[str]:
  """Lines staging the work tree into a temporary copy of the index."""
  return [
      'index="$(mktemp)"',
      "trap 'rm -f \"$index\"' EXIT",
      (
          f'cp "$({_GIT} rev-parse --git-path index)" "$index"'
          ' 2>/dev/null || rm -f "$index"'
      ),
      f'GIT_INDEX_FILE="$index" {git} add -A',
  ]


def repo_base_command() -> str:
  """Shell command printing the repo root, HEAD and the work tree's tree id.

  The tree id snapshots the starting work tree, untracked files included
  (`.gitignore`d ones are not), so files the task image ships outside git
  (e.g. build output) are not reported as the agent's. Only git objects are
  written; the index, refs and work tree are not changed. Fails outside a git
  repo.

  Returns:
    A POSIX shell command printing three lines.
  """
  return "\n".join([
      "set -eu",
      f'cd "$({_GIT} rev-parse --show-toplevel 2>/dev/null)"',
      *_snapshot_index_lines(_GIT),
      "pwd",
      f"{_GIT} rev-parse HEAD",
      f'GIT_INDEX_FILE="$index" {_GIT} write-tree',
  ])


def final_diff_command(repo: str, base_tree: str, out: str) -> str:
  """Shell command writing the repo's changes since `base_tree` to `out`.

  Untracked files are included (`.gitignore`d ones are not) and binary files
  are encoded (`--binary`), so `git apply` on a fresh copy of the starting
  work tree recreates the agent's. A copy of the index is used, so the repo
  is not changed.

  Args:
    repo: Repo root in the sandbox.
    base_tree: Tree id of the starting work tree (`repo_base_command`).
    out: File to write the diff to.

  Returns:
    A POSIX shell command.
  """
  git = f"{_GIT} -c core.quotepath=off"
  return "\n".join([
      "set -eu",
      f"cd -- {shlex.quote(repo)}",
      *_snapshot_index_lines(git),
      f'GIT_INDEX_FILE="$index" {git} diff --cached --binary'
      f" {shlex.quote(base_tree)} > {shlex.quote(out)}",
  ])


def lock_verifier_dir_command(verifier_dir: str, user: str | int | None) -> str:
  """Shell command (run as root) giving `verifier_dir` only to the grader."""
  owner = "0:0" if user is None else str(user)
  q_owner = shlex.quote(owner)
  q_dir = shlex.quote(verifier_dir)
  return f"chown -- {q_owner} {q_dir} && chmod 700 {q_dir}"


def prepare_sandbox_command(paths: EnvironmentPaths) -> str:
  """Shell command (run as root) that hides grading files from the agent.

  Removes `/tests` and `/solution`, creates `/logs/agent` and
  `/logs/artifacts` world-writable (as Harbor does for its log mounts), and
  leaves `/logs/verifier` empty and `0700 root:root`.

  Args:
    paths: The task's in-sandbox paths.

  Returns:
    A POSIX shell command.
  """
  open_dirs = f"'{paths.agent_dir}' '{paths.artifacts_dir}'"
  verifier_dir = f"'{paths.verifier_dir}'"
  return "\n".join([
      "set -eu",
      f"rm -rf -- '{paths.tests_dir}' '{paths.solution_dir}'",
      f"mkdir -p {open_dirs} {verifier_dir}",
      f"chmod a=rwx {open_dirs}",
      f"find {verifier_dir} -mindepth 1 -delete",
      f"chown 0:0 {verifier_dir}",
      f"chmod 700 {verifier_dir}",
  ])


class HarborSandboxEnv:
  """One episode of a Harbor task as an `AsyncEnv`.

  Create one instance per episode: `reset()` starts a fresh sandbox, and
  `close()` stops and deletes it. Always call `close()` in a `finally` block,
  even if `reset()` raised: a failed `reset()` can leave a started sandbox
  behind.
  """

  def __init__(
      self,
      task_dir: str | pathlib.Path,
      *,
      trial_dir: str | pathlib.Path,
      harness: async_env.Harness | None = None,
      environment_import_path: str = DEFAULT_ENVIRONMENT,
      environment_kwargs: Mapping[str, Any] | None = None,
      session_id: str | None = None,
      logger: logging.Logger | None = None,
      stop_agent_processes: bool = False,
      save_final_diff: bool = False,
      verify_timeout_sec: float | None = None,
  ):
    """Initializes the episode; nothing starts until `reset()`.

    Args:
      task_dir: Harbor task directory (`task.toml`, `instruction.md`,
        `environment/`, `tests/`).
      trial_dir: Local directory for this episode's outputs (Harbor's trial
        layout; the verifier's files land in `<trial_dir>/verifier/`).
      harness: Agent loop driven by `step()`. Without one, `reset()` returns the
        instruction as a user message and callers drive `environment` directly
        (e.g. Harbor's Oracle or Nop agents).
      environment_import_path: Harbor environment class, `module:Class`.
      environment_kwargs: Keyword arguments for that class (Harbor's `--ek`).
      session_id: Sandbox session id; defaults to `<task>__<random>`.
      logger: Logger; defaults to this module's.
      stop_agent_processes: Kill every process the agent left running before
        grading. Off by default, as in Harbor's trials: tests may check a
        service the agent started.
      save_final_diff: Before grading, save the agent's changes to the task's
        git repo (the default working directory's) as
        `<trial_dir>/agent/final.diff`, relative to the work tree at reset
        (untracked files the image ships are not the agent's), with the repo
        root, base commit and starting tree in `final_diff.json`, so the work
        can be graded again elsewhere (e.g. stock `harbor run` with
        `ApplyDiffAgent`). Tasks without a git repo save nothing.
      verify_timeout_sec: Optional upper bound on grading time (in seconds);
        effective timeout is `min(task.config.verifier.timeout_sec,
        verify_timeout_sec)` when set.
    """
    if verify_timeout_sec is not None and verify_timeout_sec <= 0:
      raise ValueError("verify_timeout_sec must be positive")
    self._task_dir = pathlib.Path(task_dir)
    self._trial_dir = pathlib.Path(trial_dir)
    self._harness = harness
    self._import_path = environment_import_path
    self._environment_kwargs = dict(environment_kwargs or {})
    self._session_id = session_id
    self._logger = logger or logging.getLogger(__name__)
    self._stop_agent_processes = stop_agent_processes
    self._save_final_diff = save_final_diff
    self._verify_timeout_sec = verify_timeout_sec
    # (repo root, HEAD, starting tree id), recorded at reset when saving the
    # final diff.
    self._repo_base: tuple[str, str, str] | None = None
    self._harness_closed = False
    self._task: Task | None = None
    self._trial_paths: TrialPaths | None = None
    self._environment: BaseEnvironment | None = None
    self._closed = False
    self._transcript: list[dict[str, Any]] = []
    self.timings: dict[str, float] = {}

  @property
  def trial_dir(self) -> pathlib.Path:
    """This episode's local output directory."""
    return self._trial_dir

  @property
  def task(self) -> Task:
    if self._task is None:
      raise RuntimeError("Call reset() first")
    return self._task

  @property
  def trial_paths(self) -> TrialPaths:
    if self._trial_paths is None:
      raise RuntimeError("Call reset() first")
    return self._trial_paths

  @property
  def environment(self) -> BaseEnvironment:
    """The started Harbor environment (the agent's sandbox)."""
    if self._environment is None:
      raise RuntimeError("Call reset() first")
    return self._environment

  async def reset(self) -> list[async_env.Message]:
    """Starts and prepares the sandbox; returns the initial prompt.

    If this raises after the sandbox was created, the sandbox may still be
    running; `close()` deletes it. If `close()` runs while this is still
    starting the sandbox or the harness, this stops what it started and
    raises, so nothing outlives the episode.

    Returns:
      The harness's initial messages, or the task instruction as one user
      message when there is no harness.

    Raises:
      RuntimeError: If called twice, after `close()`, or `close()` ran during
        it.
      NotImplementedError: For multi-step, separate-verifier or Windows
        tasks, phase-specific network policies, or a backend that mounts log
        directories from the host.
    """
    if self._task is not None or self._closed:
      raise RuntimeError("reset() runs once per HarborSandboxEnv")
    task = Task(self._task_dir)
    if task.has_steps:
      raise NotImplementedError(f"{task.short_name}: multi-step task")
    if (
        resolve_task_verifier_mode(task.config)
        != VerifierEnvironmentMode.SHARED
    ):
      raise NotImplementedError(
          f"{task.short_name}: separate verifier environment"
      )
    if task.config.environment.os == TaskOS.WINDOWS:
      raise NotImplementedError(f"{task.short_name}: Windows task")
    network_policy = task.config.environment.resolve_baseline()
    for phase in (task.config.agent, task.config.verifier):
      override = phase.explicit_phase_policy()
      if override is not None and override != network_policy:
        raise NotImplementedError(
            f"{task.short_name}: per-phase network policy (no phase switching)"
        )
    self._task = task
    self._trial_paths = TrialPaths(self._trial_dir)
    self._trial_paths.mkdir()

    environment = EnvironmentFactory.create_environment_from_import_path(
        self._import_path,
        environment_dir=task.paths.environment_dir,
        environment_name=task.short_name,
        session_id=self._session_id
        or f"{task.short_name}__{uuid.uuid4().hex[:8]}",
        trial_paths=self._trial_paths,
        task_env_config=task.config.environment,
        logger=self._logger,
        network_policy=network_policy,
        **self._environment_kwargs,
    )
    if environment.capabilities.mounted:
      raise NotImplementedError(
          f"{self._import_path}: backends that mount log directories from the"
          " host are not supported"
      )
    self._environment = environment
    try:
      with self._timed("start"):
        await asyncio.wait_for(
            environment.start(force_build=False),
            timeout=task.config.environment.build_timeout_sec,
        )
        await environment.run_healthcheck()
      await self._raise_if_closed()
      with self._timed("prepare"):
        await self._exec_as_root(
            prepare_sandbox_command(EnvironmentPaths.for_os(environment.os)),
            what="prepare sandbox",
        )
        if self._save_final_diff:
          await self._record_repo_base()
      if self._harness is None:
        messages = [{"role": "user", "content": task.instruction}]
      else:
        with environment.with_default_user(task.config.agent.user):
          messages = await self._harness.reset(environment, task.instruction)
        self._record({"messages": messages})
      await self._raise_if_closed()
    except BaseException as e:
      if isinstance(e, Exception) and not self._closed:
        end = await self._check_sandbox_end()
        if end is not None:
          self._logger.warning(
              "%s: sandbox ended during reset (%s): %s",
              task.short_name,
              end.reason,
              end,
          )
      if self._closed:
        await self._stop_after_close()
      raise
    return messages

  async def step(self, model_text: str) -> async_env.StepResult:
    """Passes one model turn to the harness, as the task's agent user."""
    if self._harness is None:
      raise RuntimeError("No harness; drive `environment` directly")
    environment = self.environment
    try:
      with environment.with_default_user(self.task.config.agent.user):
        result = await self._harness.step(model_text)
    except Exception:  # pylint: disable=broad-exception-caught
      end = await self._check_sandbox_end()
      if end is None or not end.agent_fault:
        if end is not None:
          self._logger.warning(
              "%s: sandbox ended (%s): %s",
              self.task.short_name,
              end.reason,
              end,
          )
        raise
      # The agent's commands ran the sandbox out of memory: the episode ends
      # here and is graded (reward 0), not failed as infra.
      self._logger.info(
          "%s: sandbox ended (%s): %s", self.task.short_name, end.reason, end
      )
      result = async_env.StepResult(
          observation=[],
          done=True,
          info={"fault": async_env.Fault.AGENT.value, "end_reason": end.reason},
      )
    self._record({
        "reply": model_text,
        "messages": result.observation,
        "done": result.done,
        "info": result.info,
    })
    return result

  def _record(self, turn: dict[str, Any]) -> None:
    """Appends a turn to `agent/transcript.json`."""
    self._transcript.append(turn)
    path = self.trial_paths.agent_dir / "transcript.json"
    path.write_text(json.dumps(self._transcript, indent=1, default=str))

  async def verify(self) -> async_env.VerifyResult:
    """Grades the sandbox with Harbor's `Verifier` (shared mode).

    The harness is closed first (and, with `stop_agent_processes`, every
    process the agent left running is killed), then `/logs/verifier` and
    `/tests` are emptied, so files the agent left there do not reach the
    grader.

    Returns:
      The verifier's rewards; reward 0 with `Fault.AGENT` if the verifier
      wrote no (or an empty) reward file on a backend that raises on infra
      errors (unless `results.json` flags `timeout_info.invalid_timeout`); or
      an invalid result with `Fault.INFRA` for any other failure or invalid
      verifier timeout.
    """
    environment, task = self.environment, self.task
    env_paths = EnvironmentPaths.for_os(environment.os)
    results_path = self.trial_paths.verifier_dir / _VERIFIER_RESULTS_FILE
    start = time.monotonic()
    end = await self._check_sandbox_end()
    if end is not None:
      # The sandbox already stopped during the episode: nothing to grade.
      return self._ended_result(end, {"verify": time.monotonic() - start})
    try:
      await self._close_harness()
      if self._stop_agent_processes:
        await self._exec_as_root(
            STOP_PROCESSES_COMMAND, what="stop agent processes"
        )
      if self._repo_base is not None:
        await self._write_final_diff(*self._repo_base)
      # As Harbor's multi-step trials do before each verification: nothing the
      # agent left in /logs/verifier or /tests reaches the grader. Harbor's
      # chmod=True would make /logs/verifier world-writable during grading.
      for directory in (env_paths.verifier_dir, env_paths.tests_dir):
        result = await environment.empty_dirs([directory], chmod=False)
        if result is not None and result.return_code != 0:
          raise RuntimeError(
              f"Emptying {directory} failed ({result.return_code}):"
              f" {result.stderr}"
          )
      await self._exec_as_root(
          lock_verifier_dir_command(
              str(env_paths.verifier_dir), task.config.verifier.user
          ),
          what="lock /logs/verifier",
      )
      for stale in (
          self.trial_paths.reward_json_path,
          self.trial_paths.reward_text_path,
          results_path,
      ):
        stale.unlink(missing_ok=True)
      with environment.with_default_user(task.config.verifier.user):
        verifier = verifier_lib.Verifier(
            task=task,
            trial_paths=self.trial_paths,
            environment=environment,
            logger=self._logger,
        )
        timeout = task.config.verifier.timeout_sec
        if self._verify_timeout_sec is not None:
          timeout = min(timeout, self._verify_timeout_sec)
        try:
          verifier_result = await asyncio.wait_for(
              verifier.verify(), timeout=timeout
          )
        except TimeoutError as e:
          if not str(e):
            raise TimeoutError(
                f"verifier timed out after {timeout:g} s"
            ) from None
          raise
    except Exception as e:  # pylint: disable=broad-exception-caught
      error = _describe(e)
      timings = {"verify": time.monotonic() - start}
      end = await self._check_sandbox_end()
      if end is not None:
        return self._ended_result(end, timings, error)
      if isinstance(e, _AGENT_OUTCOMES) and getattr(
          environment, "raises_on_infra_errors", False
      ):
        invalid_timeout = _invalid_timeout_error(results_path)
        if invalid_timeout is None:
          return async_env.VerifyResult(
              rewards={"reward": 0.0},
              is_valid=True,
              fault=async_env.Fault.AGENT,
              error=error,
              timings=timings,
          )
        error = f"{invalid_timeout} ({error})"
      self._logger.warning("%s: grading failed: %s", task.short_name, error)
      return async_env.VerifyResult(
          rewards={},
          is_valid=False,
          fault=async_env.Fault.INFRA,
          error=error,
          timings=timings,
      )
    timings = {"verify": time.monotonic() - start}
    invalid_timeout = _invalid_timeout_error(results_path)
    if invalid_timeout is not None:
      self._logger.warning(
          "%s: grading failed: %s", task.short_name, invalid_timeout
      )
      return async_env.VerifyResult(
          rewards={},
          is_valid=False,
          fault=async_env.Fault.INFRA,
          error=invalid_timeout,
          timings=timings,
      )
    return async_env.VerifyResult(
        rewards=dict(verifier_result.rewards or {}),
        is_valid=True,
        timings=timings,
    )

  def _sandbox_end(self) -> Any:
    """The backend's `pod_end` (why its sandbox stopped), if it reports one."""
    return getattr(self._environment, "pod_end", None)

  async def _check_sandbox_end(self) -> Any:
    """Returns `pod_end`, probing the backend once if none is recorded yet."""
    end = self._sandbox_end()
    if end is None:
      check_pod = getattr(self._environment, "check_pod", None)
      if callable(check_pod):
        try:
          await check_pod()
        except Exception as e:  # pylint: disable=broad-exception-caught
          self._logger.warning("Pod check failed: %s", e)
      end = self._sandbox_end()
    return end

  def _ended_result(
      self, end: Any, timings: dict[str, float], error: str | None = None
  ) -> async_env.VerifyResult:
    """The result of an episode whose sandbox stopped: see `pod_io.PodEnd`."""
    error = f"sandbox ended ({end.reason}): {end.detail}" + (
        f"; {error}" if error else ""
    )
    if end.agent_fault:
      return async_env.VerifyResult(
          rewards={"reward": 0.0},
          is_valid=True,
          fault=async_env.Fault.AGENT,
          error=error,
          timings=timings,
      )
    self._logger.warning("%s: grading failed: %s", self.task.short_name, error)
    return async_env.VerifyResult(
        rewards={},
        is_valid=False,
        fault=async_env.Fault.INFRA,
        error=error,
        timings=timings,
    )

  async def _record_repo_base(self) -> None:
    """Records the working directory's repo root, HEAD and starting tree."""
    result = await self.environment.exec(repo_base_command(), user="root")
    lines = (result.stdout or "").split()
    if result.return_code != 0 or len(lines) != 3:
      self._logger.info(
          "%s: no git repo in the working directory; no final diff",
          self.task.short_name,
      )
      return
    self._repo_base = (lines[0], lines[1], lines[2])

  async def _write_final_diff(self, repo: str, base: str, tree: str) -> None:
    """Saves the agent's changes since `tree`; failures only lose the diff."""
    agent_dir = self.trial_paths.agent_dir
    remote_diff: str | None = None
    try:
      remote_diff = await self._exec_as_root(
          "mktemp", what="create final diff temp file"
      )
      if not remote_diff:
        raise RuntimeError("mktemp returned empty path")
      await self._exec_as_root(
          final_diff_command(repo, tree, remote_diff),
          what="save final diff",
      )
      # A download, not exec output: that is capped and stripped.
      await self.environment.download_file(
          remote_diff, agent_dir / FINAL_DIFF_FILE
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._logger.warning(
          "%s: saving the final diff failed: %s", self.task.short_name, e
      )
      return
    finally:
      if remote_diff:
        with contextlib.suppress(Exception):
          await self._exec_as_root(
              f"rm -f {shlex.quote(remote_diff)}", what="remove final diff"
          )
    size = (agent_dir / FINAL_DIFF_FILE).stat().st_size
    (agent_dir / FINAL_DIFF_INFO_FILE).write_text(
        json.dumps(
            {"repo": repo, "base": base, "base_tree": tree, "bytes": size}
        )
    )

  async def close(self) -> None:
    """Closes the harness, then stops and deletes the sandbox."""
    if self._closed:
      return
    self._closed = True
    try:
      await self._close_harness()
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._logger.warning("Harness close failed: %s", e)
    if self._environment is not None:
      try:
        await asyncio.shield(self._environment.stop(delete=True))
      except Exception as e:  # pylint: disable=broad-exception-caught
        self._logger.error(
            "Stopping sandbox %s failed: %s", self._session_id, e
        )

  async def _raise_if_closed(self) -> None:
    """Raises if `close()` ran while `reset()` was starting things."""
    if self._closed:
      raise RuntimeError("HarborSandboxEnv was closed during reset()")

  async def _stop_after_close(self) -> None:
    """Stops what `reset()` started after `close()` had already run.

    `close()` found no claim or harness loop yet (the sandbox was still being
    claimed, or the harness had not started), so it released nothing.
    """
    with contextlib.suppress(Exception):
      if self._harness is not None:
        await asyncio.shield(self._harness.close())
    if self._environment is not None:
      try:
        await asyncio.shield(self._environment.stop(delete=True))
      except Exception as e:  # pylint: disable=broad-exception-caught
        self._logger.error(
            "Stopping sandbox %s failed: %s", self._session_id, e
        )

  async def _close_harness(self) -> None:
    """Closes the harness once (it stops the harness's processes)."""
    if self._harness is None or self._harness_closed:
      return
    self._harness_closed = True
    await self._harness.close()

  async def _exec_as_root(
      self,
      command: str,
      *,
      what: str,
  ) -> str:
    """Runs `command` as root; returns its stdout or raises on failure."""
    result = await self.environment.exec(command, user="root")
    if result.return_code != 0:
      raise RuntimeError(
          f"{what} failed ({result.return_code}): {result.stderr or ''}"
          f" {result.stdout or ''}".strip()
      )
    return (result.stdout or "").strip()

  def _timed(self, phase: str) -> _Timer:
    return _Timer(self.timings, phase)


def _invalid_timeout_error(results_path: pathlib.Path) -> str | None:
  """Returns an error message if `results.json` flags an invalid timeout.

  Some task verifiers write `results.json` with
  `{"timeout_info": {"invalid_timeout": true}}` when grading timed out due to
  infrastructure or pre-test stalls (as opposed to agent-induced test hangs,
  where `invalid_timeout` is `false` and the 0.0 reward stays valid).

  Args:
    results_path: Local path to the downloaded verifier `results.json`.

  Returns:
    A descriptive error string when `timeout_info.invalid_timeout` is `True`,
    or `None` when the file is missing, unreadable, malformed, or does not flag
    an invalid timeout.
  """
  try:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return None
  if not isinstance(payload, dict):
    return None
  timeout_info = payload.get("timeout_info")
  if isinstance(timeout_info, dict):
    invalid_timeout = timeout_info.get("invalid_timeout")
    if isinstance(invalid_timeout, bool) and invalid_timeout:
      detail = json.dumps(timeout_info, sort_keys=True)
      return f"Verifier reported invalid timeout: {detail}"
  return None


def _describe(error: BaseException, depth: int = 3) -> str:
  """`Type: message`, followed by up to `depth` underlying causes."""
  parts = []
  while error is not None and len(parts) <= depth:
    parts.append(f"{type(error).__name__}: {error}")
    if error.__cause__ is not None:
      error = error.__cause__
    elif error.__suppress_context__:
      break
    else:
      error = error.__context__
  return " <- ".join(parts)


class _Timer:
  """Context manager adding the block's duration to `timings[phase]`."""

  def __init__(self, timings: dict[str, float], phase: str):
    self._timings = timings
    self._phase = phase
    self._start = 0.0

  def __enter__(self) -> None:
    self._start = time.monotonic()

  def __exit__(self, *exc_info: Any) -> None:
    self._timings[self._phase] = time.monotonic() - self._start
