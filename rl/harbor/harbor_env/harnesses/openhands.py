"""Tunix's OpenHands CodeAct scaffold as a turn-by-turn harness.

`OpenHandsTunixHarness` runs the OpenHands CodeAct scaffold of Tunix's DeepSWE
recipe (the setup of the MLPerf Qwen3.5 GRPO reference), copied into
`openhands_tunix/` with only the changes listed in each file's header: its
system and user prompts, its reply parser, and `step_openhands` with its tools
(`execute_bash`, `str_replace_editor` as an OHEditor port that runs in the
sandbox, `think`, `task_tracker`, `finish`). This module is the glue that
Tunix's `CodeActAgent` and `DeepSWEEnv` provide there:

- Messages: the system prompt, then the user prompt with the task instruction
  as the issue. Each model reply is appended verbatim as an assistant message,
  each tool result as a `tool` message. A reply without a tool call stays in
  the history and gets a `user` message asking the model to go on.
- Steps: the episode ends on `finish`, or after `max_steps` steps (model
  replies, or tool calls when `multi_tool_calls` is enabled; the last reply's
  tools within budget still run, as in Tunix's `BaseTaskEnv.step`); the latter
  reports `info["truncated"]`.
- Workspace: the scaffold runs commands through an OpenHands agent-server
  (`workspace.execute_command`). Here they run with Harbor's
  `BaseEnvironment.exec` (`bash -c`), so the sandbox needs no agent-server. As
  with the agent-server, a command that runs out of time is stopped and
  reported with exit code -1 and the output it printed so far. Unlike the
  scaffold, a sandbox infrastructure error ends the episode (`step()` raises
  `runtime.HarnessFailedError`) instead of reaching the model as "Command
  execution failed: ...".

The scaffold's environment variables still apply: `COMMAND_EXEC_TIMEOUT`
(default 60; read when `openhands_template` is imported, for the system
prompt, and as the largest `timeout` a command may ask for) and
`OPENHANDS_MULTI_TOOL_CALLS` (default false; used when `multi_tool_calls`
is `None`).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import functools
import math
import shlex
import threading
import time
from typing import Any

from harbor_env.core import async_env
from harbor_env.harnesses import runtime
from harbor_env.harnesses.openhands_tunix import codeact_parsing
from harbor_env.harnesses.openhands_tunix import openhands_template
from harbor_env.harnesses.openhands_tunix import openhands_utils

# Extra time Harbor's exec gets beyond a command's own `timeout`.
_KILL_GRACE_SEC = 5
_EXEC_HEADROOM_SEC = 30
# Keeps `bash -c` alive until its children exit after `timeout`'s SIGTERM, so a
# child that ignores SIGTERM is SIGKILLed after the grace period instead of
# outliving `timeout` and holding the output open.
_TERM_TRAP = "trap 'exit 124' TERM\n"
# A timed-out command: `timeout` (or the trap) exits 124; after SIGKILL the
# exit is 128 + 9, or -9 from a shell that reports the signal.
_TIMEOUT_EXIT_CODES = frozenset({124, 137, -9})


@dataclasses.dataclass(frozen=True)
class CommandResult:
  """An OpenHands workspace command result, as the scaffold reads it."""

  stdout: str
  stderr: str
  exit_code: int
  timeout_occurred: bool


class SandboxWorkspace:
  """`execute_command` of an OpenHands workspace, run with Harbor's exec.

  The scaffold's tools are synchronous and run in a worker thread; each
  command runs on the harness's event loop. An exception from `exec` is a
  sandbox infrastructure failure: it is kept in `error` (the scaffold turns it
  into an observation) so the harness can end the episode with it. `close()`
  cancels the running command and fails later ones.
  """

  def __init__(self, environment: Any, loop: asyncio.AbstractEventLoop):
    self._environment = environment
    self._loop = loop
    self._lock = threading.Lock()
    self._closed = False
    self._running: concurrent.futures.Future[CommandResult] | None = None
    self.error: Exception | None = None

  def execute_command(self, command: str, timeout: float) -> CommandResult:
    """Runs `command` in the sandbox, stopping it after `timeout` seconds."""
    try:
      with self._lock:
        if self._closed:
          raise RuntimeError("The harness is closed")
        future = asyncio.run_coroutine_threadsafe(
            self.execute_command_async(command, timeout), self._loop
        )
        self._running = future
      try:
        return future.result()
      finally:
        with self._lock:
          self._running = None
    except Exception as e:
      self.error = self.error or e
      raise

  def close(self) -> None:
    """Cancels the running command; later commands fail."""
    with self._lock:
      self._closed = True
      if self._running is not None:
        self._running.cancel()

  async def execute_command_async(
      self, command: str, timeout: float
  ) -> CommandResult:
    """Async `execute_command`."""
    seconds = max(1, math.ceil(timeout))
    start = time.monotonic()
    result = await self._environment.exec(
        f"timeout -s TERM -k {_KILL_GRACE_SEC}s {seconds}s"
        f" bash -c {shlex.quote(_TERM_TRAP + command)}",
        timeout_sec=seconds + _KILL_GRACE_SEC + _EXEC_HEADROOM_SEC,
    )
    # A command's own 124 or 137 comes back early.
    timed_out = (
        result.return_code in _TIMEOUT_EXIT_CODES
        and time.monotonic() - start >= 0.95 * timeout
    )
    return CommandResult(
        stdout=result.stdout or "",
        stderr=result.stderr or "",
        exit_code=-1 if timed_out else result.return_code,
        timeout_occurred=timed_out,
    )


class _ScaffoldEnv:
  """The `DeepSWEEnv` attributes `step_openhands` reads and writes."""

  def __init__(
      self,
      workspace: SandboxWorkspace,
      max_steps: int,
      step_timeout: float,
      disabled_tools: frozenset[str] = frozenset(),
  ):
    self.workspace = workspace
    self.max_steps = max_steps
    self.step_timeout = step_timeout
    self.disabled_tools = disabled_tools
    self.step_count = 0
    self.total_steps = 0


class OpenHandsTunixHarness(runtime.InterceptedHarness):
  """Tunix's OpenHands CodeAct scaffold driven one model turn at a time."""

  def __init__(
      self,
      *,
      max_steps: int = 50,
      command_timeout_sec: float = 60.0,
      workspace_path: str = "/testbed",
      repo_language: str = "python",
      multi_tool_calls: bool | None = None,
      enable_think: bool = True,
      enable_task_tracker: bool = True,
      step_timeout_sec: float = runtime.DEFAULT_STEP_TIMEOUT_SEC,
  ):
    """Initializes the harness.

    Args:
      max_steps: Most tool-call steps per episode (Tunix `max_steps`; equals
        model replies when `multi_tool_calls` is false).
      command_timeout_sec: Default command timeout (Tunix `step_timeout`).
      workspace_path: Repository path named in the user prompt.
      repo_language: Repository language named in the user prompt.
      multi_tool_calls: Run every tool call of a reply, not just the first. When
        `None`, reads `OPENHANDS_MULTI_TOOL_CALLS` (default false).
      enable_think: Allow the `think` tool (system prompt schema and execution).
      enable_task_tracker: Allow the `task_tracker` tool (system prompt schema,
        task-tracking prompt sections, and execution).
      step_timeout_sec: Longest tool execution between two model calls.
    """
    super().__init__(step_timeout_sec=step_timeout_sec)
    if max_steps < 1:
      raise ValueError(f"max_steps must be positive, got {max_steps}")
    self._max_steps = max_steps
    self._command_timeout_sec = command_timeout_sec
    self._workspace_path = workspace_path
    self._repo_language = repo_language
    if multi_tool_calls is None:
      self._multi_tool_calls = codeact_parsing.multi_tool_calls_enabled()
    else:
      self._multi_tool_calls = multi_tool_calls
    self._enable_think = enable_think
    self._enable_task_tracker = enable_task_tracker
    self._disabled_tools = frozenset(
        name
        for name, enabled in (
            ("think", enable_think),
            ("task_tracker", enable_task_tracker),
        )
        if not enabled
    )
    self.env: _ScaffoldEnv | None = None
    self.exit_status: str | None = None

  async def run_loop(self, environment: Any, instruction: str) -> None:
    """Sets up the repository and runs the CodeAct loop."""
    workspace = SandboxWorkspace(environment, asyncio.get_running_loop())
    # Its own thread: scaffold code blocks on commands that need the event
    # loop's default executor (Harbor's exec), which it must not fill up.
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="openhands-tunix"
    )
    try:
      await self._run(workspace, executor, instruction)
    finally:
      workspace.close()
      executor.shutdown(wait=False, cancel_futures=True)

  async def _run(
      self,
      workspace: SandboxWorkspace,
      executor: concurrent.futures.Executor,
      instruction: str,
  ) -> None:
    """`run_loop` with its workspace and scaffold thread."""
    env = _ScaffoldEnv(
        workspace,
        self._max_steps,
        self._command_timeout_sec,
        disabled_tools=self._disabled_tools,
    )
    self.env = env
    entry: dict[str, Any] = {}
    await self._in_thread(
        executor,
        workspace,
        openhands_utils.setup_openhands_workspace,
        workspace,
        entry,
    )
    messages: list[async_env.Message] = [
        {
            "role": "system",
            "content": openhands_template.format_openhands_system_prompt(
                enable_think=self._enable_think,
                enable_task_tracker=self._enable_task_tracker,
            ),
        },
        {
            "role": "user",
            "content": openhands_template.format_openhands_user_prompt(
                problem_statement=instruction,
                workspace_path=self._workspace_path,
                repo_language=self._repo_language,
                base_commit=str(entry.get("base_commit") or ""),
            ),
        },
    ]
    while True:
      reply = (await self.broker.call(messages)).text
      messages.append({"role": "assistant", "content": reply})
      env.step_count += 1
      observations, done = await self._run_tools(
          executor, workspace, env, reply
      )
      if done:
        self.exit_status = "finished"
        return
      if env.step_count >= env.max_steps:
        self.exit_status = "max_steps"
        self.turn_limit_reached = True
        self.agent_finished = False
        return
      messages.extend(observations)

  async def _run_tools(
      self,
      executor: concurrent.futures.Executor,
      workspace: SandboxWorkspace,
      env: _ScaffoldEnv,
      reply: str,
  ) -> tuple[list[async_env.Message], bool]:
    """Runs the reply's tool calls; returns the new messages and `done`.

    `CodeActAgent.update_from_model`, `DeepSWEEnv._step_impl` and
    `CodeActAgent._observation_to_messages`, for one reply.

    Args:
      executor: The scaffold's thread.
      workspace: Where commands run.
      env: The scaffold's environment state.
      reply: The model's reply.

    Returns:
      The observation messages, and whether a tool ended the episode.
    """
    _, action = codeact_parsing.parse_codeact_response(reply)
    calls = [action.to_xml_string()] if action.function_name else []
    if self._multi_tool_calls:
      _, actions = codeact_parsing.parse_codeact_response_all(reply)
      calls = [a.to_xml_string() for a in actions if a.function_name] or calls
    if not calls:
      fake = openhands_template.OPENHANDS_FAKE_USER_RESPONSE
      return [{"role": "user", "content": fake}], False
    budget = max(1, env.max_steps - env.step_count + 1)
    observations: list[async_env.Message] = []
    for i, call in enumerate(calls[:budget]):
      if i > 0:
        env.step_count += 1
      result = await self._in_thread(
          executor,
          workspace,
          openhands_utils.step_openhands,
          env,
          openhands_utils.parse_openhands_action_str(call),
      )
      observations.append({"role": "tool", "content": str(result.observation)})
      if result.done:
        return observations, True
    remaining = env.max_steps - env.step_count
    if observations and (remaining == 10 or 0 < remaining <= 5):
      noun = "turn" if remaining == 1 else "turns"
      observations[-1]["content"] += (
          f"\n[System: {remaining} {noun} remaining. Finalize your edit,"
          " run targeted tests, and call `finish`.]"
      )
    return observations, False

  @staticmethod
  async def _in_thread(
      executor: concurrent.futures.Executor,
      workspace: SandboxWorkspace,
      fn: Any,
      *args: Any,
  ) -> Any:
    """Runs scaffold code in its thread; raises a sandbox error it swallowed."""
    result = await asyncio.get_running_loop().run_in_executor(
        executor, functools.partial(fn, *args)
    )
    if workspace.error is not None:
      raise RuntimeError(
          f"Sandbox command failed: {workspace.error}"
      ) from workspace.error
    return result
