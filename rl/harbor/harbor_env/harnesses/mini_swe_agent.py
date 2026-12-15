"""mini-swe-agent as a turn-by-turn harness.

`MiniSweAgentHarness` runs the stock mini-swe-agent loop (`DefaultAgent`,
text-based `mini_textbased` config: its prompts, ```mswea_bash_command```
parsing, format errors, observation template and submission detection) in a
worker subprocess, `mini_swe_agent_worker.py`, the same split as GCEval for
Harbor's host-side mini-swe-agent. The worker's model calls come back here and
go to the trainer through `runtime.ModelCallBroker`; its shell commands come
back here and run in the sandbox with `BaseEnvironment.exec`.

The worker runs on `python_executable` (default: this Python), which must have
`mini-swe-agent` installed: the prebuilt images install it from their
hash-pinned lock, or into a separate venv when it conflicts with an image's
packages. This module itself does not import mini-swe-agent.

Text-based mode only: the trainer replies with text, so tool-calling mode
(mini-swe-agent's default `mini` config) would need tool calls parsed from
the model's text first. A reply mini-swe-agent cannot parse is left out of
its history (stock behavior); `step()` then reports `info["reply_dropped"]`.
The model sees `{"role", "content"}` messages; the
other keys mini-swe-agent keeps on its messages (e.g. `tool_calls: None`) are
dropped before the broker, which is what the chat template renders anyway.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import contextlib
import os
import pathlib
import shlex
import signal
import socket
import sys
import tempfile
from typing import Any

from harbor_env.harnesses import mini_swe_agent_worker as worker
from harbor_env.harnesses import runtime

WORKER_PATH = pathlib.Path(worker.__file__)
# Extra time Harbor's exec gets beyond a command's own `timeout`.
_KILL_GRACE_SEC = 5
_EXEC_HEADROOM_SEC = 30
# Config keys the harness owns: the model client and the trajectory path.
_LOCKED_MODEL_KEYS = frozenset({
    "model_class",
    "model_name",
    "model_kwargs",
    "litellm_model_registry",
    "set_cache_control",
    "cost_tracking",
})
_PLATFORM_KEYS = ("system", "node", "release", "version", "machine")
# Command output is cut in the middle beyond this many characters, so a reply
# frame stays far below `worker.MAX_FRAME_BYTES` (as GCEval does).
_MAX_COMMAND_OUTPUT_CHARS = 1024 * 1024
# The worker's stdout/stderr goes to this file in the trial's agent dir, up to
# `_MAX_WORKER_LOG_BYTES`; `worker_output` keeps the last
# `_WORKER_OUTPUT_TAIL_CHARS` characters.
_WORKER_LOG = "mini-swe-agent.txt"
_MAX_WORKER_LOG_BYTES = 32 * 1024 * 1024
_WORKER_OUTPUT_TAIL_CHARS = 20000
# How much of the worker's last output an exit error includes.
_EXIT_ERROR_TAIL_CHARS = 4000


def _bounded_output(output: str) -> str:
  """Cuts oversized command output in the middle."""
  if len(output) <= _MAX_COMMAND_OUTPUT_CHARS:
    return output
  half = _MAX_COMMAND_OUTPUT_CHARS // 2
  omitted = len(output) - _MAX_COMMAND_OUTPUT_CHARS
  return f"{output[:half]}\n... [{omitted} chars omitted] ...\n{output[-half:]}"


def _timeout_result(
    command: str, timeout: int | None, output: str = ""
) -> dict[str, Any]:
  """What mini-swe-agent's LocalEnvironment returns for a timed-out command."""
  # str(subprocess.TimeoutExpired(command, timeout)).
  detail = f"Command '{command}' timed out after {timeout} seconds"
  return {
      "output": output,
      "returncode": -1,
      "exception_info": (
          f"An error occurred while executing the command: {detail}"
      ),
      "extra": {"exception_type": "TimeoutExpired", "exception": detail},
  }


class MiniSweAgentHarness(runtime.InterceptedHarness):
  """mini-swe-agent driven one model turn at a time."""

  # mini-swe-agent replaces a reply it cannot parse (no action, or more than
  # one) with a format error message instead of keeping it in its history.
  DROPS_INVALID_REPLIES = True

  def __init__(
      self,
      *,
      python_executable: str | None = None,
      model_name: str = "policy",
      config: Mapping[str, Mapping[str, Any]] | None = None,
      step_timeout_sec: float = runtime.DEFAULT_STEP_TIMEOUT_SEC,
  ):
    """Initializes the harness.

    Args:
      python_executable: Python with `mini-swe-agent` installed, for the worker;
        default this Python (`python3` where there is no `sys.executable`).
      model_name: Model label recorded in mini-swe-agent's trajectory.
      config: Overrides merged into mini-swe-agent's `mini_textbased` config, as
        `{"agent": {...}, "environment": {...}, "model": {...}}` (e.g.
        `{"agent": {"step_limit": 100}, "environment": {"timeout": 60}}`). The
        model client keys are set by the harness.
      step_timeout_sec: Longest tool execution between two model calls.

    Raises:
      ValueError: On an unknown section or a model client key.
    """
    super().__init__(step_timeout_sec=step_timeout_sec)
    config = {k: dict(v) for k, v in (config or {}).items()}
    unknown = sorted(set(config) - {"agent", "environment", "model"})
    locked = sorted(set(config.get("model", {})) & _LOCKED_MODEL_KEYS)
    if "output_path" in config.get("agent", {}):
      locked.append("agent.output_path")
    if "environment_class" in config.get("environment", {}):
      locked.append("environment.environment_class")
    if unknown or locked:
      raise ValueError(
          "MiniSweAgentHarness config takes agent/environment/model overrides"
          f" without model client keys; got {unknown + locked}"
      )
    config.setdefault("model", {}).update(
        model_name=model_name, cost_tracking="ignore_errors"
    )
    self._python = python_executable or sys.executable or "python3"
    self._config = config
    self.exit_status: str | None = None
    self.submission: str | None = None
    self.worker_output = ""

  async def run_loop(self, environment: Any, instruction: str) -> None:
    """Runs mini-swe-agent's loop in a worker, serving its requests."""
    platform, cwd = await self._probe(environment)
    config = {k: dict(v) for k, v in self._config.items()}
    config.setdefault("environment", {}).setdefault("cwd", cwd)
    agent_dir = pathlib.Path(environment.trial_paths.agent_dir)
    output_path = agent_dir / "trajectory.json"
    parent, child = socket.socketpair()
    parent.setblocking(False)
    proc = None
    drain = None
    # mini-swe-agent reads a global .env from here; keep the user's out.
    config_dir = tempfile.TemporaryDirectory(prefix="mswea-")
    try:
      proc = await asyncio.create_subprocess_exec(
          self._python,
          str(WORKER_PATH),
          "--socket-fd",
          str(child.fileno()),
          pass_fds=(child.fileno(),),
          start_new_session=True,
          stdout=asyncio.subprocess.PIPE,
          stderr=asyncio.subprocess.STDOUT,
          env=self._worker_env(config_dir.name),
      )
      child.close()
      # Read the worker's output while it runs: an undrained pipe fills up and
      # blocks the worker's next write.
      drain = asyncio.create_task(
          self._drain_output(proc.stdout, agent_dir / _WORKER_LOG)
      )
      try:
        await worker.send_frame_async(
            parent,
            {
                "type": "start",
                "instruction": instruction,
                "config": config,
                "platform": platform,
                "output_path": str(output_path),
            },
        )
        await self._serve(parent, environment)
      except (EOFError, ConnectionError) as e:
        # The worker may have exited without a done/failed frame (e.g. an
        # import error or a crash): report its exit code and last output.
        with contextlib.suppress(TimeoutError, asyncio.TimeoutError):
          await asyncio.wait_for(proc.wait(), 5)
        if proc.returncode is None:
          raise
        await self._stop(proc, drain)
        tail = self.worker_output[-_EXIT_ERROR_TAIL_CHARS:].strip()
        raise RuntimeError(
            f"mini-swe-agent worker exited with code {proc.returncode}"
            f" (log: {agent_dir / _WORKER_LOG}):\n{tail or '(no output)'}"
        ) from e
    finally:
      parent.close()
      child.close()
      if proc is not None:
        await self._stop(proc, drain)
      config_dir.cleanup()

  async def _serve(self, sock: socket.socket, environment: Any) -> None:
    """Answers the worker's requests until it is done.

    Args:
      sock: The harness's end of the worker's socket.
      environment: The sandbox.

    Raises:
      EOFError: The worker exited before sending `done` or `failed`.
    """
    while True:
      message = await worker.recv_frame_async(sock)
      kind = message.get("type")
      if kind == "model":
        reply = await self.broker.call([
            {"role": m["role"], "content": m["content"]}
            for m in message["messages"]
        ])
        await worker.send_frame_async(
            sock, {"type": "model_result", "content": reply.text}
        )
      elif kind == "exec":
        result = await self._exec(environment, message)
        await worker.send_frame_async(
            sock, {"type": "exec_result", "result": result}
        )
      elif kind == "done":
        self.exit_status = message.get("exit_status")
        self.submission = message.get("submission")
        if self.exit_status == "LimitsExceeded":
          self.turn_limit_reached = True
          self.agent_finished = False
        elif self.exit_status != "Submitted":
          self.agent_finished = False
        return
      elif kind == "failed":
        raise RuntimeError(f"mini-swe-agent failed:\n{message.get('error')}")
      else:
        raise worker.ProtocolError(f"unexpected frame type {kind!r}")

  @staticmethod
  async def _probe(environment: Any) -> tuple[dict[str, str], str]:
    """Returns the sandbox's `uname` fields and working directory."""
    result = await environment.exec(
        "uname -s; uname -n; uname -r; uname -v; uname -m; pwd", timeout_sec=60
    )
    lines = (result.stdout or "").splitlines()
    if result.return_code != 0 or len(lines) < len(_PLATFORM_KEYS) + 1:
      raise RuntimeError(
          "Could not read the sandbox platform:"
          f" {result.stderr or result.stdout}"
      )
    platform = dict(zip(_PLATFORM_KEYS, lines))
    return platform, lines[len(_PLATFORM_KEYS)]

  @staticmethod
  async def _exec(environment: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Runs one command like mini-swe-agent's LocalEnvironment, in the sandbox.

    `/bin/sh -c COMMAND` with stderr merged into stdout, stopped after the
    command's timeout (as GCEval's host-side mini-swe-agent does); the result
    has LocalEnvironment's fields.

    Args:
      environment: The sandbox.
      request: The worker's `exec` frame.

    Returns:
      `{"output", "returncode", "exception_info"[, "extra"]}`.
    """
    timeout = request.get("timeout")
    command = str(request.get("command", ""))
    shell = f"/bin/sh -c {shlex.quote(command)}"
    if timeout:
      shell = f"timeout -s TERM -k {_KILL_GRACE_SEC}s {int(timeout)}s {shell}"
    env = {str(k): str(v) for k, v in (request.get("env") or {}).items()}
    try:
      result = await environment.exec(
          f"{shell} 2>&1",
          cwd=request.get("cwd") or None,
          env=env or None,
          timeout_sec=(
              int(timeout) + _KILL_GRACE_SEC + _EXEC_HEADROOM_SEC
              if timeout
              else None
          ),
      )
    except (TimeoutError, asyncio.TimeoutError):
      return _timeout_result(command, timeout)
    output = _bounded_output(f"{result.stdout or ''}{result.stderr or ''}")
    # `timeout` exits 124 when the command ran out of time.
    if timeout and result.return_code == 124:
      return _timeout_result(command, timeout, output)
    return {
        "output": output,
        "returncode": result.return_code,
        "exception_info": "",
    }

  @staticmethod
  def _worker_env(config_dir: str) -> dict[str, str]:
    """The worker's environment: no API keys, no mini-swe-agent setup."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "VIRTUAL_ENV")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(
        MSWEA_CONFIGURED="true",
        MSWEA_SILENT_STARTUP="1",
        MSWEA_COST_TRACKING="ignore_errors",
        MSWEA_GLOBAL_CONFIG_DIR=config_dir,
        PYTHONUNBUFFERED="1",
    )
    return env

  async def _drain_output(
      self, stream: asyncio.StreamReader, path: pathlib.Path
  ) -> None:
    """Copies the worker's output to `path` (bounded) and `worker_output`."""
    tail = b""
    logged = 0
    with path.open("wb") as log_file:
      while chunk := await stream.read(65536):
        if logged < _MAX_WORKER_LOG_BYTES:
          written = chunk[: _MAX_WORKER_LOG_BYTES - logged]
          log_file.write(written)
          log_file.flush()
          logged += len(written)
        # 4 bytes per character at most, so this keeps enough for the tail.
        tail = (tail + chunk)[-4 * _WORKER_OUTPUT_TAIL_CHARS :]
        self.worker_output = tail.decode(errors="replace")[
            -_WORKER_OUTPUT_TAIL_CHARS:
        ]

  async def _stop(
      self, proc: asyncio.subprocess.Process, drain: asyncio.Task | None
  ) -> None:
    """Kills the worker's process group and waits for its output."""
    if proc.returncode is None:
      with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
      await asyncio.wait_for(proc.wait(), 10)
    if drain is not None:
      with contextlib.suppress(Exception):
        await asyncio.wait_for(drain, 10)
      if not drain.done():
        drain.cancel()
