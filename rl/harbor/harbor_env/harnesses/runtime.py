"""Runs a stock agent loop one model turn at a time (model-call interception).

A host-side harness (Terminus-2, mini-swe-agent, ...) owns its loop: render a
prompt, call the model, parse the reply, run tools, repeat. RL needs the
trainer to make every model call instead. `InterceptedHarness` runs the
harness's own loop unchanged in a background task with its model client
replaced by a stub that hands each request to a `ModelCallBroker`:

- `reset()` starts the loop and waits for its first model call; the request's
  messages are the initial prompt.
- `step(model_text)` answers the pending call with `model_text` and waits for
  the next call (its new messages are the observation) or for the loop to end
  (`done`).

The conversation must only grow: each request must be the previous request,
the model's reply, then new messages. A harness that rewrites history (e.g.
summarization) raises `HistoryRewrittenError`, because the trainer's token
record would no longer match what the model saw. Subclasses turn such
features off.

One exception is allowed for harnesses that set `DROPS_INVALID_REPLIES`:
stock mini-swe-agent leaves a reply it cannot parse out of its history and
only appends an error message. Then the request is the previous request plus
new messages, and `step()` reports `info["reply_dropped"] = True`: the reply
is not part of the conversation.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import dataclasses
from typing import Any

from harbor_env.core import async_env

DEFAULT_STEP_TIMEOUT_SEC = 600.0


class HistoryRewrittenError(RuntimeError):
  """The harness changed messages the model has already seen."""


class HarnessFailedError(RuntimeError):
  """The stock loop crashed, or made no model call within the step timeout.

  Raised from `step()` rather than ending the episode as done, so the result
  is never graded as the agent's work: e.g. a sandbox infrastructure error
  (`pod_io.SandboxInfraError`) inside the loop, or a hung exec.
  """


@dataclasses.dataclass(frozen=True)
class ModelReply:
  """The trainer's answer to one model call."""

  text: str


@dataclasses.dataclass
class _PendingCall:
  messages: list[async_env.Message]
  reply: asyncio.Future[ModelReply]


class ModelCallBroker:
  """Hands model calls from a harness's loop to `InterceptedHarness`."""

  def __init__(self) -> None:
    self._calls: asyncio.Queue[_PendingCall] = asyncio.Queue()

  async def call(self, messages: list[async_env.Message]) -> ModelReply:
    """Called by the harness's model stub; returns the trainer's reply."""
    reply = asyncio.get_running_loop().create_future()
    await self._calls.put(_PendingCall([dict(m) for m in messages], reply))
    return await reply

  async def next_call(self) -> _PendingCall:
    return await self._calls.get()


class InterceptedHarness(abc.ABC):
  """`Harness` that drives a stock agent loop through a `ModelCallBroker`."""

  # Whether the stock loop may leave a reply out of its history (see above).
  DROPS_INVALID_REPLIES = False

  def __init__(self, *, step_timeout_sec: float = DEFAULT_STEP_TIMEOUT_SEC):
    """Initializes the harness.

    Args:
      step_timeout_sec: Longest time the loop may run between two model calls
        (tool execution of one turn) before the episode ends.
    """
    self._step_timeout_sec = step_timeout_sec
    self._broker = ModelCallBroker()
    self._loop_task: asyncio.Task[None] | None = None
    self._pending: _PendingCall | None = None
    self._history: list[async_env.Message] = []
    self._done = False
    # Set by `run_loop` when the loop stopped only because it hit its own turn
    # limit; the last step then reports `info["truncated"]`.
    self.turn_limit_reached = False
    # Set to False by `run_loop` when the loop ended without an explicit agent
    # finish/submission. When not `turn_limit_reached`, the last step reports
    # `info["agent_finished"] = False`.
    self.agent_finished = True

  @property
  def broker(self) -> ModelCallBroker:
    return self._broker

  @abc.abstractmethod
  async def run_loop(self, environment: Any, instruction: str) -> None:
    """Runs the stock agent loop to completion.

    The loop must call the model only via `self.broker` (through the
    harness's model stub).
    """

  async def reset(
      self, environment: Any, instruction: str
  ) -> list[async_env.Message]:
    """Starts the loop; returns the messages of its first model call.

    Args:
      environment: The started sandbox.
      instruction: The task instruction.

    Returns:
      The first request's messages.

    Raises:
      RuntimeError: If called twice, or if the loop ends or times out before
        calling the model.
    """
    if self._loop_task is not None:
      raise RuntimeError("reset() runs once per harness")
    self._loop_task = asyncio.create_task(
        self.run_loop(environment, instruction)
    )
    pending, info = await self._next_call()
    if pending is None:
      raise RuntimeError(
          f"Harness ended before its first model call: {info.get('error')}"
      )
    self._pending = pending
    self._history = list(pending.messages)
    return [dict(m) for m in self._history]

  async def step(self, model_text: str) -> async_env.StepResult:
    """Answers the pending model call and runs the loop to the next one.

    Args:
      model_text: The model's reply to the pending call.

    Returns:
      The messages the harness added before its next model call, or
      `done=True` when the loop finished cleanly.

    Raises:
      RuntimeError: There is no pending call (before `reset()` or after the
        episode ended).
      HarnessFailedError: The loop raised (chained) or timed out; the episode
        is over and must not be graded.
      HistoryRewrittenError: The harness changed earlier messages.
    """
    if self._pending is None:
      raise RuntimeError(
          "Episode is over" if self._done else "Call reset() first"
      )
    expected = [*self._history, {"role": "assistant", "content": model_text}]
    # The loop may have ended while the trainer was sampling, cancelling the
    # pending call; then `_next_call` below reports how it ended.
    if not self._pending.reply.done():
      self._pending.reply.set_result(ModelReply(text=model_text))
    self._pending = None
    pending, info = await self._next_call()
    if pending is None:
      self._done = True
      if info["exit"] != "finished":
        await self.close()
        cause = None
        if self._loop_task is not None and not self._loop_task.cancelled():
          cause = self._loop_task.exception()
        raise HarnessFailedError(
            f"Harness {info['exit']}: {info['error']}"
        ) from cause
      if self.turn_limit_reached:
        info["truncated"] = True
      elif not self.agent_finished:
        info["agent_finished"] = False
      return async_env.StepResult(observation=[], done=True, info=info)
    info: dict[str, Any] = {}
    if pending.messages[: len(expected)] == expected:
      kept = len(expected)
    elif self._reply_dropped(pending.messages):
      kept = len(self._history)
      info["reply_dropped"] = True
    else:
      self._pending = pending
      await self.close()
      raise HistoryRewrittenError(
          "The harness changed earlier messages (e.g. summarization); its"
          " requests must extend the previous one and the model's reply"
      )
    self._pending = pending
    self._history = list(pending.messages)
    observation = [dict(m) for m in pending.messages[kept:]]
    return async_env.StepResult(observation=observation, done=False, info=info)

  def _reply_dropped(self, messages: list[async_env.Message]) -> bool:
    """Whether `messages` extend the history without the model's reply."""
    history = self._history
    return (
        self.DROPS_INVALID_REPLIES
        and messages[: len(history)] == history
        and len(messages) > len(history)
        and messages[len(history)].get("role") != "assistant"
    )

  async def close(self) -> None:
    """Stops the loop if it still runs."""
    self._done = True
    if self._loop_task is not None and not self._loop_task.done():
      self._loop_task.cancel()
      with contextlib.suppress(asyncio.CancelledError, Exception):
        await self._loop_task
    self._pending = None

  async def _next_call(self) -> tuple[_PendingCall | None, dict[str, Any]]:
    """Waits for the loop's next model call, its end, or the step timeout."""
    assert self._loop_task is not None
    get = asyncio.ensure_future(self._broker.next_call())
    done, _ = await asyncio.wait(
        {get, self._loop_task},
        timeout=self._step_timeout_sec,
        return_when=asyncio.FIRST_COMPLETED,
    )
    if get in done:
      return get.result(), {}
    get.cancel()
    if self._loop_task in done:
      error = self._loop_task.exception()
      if error is None:
        return None, {"exit": "finished"}
      return None, {
          "exit": "error",
          "error": f"{type(error).__name__}: {error}",
      }
    await self.close()
    return None, {
        "exit": "timeout",
        "error": f"No model call within {self._step_timeout_sec:g} s",
    }
