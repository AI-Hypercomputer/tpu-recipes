"""Unit tests for harbor_env.harnesses (runtime and Terminus-2)."""

# Tests reach into the harness to check its stock agent's configuration.
# pylint: disable=protected-access

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
  sys.path.append(_TESTS_DIR)

# pylint: disable=g-import-not-at-top
import local_env
from harbor_env.core import async_env
from harbor_env.harnesses import runtime
from harbor_env.harnesses import terminus2

# pylint: enable=g-import-not-at-top


class _ScriptedLoop(runtime.InterceptedHarness):
  """A toy agent loop: prompt, model call, next prompt from `observations`."""

  def __init__(self, observations: list[str], **kwargs: Any):
    super().__init__(**kwargs)
    self.observations = observations
    self.replies: list[str] = []
    self.rewrite_at: int | None = None
    self.drop_reply_at: int | None = None
    self.fail_at: int | None = None
    self.hang_at: int | None = None

  async def run_loop(self, environment: Any, instruction: str) -> None:
    history: list[async_env.Message] = []
    prompt = f"task: {instruction}"
    for i, observation in enumerate(self.observations):
      if i == self.rewrite_at:
        history = history[2:]  # e.g. summarization dropping old turns
      reply = await self.broker.call(
          [*history, {"role": "user", "content": prompt}]
      )
      self.replies.append(reply.text)
      if i == self.fail_at:
        raise ValueError("parser crashed")
      if i == self.hang_at:
        await asyncio.sleep(3600)
      history.append({"role": "user", "content": prompt})
      if i != self.drop_reply_at:  # e.g. mini-swe-agent's format errors
        history.append({"role": "assistant", "content": reply.text})
      prompt = observation


class InterceptedHarnessTest(unittest.IsolatedAsyncioTestCase):
  """The shared runtime, driven through a toy agent loop."""

  async def test_runs_the_loop_one_model_turn_at_a_time(self):
    """reset() returns the first request; step() returns only new messages."""
    harness = _ScriptedLoop(["obs 1", "obs 2"])
    self.assertIsInstance(harness, async_env.Harness)
    first = await harness.reset(None, "fix it")
    self.assertEqual(first, [{"role": "user", "content": "task: fix it"}])

    result = await harness.step("cmd 1")
    self.assertEqual(result.observation, [{"role": "user", "content": "obs 1"}])
    self.assertFalse(result.done)
    # The loop ends after the model's reply to its last request.
    result = await harness.step("cmd 2")
    self.assertTrue(result.done)
    self.assertEqual(result.observation, [])
    self.assertEqual(result.info, {"exit": "finished"})
    self.assertEqual(harness.replies, ["cmd 1", "cmd 2"])
    with self.assertRaisesRegex(RuntimeError, "over"):
      await harness.step("more")

  async def test_turn_limit_end_is_reported_as_truncated(self):
    """A loop that stops at its own turn limit marks the last step."""

    class _Limited(_ScriptedLoop):

      async def run_loop(self, environment, instruction):
        await super().run_loop(environment, instruction)
        self.turn_limit_reached = True
        self.agent_finished = False

    harness = _Limited(["obs 1"])
    await harness.reset(None, "t")
    result = await harness.step("cmd 1")
    self.assertTrue(result.done)
    self.assertEqual(result.info, {"exit": "finished", "truncated": True})

  async def test_non_completion_without_turn_limit_is_reported(self):
    """A loop that exits unfinished without hitting a turn limit marks it."""

    class _Aborted(_ScriptedLoop):

      async def run_loop(self, environment, instruction):
        await super().run_loop(environment, instruction)
        self.agent_finished = False

    harness = _Aborted(["obs 1"])
    await harness.reset(None, "t")
    result = await harness.step("cmd 1")
    self.assertTrue(result.done)
    self.assertEqual(result.info, {"exit": "finished", "agent_finished": False})

  async def test_call_order_errors(self):
    """step() before reset() and a second reset() are errors."""
    harness = _ScriptedLoop(["obs"])
    with self.assertRaisesRegex(RuntimeError, "reset"):
      await harness.step("x")
    await harness.reset(None, "t")
    with self.assertRaisesRegex(RuntimeError, "once"):
      await harness.reset(None, "t")
    await harness.close()

  async def test_rewritten_history_is_an_error(self):
    """A request that drops or edits earlier turns stops the episode."""
    harness = _ScriptedLoop(["obs 1", "obs 2", "obs 3"])
    harness.rewrite_at = 2
    await harness.reset(None, "t")
    await harness.step("a")
    with self.assertRaises(runtime.HistoryRewrittenError):
      await harness.step("b")
    self.assertTrue(harness._loop_task.done())

  async def test_dropped_reply_needs_opt_in_and_is_reported(self):
    """A request without the model's reply is allowed only when declared."""
    strict = _ScriptedLoop(["obs 1", "obs 2"])
    strict.drop_reply_at = 0
    await strict.reset(None, "t")
    with self.assertRaises(runtime.HistoryRewrittenError):
      await strict.step("bad")

    class _Lenient(_ScriptedLoop):
      DROPS_INVALID_REPLIES = True

    lenient = _Lenient(["obs 1", "obs 2", "obs 3"])
    lenient.drop_reply_at = 0
    await lenient.reset(None, "t")
    result = await lenient.step("bad")
    self.assertEqual(result.info, {"reply_dropped": True})
    self.assertEqual(result.observation, [{"role": "user", "content": "obs 1"}])
    result = await lenient.step("good")
    self.assertEqual(result.info, {})
    await lenient.close()

  async def test_edited_reply_is_still_an_error_with_opt_in(self):
    """Opting in does not allow changing the reply's text."""

    class _Edits(_ScriptedLoop):
      DROPS_INVALID_REPLIES = True

      async def run_loop(self, environment, instruction):
        await self.broker.call([{"role": "user", "content": "p"}])
        await self.broker.call([
            {"role": "user", "content": "p"},
            {"role": "assistant", "content": "edited"},
            {"role": "user", "content": "o"},
        ])

    harness = _Edits([])
    await harness.reset(None, "t")
    with self.assertRaises(runtime.HistoryRewrittenError):
      await harness.step("original")

  async def test_loop_errors_raise_instead_of_ending_as_done(self):
    """A crash in the stock loop is never graded as the agent's result."""
    harness = _ScriptedLoop(["obs 1", "obs 2"])
    harness.fail_at = 0
    await harness.reset(None, "t")
    with self.assertRaisesRegex(
        runtime.HarnessFailedError, "error: ValueError: parser crashed"
    ) as caught:
      await harness.step("a")
    self.assertIsInstance(caught.exception.__cause__, ValueError)
    with self.assertRaisesRegex(RuntimeError, "Episode is over"):
      await harness.step("b")

  async def test_loop_that_never_calls_the_model(self):
    harness = _ScriptedLoop([])
    with self.assertRaisesRegex(RuntimeError, "before its first model call"):
      await harness.reset(None, "t")

  async def test_step_timeout_stops_the_loop(self):
    """Tool execution longer than step_timeout_sec ends the episode."""
    harness = _ScriptedLoop(["obs 1", "obs 2"], step_timeout_sec=0.05)
    harness.hang_at = 0
    await harness.reset(None, "t")
    with self.assertRaisesRegex(runtime.HarnessFailedError, "timeout"):
      await harness.step("a")
    self.assertTrue(harness._loop_task.cancelled())

  async def test_close_cancels_a_waiting_loop(self):
    harness = _ScriptedLoop(["obs 1"])
    await harness.reset(None, "t")
    await harness.close()
    await harness.close()
    self.assertTrue(harness._loop_task.cancelled())


class Terminus2OptionsTest(unittest.IsolatedAsyncioTestCase):
  """Terminus2Harness configuration and its model stub."""

  def test_rejects_model_client_and_unlocked_options(self):
    """Only the harness picks the model client and the locked options."""
    for options in (
        {"llm_backend": "litellm"},
        {"api_base": "http://x"},
        {"enable_summarize": True},
        {"record_terminal_session": True},
    ):
      with self.subTest(options=options):
        with self.assertRaises(ValueError):
          terminus2.Terminus2Harness(**options)
    harness = terminus2.Terminus2Harness(
        enable_summarize=False, parser_name="json", max_turns=5
    )
    self.assertEqual(harness._options["max_turns"], 5)
    self.assertFalse(harness._options["enable_summarize"])

  async def test_broker_llm_sends_history_plus_prompt(self):
    """The stub forwards history + prompt and returns the reply text."""
    broker = runtime.ModelCallBroker()
    llm = terminus2._BrokerLLM(broker, context_limit=1000, output_limit=None)
    history = [
        {"role": "user", "content": "p1"},
        {"role": "assistant", "content": "r1"},
    ]
    call = asyncio.create_task(
        llm.call("p2", message_history=history, temperature=0.3)
    )
    pending = await broker.next_call()
    self.assertEqual(
        pending.messages, [*history, {"role": "user", "content": "p2"}]
    )
    pending.reply.set_result(runtime.ModelReply(text="r2"))
    response = await call
    self.assertEqual(response.content, "r2")
    self.assertEqual(llm.get_model_context_limit(), 1000)


def _reply(keystrokes: str = "", task_complete: bool = False) -> str:
  commands = [{"keystrokes": keystrokes, "duration": 0.5}] if keystrokes else []
  return json.dumps({
      "analysis": "a",
      "plan": "p",
      "commands": commands,
      "task_complete": task_complete,
  })


class _FakeTmuxSession:
  """Minimal async TmuxSession stub for testing Terminus-2 loop exits."""

  def __init__(self, *, die_after_send: bool = False):
    self.alive = True
    self._die_after_send = die_after_send

  async def is_session_alive(self) -> bool:
    return self.alive

  async def send_keys(
      self, keystrokes: str, *, block: bool = False, min_timeout_sec: float = 0
  ) -> None:
    del keystrokes, block, min_timeout_sec
    if self._die_after_send:
      self.alive = False

  async def get_incremental_output(self) -> str:
    return "$ "


class Terminus2ExitStatusTest(unittest.IsolatedAsyncioTestCase):
  """Tests Terminus2Harness completion vs max_turns vs dead-session signals."""

  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.environment = local_env.LocalEnvironment.create(
        self.tmp, self.tmp / "state"
    )
    self.addAsyncCleanup(self.environment.stop, delete=True)

  def _patch_session(self, session: _FakeTmuxSession):
    async def fake_setup(agent_self, environment):
      del environment
      agent_self._session = session

    return mock.patch.object(terminus2.Terminus2, "setup", fake_setup)

  async def test_confirmed_completion_on_last_turn_is_finished(self):
    """Confirming task_complete on the final turn is a normal finish."""
    with self._patch_session(_FakeTmuxSession()):
      harness = terminus2.Terminus2Harness(
          max_turns=2, suppress_max_turns_warning=True
      )
      await harness.reset(self.environment, "t")
      r1 = await harness.step(_reply(task_complete=True))
      self.assertFalse(r1.done)
      r2 = await harness.step(_reply(task_complete=True))
      self.assertTrue(r2.done)
      self.assertEqual(r2.info, {"exit": "finished"})
      self.assertEqual(harness.exit_status, "finished")
      self.assertTrue(harness.agent_finished)
      self.assertFalse(harness.turn_limit_reached)

  async def test_max_turns_without_completion_reports_truncated(self):
    """Exhausting max_turns sets truncated=True and agent_finished=False."""
    with self._patch_session(_FakeTmuxSession()):
      harness = terminus2.Terminus2Harness(
          max_turns=2, suppress_max_turns_warning=True
      )
      await harness.reset(self.environment, "t")
      r1 = await harness.step(_reply("ls\n"))
      self.assertFalse(r1.done)
      r2 = await harness.step(_reply("pwd\n"))
      self.assertTrue(r2.done)
      self.assertEqual(r2.info, {"exit": "finished", "truncated": True})
      self.assertEqual(harness.exit_status, "max_turns")
      self.assertFalse(harness.agent_finished)
      self.assertTrue(harness.turn_limit_reached)

  async def test_unconfirmed_completion_on_last_turn_reports_truncated(self):
    """First (unconfirmed) task_complete on the final turn is still truncated."""
    with self._patch_session(_FakeTmuxSession()):
      harness = terminus2.Terminus2Harness(
          max_turns=2, suppress_max_turns_warning=True
      )
      await harness.reset(self.environment, "t")
      r1 = await harness.step(_reply("ls\n"))
      self.assertFalse(r1.done)
      r2 = await harness.step(_reply(task_complete=True))
      self.assertTrue(r2.done)
      self.assertEqual(r2.info, {"exit": "finished", "truncated": True})
      self.assertEqual(harness.exit_status, "max_turns")
      self.assertFalse(harness.agent_finished)
      self.assertTrue(harness.turn_limit_reached)

  async def test_dead_session_reports_agent_finished_false(self):
    """A tmux session dying before confirmed finish sets agent_finished=False."""
    for first_reply in (_reply("exit\n"), _reply("exit\n", task_complete=True)):
      with self.subTest(first_reply=first_reply):
        with self._patch_session(_FakeTmuxSession(die_after_send=True)):
          harness = terminus2.Terminus2Harness(
              max_turns=5, suppress_max_turns_warning=True
          )
          await harness.reset(self.environment, "t")
          r1 = await harness.step(first_reply)
          self.assertTrue(r1.done)
          self.assertEqual(
              r1.info, {"exit": "finished", "agent_finished": False}
          )
          self.assertEqual(harness.exit_status, "session_ended")
          self.assertFalse(harness.agent_finished)
          self.assertFalse(harness.turn_limit_reached)


@unittest.skipIf(shutil.which("tmux") is None, "needs tmux")
class Terminus2HarnessLocalTest(unittest.IsolatedAsyncioTestCase):
  """Stock Terminus-2 with real tmux on this machine, model turns scripted."""

  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.environment = local_env.LocalEnvironment.create(
        self.tmp, self.tmp / "state"
    )
    self.addAsyncCleanup(self.environment.stop, delete=True)

  async def test_episode_with_command_and_confirmed_completion(self):
    """A command runs in tmux; completion needs Terminus-2's confirmation."""
    harness = terminus2.Terminus2Harness(step_timeout_sec=60)
    first = await harness.reset(self.environment, "Print a marker.")
    self.assertEqual(len(first), 1)
    self.assertEqual(first[0]["role"], "user")
    self.assertIn("Print a marker.", first[0]["content"])

    result = await harness.step(_reply("echo trellis-$((40+2))\n"))
    self.assertFalse(result.done)
    (observation,) = result.observation
    self.assertEqual(observation["role"], "user")
    self.assertIn("trellis-42", observation["content"])

    result = await harness.step(_reply(task_complete=True))
    self.assertFalse(result.done)
    self.assertIn("Are you sure", result.observation[0]["content"])

    result = await harness.step(_reply(task_complete=True))
    self.assertTrue(result.done)
    self.assertEqual(result.info, {"exit": "finished"})
    trajectory = self.environment.trial_paths.agent_dir / "trajectory.json"
    self.assertTrue(trajectory.exists())

  async def test_parse_errors_come_back_as_observations(self):
    harness = terminus2.Terminus2Harness(step_timeout_sec=60)
    await harness.reset(self.environment, "t")
    result = await harness.step("not json")
    self.assertFalse(result.done)
    self.assertIn("parsing errors", result.observation[0]["content"])
    await harness.close()


if __name__ == "__main__":
  unittest.main()
