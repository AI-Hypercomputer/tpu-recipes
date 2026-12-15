"""Harness equivalence: Terminus2Harness vs stock Terminus-2 on scripted turns.

M1 exit criterion 4: given the same model replies, our harness must send the
model exactly the requests stock Terminus-2 sends, and type exactly the same
keystrokes. The reference arm is stock `Terminus2` as `harbor run` configures
it for a vLLM endpoint (LiteLLM backend, `hosted_vllm/...` with `model_info`,
`record_terminal_session=False`, other options at their defaults), with
`litellm.acompletion` answered by LiteLLM's own `mock_response`; its requests
are the `messages` LiteLLM would send to the API. Our arm is
`Terminus2Harness` driven through reset()/step(); its requests are what the
trainer receives. Both arms run in the same directory against real tmux, one
after the other.

The script covers several commands per turn, long output (truncated by
Terminus-2), a parse error, a parser warning, an empty turn, and completion
that is confirmed, withdrawn, then confirmed again.
"""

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
from harbor.agents.terminus_2 import tmux_session
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms import lite_llm
from harbor.models.agent.context import AgentContext
import local_env
from harbor_env.harnesses import terminus2

# pylint: enable=g-import-not-at-top

_INSTRUCTION = "Create notes.txt containing the word ready, then finish."
# Stands in for model latency between turns in both arms, so command output has
# settled on screen before the next capture. The login shell's startup no
# longer races the first capture: LocalEnvironment waits for its prompt.
_MODEL_LATENCY_SEC = 0.5


def _reply(
    *keystrokes: str, task_complete: bool = False, prefix: str = ""
) -> str:
  return prefix + json.dumps({
      "analysis": "scripted analysis",
      "plan": "scripted plan",
      "commands": [{"keystrokes": k, "duration": 0.3} for k in keystrokes],
      "task_complete": task_complete,
  })


# One model reply per Terminus-2 request, in order.
_SCRIPT = (
    _reply("echo hello-trellis\n", "pwd\n"),  # two commands
    # One 12 KB line (> Terminus-2's 10 KB limit): its output is truncated.
    _reply("head -c 12000 /dev/zero | tr '\\0' x; echo\n"),
    "this is not json",  # parse error
    "Sure! " + _reply("echo ready > notes.txt\n"),  # warning: extra text
    _reply(),  # no commands
    _reply(task_complete=True),  # asks for confirmation
    _reply("cat notes.txt\n"),  # withdraws completion
    _reply(task_complete=True),  # asks again
    _reply(task_complete=True),  # confirmed: the loop ends
)


class _KeystrokeLog:
  """Records every `TmuxSession.send_keys` call (what the agent types)."""

  def __init__(self) -> None:
    self.calls: list[dict[str, Any]] = []
    self._send_keys = tmux_session.TmuxSession.send_keys

  def __enter__(self) -> _KeystrokeLog:
    log, original = self, self._send_keys

    async def send_keys(session, keys, *args, **kwargs):
      log.calls.append({"keys": keys, "args": args, "kwargs": kwargs})
      return await original(session, keys, *args, **kwargs)

    self._patch = mock.patch.object(
        tmux_session.TmuxSession, "send_keys", send_keys
    )
    self._patch.start()
    return self

  def __exit__(self, *exc_info: Any) -> None:
    self._patch.stop()


@unittest.skipIf(shutil.which("tmux") is None, "needs tmux")
class Terminus2EquivalenceTest(unittest.IsolatedAsyncioTestCase):
  """Same scripted replies -> same requests and keystrokes in both arms."""

  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.workdir = self.root / "work"

  def _fresh_workdir(self) -> None:
    shutil.rmtree(self.workdir, ignore_errors=True)
    self.workdir.mkdir()

  async def _stock_arm(self) -> tuple[list[list[dict[str, Any]]], list[Any]]:
    """Stock Terminus-2 + LiteLLM; returns the API requests and keystrokes."""
    self._fresh_workdir()
    environment = local_env.LocalEnvironment.create(
        self.workdir, self.root / "stock"
    )
    requests: list[list[dict[str, Any]]] = []
    replies = iter(_SCRIPT)
    acompletion = lite_llm.litellm.acompletion

    async def fake_acompletion(**kwargs):
      requests.append([dict(m) for m in kwargs["messages"]])
      await asyncio.sleep(_MODEL_LATENCY_SEC)
      return await acompletion(**kwargs, mock_response=next(replies))

    agent = Terminus2(
        logs_dir=environment.trial_paths.agent_dir,
        model_name="hosted_vllm/policy",
        api_base="http://127.0.0.1:9/v1",  # never contacted (mock_response)
        model_info={
            "max_input_tokens": 65536,
            "max_output_tokens": 8192,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
        record_terminal_session=False,
    )
    try:
      with _KeystrokeLog() as keys, mock.patch.object(
          lite_llm.litellm, "acompletion", fake_acompletion
      ):
        await agent.setup(environment)
        await agent.run(_INSTRUCTION, environment, AgentContext())
    finally:
      await environment.stop(delete=True)
    return requests, keys.calls

  async def _our_arm(self) -> tuple[list[list[dict[str, Any]]], list[Any]]:
    """Terminus2Harness via reset()/step(); returns requests and keystrokes."""
    self._fresh_workdir()
    environment = local_env.LocalEnvironment.create(
        self.workdir, self.root / "ours"
    )
    harness = terminus2.Terminus2Harness(step_timeout_sec=120)
    requests: list[list[dict[str, Any]]] = []
    try:
      with _KeystrokeLog() as keys:
        history = await harness.reset(environment, _INSTRUCTION)
        requests.append(history)
        for i, text in enumerate(_SCRIPT):
          await asyncio.sleep(_MODEL_LATENCY_SEC)
          result = await harness.step(text)
          if result.done:
            self.assertEqual(i, len(_SCRIPT) - 1, result.info)
            break
          history = [
              *history,
              {"role": "assistant", "content": text},
              *result.observation,
          ]
          requests.append(history)
    finally:
      await harness.close()
      await environment.stop(delete=True)
    return requests, keys.calls

  async def test_same_requests_and_keystrokes(self):
    """Both arms send identical model requests and type identical keys."""
    stock_requests, stock_keys = await self._stock_arm()
    our_requests, our_keys = await self._our_arm()

    self.assertEqual(len(stock_requests), len(_SCRIPT))
    self.assertEqual(len(our_requests), len(stock_requests))
    for i, (ours, stock) in enumerate(zip(our_requests, stock_requests)):
      self.assertEqual(ours, stock, f"request {i} differs")
    self.assertEqual(our_keys, stock_keys)

    # The script reached every branch it is meant to cover.
    last = stock_requests[-1]
    prompts = [m["content"] for m in last if m["role"] == "user"]
    self.assertIn("hello-trellis", prompts[1])
    self.assertIn("output limited to 10000 bytes", prompts[2])
    self.assertIn("parsing errors", prompts[3])
    self.assertIn("WARNINGS", prompts[4])
    self.assertEqual(sum("Are you sure" in p for p in prompts), 2)
    self.assertTrue((self.workdir / "notes.txt").exists())


if __name__ == "__main__":
  unittest.main()
