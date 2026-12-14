"""Tests for harbor_env.harnesses.chat_proxy and openhands_sdk.

The stock OpenHands loop itself (agent-server in a sandbox) is covered by real
sandbox runs (see the CL description): its SDK is not a harbor_env
dependency.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import types
from typing import Any
import unittest
from unittest import mock
import urllib.error
import urllib.request

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
from harbor_env.harnesses import chat_proxy
from harbor_env.harnesses import openhands_sdk
from harbor_env.harnesses import runtime

# pylint: enable=g-import-not-at-top


def _post(port: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
  request = urllib.request.Request(
      f"http://127.0.0.1:{port}/v1/chat/completions",
      data=json.dumps(body).encode(),
      headers={"Content-Type": "application/json"},
  )
  try:
    with urllib.request.urlopen(request, timeout=10) as response:
      return response.status, json.loads(response.read())
  except urllib.error.HTTPError as e:
    return e.code, json.loads(e.read())


class _ProxyHarness(runtime.InterceptedHarness):
  """Sends each scripted request through a proxy; its loop is the client."""

  def __init__(self, requests, restore=True):
    super().__init__(step_timeout_sec=10)
    self._requests = requests
    self.proxy = None
    self._restore = restore
    self.responses = []

  async def run_loop(self, environment, instruction):
    del environment, instruction
    self.proxy = chat_proxy.ChatCompletionsProxy(
        self.broker, host="127.0.0.1", restore_replies=self._restore
    )
    port = await self.proxy.start()
    try:
      for body in self._requests:
        self.responses.append(await asyncio.to_thread(_post, port, body))
    finally:
      await self.proxy.close()


class _DroppingProxyHarness(_ProxyHarness):
  """A `_ProxyHarness` whose scripted requests may leave a reply out."""

  DROPS_INVALID_REPLIES = True


class RequestMessagesTest(unittest.TestCase):
  """Tests for `request_messages`."""

  def test_flattens_text_parts(self):
    body = {
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"},
                ],
            },
            {"role": "user", "content": "hi"},
        ]
    }
    self.assertEqual(
        chat_proxy.request_messages(body),
        [
            {"role": "system", "content": "ab"},
            {"role": "user", "content": "hi"},
        ],
    )

  def test_rejects_native_tools_and_streaming(self):
    msgs = [{"role": "user", "content": "x"}]
    for body in (
        {"messages": msgs, "tools": [{"type": "function"}]},
        {"messages": msgs, "stream": True},
        {"messages": [{"role": "tool", "content": "r"}]},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        {"messages": []},
    ):
      with self.assertRaises(chat_proxy.ProxyRequestError):
        chat_proxy.request_messages(body)


class ChatCompletionsProxyTest(unittest.IsolatedAsyncioTestCase):
  """Tests for `ChatCompletionsProxy` behind an `InterceptedHarness`."""

  async def test_turns_go_through_the_broker(self):
    sys_msg = {"role": "system", "content": "s"}
    user = {"role": "user", "content": "task"}
    obs = {"role": "user", "content": "result"}
    harness = _ProxyHarness([
        {"model": "m", "messages": [sys_msg, user]},
        # The harness re-rendered the reply ("\n\n" instead of "\n").
        {
            "model": "m",
            "messages": [
                sys_msg,
                user,
                {"role": "assistant", "content": "a\n\nb"},
                obs,
            ],
        },
    ])
    first = await harness.reset(None, "task")
    self.assertEqual(first, [sys_msg, user])
    step = await harness.step("a\nb")
    self.assertFalse(step.done)
    self.assertEqual(step.observation, [obs])
    step = await harness.step("done")
    self.assertTrue(step.done)
    self.assertEqual(harness.proxy.rerendered_replies, 1)
    status, body = harness.responses[0]
    self.assertEqual(status, 200)
    self.assertEqual(
        body["choices"][0]["message"], {"role": "assistant", "content": "a\nb"}
    )
    self.assertEqual(
        harness.responses[1][1]["choices"][0]["message"]["content"], "done"
    )

  async def test_dropped_reply_does_not_shift_restoring(self):
    sys_msg = {"role": "system", "content": "s"}
    err = {"role": "user", "content": "unknown tool"}
    obs = {"role": "user", "content": "r"}
    harness = _DroppingProxyHarness([
        {"messages": [sys_msg]},
        {"messages": [sys_msg, err]},  # reply "bad" dropped
        {
            "messages": [
                sys_msg,
                err,
                {"role": "assistant", "content": "x\n\ny"},
                obs,
            ]
        },
        {
            "messages": [
                sys_msg,
                err,
                {"role": "assistant", "content": "x\n\ny"},
                obs,
                {"role": "assistant", "content": "z"},
                obs,
            ]
        },
    ])
    await harness.reset(None, "task")
    step = await harness.step("bad")
    self.assertTrue(step.info.get("reply_dropped"))
    step = await harness.step("x\ny")
    self.assertEqual(step.observation, [obs])
    step = await harness.step("z")
    self.assertEqual(step.observation, [obs])
    self.assertEqual(harness.proxy.rerendered_replies, 1)
    await harness.close()

  async def test_rerendered_reply_without_restore_is_a_rewrite(self):
    sys_msg = {"role": "system", "content": "s"}
    harness = _ProxyHarness(
        [
            {"messages": [sys_msg]},
            {
                "messages": [
                    sys_msg,
                    {"role": "assistant", "content": "a\n\nb"},
                    {"role": "user", "content": "r"},
                ]
            },
        ],
        restore=False,
    )
    await harness.reset(None, "task")
    with self.assertRaises(runtime.HistoryRewrittenError):
      await harness.step("a\nb")

  async def test_rewritten_earlier_reply_is_not_restored(self):
    """A reply the harness later summarizes is a rewrite, not a re-render."""
    sys_msg = {"role": "system", "content": "s"}
    obs = {"role": "user", "content": "r"}
    harness = _ProxyHarness([
        {"messages": [sys_msg]},
        {
            "messages": [
                sys_msg,
                {"role": "assistant", "content": "a\n\nb"},
                obs,
            ]
        },
        {
            "messages": [
                sys_msg,
                {"role": "assistant", "content": "SUMMARY"},
                obs,
                {"role": "assistant", "content": "c"},
                obs,
            ]
        },
    ])
    await harness.reset(None, "task")
    step = await harness.step("a\nb")  # re-rendered reply: restored
    self.assertEqual(step.observation, [obs])
    with self.assertRaises(runtime.HistoryRewrittenError):
      await harness.step("c")

  async def test_bad_request_is_400_and_close_drops_pending_calls(self):
    harness = _ProxyHarness([
        {"messages": [{"role": "user", "content": "x"}], "stream": True},
        {"messages": [{"role": "user", "content": "x"}]},
    ])
    await harness.reset(None, "task")
    self.assertEqual(harness.responses[0][0], 400)
    # A call is pending; closing must not hang.
    await asyncio.wait_for(harness.close(), timeout=10)


class _CancellingHarness(runtime.InterceptedHarness):
  """Its loop ends while the trainer samples, cancelling the pending call."""

  async def run_loop(self, environment, instruction):
    del environment, instruction
    call = asyncio.create_task(
        self.broker.call([{"role": "user", "content": "q"}])
    )
    await asyncio.sleep(0.05)
    call.cancel()  # e.g. the proxy closing its connection handlers
    raise RuntimeError("agent-server disconnected")


class LoopEndsDuringSamplingTest(unittest.IsolatedAsyncioTestCase):

  async def test_step_reports_a_harness_failure(self):
    harness = _CancellingHarness(step_timeout_sec=10)
    await harness.reset(None, "task")
    await asyncio.sleep(0.2)  # the loop ends while the trainer "samples"
    with self.assertRaisesRegex(
        runtime.HarnessFailedError, "agent-server disconnected"
    ):
      await harness.step("reply")


class _Result:
  """A Harbor `ExecResult` stand-in."""

  def __init__(self, return_code, stdout="", stderr=""):
    self.return_code = return_code
    self.stdout = stdout
    self.stderr = stderr


class _FakeSandbox:
  """Answers the harness's agent-server start and `hostname -i` commands."""

  def __init__(self, healthy):
    self.commands = []
    self._healthy = healthy

  async def exec(self, command, timeout_sec=None):
    del timeout_sec
    self.commands.append(command)
    if command == "hostname -i":
      return _Result(0, "10.0.0.7\n")
    return _Result(0) if self._healthy else _Result(1, "boom")


class OpenHandsSdkHarnessTest(unittest.IsolatedAsyncioTestCase):
  """Tests for `OpenHandsSdkHarness` parts that need no OpenHands SDK."""

  async def test_start_server(self):
    sandbox = _FakeSandbox(healthy=True)
    harness = openhands_sdk.OpenHandsSdkHarness(server_port=9000)
    url = await harness.start_server(sandbox)
    self.assertEqual(url, "http://10.0.0.7:9000")
    self.assertIn(
        "/oh/openhands-agent-server --host 0.0.0.0 --port 9000",
        sandbox.commands[0],
    )
    self.assertTrue(harness.DROPS_INVALID_REPLIES)

  async def test_start_server_failure(self):
    harness = openhands_sdk.OpenHandsSdkHarness()
    with self.assertRaisesRegex(RuntimeError, "boom"):
      await harness.start_server(_FakeSandbox(healthy=False))


class _Response:

  def __init__(self, status_code, body=None):
    self.status_code = status_code
    self._body = body or {}

  def raise_for_status(self):
    if self.status_code >= 400:
      raise RuntimeError(f"HTTP {self.status_code}")

  def json(self):
    return self._body


class _FakeClient:
  """agent-server API: `run` makes one model call through the proxy."""

  def __init__(self, sdk):
    self._sdk = sdk
    self.closed = False

  def post(self, url, timeout=None):
    self._sdk.run_timeouts.append(timeout)
    base = self._sdk.llm_kwargs["base_url"].replace("0.0.0.0", "127.0.0.1")
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(
            {"messages": [{"role": "user", "content": "task"}]}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
      response.read()
    return _Response(200)

  def get(self, url):
    del url
    return _Response(200, {"execution_status": self._sdk.final_status})

  def close(self):
    self.closed = True


def _fake_sdk(final_status="finished", conversation_error=None):
  """Fake `openhands.sdk` and `pydantic` modules for `run_loop`."""
  sdk = types.SimpleNamespace(
      final_status=final_status,
      llm_kwargs={},
      run_timeouts=[],
      conversations=[],
      workspaces=[],
  )

  def llm(**kwargs):
    sdk.llm_kwargs = kwargs
    return kwargs

  class Workspace:

    def __init__(self, host, working_dir):
      del host, working_dir
      self.client = _FakeClient(sdk)
      sdk.workspaces.append(self)

  def conversation(**kwargs):
    if conversation_error is not None:
      raise conversation_error
    conv = types.SimpleNamespace(
        id="c1",
        send_message=lambda text: None,
        closed=False,
        workspace=kwargs["workspace"],
    )

    def close():
      conv.closed = True
      conv.workspace.client.close()

    conv.close = close
    sdk.conversations.append(conv)
    return conv

  module = types.ModuleType("openhands.sdk")
  module.Agent = lambda **kwargs: kwargs
  module.Tool = lambda **kwargs: kwargs
  module.LLM = llm
  module.RemoteWorkspace = Workspace
  module.Conversation = conversation
  pydantic = types.ModuleType("pydantic")
  pydantic.SecretStr = str
  modules = {
      "openhands": types.ModuleType("openhands"),
      "openhands.sdk": module,
      "pydantic": pydantic,
  }
  return sdk, modules


class OpenHandsSdkRunLoopTest(unittest.IsolatedAsyncioTestCase):
  """`run_loop` against a fake SDK: status contract and cleanup."""

  def _harness(self):
    return openhands_sdk.OpenHandsSdkHarness(
        proxy_host="127.0.0.1", step_timeout_sec=10
    )

  async def test_finished_or_max_iterations_ends_cleanly(self):
    for status in ("finished", "running"):  # running: max_iterations hit
      with self.subTest(status=status):
        sdk, modules = _fake_sdk(final_status=status)
        with mock.patch.dict(sys.modules, modules):
          harness = self._harness()
          await harness.reset(_FakeSandbox(healthy=True), "task")
          step = await harness.step("done")
        self.assertTrue(step.done)
        self.assertEqual(sdk.llm_kwargs["timeout"], 6 * 3600)
        self.assertEqual(sdk.run_timeouts, [None])
        self.assertTrue(sdk.conversations[0].closed)
        self.assertTrue(sdk.workspaces[0].client.closed)

  async def test_error_or_stuck_is_a_harness_failure(self):
    for status in ("error", "stuck"):
      with self.subTest(status=status):
        sdk, modules = _fake_sdk(final_status=status)
        with mock.patch.dict(sys.modules, modules):
          harness = self._harness()
          await harness.reset(_FakeSandbox(healthy=True), "task")
          with self.assertRaisesRegex(runtime.HarnessFailedError, status):
            await harness.step("done")
        self.assertTrue(sdk.conversations[0].closed)

  async def test_setup_failure_closes_the_proxy_and_client(self):
    sdk, modules = _fake_sdk(conversation_error=OSError("no agent-server"))
    with mock.patch.dict(sys.modules, modules):
      harness = self._harness()
      with self.assertRaisesRegex(RuntimeError, "no agent-server"):
        await harness.reset(_FakeSandbox(healthy=True), "task")
    self.assertIsNone(harness.proxy._server)
    self.assertTrue(sdk.workspaces[0].client.closed)


if __name__ == "__main__":
  unittest.main()
