"""Tests for harbor_env.harnesses.mini_swe_agent.

The protocol, command runner and config checks run anywhere. The tests that
need `mini-swe-agent` (a real worker, and equivalence with stock
mini-swe-agent) skip without it; run them where it is installed, e.g. in the
prebuilt driver image.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import pathlib
import shutil
import socket
import sys
import tempfile
import textwrap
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
_TESTS = os.path.dirname(os.path.abspath(__file__))
if _TESTS not in sys.path:
  sys.path.append(_TESTS)

# pylint: disable=g-import-not-at-top
import local_env
from harbor_env.harnesses import mini_swe_agent
from harbor_env.harnesses import mini_swe_agent_worker as worker
from harbor_env.harnesses import runtime

# pylint: enable=g-import-not-at-top

_HAS_MSWEA = importlib.util.find_spec("minisweagent") is not None
# An interpreter for the stand-in worker (Blaze's embedded one has no path).
_PYTHON = sys.executable or shutil.which("python3")

# A stand-in worker: standard library only, same framing as the real one.
_FAKE_WORKER = textwrap.dedent("""\
    import json, socket, struct, sys
    H = struct.Struct("!I")
    sock = socket.socket(fileno=int(sys.argv[2]))
    def send(m):
      p = json.dumps(m).encode(); sock.sendall(H.pack(len(p)) + p)
    def recv():
      def read(n):
        b = b""
        while len(b) < n:
          c = sock.recv(n - len(b))
          if not c: raise EOFError
          b += c
        return b
      return json.loads(read(H.unpack(read(H.size))[0]))
    start = recv()
    msgs = [{"role": "system", "content": "sys " + start["platform"]["system"]},
            {"role": "user", "content": start["instruction"]}]
    send({"type": "model", "messages": msgs})
    reply = recv()["content"]
    send({"type": "exec", "command": reply, "cwd": "", "timeout": 10,
          "env": {"FOO": "bar"}})
    out = recv()["result"]
    msgs += [{"role": "assistant", "content": reply, "tool_calls": None},
             {"role": "user", "content": "rc=%d %s" % (out["returncode"],
                                                       out["output"])}]
    send({"type": "model", "messages": msgs})
    recv()
    send({"type": "done", "exit_status": "Submitted", "submission": "ok"})
""")


class _HarnessTestCase(unittest.IsolatedAsyncioTestCase):
  """Gives each test a local Harbor environment in a fresh directory."""

  def setUp(self):
    """Creates the work directory and the environment."""
    super().setUp()
    tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.workdir = tmp / "work"
    self.workdir.mkdir()
    self.env = local_env.LocalEnvironment.create(self.workdir, tmp / "state")


class FramingTest(unittest.IsolatedAsyncioTestCase):
  """Tests for the length-prefixed JSON frames."""

  async def test_sync_and_async_round_trip(self):
    """Frames cross between the blocking and asyncio sides intact."""
    a, b = socket.socketpair()
    a.setblocking(False)
    with a, b:
      worker.send_frame(b, {"type": "model", "messages": ["x" * 100000]})
      self.assertEqual(
          await worker.recv_frame_async(a),
          {"type": "model", "messages": ["x" * 100000]},
      )
      await worker.send_frame_async(a, {"type": "model_result", "content": "é"})
      self.assertEqual(
          worker.recv_frame(b), {"type": "model_result", "content": "é"}
      )
      b.close()
      with self.assertRaises(EOFError):
        await worker.recv_frame_async(a)


class ConfigTest(unittest.TestCase):
  """Tests for the config overrides the harness accepts."""

  def test_rejects_model_client_and_owned_keys(self):
    """The model client and trajectory path belong to the harness."""
    for config in (
        {"model": {"model_class": "litellm"}},
        {"model": {"model_kwargs": {"api_base": "x"}}},
        {"agent": {"output_path": "/tmp/x"}},
        {"environment": {"environment_class": "docker"}},
        {"run": {}},
    ):
      with self.subTest(config=config), self.assertRaises(ValueError):
        mini_swe_agent.MiniSweAgentHarness(config=config)

  def test_accepts_agent_and_environment_overrides(self):
    """Agent and environment settings pass through; the model is pinned."""
    h = mini_swe_agent.MiniSweAgentHarness(
        model_name="m",
        config={"agent": {"step_limit": 5}, "environment": {"timeout": 9}},
    )
    self.assertEqual(h._config["agent"], {"step_limit": 5})  # pylint: disable=protected-access
    self.assertEqual(
        h._config["model"], {"model_name": "m", "cost_tracking": "ignore_errors"}  # pylint: disable=protected-access
    )


class ExecTest(_HarnessTestCase):
  """Tests for running worker commands in the sandbox."""

  async def _exec(self, command, timeout=10, env=None):
    return await mini_swe_agent.MiniSweAgentHarness._exec(  # pylint: disable=protected-access
        self.env,
        {"command": command, "cwd": "", "timeout": timeout, "env": env or {}},
    )

  async def test_merges_stderr_and_keeps_the_exit_code(self):
    """Output is stdout+stderr with the env applied; exit code kept."""
    result = await self._exec(
        "echo out; echo err >&2; echo $FOO; exit 3", env={"FOO": "bar"}
    )
    self.assertEqual(
        result,
        {"output": "out\nerr\nbar\n", "returncode": 3, "exception_info": ""},
    )

  async def test_timeout_matches_local_environment(self):
    """A timed-out command reports like mini-swe-agent's LocalEnvironment."""
    result = await self._exec("echo started; sleep 5", timeout=1)
    self.assertEqual(result["returncode"], -1)
    self.assertEqual(result["output"], "started\n")
    self.assertEqual(
        result["exception_info"],
        "An error occurred while executing the command: Command 'echo"
        " started; sleep 5' timed out after 1 seconds",
    )

  async def test_cuts_huge_output_in_the_middle(self):
    """Output over the cap keeps its head and tail, so the frame fits."""
    result = await self._exec(
        "printf START; head -c 1200000 /dev/zero | tr '\\0' a; printf END"
    )
    output = result["output"]
    cap = mini_swe_agent._MAX_COMMAND_OUTPUT_CHARS  # pylint: disable=protected-access
    self.assertTrue(output.startswith("STARTa"))
    self.assertTrue(output.endswith("aEND"))
    self.assertIn(f"\n... [{1200008 - cap} chars omitted] ...\n", output)
    self.assertLess(len(output), cap + 100)
    self.assertEqual(result["returncode"], 0)


class ServeExitStatusTest(_HarnessTestCase):
  """Tests MiniSweAgentHarness exit-status signaling without a subprocess."""

  async def _run_with_exit_status(self, exit_status: str, submission: str = ""):
    """Drives `_serve()` over a socketpair and returns the harness and step."""
    parent, child = socket.socketpair()
    parent.setblocking(False)
    child.setblocking(False)

    class _InProcessHarness(mini_swe_agent.MiniSweAgentHarness):

      async def run_loop(self, environment, instruction):
        del instruction
        await self._serve(parent, environment)

    async def fake_worker():
      await worker.send_frame_async(
          child,
          {
              "type": "model",
              "messages": [{"role": "user", "content": "do it"}],
          },
      )
      await worker.recv_frame_async(child)
      await worker.send_frame_async(
          child,
          {
              "type": "done",
              "exit_status": exit_status,
              "submission": submission,
          },
      )

    worker_task = asyncio.create_task(fake_worker())
    harness = _InProcessHarness(step_timeout_sec=10)
    try:
      await harness.reset(self.env, "do it")
      step = await harness.step("reply")
      await worker_task
      return harness, step
    finally:
      await harness.close()
      parent.close()
      child.close()

  async def test_submitted_exit_is_finished(self):
    h, step = await self._run_with_exit_status("Submitted", "ok")
    self.assertTrue(step.done)
    self.assertEqual(step.info, {"exit": "finished"})
    self.assertTrue(h.agent_finished)
    self.assertFalse(h.turn_limit_reached)
    self.assertEqual((h.exit_status, h.submission), ("Submitted", "ok"))

  async def test_limits_exceeded_marks_truncated(self):
    h, step = await self._run_with_exit_status("LimitsExceeded")
    self.assertTrue(step.done)
    self.assertEqual(step.info, {"exit": "finished", "truncated": True})
    self.assertTrue(h.turn_limit_reached)
    self.assertFalse(h.agent_finished)
    self.assertEqual(h.exit_status, "LimitsExceeded")

  async def test_other_non_submitted_exit_marks_agent_not_finished(self):
    h, step = await self._run_with_exit_status("UserInterruption")
    self.assertTrue(step.done)
    self.assertEqual(step.info, {"exit": "finished", "agent_finished": False})
    self.assertFalse(h.turn_limit_reached)
    self.assertFalse(h.agent_finished)
    self.assertEqual(h.exit_status, "UserInterruption")


@unittest.skipUnless(_PYTHON, "needs a Python interpreter path")
class FakeWorkerTest(_HarnessTestCase):
  """The harness's side of the protocol, against a stand-in worker."""

  async def test_turns_go_through_the_broker(self):
    """Model calls reach the broker; commands run in the environment."""
    fake = self.workdir.parent / "fake_worker.py"
    fake.write_text(_FAKE_WORKER)
    with mock.patch.object(mini_swe_agent, "WORKER_PATH", fake):
      h = mini_swe_agent.MiniSweAgentHarness(
          python_executable=_PYTHON, step_timeout_sec=30
      )
      first = await h.reset(self.env, "do it")
      self.assertEqual(first[1], {"role": "user", "content": "do it"})
      self.assertTrue(first[0]["content"].startswith("sys "))
      step = await h.step("echo $FOO")
      # `tool_calls` was dropped, so the history check passed.
      self.assertEqual(
          step.observation, [{"role": "user", "content": "rc=0 bar\n"}]
      )
      self.assertFalse(step.done)
      step = await h.step("bye")
      self.assertTrue(step.done)
      self.assertEqual(step.info, {"exit": "finished"})
      self.assertTrue(h.agent_finished)
      self.assertFalse(h.turn_limit_reached)
      self.assertEqual((h.exit_status, h.submission), ("Submitted", "ok"))
      await h.close()

  async def test_limits_exceeded_marks_truncated(self):
    """`LimitsExceeded` emits truncated=True and agent_finished=False."""
    fake = self.workdir.parent / "limits_worker.py"
    fake.write_text(
        _FAKE_WORKER.replace(
            '{"type": "done", "exit_status": "Submitted", "submission": "ok"}',
            '{"type": "done", "exit_status": "LimitsExceeded",'
            ' "submission": ""}',
        )
    )
    with mock.patch.object(mini_swe_agent, "WORKER_PATH", fake):
      h = mini_swe_agent.MiniSweAgentHarness(
          python_executable=_PYTHON, step_timeout_sec=30
      )
      await h.reset(self.env, "do it")
      await h.step("true")
      step = await h.step("bye")
      self.assertTrue(step.done)
      self.assertEqual(step.info, {"exit": "finished", "truncated": True})
      self.assertTrue(h.turn_limit_reached)
      self.assertFalse(h.agent_finished)
      self.assertEqual(h.exit_status, "LimitsExceeded")
      await h.close()

  async def test_non_submitted_exit_marks_agent_not_finished(self):
    """Other non-Submitted exits emit agent_finished=False without truncated."""
    fake = self.workdir.parent / "interrupted_worker.py"
    fake.write_text(
        _FAKE_WORKER.replace(
            '{"type": "done", "exit_status": "Submitted", "submission": "ok"}',
            '{"type": "done", "exit_status": "UserInterruption",'
            ' "submission": ""}',
        )
    )
    with mock.patch.object(mini_swe_agent, "WORKER_PATH", fake):
      h = mini_swe_agent.MiniSweAgentHarness(
          python_executable=_PYTHON, step_timeout_sec=30
      )
      await h.reset(self.env, "do it")
      await h.step("true")
      step = await h.step("bye")
      self.assertTrue(step.done)
      self.assertEqual(step.info, {"exit": "finished", "agent_finished": False})
      self.assertFalse(h.turn_limit_reached)
      self.assertFalse(h.agent_finished)
      self.assertEqual(h.exit_status, "UserInterruption")
      await h.close()

  async def test_worker_output_is_drained_while_it_runs(self):
    """A worker that prints a lot keeps going; its output lands in a log."""
    noise = "noise\n" * 100000  # 600 KB, more than the pipe buffers hold.
    fake = self.workdir.parent / "noisy_worker.py"
    fake.write_text(
        _FAKE_WORKER.replace(
            "start = recv()\n",
            f"start = recv()\nsys.stdout.write({noise!r});"
            " sys.stdout.flush()\n",
        )
    )
    with mock.patch.object(mini_swe_agent, "WORKER_PATH", fake):
      h = mini_swe_agent.MiniSweAgentHarness(
          python_executable=_PYTHON, step_timeout_sec=10
      )
      await h.reset(self.env, "do it")
      await h.step("true")
      step = await h.step("bye")
      self.assertTrue(step.done)
      await h.close()
    log = self.env.trial_paths.agent_dir / "mini-swe-agent.txt"
    self.assertEqual(log.read_text(), noise)
    self.assertTrue(h.worker_output.endswith("noise\n"))
    self.assertLessEqual(len(h.worker_output), 20000)

  async def test_worker_exit_reports_code_and_output(self):
    """A worker that dies early shows its exit code and last output."""
    fake = self.workdir.parent / "crash.py"
    fake.write_text(
        "import sys\nprint('Traceback: no module named minisweagent',"
        " file=sys.stderr)\nsys.exit(3)\n"
    )
    with mock.patch.object(mini_swe_agent, "WORKER_PATH", fake):
      h = mini_swe_agent.MiniSweAgentHarness(python_executable=_PYTHON)
      with self.assertRaisesRegex(
          RuntimeError,
          r"worker exited with code 3 \(log: .*mini-swe-agent\.txt\):\n"
          r"Traceback: no module named minisweagent",
      ):
        await h.reset(self.env, "x")
      await h.close()

  async def test_close_kills_the_worker(self):
    """close() ends a loop that waits on the trainer."""
    fake = self.workdir.parent / "hang.py"
    fake.write_text(_FAKE_WORKER)
    with mock.patch.object(mini_swe_agent, "WORKER_PATH", fake):
      h = mini_swe_agent.MiniSweAgentHarness(python_executable=_PYTHON)
      await h.reset(self.env, "x")
      await h.close()
    self.assertTrue(h._loop_task.done())  # pylint: disable=protected-access


# Scripted replies covering a normal command, a failing command with stderr,
# two kinds of format errors, long output, a timeout and submission.
_SCRIPT = (
    (
        "THOUGHT: look around\n\n```mswea_bash_command\nls -1 && echo err >&2"
        " && false\n```"
    ),
    "I think I am done.",
    "```mswea_bash_command\necho a\n```\n```mswea_bash_command\necho b\n```",
    "```mswea_bash_command\npython3 -c \"print('x' * 12000)\"\n```",
    "```mswea_bash_command\necho slow && sleep 5\n```",
    (
        "```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT &&"
        " echo patch\n```"
    ),
)
_CONFIG = {"agent": {"step_limit": 20}, "environment": {"timeout": 2}}
_MODEL = "openai/policy"
_TASK = "Fix the bug in a.py."


def _role_content(messages):
  return [{"role": m["role"], "content": m["content"]} for m in messages]


@unittest.skipUnless(_HAS_MSWEA, "needs mini-swe-agent")
class EquivalenceTest(_HarnessTestCase):
  """Same scripted replies -> same requests as stock mini-swe-agent."""

  def _stock(self, workdir):
    """Runs stock mini-swe-agent with a mocked LiteLLM; returns requests."""
    # pylint: disable=g-import-not-at-top
    import litellm
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    from minisweagent.utils.serialize import recursive_merge
    # pylint: enable=g-import-not-at-top

    config = recursive_merge(
        get_config_from_spec("mini_textbased"),
        _CONFIG,
        {
            "model": {"model_name": _MODEL, "cost_tracking": "ignore_errors"},
            "environment": {"cwd": str(workdir)},
        },
    )
    requests = []
    real = litellm.completion

    def completion(**kwargs):
      requests.append(_role_content(kwargs["messages"]))
      return real(**{**kwargs, "mock_response": _SCRIPT[len(requests) - 1]})

    with mock.patch.object(litellm, "completion", completion):
      agent = DefaultAgent(
          LitellmTextbasedModel(**config["model"]),
          LocalEnvironment(**config["environment"]),
          **config["agent"],
      )
      extra = agent.run(_TASK)
    return requests, (extra.get("exit_status"), extra.get("submission"))

  async def _ours(self, harness):
    """Runs our harness with the script; returns its requests and result."""
    requests = [await harness.reset(self.env, _TASK)]
    for text in _SCRIPT:
      step = await harness.step(text)
      if step.done:
        break
      reply = (
          []
          if step.info.get("reply_dropped")
          else [{"role": "assistant", "content": text}]
      )
      requests.append([*requests[-1], *reply, *step.observation])
    await harness.close()
    return requests, (harness.exit_status, harness.submission)

  def _seed(self, workdir):
    """Writes the same files into a work directory."""
    (workdir / "a.py").write_text("print(1)\n")
    (workdir / "b.txt").write_text("b\n")

  async def test_requests_and_result_match_stock(self):
    """Every model request and the submission equal stock mini-swe-agent's."""
    stock_dir = self.workdir.parent / "stock"
    stock_dir.mkdir()
    self._seed(stock_dir)
    self._seed(self.workdir)
    stock_requests, stock_result = await asyncio.to_thread(
        self._stock, stock_dir
    )
    ours, result = await self._ours(
        mini_swe_agent.MiniSweAgentHarness(model_name=_MODEL, config=_CONFIG)
    )
    self.assertEqual(len(stock_requests), len(_SCRIPT))
    self.assertEqual(stock_result, ("Submitted", "patch\n"))
    for i, (theirs, mine) in enumerate(zip(stock_requests, ours)):
      self.assertEqual(theirs, mine, f"request {i}")
    self.assertEqual(len(ours), len(stock_requests))
    self.assertEqual(result, stock_result)

  async def test_negative_control_detects_a_changed_observation(self):
    """One extra space in an observation is caught."""
    self._seed(self.workdir)
    stock_dir = self.workdir.parent / "stock"
    stock_dir.mkdir()
    self._seed(stock_dir)
    stock_requests, _ = await asyncio.to_thread(self._stock, stock_dir)
    real_exec = mini_swe_agent.MiniSweAgentHarness._exec  # pylint: disable=protected-access

    async def changed(environment, request):
      result = await real_exec(environment, request)
      return {**result, "output": result["output"] + " "}

    with mock.patch.object(
        mini_swe_agent.MiniSweAgentHarness, "_exec", staticmethod(changed)
    ):
      ours, _ = await self._ours(
          mini_swe_agent.MiniSweAgentHarness(model_name=_MODEL, config=_CONFIG)
      )
    self.assertNotEqual(stock_requests[1], ours[1])


@unittest.skipUnless(_HAS_MSWEA, "needs mini-swe-agent")
class HistoryTest(_HarnessTestCase):
  """Tests for mini-swe-agent's history in the trainer's view."""

  async def test_only_unparsable_replies_are_dropped(self):
    """Format errors drop the reply; other turns keep it."""
    h = mini_swe_agent.MiniSweAgentHarness(config=_CONFIG)
    await h.reset(self.env, _TASK)
    dropped = []
    for text in _SCRIPT:
      try:
        step = await h.step(text)
      except runtime.HistoryRewrittenError:
        self.fail("mini-swe-agent rewrote its history")
      if step.done:
        break
      dropped.append(bool(step.info.get("reply_dropped")))
    # Replies 1 (no action) and 2 (two actions) are format errors.
    self.assertEqual(dropped, [False, True, True, False, False])
    self.assertEqual(h.exit_status, "Submitted")
    traj = self.env.trial_paths.agent_dir / "trajectory.json"
    self.assertTrue(traj.exists())
    await h.close()


if __name__ == "__main__":
  unittest.main()
