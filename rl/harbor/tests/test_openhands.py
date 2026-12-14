"""Tests for harbor_env.harnesses.openhands (Tunix's OpenHands scaffold).

The sandbox is a fake that answers commands from a handler, so these tests
check the glue around the copied scaffold: messages, steps, the workspace
shim (timeouts, infrastructure errors). That the glue
matches Tunix's `CodeActAgent` + `DeepSWEEnv` byte for byte is checked by
running both against one sandbox (see the CL description); real sandbox runs
cover the tools.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import importlib.util
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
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

# pylint: disable=g-import-not-at-top
from harbor.environments.base import ExecResult
from harbor_env.harnesses import openhands
from harbor_env.harnesses import runtime
from harbor_env.harnesses.openhands_tunix import codeact_parsing
from harbor_env.harnesses.openhands_tunix import openhands_template
from harbor_env.harnesses.openhands_tunix import openhands_utils

# pylint: enable=g-import-not-at-top

_SHA = "0123456789abcdef0123456789abcdef01234567"
_META = "\n__OH_BASH_META__/testbed\t/usr/bin/python\n"


def _call(function: str, **params: str) -> str:
  body = "".join(
      f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items()
  )
  return f"<tool_call>\n<function={function}>\n{body}</function>\n</tool_call>"


class _FakeSandbox:
  """Answers `exec` with `handler(command)`; records every command."""

  def __init__(self, handler=None, delay_sec: float = 0.0):
    self.commands: list[str] = []
    self.timeouts: list[int | None] = []
    self._handler = handler or self.default
    self._delay_sec = delay_sec

  @staticmethod
  def default(command: str) -> ExecResult:
    if "rev-parse HEAD" in command and "__OH_BASH_META__" not in command:
      return ExecResult(stdout=f"{_SHA}\n", stderr="", return_code=0)
    out = re.search(r"echo (\w+)", command)
    stdout = f"{out.group(1)}\n" if out else ""
    return ExecResult(stdout=stdout + _META, stderr="", return_code=0)

  async def exec(
      self, command, cwd=None, env=None, timeout_sec=None, user=None
  ) -> ExecResult:
    del cwd, env, user
    self.commands.append(command)
    self.timeouts.append(timeout_sec)
    await asyncio.sleep(self._delay_sec)
    return self._handler(command)


class OpenHandsTunixHarnessTest(unittest.IsolatedAsyncioTestCase):
  """The harness glue around the copied scaffold."""

  async def test_messages_follow_codeact_agent(self):
    """Prompts, tool and fake-user messages, and `finish`, as in CodeActAgent."""
    sandbox = _FakeSandbox()
    harness = openhands.OpenHandsTunixHarness()
    first = await harness.reset(sandbox, "Fix the bug.")
    self.assertEqual(
        first,
        [
            {
                "role": "system",
                "content": openhands_template.OPENHANDS_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": openhands_template.format_openhands_user_prompt(
                    problem_statement="Fix the bug.", base_commit=_SHA
                ),
            },
        ],
    )
    self.assertIn(f"base commit {_SHA}.", first[1]["content"])
    self.assertIn("timeout -s TERM -k 5s 180s bash -c", sandbox.commands[0])

    bash = await harness.step(
        "I will look.\n" + _call("execute_bash", command="echo hello")
    )
    self.assertEqual(
        bash.observation,
        [{
            "role": "tool",
            "content": (
                "hello\n[The command completed with exit code 0.]\n[Current"
                " working directory: /testbed]\n[Python interpreter:"
                " /usr/bin/python]\n[Command finished with exit code 0]"
            ),
        }],
    )
    self.assertIn("timeout -s TERM -k 5s 60s bash -c", sandbox.commands[1])

    no_call = await harness.step("Let me think about it.")
    self.assertFalse(no_call.done)
    self.assertNotIn("reply_dropped", no_call.info)
    self.assertEqual(
        no_call.observation,
        [{
            "role": "user",
            "content": openhands_template.OPENHANDS_FAKE_USER_RESPONSE,
        }],
    )

    think = await harness.step(_call("think", thought="hmm"))
    self.assertEqual(
        think.observation,
        [{"role": "tool", "content": "Your thought has been logged."}],
    )

    done = await harness.step(_call("finish", message="done"))
    self.assertTrue(done.done)
    self.assertNotIn("truncated", done.info)
    self.assertEqual(harness.exit_status, "finished")
    self.assertEqual(harness.env.step_count, 4)
    self.assertEqual(len(sandbox.commands), 2)

  async def test_max_steps_ends_after_last_tool(self):
    """The last allowed reply's tool runs, then the episode ends."""
    sandbox = _FakeSandbox()
    harness = openhands.OpenHandsTunixHarness(max_steps=2)
    await harness.reset(sandbox, "task")
    self.assertFalse((await harness.step("no call")).done)
    last = await harness.step(_call("execute_bash", command="echo last"))
    self.assertTrue(last.done)
    self.assertTrue(last.info["truncated"])
    self.assertEqual(harness.exit_status, "max_steps")
    self.assertIn("echo last", sandbox.commands[-1])

  async def test_timeout_reports_partial_output(self):
    """A command stopped by `timeout` is reported as an OpenHands timeout."""

    def timed_out(command):
      if "__OH_BASH_META__" not in command:
        return _FakeSandbox.default(command)
      return ExecResult(stdout="partial\n", stderr="", return_code=124)

    sandbox = _FakeSandbox(timed_out, delay_sec=0.1)
    harness = openhands.OpenHandsTunixHarness(command_timeout_sec=0.05)
    await harness.reset(sandbox, "task")
    result = await harness.step(_call("execute_bash", command="sleep 9"))
    self.assertEqual(
        result.observation[0]["content"],
        "partial\n[The command timed out after 0.05 seconds. "
        + openhands_utils._BASH_TIMEOUT_MESSAGE  # pylint: disable=protected-access
        + "]",
    )
    self.assertEqual(sandbox.timeouts[-1], 1 + 5 + 30)

  async def test_sigkill_timeout_is_a_timeout(self):
    """A command SIGKILLed after the grace period (137 / -9) timed out."""
    for code in (137, -9):

      def killed(command, code=code):
        if "__OH_BASH_META__" not in command:
          return _FakeSandbox.default(command)
        return ExecResult(stdout="partial\n", stderr="", return_code=code)

      harness = openhands.OpenHandsTunixHarness(command_timeout_sec=0.05)
      await harness.reset(_FakeSandbox(killed, delay_sec=0.1), "task")
      result = await harness.step(_call("execute_bash", command="sleep 9"))
      self.assertIn(
          "[The command timed out after 0.05 seconds.",
          result.observation[0]["content"],
      )

  async def test_command_runs_under_the_term_trap(self):
    """`bash -c` traps SIGTERM so `timeout -k` reaches children ignoring it."""
    sandbox = _FakeSandbox()
    harness = openhands.OpenHandsTunixHarness()
    await harness.reset(sandbox, "task")
    script = shlex.split(sandbox.commands[0])[-1]
    self.assertTrue(script.startswith("trap 'exit 124' TERM\n"))

  async def test_scaffold_does_not_use_the_default_executor(self):
    """Episodes still run when the loop's default executor is full."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
    release = threading.Event()
    blocker = loop.run_in_executor(None, release.wait)
    try:
      sandbox = _FakeSandbox()
      harness = openhands.OpenHandsTunixHarness()
      await asyncio.wait_for(harness.reset(sandbox, "task"), 10)
      result = await asyncio.wait_for(
          harness.step(_call("execute_bash", command="echo hi")), 10
      )
      self.assertIn("hi", result.observation[0]["content"])
    finally:
      release.set()
      await blocker

  async def test_close_cancels_the_running_command(self):
    """`close()` cancels an in-flight command and fails later ones."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class _HangingSandbox(_FakeSandbox):

      async def exec(self, command, **kwargs):
        if "__OH_BASH_META__" not in command:
          return await super().exec(command, **kwargs)
        started.set()
        try:
          await asyncio.sleep(3600)
        except asyncio.CancelledError:
          cancelled.set()
          raise

    harness = openhands.OpenHandsTunixHarness()
    await harness.reset(_HangingSandbox(), "task")
    step = asyncio.create_task(
        harness.step(_call("execute_bash", command="sleep 3600"))
    )
    await asyncio.wait_for(started.wait(), 10)
    await harness.close()
    await asyncio.wait_for(cancelled.wait(), 10)
    step.cancel()
    await asyncio.gather(step, return_exceptions=True)

  def test_closed_workspace_rejects_commands(self):
    """A closed workspace fails commands instead of running them."""
    workspace = openhands.SandboxWorkspace(_FakeSandbox(), loop=None)
    workspace.close()
    with self.assertRaisesRegex(RuntimeError, "closed"):
      workspace.execute_command("ls", 1)
    self.assertIsNotNone(workspace.error)

  async def test_fast_exit_124_is_not_a_timeout(self):
    """A command's own exit code 124 is not mistaken for a timeout."""

    def exit_124(command):
      if "__OH_BASH_META__" not in command:
        return _FakeSandbox.default(command)
      return ExecResult(stdout="x" + _META, stderr="", return_code=124)

    harness = openhands.OpenHandsTunixHarness()
    await harness.reset(_FakeSandbox(exit_124), "task")
    result = await harness.step(_call("execute_bash", command="timeout 1 x"))
    self.assertIn(
        "[The command completed with exit code 124.]",
        result.observation[0]["content"],
    )

  async def test_sandbox_error_ends_episode(self):
    """Sandbox failures end the episode as an error, never as done."""

    def broken(command):
      if "__OH_BASH_META__" not in command:
        return _FakeSandbox.default(command)
      raise ConnectionError("pod gone")

    harness = openhands.OpenHandsTunixHarness()
    await harness.reset(_FakeSandbox(broken), "task")
    with self.assertRaisesRegex(
        runtime.HarnessFailedError, "Sandbox command failed: pod gone"
    ):
      await harness.step(_call("execute_bash", command="ls"))

  async def test_multi_tool_calls(self):
    """Only the first call runs unless `multi_tool_calls` is set."""
    reply = _call("think", thought="a") + _call("think", thought="b")
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("OPENHANDS_MULTI_TOOL_CALLS", None)
      single = openhands.OpenHandsTunixHarness()
      await single.reset(_FakeSandbox(), "task")
      self.assertEqual(len((await single.step(reply)).observation), 1)

    multi = openhands.OpenHandsTunixHarness(multi_tool_calls=True)
    await multi.reset(_FakeSandbox(), "task")
    result = await multi.step(reply)
    self.assertEqual(
        result.observation,
        [{"role": "tool", "content": "Your thought has been logged."}] * 2,
    )
    self.assertEqual(multi.env.step_count, 2)

  async def test_multi_tool_calls_reads_env_and_allows_explicit_false(self):
    """`multi_tool_calls=None` follows `OPENHANDS_MULTI_TOOL_CALLS`."""
    reply = _call("think", thought="a") + _call("think", thought="b")
    with mock.patch.dict(
        os.environ, {"OPENHANDS_MULTI_TOOL_CALLS": "true"}, clear=False
    ):
      from_env = openhands.OpenHandsTunixHarness()
      await from_env.reset(_FakeSandbox(), "task")
      self.assertEqual(len((await from_env.step(reply)).observation), 2)

      override_false = openhands.OpenHandsTunixHarness(multi_tool_calls=False)
      await override_false.reset(_FakeSandbox(), "task")
      self.assertEqual(len((await override_false.step(reply)).observation), 1)

  async def test_optional_tools_toggled_in_system_prompt(self):
    """`enable_think` and `enable_task_tracker` prune tool schemas and prose."""

    def _tool_names(prompt: str) -> list[str]:
      match = re.search(r"<tools>\n(.*?)\n</tools>", prompt, flags=re.DOTALL)
      self.assertIsNotNone(match)
      assert match is not None
      return [
          json.loads(line)["function"]["name"]
          for line in match.group(1).splitlines()
      ]

    default_prompt = openhands_template.format_openhands_system_prompt()
    self.assertEqual(default_prompt, openhands_template.OPENHANDS_SYSTEM_PROMPT)
    self.assertEqual(
        _tool_names(default_prompt),
        [
            "execute_bash",
            "think",
            "finish",
            "task_tracker",
            "str_replace_editor",
        ],
    )

    no_think_harness = openhands.OpenHandsTunixHarness(enable_think=False)
    no_think_msgs = await no_think_harness.reset(_FakeSandbox(), "task")
    no_think = no_think_msgs[0]["content"]
    self.assertEqual(
        _tool_names(no_think),
        ["execute_bash", "finish", "task_tracker", "str_replace_editor"],
    )
    self.assertIn("<TASK_MANAGEMENT>", no_think)
    self.assertIn("<TASK_TRACKING_PERSISTENCE>", no_think)

    no_tracker_harness = openhands.OpenHandsTunixHarness(
        enable_task_tracker=False
    )
    no_tracker_msgs = await no_tracker_harness.reset(_FakeSandbox(), "task")
    no_tracker = no_tracker_msgs[0]["content"]
    self.assertEqual(
        _tool_names(no_tracker),
        ["execute_bash", "think", "finish", "str_replace_editor"],
    )
    self.assertNotIn("task_tracker", no_tracker)
    self.assertNotIn("<TASK_MANAGEMENT>", no_tracker)
    self.assertNotIn("<TASK_TRACKING_PERSISTENCE>", no_tracker)
    self.assertIn("<PROCESS_MANAGEMENT>", no_tracker)

    neither_harness = openhands.OpenHandsTunixHarness(
        enable_think=False, enable_task_tracker=False
    )
    neither_msgs = await neither_harness.reset(_FakeSandbox(), "task")
    neither = neither_msgs[0]["content"]
    self.assertEqual(
        _tool_names(neither),
        ["execute_bash", "finish", "str_replace_editor"],
    )
    self.assertNotIn("task_tracker", neither)
    self.assertNotIn("<TASK_MANAGEMENT>", neither)
    self.assertNotIn("<TASK_TRACKING_PERSISTENCE>", neither)

  async def test_disabled_tools_rejected_at_execution_and_omitted_from_errors(
      self,
  ):
    """Disabled `think`/`task_tracker` calls fail and are omitted from errors."""
    sandbox = _FakeSandbox()
    no_think = openhands.OpenHandsTunixHarness(
        enable_think=False, multi_tool_calls=True
    )
    await no_think.reset(sandbox, "task")
    # Calling disabled `think` alongside `execute_bash` rejects `think` and
    # still runs `execute_bash`.
    mixed = await no_think.step(
        _call("think", thought="secret")
        + _call("execute_bash", command="echo ok")
    )
    self.assertFalse(mixed.done)
    self.assertEqual(len(mixed.observation), 2)
    self.assertIn("Tool 'think' is disabled", mixed.observation[0]["content"])
    self.assertIn("ok", mixed.observation[1]["content"])
    self.assertEqual(no_think.env.total_steps, 1)

    unknown_no_think = await no_think.step(_call("bogus"))
    unknown_msg = unknown_no_think.observation[0]["content"]
    self.assertIn("not recognized", unknown_msg)
    self.assertNotIn("'think'", unknown_msg)
    self.assertIn("'task_tracker'", unknown_msg)

    no_tracker = openhands.OpenHandsTunixHarness(enable_task_tracker=False)
    await no_tracker.reset(_FakeSandbox(), "task")
    tracker_res = await no_tracker.step(
        _call(
            "task_tracker",
            command="plan",
            task_list='[{"title": "t1", "status": "todo"}]',
        )
    )
    self.assertFalse(tracker_res.done)
    self.assertIn(
        "Tool 'task_tracker' is disabled",
        tracker_res.observation[0]["content"],
    )
    self.assertFalse(hasattr(no_tracker.env, "_task_list"))
    self.assertEqual(no_tracker.env.total_steps, 0)

    unknown_no_tracker = await no_tracker.step(_call("bogus"))
    tracker_unknown_msg = unknown_no_tracker.observation[0]["content"]
    self.assertIn("not recognized", tracker_unknown_msg)
    self.assertIn("'think'", tracker_unknown_msg)
    self.assertNotIn("'task_tracker'", tracker_unknown_msg)

    neither = openhands.OpenHandsTunixHarness(
        enable_think=False, enable_task_tracker=False
    )
    await neither.reset(_FakeSandbox(), "task")
    unknown_neither = await neither.step(_call("bogus"))
    neither_msg = unknown_neither.observation[0]["content"]
    self.assertNotIn("'think'", neither_msg)
    self.assertNotIn("'task_tracker'", neither_msg)
    self.assertIn("'execute_bash'", neither_msg)
    self.assertIn("'submit'", neither_msg)

  async def test_efficiency_prompt_and_remaining_turns_warning(self):
    """System prompt discourages test loops and step() warns near max_steps."""
    self.assertIn(
        "run only the targeted tests for the modified module or issue",
        openhands_template.OPENHANDS_SYSTEM_PROMPT,
    )
    self.assertIn("call `finish` immediately", openhands_template.OPENHANDS_SYSTEM_PROMPT)

    harness = openhands.OpenHandsTunixHarness(max_steps=12)
    await harness.reset(_FakeSandbox(), "task")

    # Step 1 (remaining=11): no warning.
    step1 = await harness.step(_call("think", thought="t1"))
    self.assertNotIn("[System:", step1.observation[0]["content"])

    # Step 2 (remaining=10): warning appended.
    step2 = await harness.step(_call("think", thought="t2"))
    self.assertIn(
        "[System: 10 turns remaining. Finalize your edit, run targeted tests,"
        " and call `finish`.]",
        step2.observation[0]["content"],
    )

    # Advance to remaining=1: singular "turn" warning appended.
    harness.env.step_count = 10
    step11 = await harness.step(_call("think", thought="t11"))
    self.assertIn(
        "[System: 1 turn remaining. Finalize your edit, run targeted tests,"
        " and call `finish`.]",
        step11.observation[0]["content"],
    )

    # Final step (remaining=0): episode terminates with no warning.
    step12 = await harness.step(_call("think", thought="t12"))
    self.assertTrue(step12.done)
    self.assertEqual(step12.observation, [])

  async def test_editor_runs_in_the_sandbox(self):
    """The editor command carries a compilable OHEditor driver."""
    sandbox = _FakeSandbox()
    harness = openhands.OpenHandsTunixHarness()
    await harness.reset(sandbox, "task")
    await harness.step(
        _call("str_replace_editor", command="view", path="/testbed/a.py")
    )
    command = sandbox.commands[-1]
    # The driver is base64 inside `python3 -c`, inside our quoted `bash -c`.
    driver = re.search(r"b64decode\(\W*([A-Za-z0-9+/=]{1000,})", command)
    self.assertIsNotNone(driver)
    source = base64.b64decode(driver.group(1)).decode()
    compile(source, "<oh_editor>", "exec")
    self.assertIn("def fuzzy_find_match", source)
    self.assertIn("def run_oh_editor_locally", source)

  def test_options_are_validated(self):
    """`max_steps` must be positive."""
    with self.assertRaises(ValueError):
      openhands.OpenHandsTunixHarness(max_steps=0)


class CopiedScaffoldTest(unittest.TestCase):
  """Spot checks of the copied scaffold code."""

  def test_parser_cases(self):
    """XML after `</think>`, a missing `</function>`, submit, no call."""
    _, action = codeact_parsing.parse_codeact_response(
        "<think>\n<function=think>x</function>\n</think>\n"
        "<function=execute_bash>\n<parameter=command>\nls -a\n</parameter>"
    )
    self.assertEqual(action.function_name, "execute_bash")
    self.assertEqual(action.parameters, {"command": "ls -a"})
    _, submit = codeact_parsing.parse_codeact_response(
        "done COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    )
    self.assertEqual(submit.function_name, "submit")
    _, none = codeact_parsing.parse_codeact_response("just text")
    self.assertEqual(none.function_name, "")

  def test_action_string_round_trip(self):
    """`to_xml_string` and `parse_openhands_action_str` lose nothing."""
    _, action = codeact_parsing.parse_codeact_response(
        _call(
            "str_replace_editor", command="create", path="/a", file_text=" x\n"
        )
    )
    again = openhands_utils.parse_openhands_action_str(action.to_xml_string())
    self.assertEqual(again.function_name, action.function_name)
    self.assertEqual(again.parameters, action.parameters)

  def test_editor_edits_files(self):
    """create, str_replace and undo_edit change the file."""
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "a.py")
      history = os.path.join(tmp, "history.json")
      run = openhands_utils.run_oh_editor_locally
      self.assertIn(
          "File created successfully",
          run(
              {"command": "create", "path": path, "file_text": "x = 1\n"},
              history,
          ),
      )
      run(
          {
              "command": "str_replace",
              "path": path,
              "old_str": "x = 1",
              "new_str": "x = 2",
          },
          history,
      )
      with open(path) as f:
        self.assertEqual(f.read(), "x = 2\n")
      run({"command": "undo_edit", "path": path}, history)
      with open(path) as f:
        self.assertEqual(f.read(), "x = 1\n")

  def _run_testbed_links(
      self, root: pathlib.Path, cwd: pathlib.Path
  ) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
    """Runs `_setup_testbed_links_cmd` under `root` with isolated git config."""
    git_config = root / ".gitconfig"
    env = {
        "HOME": str(root),
        "GIT_CONFIG_GLOBAL": str(git_config),
        "PATH": os.environ.get("PATH", ""),
    }
    cmd = openhands_utils._setup_testbed_links_cmd(root=str(root))  # pylint: disable=protected-access
    proc = subprocess.run(
        ["bash", "-c", cmd],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc, git_config

  def test_workspace_links_preserve_existing_testbed_git_repo(self):
    """Existing `/testbed/.git` stays untouched and links missing `/workspace`."""
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str).resolve()
      (root / "testbed" / ".git").mkdir(parents=True)
      (root / "flit" / ".git").mkdir(parents=True)

      proc, _ = self._run_testbed_links(root, cwd=root / "testbed")
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertFalse((root / "testbed").is_symlink())
      self.assertTrue((root / "workspace").is_symlink())
      self.assertEqual(
          pathlib.Path(os.readlink(root / "workspace")), root / "testbed"
      )

  def test_workspace_links_prefer_git_repo_over_empty_workspace(self):
    """`/flit/.git` + empty `/workspace` + no `/testbed` links `/flit`."""
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str).resolve()
      flit = root / "flit"
      (flit / ".git").mkdir(parents=True)
      (root / "workspace").mkdir()

      proc, git_config = self._run_testbed_links(root, cwd=root)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue((root / "testbed").is_symlink())
      self.assertEqual(pathlib.Path(os.readlink(root / "testbed")), flit)
      if shutil.which("git"):  # Forge test hosts have no git.
        self.assertIn(f"directory = {flit}\n", git_config.read_text())

  def test_workspace_links_replace_empty_testbed_dir_with_git_repo(self):
    """`/flit/.git` + empty `/testbed` + empty `/workspace` links `/flit`.

    The shell runs in the empty `/testbed` (as `exec` does), so `rmdir` removes
    its working directory; `safe.directory` must still be recorded.
    """
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str).resolve()
      flit = root / "flit"
      (flit / ".git").mkdir(parents=True)
      (root / "testbed").mkdir()
      (root / "workspace").mkdir()

      proc, git_config = self._run_testbed_links(root, cwd=root / "testbed")
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue((root / "testbed").is_symlink())
      self.assertEqual(pathlib.Path(os.readlink(root / "testbed")), flit)
      if shutil.which("git"):  # Forge test hosts have no git.
        self.assertIn(f"directory = {flit}\n", git_config.read_text())

  def test_workspace_links_keep_nonempty_testbed_without_git(self):
    """A non-empty `/testbed` without `.git` is never removed or replaced."""
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str).resolve()
      (root / "flit" / ".git").mkdir(parents=True)
      (root / "testbed").mkdir()
      (root / "testbed" / "main.py").write_text("print(1)\n")

      proc, _ = self._run_testbed_links(root, cwd=root / "testbed")
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertFalse((root / "testbed").is_symlink())
      self.assertTrue((root / "testbed" / "main.py").exists())

  def test_workspace_links_fallback_to_workspace_when_no_git_repo(self):
    """Without any `.git` repo, missing `/testbed` falls back to `/workspace`."""
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str).resolve()
      ws = root / "workspace"
      ws.mkdir()

      proc, _ = self._run_testbed_links(root, cwd=root)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue((root / "testbed").is_symlink())
      self.assertEqual(pathlib.Path(os.readlink(root / "testbed")), ws)

  def test_workspace_links_detect_git_file_worktree(self):
    """A git worktree/submodule (`.git` file) is linked to `/testbed`."""
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str).resolve()
      wt = root / "wt"
      wt.mkdir()
      (wt / ".git").write_text("gitdir: /somewhere/.git/worktrees/wt\n")
      (root / "workspace").mkdir()

      proc, _ = self._run_testbed_links(root, cwd=root)
      self.assertEqual(proc.returncode, 0, proc.stderr)
      self.assertTrue((root / "testbed").is_symlink())
      self.assertEqual(pathlib.Path(os.readlink(root / "testbed")), wt)


if __name__ == "__main__":
  unittest.main()
