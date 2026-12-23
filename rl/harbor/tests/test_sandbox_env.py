"""Unit tests for harbor_env.core.async_env and HarborSandboxEnv."""

# Tests stub Harbor's environment factory and verifier.
# pylint: disable=protected-access

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import types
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

# pylint: disable=g-import-not-at-top
from harbor.environments.base import ExecResult
from harbor.models.task.config import TaskOS
from harbor.models.trial.paths import EnvironmentPaths
from harbor.models.verifier.result import VerifierResult
from harbor.verifier import verifier as verifier_lib
from harbor_env.core import async_env
from harbor_env.harbor import pod_io
from harbor_env.harbor import sandbox_env
from harbor_env.harnesses import runtime

# pylint: enable=g-import-not-at-top

_TASK_TOML = """\
version = "1.0"

[verifier]
timeout_sec = 30.0
user = "grader"

[agent]
user = "agent"

[environment]
workdir = "/testbed"
"""


def _write_task(
    root: pathlib.Path, task_toml: str = _TASK_TOML
) -> pathlib.Path:
  task_dir = root / "task"
  (task_dir / "environment").mkdir(parents=True)
  (task_dir / "tests").mkdir()
  (task_dir / "task.toml").write_text(task_toml)
  (task_dir / "instruction.md").write_text("Fix the bug.\n")
  (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
  (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\n")
  (task_dir / "tests" / "test.bat").write_text("exit 0\n")  # Windows tasks
  return task_dir


class _FakeEnvironment:
  """Records calls in order, with the default user each one ran as."""

  def __init__(self) -> None:
    self.os = TaskOS.LINUX
    self.default_user: str | None = None
    self.calls: list[tuple[str, Any, str | None]] = []
    self.exec_results: dict[str, ExecResult] = {}
    self.downloads: dict[str, str] = {}
    self.stop_error: Exception | None = None
    self.capabilities = types.SimpleNamespace(mounted=False)
    self.raises_on_infra_errors = True
    self.pod_end: Any = None

  def _record(self, name: str, detail: Any = None) -> None:
    self.calls.append((name, detail, self.default_user))

  def names(self) -> list[str]:
    return [name for name, _, _ in self.calls]

  async def start(self, force_build: bool) -> None:
    self._record("start", force_build)

  async def run_healthcheck(self) -> None:
    self._record("healthcheck")

  async def exec(
      self,
      command: str,
      cwd: str | None = None,
      env: dict[str, str] | None = None,
      timeout_sec: int | None = None,
      user: str | None = None,
  ) -> ExecResult:
    """Records the command; returns a scripted result if one matches."""
    del env, timeout_sec
    self.calls.append(("exec", (command, cwd), user))
    for key, result in self.exec_results.items():
      if key in command:
        return result
    return ExecResult(return_code=0, stdout="", stderr="")

  async def empty_dirs(self, dirs: list[Any], *, chmod: bool = True) -> None:
    self._record("empty_dirs", ([str(d) for d in dirs], chmod))

  async def download_file(self, source_path: str, target_path: Any) -> None:
    self._record("download_file", source_path)
    pathlib.Path(target_path).write_text(self.downloads.get(source_path, ""))

  @contextlib.contextmanager
  def with_default_user(self, user: str | None):
    previous, self.default_user = self.default_user, user
    try:
      yield
    finally:
      self.default_user = previous

  async def stop(self, delete: bool) -> None:
    self._record("stop", delete)
    if self.stop_error is not None:
      raise self.stop_error


class _FakeHarness:
  """Scripted harness that records the environment's user per call."""

  def __init__(self) -> None:
    self.environment: _FakeEnvironment | None = None
    self.calls: list[tuple[str, Any, str | None]] = []

  def _user(self) -> str | None:
    return self.environment.default_user if self.environment else None

  async def reset(
      self, environment: Any, instruction: str
  ) -> list[async_env.Message]:
    self.environment = environment
    self.calls.append(("reset", instruction, self._user()))
    return [{"role": "user", "content": f"<prompt>{instruction}"}]

  async def step(self, model_text: str) -> async_env.StepResult:
    self.calls.append(("step", model_text, self._user()))
    return async_env.StepResult(
        observation=[{"role": "user", "content": "ok"}], done=True
    )

  async def close(self) -> None:
    self.calls.append(("close", None, self._user()))


class AsyncEnvTypesTest(unittest.TestCase):
  """Tests for the protocol types."""

  def test_reward_is_none_unless_valid(self):
    valid = async_env.VerifyResult(rewards={"reward": 1}, is_valid=True)
    self.assertEqual(valid.reward, 1.0)
    invalid = async_env.VerifyResult(
        rewards={"reward": 1}, is_valid=False, fault=async_env.Fault.INFRA
    )
    self.assertIsNone(invalid.reward)
    self.assertIsNone(
        async_env.VerifyResult(rewards={"pass": 1}, is_valid=True).reward
    )

  def test_protocols_match_the_implementations(self):
    self.assertIsInstance(
        sandbox_env.HarborSandboxEnv("t", trial_dir="d"), async_env.AsyncEnv
    )
    self.assertIsInstance(_FakeHarness(), async_env.Harness)


class HarborSandboxEnvTest(unittest.IsolatedAsyncioTestCase):
  """HarborSandboxEnv with Harbor's factory and Verifier stubbed."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.task_dir = _write_task(self.tmp)
    self.environment = _FakeEnvironment()
    self.factory = mock.Mock(return_value=self.environment)
    self.enterContext(
        mock.patch.object(
            sandbox_env.EnvironmentFactory,
            "create_environment_from_import_path",
            self.factory,
        )
    )
    self.verifier_users: list[str | None] = []
    self.verifier_outcome: Any = VerifierResult(rewards={"reward": 1.0})
    self.verifier_results_text: str | None = None
    self.enterContext(
        mock.patch.object(verifier_lib, "Verifier", self._fake_verifier)
    )

  def _fake_verifier(self, *, task, trial_paths, environment, logger):
    """Stands in for verifier_lib.Verifier; outcome set by the test."""
    del task, logger
    test = self

    class _Verifier:

      async def verify(self) -> VerifierResult:
        environment._record("verify")
        test.verifier_users.append(environment.default_user)
        if test.verifier_results_text is not None:
          (trial_paths.verifier_dir / "results.json").write_text(
              test.verifier_results_text, encoding="utf-8"
          )
        if isinstance(test.verifier_outcome, BaseException):
          raise test.verifier_outcome
        return test.verifier_outcome

    return _Verifier()

  def make(self, **kwargs: Any) -> sandbox_env.HarborSandboxEnv:
    return sandbox_env.HarborSandboxEnv(
        self.task_dir,
        trial_dir=self.tmp / "trial",
        environment_kwargs={"namespace": "trellis"},
        session_id="task__s1",
        **kwargs,
    )

  def exec_commands(self) -> list[tuple[str, str | None, str | None]]:
    return [
        (detail[0], detail[1], user)
        for name, detail, user in self.environment.calls
        if name == "exec"
    ]

  async def test_reset_starts_prepares_and_resets_the_harness(self):
    """reset() starts, hides grading files as root, then resets the harness."""
    harness = _FakeHarness()
    env = self.make(harness=harness)
    messages = await env.reset()

    self.assertEqual(
        messages, [{"role": "user", "content": "<prompt>Fix the bug.\n"}]
    )
    kwargs = self.factory.call_args.kwargs
    self.assertEqual(
        self.factory.call_args.args, (sandbox_env.DEFAULT_ENVIRONMENT,)
    )
    self.assertEqual(kwargs["environment_dir"], self.task_dir / "environment")
    self.assertEqual(kwargs["session_id"], "task__s1")
    self.assertEqual(kwargs["namespace"], "trellis")
    self.assertEqual(kwargs["task_env_config"].workdir, "/testbed")
    self.assertEqual(self.environment.names()[:2], ["start", "healthcheck"])
    ((prepare, _, prepare_user),) = self.exec_commands()
    self.assertIn("rm -rf -- '/tests' '/solution'", prepare)
    self.assertIn("chmod 700 '/logs/verifier'", prepare)
    self.assertEqual(prepare_user, "root")
    self.assertEqual(harness.calls, [("reset", "Fix the bug.\n", "agent")])
    self.assertEqual(set(env.timings), {"start", "prepare"})
    self.assertTrue((self.tmp / "trial" / "verifier").is_dir())

  async def test_reset_without_harness_returns_the_instruction(self):
    env = self.make()
    messages = await env.reset()
    self.assertEqual(messages, [{"role": "user", "content": "Fix the bug.\n"}])
    with self.assertRaisesRegex(RuntimeError, "No harness"):
      await env.step("ls")

  async def test_reset_fails_if_preparing_the_sandbox_fails(self):
    self.environment.exec_results["rm -rf --"] = ExecResult(
        return_code=1, stdout="", stderr="read-only file system"
    )
    env = self.make(harness=_FakeHarness())
    with self.assertRaisesRegex(
        RuntimeError, "prepare sandbox failed.*read-only file system"
    ):
      await env.reset()
    await env.close()
    self.assertEqual(self.environment.calls[-1][:2], ("stop", True))

  async def test_reset_rejects_unsupported_tasks(self):
    for extra in (
        '\n[verifier.environment]\ndocker_image = "grader:1"\n',
        '\n[environment]\nos = "windows"\n',
    ):
      with self.subTest(extra=extra):
        shutil.rmtree(self.task_dir)
        toml = _TASK_TOML.replace('[environment]\nworkdir = "/testbed"\n', "")
        self.task_dir = _write_task(self.tmp, toml + extra)
        with self.assertRaises(NotImplementedError):
          await self.make().reset()
    self.factory.assert_not_called()

  async def test_reset_passes_the_task_network_policy(self):
    """The backend sees the task's policy, so it can reject what it can't do."""
    shutil.rmtree(self.task_dir)
    toml = _TASK_TOML.replace(
        '[environment]\nworkdir = "/testbed"\n',
        '[environment]\nworkdir = "/testbed"\nnetwork_mode = "no-network"\n',
    )
    self.task_dir = _write_task(self.tmp, toml)
    await self.make().reset()
    policy = self.factory.call_args.kwargs["network_policy"]
    self.assertEqual(policy.network_mode.value, "no-network")

  async def test_reset_rejects_phase_policies_and_mounted_backends(self):
    """Unsupported: per-phase network switching and host-mounted log dirs."""
    shutil.rmtree(self.task_dir)
    self.task_dir = _write_task(
        self.tmp,
        _TASK_TOML.replace(
            '[agent]\nuser = "agent"\n',
            '[agent]\nuser = "agent"\nnetwork_mode = "no-network"\n',
        ),
    )
    with self.assertRaisesRegex(NotImplementedError, "per-phase"):
      await self.make().reset()
    shutil.rmtree(self.task_dir)
    self.task_dir = _write_task(self.tmp)
    self.environment.capabilities.mounted = True
    with self.assertRaisesRegex(NotImplementedError, "mount"):
      await self.make().reset()

  async def test_verify_closes_the_harness_and_keeps_processes_by_default(self):
    """As in Harbor's trials: tests may check a service the agent started."""
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.reset()
    await env.verify()
    self.assertEqual(harness.calls[-1][0], "close")
    self.assertNotIn(
        sandbox_env.STOP_PROCESSES_COMMAND, [c[0] for c in self.exec_commands()]
    )
    await env.close()
    self.assertEqual([c[0] for c in harness.calls].count("close"), 1)

  async def test_verify_stops_agent_processes_when_asked(self):
    """Opt-in: processes are killed as root after the harness closes."""
    harness = _FakeHarness()
    env = self.make(harness=harness, stop_agent_processes=True)
    await env.reset()
    result = await env.verify()
    self.assertEqual(harness.calls[-1][0], "close")
    self.assertEqual(
        self.environment.names()[-5:],
        ["exec", "empty_dirs", "empty_dirs", "exec", "verify"],
    )
    stop = self.exec_commands()[-2]
    self.assertEqual(stop, (sandbox_env.STOP_PROCESSES_COMMAND, None, "root"))
    self.assertTrue(result.is_valid)

  async def test_missing_reward_is_infra_on_backends_that_hide_errors(self):
    """Stock backends turn exec errors into exit codes: no AGENT verdict."""
    self.environment.raises_on_infra_errors = False
    self.verifier_outcome = verifier_lib.RewardFileNotFoundError("none")
    env = self.make()
    await env.reset()
    result = await env.verify()
    self.assertEqual(
        (result.is_valid, result.fault), (False, async_env.Fault.INFRA)
    )

  async def test_reset_runs_once(self):
    env = self.make()
    await env.reset()
    with self.assertRaisesRegex(RuntimeError, "once"):
      await env.reset()

  async def test_final_diff_is_saved_before_grading(self):
    """The diff is taken after the agent stops and before /tests is emptied."""
    self.environment.exec_results["rev-parse --show-toplevel"] = ExecResult(
        return_code=0, stdout="/testbed\nabc123\ntree456\n", stderr=""
    )
    self.environment.exec_results["mktemp"] = ExecResult(
        return_code=0, stdout="/tmp/tmp.abc123\n", stderr=""
    )
    self.environment.downloads["/tmp/tmp.abc123"] = "diff --git a\n"
    env = self.make(save_final_diff=True)
    await env.reset()
    await env.verify()
    names = self.environment.names()
    self.assertLess(names.index("download_file"), names.index("empty_dirs"))
    diff_cmd = next(
        c for c, _, _ in self.exec_commands() if "diff --cached" in c
    )
    self.assertIn("cd -- /testbed", diff_cmd)
    self.assertIn("--binary tree456 > /tmp/tmp.abc123", diff_cmd)
    self.assertTrue(
        any(c == "rm -f /tmp/tmp.abc123" for c, _, _ in self.exec_commands())
    )
    agent_dir = env.trial_paths.agent_dir
    self.assertEqual(
        (agent_dir / sandbox_env.FINAL_DIFF_FILE).read_text(), "diff --git a\n"
    )
    self.assertEqual(
        json.loads((agent_dir / sandbox_env.FINAL_DIFF_INFO_FILE).read_text()),
        {
            "repo": "/testbed",
            "base": "abc123",
            "base_tree": "tree456",
            "bytes": 13,
        },
    )

  async def test_final_diff_is_off_by_default_and_skipped_without_git(self):
    """Nothing runs unless asked, and a task without git saves nothing."""
    env = self.make()
    await env.reset()
    await env.verify()
    self.assertFalse(any("rev-parse" in c for c, _, _ in self.exec_commands()))
    self.environment = _FakeEnvironment()
    self.factory.return_value = self.environment
    self.environment.exec_results["rev-parse --show-toplevel"] = ExecResult(
        return_code=128, stdout="", stderr="not a git repository"
    )
    env = sandbox_env.HarborSandboxEnv(
        self.task_dir,
        trial_dir=self.tmp / "trial2",
        save_final_diff=True,
    )
    await env.reset()
    result = await env.verify()
    self.assertTrue(result.is_valid)
    self.assertNotIn("download_file", self.environment.names())
    self.assertFalse(
        (env.trial_paths.agent_dir / sandbox_env.FINAL_DIFF_FILE).exists()
    )

  async def test_final_diff_failure_does_not_fail_grading(self):
    """A failed diff is logged; the episode is still graded."""
    self.environment.exec_results["rev-parse --show-toplevel"] = ExecResult(
        return_code=0, stdout="/testbed\nabc123\ntree456\n", stderr=""
    )
    self.environment.exec_results["diff --cached"] = ExecResult(
        return_code=1, stdout="", stderr="disk full"
    )
    self.environment.exec_results["mktemp"] = ExecResult(
        return_code=0, stdout="/tmp/tmp.abc123\n", stderr=""
    )
    env = self.make(save_final_diff=True)
    await env.reset()
    with self.assertLogs(level="WARNING") as logs:
      result = await env.verify()
    self.assertIn("disk full", "\n".join(logs.output))
    self.assertTrue(
        any(c == "rm -f /tmp/tmp.abc123" for c, _, _ in self.exec_commands())
    )
    self.assertEqual(result.reward, 1.0)
    self.assertFalse(
        (env.trial_paths.agent_dir / sandbox_env.FINAL_DIFF_FILE).exists()
    )

  async def test_step_runs_as_the_agent_user(self):
    harness = _FakeHarness()
    env = self.make(harness=harness)
    with self.assertRaisesRegex(RuntimeError, "reset"):
      await env.step("ls")
    await env.reset()
    result = await env.step("ls")
    self.assertTrue(result.done)
    self.assertEqual(harness.calls[-1], ("step", "ls", "agent"))

  async def test_verify_wipes_grading_dirs_then_runs_harbor_verifier(self):
    """Planted rewards and stale results.json are wiped before grading."""
    env = self.make()
    await env.reset()
    stale = env.trial_paths.reward_json_path
    stale.write_text('{"reward": 1}')
    stale_results = env.trial_paths.verifier_dir / "results.json"
    stale_results.write_text(
        json.dumps({"timeout_info": {"invalid_timeout": True}})
    )
    result = await env.verify()

    self.assertEqual(
        self.environment.names()[-4:],
        ["empty_dirs", "empty_dirs", "exec", "verify"],
    )
    lock = self.exec_commands()[-1]
    # Never world-writable: emptied with chmod=False, then only the grader's.
    wipes = [c[1] for c in self.environment.calls if c[0] == "empty_dirs"]
    self.assertEqual(wipes, [(["/logs/verifier"], False), (["/tests"], False)])
    self.assertEqual(
        lock,
        (
            "chown -- grader /logs/verifier && chmod 700 /logs/verifier",
            None,
            "root",
        ),
    )
    self.assertFalse(stale.exists())
    self.assertFalse(stale_results.exists())
    self.assertEqual(self.verifier_users, ["grader"])
    self.assertTrue(result.is_valid)
    self.assertEqual(result.reward, 1.0)
    self.assertEqual(result.fault, async_env.Fault.NONE)
    self.assertIn("verify", result.timings)

  async def test_verify_invalid_timeout_in_results_json_is_infra_fault(self):
    """Verifier `results.json` `timeout_info.invalid_timeout=True` is invalid."""
    env = self.make()
    await env.reset()
    self.verifier_outcome = VerifierResult(rewards={"reward": 0.0})
    self.verifier_results_text = json.dumps({
        "timeout_info": {"invalid_timeout": True, "phase": "p2p"},
    })
    with self.assertLogs(level="WARNING") as logs:
      result = await env.verify()
    self.assertFalse(result.is_valid)
    self.assertIsNone(result.reward)
    self.assertEqual(result.rewards, {})
    self.assertEqual(result.fault, async_env.Fault.INFRA)
    self.assertIn("invalid timeout", result.error)
    self.assertIn("p2p", result.error)
    self.assertIn("invalid timeout", "\n".join(logs.output))
    self.assertIn("verify", result.timings)

  async def test_verify_invalid_timeout_overrides_missing_reward(self):
    """Missing reward + `invalid_timeout=True` is INFRA, not AGENT 0.0."""
    env = self.make()
    await env.reset()
    self.verifier_outcome = verifier_lib.RewardFileNotFoundError("none")
    self.verifier_results_text = json.dumps({
        "timeout_info": {"invalid_timeout": True},
    })
    with self.assertLogs(level="WARNING"):
      result = await env.verify()
    self.assertFalse(result.is_valid)
    self.assertIsNone(result.reward)
    self.assertEqual(result.fault, async_env.Fault.INFRA)
    self.assertIn("invalid timeout", result.error)

  async def test_verify_valid_f2p_timeout_keeps_zero_reward(self):
    """`timeout_info.invalid_timeout=False` keeps valid 0.0 reward."""
    env = self.make()
    await env.reset()
    self.verifier_outcome = VerifierResult(rewards={"reward": 0.0})
    self.verifier_results_text = json.dumps({
        "timeout_info": {"invalid_timeout": False, "phase": "f2p"},
    })
    result = await env.verify()
    self.assertTrue(result.is_valid)
    self.assertEqual(result.reward, 0.0)
    self.assertEqual(result.fault, async_env.Fault.NONE)

  async def test_verify_ignores_missing_or_malformed_results_json(self):
    """Missing, malformed, or non-dict `results.json` leaves rewards intact."""
    for label, text in (
        ("missing", None),
        ("malformed", "{not json"),
        ("non_dict", '["not", "a", "dict"]'),
        ("null_timeout_info", '{"timeout_info": null}'),
        ("truthy_non_bool", '{"timeout_info": {"invalid_timeout": "true"}}'),
        ("truthy_int", '{"timeout_info": {"invalid_timeout": 1}}'),
    ):
      with self.subTest(case=label):
        self.environment = _FakeEnvironment()
        self.factory.return_value = self.environment
        self.verifier_outcome = VerifierResult(rewards={"reward": 1.0})
        self.verifier_results_text = text
        env = self.make()
        await env.reset()
        result = await env.verify()
        self.assertTrue(result.is_valid)
        self.assertEqual(result.reward, 1.0)
        self.assertEqual(result.fault, async_env.Fault.NONE)

  async def _run_until_the_sandbox_ends(
      self, end: Any
  ) -> tuple[sandbox_env.HarborSandboxEnv, Any]:
    """Resets, then a turn whose harness fails as the sandbox ends with `end`."""
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.reset()

    async def failing_step(model_text: str) -> async_env.StepResult:
      del model_text
      self.environment.pod_end = end
      raise RuntimeError("Harness crashed: exec failed")

    harness.step = failing_step
    return env, env.step("ls")

  async def test_oom_kill_ends_the_episode_with_reward_zero(self):
    """The agent ran the sandbox out of its memory: graded 0, valid."""
    end = pod_io.PodEnd(pod_io.OOM_KILLED, "container OOMKilled")
    env, step = await self._run_until_the_sandbox_ends(end)
    result = await step
    self.assertTrue(result.done)
    self.assertEqual(result.observation, [])
    self.assertEqual(
        result.info, {"fault": "agent", "end_reason": "oom_killed"}
    )
    verified = await env.verify()
    self.assertNotIn("verify", self.environment.names())  # Nothing to grade.
    self.assertTrue(verified.is_valid)
    self.assertEqual(verified.reward, 0.0)
    self.assertEqual(verified.fault, async_env.Fault.AGENT)
    self.assertIn("oom_killed", verified.error)

  async def test_lost_sandbox_fails_the_turn_and_is_infra(self):
    """Any other end of the sandbox fails the turn; grading says infra."""
    for reason in ("deleted", "evicted", "preempted", "node_lost", "failed"):
      with self.subTest(reason=reason):
        self.environment = _FakeEnvironment()
        self.factory.return_value = self.environment
        env, step = await self._run_until_the_sandbox_ends(
            pod_io.PodEnd(reason, "test")
        )
        with self.assertRaisesRegex(RuntimeError, "Harness crashed"):
          await step
        verified = await env.verify()
        self.assertNotIn("verify", self.environment.names())
        self.assertFalse(verified.is_valid)
        self.assertEqual(verified.fault, async_env.Fault.INFRA)
        self.assertIn(reason, verified.error)

  async def test_pod_checked_before_grading(self):
    """A sandbox that restarted between commands is never graded."""
    env = self.make()
    await env.reset()

    async def check_pod() -> Any:
      self.environment.pod_end = pod_io.PodEnd("container_restarted", "x")
      return self.environment.pod_end

    self.environment.check_pod = check_pod
    result = await env.verify()
    self.assertNotIn("verify", self.environment.names())
    self.assertEqual(result.fault, async_env.Fault.INFRA)
    self.assertIn("container_restarted", result.error)

  async def test_harness_failure_without_a_sandbox_end_is_raised(self):
    """Without a sandbox end, a harness failure is raised as before."""
    _, step = await self._run_until_the_sandbox_ends(None)
    with self.assertRaisesRegex(RuntimeError, "Harness crashed"):
      await step

  async def test_pod_checked_after_harness_step_error(self):
    """A harness error probes the pod (e.g. tmux failing on a replaced pod)."""
    # Pod replaced under Terminus-2: check_pod records end_reason="replaced"
    # and the harness error still propagates so training masks the episode.
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.reset()
    checks = 0

    async def check_replaced() -> Any:
      nonlocal checks
      checks += 1
      self.environment.pod_end = pod_io.PodEnd("replaced", "uid changed")
      return self.environment.pod_end

    self.environment.check_pod = check_replaced

    async def tmux_gone(model_text: str) -> async_env.StepResult:
      del model_text
      raise runtime.HarnessFailedError("Harness error: tmux: no server running")

    harness.step = tmux_gone
    with (
        self.assertLogs(level="WARNING") as logs,
        self.assertRaisesRegex(runtime.HarnessFailedError, "tmux"),
    ):
      await env.step("ls")
    self.assertIn("replaced", "\n".join(logs.output))
    self.assertEqual(checks, 1)
    self.assertEqual(self.environment.pod_end.reason, "replaced")
    # verify() sees the recorded end without running grading or re-probing.
    verified = await env.verify()
    self.assertEqual(checks, 1)
    self.assertNotIn("verify", self.environment.names())
    self.assertEqual(verified.fault, async_env.Fault.INFRA)
    self.assertIn("replaced", verified.error)

    # Container OOM-restarted between turns: check_pod finds oom_killed, so the
    # step ends cleanly as an agent fault instead of failing as infra.
    self.environment = _FakeEnvironment()
    self.factory.return_value = self.environment
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.reset()

    async def check_oom() -> Any:
      self.environment.pod_end = pod_io.PodEnd(
          pod_io.OOM_KILLED, "container OOMKilled"
      )
      return self.environment.pod_end

    self.environment.check_pod = check_oom
    harness.step = tmux_gone
    result = await env.step("ls")
    self.assertTrue(result.done)
    self.assertEqual(
        result.info, {"fault": "agent", "end_reason": "oom_killed"}
    )

    # Healthy pod (e.g. agent exited tmux via Ctrl+D): stays unlabelled.
    self.environment = _FakeEnvironment()
    self.factory.return_value = self.environment
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.reset()
    healthy_checks = 0

    async def check_healthy() -> Any:
      nonlocal healthy_checks
      healthy_checks += 1
      return None

    self.environment.check_pod = check_healthy
    harness.step = tmux_gone
    with self.assertRaisesRegex(runtime.HarnessFailedError, "tmux"):
      await env.step("ls")
    self.assertEqual(healthy_checks, 1)
    self.assertIsNone(self.environment.pod_end)

  async def test_pod_check_error_does_not_mask_step_error(self):
    """A failing check_pod logs a warning and still raises the step error."""
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.reset()

    async def broken_check() -> Any:
      raise RuntimeError("api down")

    self.environment.check_pod = broken_check

    async def tmux_gone(model_text: str) -> async_env.StepResult:
      del model_text
      raise runtime.HarnessFailedError("Harness error: tmux gone")

    harness.step = tmux_gone
    with (
        self.assertLogs(level="WARNING") as logs,
        self.assertRaisesRegex(runtime.HarnessFailedError, "tmux gone"),
    ):
      await env.step("ls")
    self.assertIn("Pod check failed", "\n".join(logs.output))

  async def test_pod_checked_after_reset_error(self):
    """A pod lost during harness setup is recorded before reset() raises."""
    harness = _FakeHarness()
    env = self.make(harness=harness)

    async def check_replaced() -> Any:
      self.environment.pod_end = pod_io.PodEnd("replaced", "uid changed")
      return self.environment.pod_end

    self.environment.check_pod = check_replaced

    async def broken_reset(environment: Any, instruction: str) -> Any:
      del environment, instruction
      raise RuntimeError("tmux new-session failed")

    harness.reset = broken_reset
    with (
        self.assertLogs(level="WARNING") as logs,
        self.assertRaisesRegex(RuntimeError, "tmux new-session failed"),
    ):
      await env.reset()
    self.assertIn("replaced", "\n".join(logs.output))
    self.assertEqual(self.environment.pod_end.reason, "replaced")

  async def test_pod_checked_after_grading_error(self):
    """A pod replaced mid-grading is infra, not an agent missing-reward 0."""
    env = self.make()
    await env.reset()
    calls = 0

    async def check_pod() -> Any:
      nonlocal calls
      calls += 1
      if calls >= 2:
        self.environment.pod_end = pod_io.PodEnd("replaced", "uid changed")
      return self.environment.pod_end

    self.environment.check_pod = check_pod
    self.verifier_outcome = verifier_lib.RewardFileNotFoundError("no reward")
    result = await env.verify()
    self.assertEqual(calls, 2)
    self.assertFalse(result.is_valid)
    self.assertEqual(result.fault, async_env.Fault.INFRA)
    self.assertIn("replaced", result.error)

  async def test_oom_kill_while_grading_is_the_agents_fault(self):
    """test.sh running the sandbox out of memory scores 0; eviction is infra."""
    env = self.make()
    await env.reset()
    oom = pod_io.PodEnd(pod_io.OOM_KILLED, "container OOMKilled")
    for end, fault in (
        (oom, async_env.Fault.AGENT),
        (pod_io.PodEnd("evicted", "x"), async_env.Fault.INFRA),
    ):
      with self.subTest(end=end.reason):
        record = self.environment._record

        def kill(name: str, detail: Any = None, end=end, record=record) -> None:
          record(name, detail)
          if name == "verify":  # test.sh ran the sandbox out of memory.
            self.environment.pod_end = end

        self.environment._record = kill
        self.verifier_outcome = pod_io.SandboxOOMError("killed", end)
        result = await env.verify()
        self.assertEqual(result.fault, fault)
        self.assertEqual(result.is_valid, fault == async_env.Fault.AGENT)
        self.environment._record = record
        self.environment.pod_end = None

  async def test_verify_classifies_failures(self):
    """No (or an empty) reward file scores 0; anything else is infra."""
    cases = [
        (verifier_lib.RewardFileNotFoundError("none"), async_env.Fault.AGENT),
        (verifier_lib.RewardFileEmptyError("empty"), async_env.Fault.AGENT),
        (verifier_lib.VerifierOutputParseError("nan"), async_env.Fault.INFRA),
        (TimeoutError(), async_env.Fault.INFRA),
        (verifier_lib.AddTestsDirError("socket closed"), async_env.Fault.INFRA),
        (RuntimeError("pod gone"), async_env.Fault.INFRA),
    ]
    for error, fault in cases:
      with self.subTest(error=type(error).__name__):
        self.environment = _FakeEnvironment()
        self.factory.return_value = self.environment
        env = self.make()
        await env.reset()
        self.verifier_outcome = error
        result = await env.verify()
        self.assertEqual(result.fault, fault)
        self.assertTrue(result.error.startswith(type(error).__name__))
        if fault == async_env.Fault.AGENT:
          self.assertTrue(result.is_valid)
          self.assertEqual(result.reward, 0.0)
        else:
          self.assertFalse(result.is_valid)
          self.assertIsNone(result.reward)

  async def test_verify_error_includes_the_cause(self):
    """Wrapped errors (e.g. DownloadVerifierDirError) keep their cause."""
    env = self.make()
    await env.reset()
    try:
      raise ConnectionResetError("stream reset")
    except ConnectionResetError as cause:
      wrapped = verifier_lib.DownloadVerifierDirError("download failed")
      wrapped.__cause__ = cause
    self.verifier_outcome = wrapped
    result = await env.verify()
    self.assertEqual(
        result.error,
        "DownloadVerifierDirError: download failed <- ConnectionResetError:"
        " stream reset",
    )

  async def test_verify_uses_the_task_verifier_timeout(self):
    """The task's verifier timeout bounds grading."""
    env = self.make()
    await env.reset()
    timeouts = []

    async def time_out(awaitable: Any, timeout: float) -> Any:
      awaitable.close()
      timeouts.append(timeout)
      raise TimeoutError()

    with mock.patch.object(sandbox_env.asyncio, "wait_for", time_out):
      result = await env.verify()
    self.assertEqual(timeouts, [30.0])
    self.assertEqual(result.fault, async_env.Fault.INFRA)
    self.assertTrue(result.error.startswith("TimeoutError"))

  async def test_verify_timeout_sec_caps_task_verifier_timeout(self):
    """verify_timeout_sec caps task.toml's timeout without raising it."""
    timeouts = []

    async def time_out(awaitable: Any, timeout: float) -> Any:
      awaitable.close()
      timeouts.append(timeout)
      raise TimeoutError()

    # Cap below task.toml's 30 s: caps at 10 s and reports a readable message.
    env = self.make(verify_timeout_sec=10.0)
    await env.reset()
    with mock.patch.object(sandbox_env.asyncio, "wait_for", time_out):
      result = await env.verify()
    self.assertEqual(timeouts, [10.0])
    self.assertEqual(result.fault, async_env.Fault.INFRA)
    self.assertEqual(
        result.error, "TimeoutError: verifier timed out after 10 s"
    )
    self.assertIn("verify", result.timings)

    # Cap above task.toml's 30 s: keeps task.toml's 30 s.
    self.environment = _FakeEnvironment()
    self.factory.return_value = self.environment
    env = self.make(verify_timeout_sec=120.0)
    await env.reset()
    with mock.patch.object(sandbox_env.asyncio, "wait_for", time_out):
      await env.verify()
    self.assertEqual(timeouts, [10.0, 30.0])

    with self.assertRaisesRegex(ValueError, "verify_timeout_sec"):
      self.make(verify_timeout_sec=0.0)

  async def test_close_during_start_stops_the_sandbox_reset_claims(self):
    """close() while the sandbox is being claimed: reset() releases it after."""
    claimed = asyncio.Event()
    real_start = self.environment.start

    async def slow_start(force_build: bool) -> None:
      await claimed.wait()
      await real_start(force_build)

    self.environment.start = slow_start
    harness = _FakeHarness()
    env = self.make(harness=harness)
    reset = asyncio.create_task(env.reset())
    await asyncio.sleep(0)
    await env.close()  # Nothing claimed yet, so this releases nothing.
    self.assertEqual(self.environment.names(), ["stop"])
    claimed.set()
    with self.assertRaisesRegex(RuntimeError, "closed during reset"):
      await reset
    self.assertEqual(
        self.environment.names(), ["stop", "start", "healthcheck", "stop"]
    )
    self.assertEqual(
        [name for name, _, _ in harness.calls], ["close", "close"]
    )  # never reset

  async def test_close_during_harness_reset_closes_the_harness_after(self):
    """close() before the harness started: reset() closes it afterwards."""
    gate = asyncio.Event()
    harness = _FakeHarness()
    real_reset = harness.reset

    async def slow_reset(environment, instruction):
      await gate.wait()
      return await real_reset(environment, instruction)

    harness.reset = slow_reset
    env = self.make(harness=harness)
    reset = asyncio.create_task(env.reset())
    while "exec" not in self.environment.names():
      await asyncio.sleep(0)
    await env.close()
    gate.set()
    with self.assertRaisesRegex(RuntimeError, "closed during reset"):
      await reset
    self.assertEqual(
        [name for name, _, _ in harness.calls], ["close", "reset", "close"]
    )
    self.assertEqual(self.environment.names().count("stop"), 2)

  async def test_close_is_idempotent_and_survives_errors(self):
    """close() stops the sandbox once, even if stopping fails."""
    harness = _FakeHarness()
    env = self.make(harness=harness)
    await env.close()  # before reset: nothing to stop
    self.assertEqual(self.environment.calls, [])

    env = self.make(harness=harness)
    await env.reset()
    self.environment.stop_error = RuntimeError("api down")
    with self.assertLogs(level="ERROR"):
      await env.close()
    await env.close()
    self.assertEqual(self.environment.names().count("stop"), 1)
    self.assertEqual([c[0] for c in harness.calls].count("close"), 2)
    with self.assertRaisesRegex(RuntimeError, "once"):
      await env.reset()


class PrepareSandboxCommandTest(unittest.TestCase):
  """Runs prepare_sandbox_command under a temporary root."""

  def test_hides_grading_files(self):
    """Removes /tests and /solution and locks /logs/verifier."""
    root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    paths = EnvironmentPaths._with_root(pathlib.PurePosixPath(root))
    for planted in (
        "tests/test.sh",
        "solution/solve.sh",
        "logs/verifier/reward.json",
    ):
      (root / planted).parent.mkdir(parents=True, exist_ok=True)
      (root / planted).write_text("x")
    # chown 0:0 needs root; record the call instead.
    bin_dir = root / "bin"
    bin_dir.mkdir()
    (bin_dir / "chown").write_text(
        f'#!/bin/sh\necho "$@" > {root}/chown.args\n'
    )
    (bin_dir / "chown").chmod(0o755)

    subprocess.run(
        ["sh", "-c", sandbox_env.prepare_sandbox_command(paths)],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        check=True,
    )
    self.assertFalse((root / "tests").exists())
    self.assertFalse((root / "solution").exists())
    verifier_dir = root / "logs" / "verifier"
    self.assertEqual(list(verifier_dir.iterdir()), [])
    self.assertEqual(stat.S_IMODE(verifier_dir.stat().st_mode), 0o700)
    self.assertEqual(
        (root / "chown.args").read_text().split(), ["0:0", str(verifier_dir)]
    )
    for open_dir in ("agent", "artifacts"):
      mode = (root / "logs" / open_dir).stat().st_mode
      self.assertEqual(stat.S_IMODE(mode), 0o777)

  def test_command_builders_quote_shell_metacharacters(self):
    diff_cmd = sandbox_env.final_diff_command(
        "/tmp/repo's dir", "tree'id", "/tmp/out'file"
    )
    self.assertIn("cd -- '/tmp/repo'\"'\"'s dir'", diff_cmd)
    self.assertIn("'/tmp/out'\"'\"'file'", diff_cmd)
    self.assertIn("'tree'\"'\"'id'", diff_cmd)

    lock_cmd = sandbox_env.lock_verifier_dir_command(
        "/logs/ver's dir", "user'1"
    )
    self.assertEqual(
        lock_cmd,
        "chown -- 'user'\"'\"'1' '/logs/ver'\"'\"'s dir'"
        " && chmod 700 '/logs/ver'\"'\"'s dir'",
    )


if __name__ == "__main__":
  unittest.main()
