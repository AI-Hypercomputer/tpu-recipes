"""Tests for harbor_env.adapters.tunix.

Tunix is not a dependency of harbor_env, so where it is not installed these
tests stand in minimal copies of the Tunix pieces the adapter uses (registry,
`BaseTaskEnv`, `ConversationAgentBase`, `Step`/`Action`). The adapter's
behavior with Tunix's real `TrajectoryCollectEngine` is checked by real runs
in the trainer image.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import importlib.util
import json
import os
import pathlib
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


def _install_tunix_stand_ins() -> None:
  """Registers minimal Tunix modules unless the real Tunix is importable."""
  try:
    importlib.import_module("tunix.rl.agentic.agents.base_agent")
    return
  except ImportError:
    pass

  class Registry:
    """Name -> class map with a `register(name)` decorator, as in Tunix."""

    def __init__(self):
      self._registry = {}

    def register(self, name):
      def decorator(cls):
        if name in self._registry:
          raise KeyError(name)
        self._registry[name] = cls
        return cls

      return decorator

    def get(self, name):
      return self._registry[name]

  envs, agents = Registry(), Registry()
  registry = types.ModuleType("tunix.dist_rl.common.registry")
  registry.ENV_REGISTRY, registry.AGENT_REGISTRY = envs, agents
  registry.register_env, registry.register_agent = (
      envs.register,
      agents.register,
  )

  agent_types = types.ModuleType("tunix.rl.agentic.agents.agent_types")

  @dataclasses.dataclass
  class Step:
    model_response: str = ""
    action: object = None
    observation: object = None
    reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = dataclasses.field(default_factory=dict)

  @dataclasses.dataclass
  class Action:
    action: object = None

  @dataclasses.dataclass
  class Trajectory:
    task: object = None
    steps: list[Any] = dataclasses.field(default_factory=list)

  agent_types.Step, agent_types.Action = Step, Action
  agent_types.Trajectory = Trajectory

  base_agent = types.ModuleType("tunix.rl.agentic.agents.base_agent")

  class ConversationAgentBase:
    """Same contract as Tunix's (base_agent.py)."""

    def __init__(self, system_prompt):
      self.system_prompt = system_prompt
      self._trajectory = Trajectory()
      self._messages = []
      self._init_messages(system_prompt)

    def _init_messages(self, system_prompt):
      self._messages = [{"role": "system", "content": system_prompt or ""}]

    @property
    def chat_completions(self):
      return self._messages

    @property
    def trajectory(self):
      return self._trajectory

    def update_from_env(self, observation, reward, done, info=None, **kw):
      del kw
      if self._trajectory.steps:
        step = self._trajectory.steps[-1]
        step.observation, step.reward, step.done = observation, reward, done
        step.info = info or {}
      if observation is not None:
        self._observation_to_messages(observation, reward, done, info)

  base_agent.ConversationAgentBase = ConversationAgentBase

  base_environment = types.ModuleType(
      "tunix.rl.agentic.environments.base_environment"
  )

  class BaseTaskEnv:
    """Same constructor contract as Tunix's (base_environment.py)."""

    def __init__(self, task=None, *, reward_fn=None, max_steps=1, **kwargs):
      self.task = task or {}
      self.reward_fn = reward_fn
      self.max_steps = max_steps
      self.step_count = 0
      self.extra_kwargs = kwargs

  base_environment.BaseTaskEnv = BaseTaskEnv
  for name, module in {
      "tunix.dist_rl.common.registry": registry,
      "tunix.rl.agentic.agents.agent_types": agent_types,
      "tunix.rl.agentic.agents.base_agent": base_agent,
      "tunix.rl.agentic.environments.base_environment": base_environment,
  }.items():
    parts = name.split(".")
    for i in range(1, len(parts)):
      sys.modules.setdefault(
          ".".join(parts[:i]), types.ModuleType(".".join(parts[:i]))
      )
    sys.modules[name] = module


_install_tunix_stand_ins()

# pylint: disable=g-import-not-at-top
from harbor_env.adapters import tunix as adapter
from harbor_env.core import async_env

# pylint: enable=g-import-not-at-top


class _FakeEpisode:
  """Stands in for HarborSandboxEnv: scripted observations, async methods."""

  instances: list[_FakeEpisode] = []

  def __init__(
      self,
      task_dir,
      *,
      trial_dir,
      harness,
      environment_kwargs,
      save_final_diff,
      verify_timeout_sec=None,
  ):
    self.task_dir, self.trial_dir = task_dir, trial_dir
    self.save_final_diff = save_final_diff
    self.verify_timeout_sec = verify_timeout_sec
    self.harness, self.environment_kwargs = harness, environment_kwargs
    self.replies: list[str] = []
    self.closed = False
    self.verify_calls = 0
    self.verify_result = async_env.VerifyResult(
        rewards={"reward": 1}, is_valid=True
    )
    self.step_delay = 0.0
    _FakeEpisode.instances.append(self)

  async def reset(self):
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]

  async def step(self, text):
    await asyncio.sleep(self.step_delay)
    self.replies.append(text)
    if text == "bad":
      return async_env.StepResult(
          observation=[{"role": "user", "content": "Format error"}],
          done=False,
          info={"reply_dropped": True},
      )
    if text == "submit":
      return async_env.StepResult(observation=[], done=True)
    if text == "submit_fault_none":
      return async_env.StepResult(
          observation=[],
          done=True,
          info={"fault": async_env.Fault.NONE.value},
      )
    if text == "incomplete":
      return async_env.StepResult(
          observation=[],
          done=True,
          info={"exit": "finished", "agent_finished": False},
      )
    if text == "oom":
      return async_env.StepResult(
          observation=[],
          done=True,
          info={
              "fault": async_env.Fault.AGENT.value,
              "end_reason": "oom_killed",
          },
      )
    if text == "last":  # The harness stopped at its own turn limit.
      return async_env.StepResult(
          observation=[],
          done=True,
          info={"exit": "finished", "truncated": True},
      )
    return async_env.StepResult(
        observation=[{"role": "user", "content": f"ran {text}"}], done=False
    )

  async def verify(self):
    self.verify_calls += 1
    return self.verify_result

  async def close(self):
    self.closed = True


def _env(**overrides):
  kwargs = {"task_dir": "/tasks/t1", "harness": "terminus2"}
  kwargs.update(overrides)
  return adapter.HarborEnv(**kwargs)


class AdapterTest(unittest.TestCase):
  """The env and agent against a scripted episode."""

  def setUp(self):
    super().setUp()
    _FakeEpisode.instances = []
    self.enterContext(
        mock.patch.object(adapter.sandbox_env, "HarborSandboxEnv", _FakeEpisode)
    )
    self.enterContext(
        mock.patch.dict(adapter.HARNESSES, {"terminus2": lambda **kw: kw})
    )

  def test_registered_under_the_documented_names(self):
    """`harbor_env` and `harbor_agent` resolve from the Tunix registry."""
    reg = adapter.registry
    self.assertIs(reg.ENV_REGISTRY.get("harbor_env"), adapter.HarborEnv)
    self.assertIs(reg.AGENT_REGISTRY.get("harbor_agent"), adapter.HarborAgent)
    self.assertEqual(
        sorted(adapter.HARNESSES),
        ["mini_swe_agent", "openhands_tunix", "terminus2"],
    )

  def test_config_from_metadata_and_tunix_keys(self):
    """env_config fields configure the episode; Tunix's keys are kept."""
    env = _env(
        harness_options={"step_timeout_sec": 5},
        environment_kwargs={"namespace": "ns"},
        max_steps=7,
        group_index=3,
        policy_version=9,
        num_generations=8,
    )
    self.assertEqual(env.max_steps, 7)
    self.assertEqual(env.task["policy_version"], 9)
    self.assertEqual(env.extra_kwargs, {"group_index": 3, "num_generations": 8})
    env.reset()
    self.assertEqual(len(_FakeEpisode.instances), 1)
    episode = _FakeEpisode.instances[0]
    self.assertEqual(episode.harness, {"step_timeout_sec": 5})
    self.assertEqual(episode.environment_kwargs, {"namespace": "ns"})
    self.assertTrue(
        str(episode.trial_dir).startswith("/tmp/harbor_env_trials/t1-")
    )
    self.assertFalse(episode.save_final_diff)
    _env(save_final_diff=True).reset()
    self.assertTrue(_FakeEpisode.instances[-1].save_final_diff)

  def test_worker_environment_kwargs_override_the_request(self):
    """The worker's own settings (e.g. owner_pod) reach every episode."""
    self.enterContext(
        mock.patch.dict(adapter.WORKER_ENVIRONMENT_KWARGS, {"owner_pod": "p:u"})
    )
    _env(environment_kwargs={"namespace": "ns", "owner_pod": "x:y"}).reset()
    self.assertEqual(
        _FakeEpisode.instances[-1].environment_kwargs,
        {"namespace": "ns", "owner_pod": "p:u"},
    )

  def test_harness_gets_the_step_timeout_by_default(self):
    """step_timeout_sec reaches the harness unless harness_options sets it."""
    _env(step_timeout_sec=42).reset()
    self.assertEqual(
        _FakeEpisode.instances[-1].harness, {"step_timeout_sec": 42}
    )

  def test_openhands_tunix_gets_max_steps_by_default(self):
    """openhands_tunix ends episodes itself, at the env's max_steps."""
    self.enterContext(
        mock.patch.dict(adapter.HARNESSES, {"openhands_tunix": lambda **kw: kw})
    )
    _env(harness="openhands_tunix", max_steps=7).reset()
    self.assertEqual(_FakeEpisode.instances[-1].harness["max_steps"], 7)
    _env(
        harness="openhands_tunix", max_steps=7, harness_options={"max_steps": 3}
    ).reset()
    self.assertEqual(_FakeEpisode.instances[-1].harness["max_steps"], 3)
    _env(max_steps=7).reset()
    self.assertNotIn("max_steps", _FakeEpisode.instances[-1].harness)

  def test_rejects_unknown_harness_and_bad_max_steps(self):
    with self.assertRaisesRegex(ValueError, "harness"):
      _env(harness="nope")
    with self.assertRaisesRegex(ValueError, "max_steps"):
      _env(max_steps=0)

  def test_episode_messages_grow_and_keep_dropped_replies(self):
    """Replies and observations append; a dropped reply stays in place."""
    env, agent = _env(), adapter.HarborAgent(scaffold="ignored")
    self.assertEqual(agent.chat_completions, [])
    obs, _ = env.reset()
    agent.update_from_env(obs, 0.0, False, {})
    turns = []
    for reply in ("ls", "bad", "submit"):
      action = agent.update_from_model(reply).action
      obs, reward, done, info = env.step(action)
      agent.update_from_env(obs, reward, done, info)
      turns.append((reward, done, info))
    self.assertEqual(
        agent.chat_completions,
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "ls"},
            {"role": "user", "content": "ran ls"},
            {"role": "assistant", "content": "bad"},
            {"role": "user", "content": "Format error"},
            {"role": "assistant", "content": "submit"},
        ],
    )
    self.assertEqual(turns[1], (0.0, False, {"reply_dropped": True}))
    self.assertTrue(turns[2][1])
    self.assertEqual(len(agent.trajectory.steps), 3)
    self.assertEqual(env.step_count, 3)

  def test_end_of_turn_marker_is_not_passed_to_the_harness(self):
    """The sampler's trailing `<|im_end|>` stays in Tunix's view only."""
    env, agent = _env(), adapter.HarborAgent()
    agent.update_from_env(env.reset()[0], 0.0, False, {})
    env.step(agent.update_from_model("ls<|im_end|>").action)
    self.assertEqual(_FakeEpisode.instances[0].replies, ["ls"])
    self.assertEqual(agent.chat_completions[-1]["content"], "ls<|im_end|>")

  def test_strip_think_blocks_disabled_by_default(self):
    """By default, reasoning text and `</think>` pass through unchanged."""
    env = _env()
    env.reset()
    env.step("thought</think>\n\nls<|im_end|>")
    self.assertEqual(
        _FakeEpisode.instances[0].replies, ["thought</think>\n\nls"]
    )

  def test_strip_think_blocks_strips_through_last_closing_tag(self):
    """When enabled, strips leading reasoning up through the last `</think>`."""
    cases = [
        ("prompt opened think</think>\n\n  ls<|im_end|>", "ls"),
        ("<think>explicit open</think>\t  ls", "ls"),
        ("mentions </think> mid-thought</think>\n\nls<|im_end|>", "ls"),
        ("no closing tag here<|im_end|>", "no closing tag here"),
        ("only thinking</think>   \n<|im_end|>", ""),
    ]
    for raw, want in cases:
      with self.subTest(raw=raw):
        env, agent = _env(strip_think_blocks=True), adapter.HarborAgent()
        agent.update_from_env(env.reset()[0], 0.0, False, {})
        env.step(agent.update_from_model(raw).action)
        self.assertEqual(_FakeEpisode.instances[-1].replies, [want])
        # Agent's chat history keeps the raw model response for tokenization.
        self.assertEqual(agent.chat_completions[-1]["content"], raw)

  def test_later_system_messages_become_user_messages(self):
    agent = adapter.HarborAgent()
    agent.update_from_env(
        {"messages": [{"role": "system", "content": "s"}]}, 0.0, False, {}
    )
    agent.update_from_model("x")
    agent.update_from_env(
        {"messages": [{"role": "system", "content": "n"}]}, 0.0, False, {}
    )
    self.assertEqual(
        [m["role"] for m in agent.chat_completions],
        ["system", "assistant", "user"],
    )

  def test_turn_limit_end_is_not_done_and_still_graded(self):
    """Tunix's own max_steps check ends it (MAX_STEPS_REACHED) in any version.

    The step keeps `info["truncated"]` for Tunix versions that read it.
    """
    env = _env(harness="terminus2", max_steps=2)
    env.reset()
    env.step("ls")
    obs, _, done, info = env.step("last")
    self.assertFalse(done)
    self.assertEqual(obs, {"messages": []})
    self.assertTrue(info["truncated"])
    self.assertEqual(env.final_reward_fn(), 1.0)

  def test_step_after_the_harness_limit_ends_the_episode(self):
    """A harness hitting its limit before max_steps ends immediately."""
    env = _env(harness="terminus2", max_steps=5)
    env.reset()
    obs, reward, done, info = env.step("last")
    self.assertEqual(obs, {"messages": []})
    self.assertEqual(reward, 0.0)
    self.assertTrue(done)
    self.assertTrue(info["truncated"])
    # A defensive follow-up step still ends cleanly without calling the episode.
    obs, reward, done, info = env.step("more")
    self.assertEqual(
        (obs, reward, done, info),
        ({"messages": []}, 0.0, True, {"truncated": True}),
    )
    self.assertEqual(_FakeEpisode.instances[-1].replies, ["last"])
    self.assertEqual(env.step_count, 2)
    self.assertEqual(env.final_reward_fn(), 1.0)

  def test_finished_episode_is_done(self):
    env = _env(max_steps=2)
    env.reset()
    _, _, done, info = env.step("submit")
    self.assertTrue(done)
    self.assertNotIn("truncated", info)

  def test_require_finish_for_reward_grades_normal_finish_including_last_turn(
      self,
  ):
    """Finished episodes (including on max_steps) run the verifier normally."""
    env = _env(max_steps=2, require_finish_for_reward=True)
    env.reset()
    env.step("ls")
    _, _, done, info = env.step("submit")
    self.assertTrue(done)
    self.assertNotIn("truncated", info)
    self.assertEqual(env.final_reward_fn(), 1.0)
    self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 1)

    # Infra faults on a finished episode still raise rather than scoring 0.
    env_err = _env(max_steps=2, require_finish_for_reward=True)
    env_err.reset()
    env_err.step("submit")
    _FakeEpisode.instances[-1].verify_result = async_env.VerifyResult(
        rewards={}, is_valid=False, fault=async_env.Fault.INFRA, error="boom"
    )
    with self.assertRaisesRegex(RuntimeError, "infra.*boom"):
      env_err.final_reward_fn()
    self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 1)

  def test_require_finish_for_reward_scores_zero_on_turn_limit(self):
    """Truncated episodes return 0.0 (Fault.AGENT) without running verify()."""
    for max_steps, steps in ((2, ("ls", "last")), (5, ("last",))):
      with self.subTest(max_steps=max_steps):
        env = _env(max_steps=max_steps, require_finish_for_reward=True)
        env.reset()
        for reply in steps:
          env.step(reply)
        self.assertEqual(env.final_reward_fn(), 0.0)
        self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 0)
        self.assertIsNotNone(env.verify_result)
        self.assertTrue(env.verify_result.is_valid)
        self.assertEqual(env.verify_result.reward, 0.0)
        self.assertEqual(env.verify_result.fault, async_env.Fault.AGENT)

  def test_require_finish_for_reward_scores_zero_when_ended_unfinished(self):
    """Episodes stopped early (e.g. MAX_CONTEXT) skip verify() and score 0.0."""
    env = _env(max_steps=5, require_finish_for_reward=True)
    env.reset()
    _, _, done, _ = env.step("ls")
    self.assertFalse(done)
    self.assertEqual(env.final_reward_fn(), 0.0)
    self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 0)
    self.assertIsNotNone(env.verify_result)
    self.assertTrue(env.verify_result.is_valid)
    self.assertEqual(env.verify_result.fault, async_env.Fault.AGENT)

  def test_require_finish_for_reward_scores_zero_on_agent_unfinished_exit(self):
    """Non-truncated unfinished harness exits (e.g. dead session) score 0.0."""
    env = _env(max_steps=5, require_finish_for_reward=True)
    env.reset()
    _, _, done, info = env.step("incomplete")
    self.assertTrue(done)
    self.assertFalse(info["agent_finished"])
    self.assertNotIn("truncated", info)
    self.assertEqual(env.final_reward_fn(), 0.0)
    self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 0)
    self.assertIsNotNone(env.verify_result)
    self.assertTrue(env.verify_result.is_valid)
    self.assertEqual(env.verify_result.fault, async_env.Fault.AGENT)

  def test_require_finish_for_reward_scores_zero_on_agent_fault_oom(self):
    """Agent-caused sandbox OOM kill is not treated as finished."""
    env = _env(max_steps=5, require_finish_for_reward=True)
    env.reset()
    _, _, done, info = env.step("oom")
    self.assertTrue(done)
    self.assertEqual(info["fault"], async_env.Fault.AGENT.value)
    self.assertEqual(env.final_reward_fn(), 0.0)
    self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 0)
    self.assertIsNotNone(env.verify_result)
    self.assertTrue(env.verify_result.is_valid)
    self.assertEqual(env.verify_result.fault, async_env.Fault.AGENT)
    self.assertIn("oom_killed", env.verify_result.error)

    # `Fault.NONE` in step info still counts as a normal finish.
    env_ok = _env(max_steps=5, require_finish_for_reward=True)
    env_ok.reset()
    env_ok.step("submit_fault_none")
    self.assertEqual(env_ok.final_reward_fn(), 1.0)
    self.assertEqual(_FakeEpisode.instances[-1].verify_calls, 1)

  def test_final_reward_is_the_verifier_reward(self):
    env = _env()
    env.reset()
    self.assertEqual(env.final_reward_fn(), 1.0)
    env.close()
    self.assertTrue(_FakeEpisode.instances[0].closed)

  def test_invalid_verifier_result_raises(self):
    """Infra faults fail the trajectory instead of scoring 0."""
    env = _env()
    env.reset()
    _FakeEpisode.instances[0].verify_result = async_env.VerifyResult(
        rewards={}, is_valid=False, fault=async_env.Fault.INFRA, error="boom"
    )
    with self.assertRaisesRegex(RuntimeError, "infra.*boom"):
      env.final_reward_fn()

  def test_verify_timeout_fails_instead_of_scoring_zero(self):
    """A slow verifier raises RuntimeError and passes verify_timeout_sec."""
    env = _env(verify_timeout_sec=0.2)
    env.reset()
    self.assertEqual(_FakeEpisode.instances[0].verify_timeout_sec, 0.2)

    async def slow():
      await asyncio.sleep(5)

    _FakeEpisode.instances[0].verify = slow
    with mock.patch.object(adapter, "_VERIFY_TIMEOUT_HEADROOM_SEC", 0.0):
      with self.assertRaisesRegex(RuntimeError, "Verifier timed out") as ctx:
        env.final_reward_fn()
    self.assertNotIsInstance(ctx.exception, TimeoutError)

    with self.assertRaisesRegex(ValueError, "verify_timeout_sec"):
      _env(verify_timeout_sec=0.0)

  def test_step_timeout_fails_and_cancels_the_coroutine(self):
    """A stuck step fails the trajectory (not ENV_TIMEOUT) and is cancelled."""
    env = _env(step_timeout_sec=0.2)
    env.reset()
    episode = _FakeEpisode.instances[0]
    episode.step_delay = 5
    with mock.patch.object(adapter, "_STEP_TIMEOUT_HEADROOM_SEC", 0.0):
      with self.assertRaisesRegex(RuntimeError, "Step timed out") as ctx:
        env.step("ls")
    self.assertNotIsInstance(ctx.exception, TimeoutError)
    self.assertEqual(episode.replies, [])  # cancelled before it finished

  def test_one_episode_per_env(self):
    env = _env()
    env.reset()
    with self.assertRaisesRegex(RuntimeError, "one episode"):
      env.reset()


class HarborEnvVerifyIntegrationTest(unittest.TestCase):
  """Verifies `HarborEnv._verify()` against real `HarborSandboxEnv.verify()`."""

  def _make_episode(
      self, trial_dir: pathlib.Path, *, verify_timeout_sec: float | None = None
  ):
    """Builds a `HarborSandboxEnv` backed by a stubbed sandbox environment."""
    trial_paths = adapter.sandbox_env.TrialPaths(trial_dir)
    trial_paths.mkdir()

    class _StubEnv:
      """Minimal sandbox stub for `HarborSandboxEnv.verify()`."""

      os = adapter.sandbox_env.TaskOS.LINUX
      raises_on_infra_errors = True

      async def empty_dirs(self, dirs, *, chmod=True):
        del dirs, chmod

      async def exec(self, command, *, user=None):
        del command, user
        return types.SimpleNamespace(return_code=0, stdout="", stderr="")

      @contextlib.contextmanager
      def with_default_user(self, user):
        del user
        yield

    episode = adapter.sandbox_env.HarborSandboxEnv(
        "/tasks/t1",
        trial_dir=trial_dir,
        verify_timeout_sec=verify_timeout_sec,
    )
    episode._environment = _StubEnv()  # pylint: disable=protected-access
    episode._trial_paths = trial_paths  # pylint: disable=protected-access
    episode._task = types.SimpleNamespace(  # pylint: disable=protected-access
        short_name="t1",
        config=types.SimpleNamespace(
            verifier=types.SimpleNamespace(user="root", timeout_sec=30.0)
        ),
    )
    return episode

  def test_invalid_timeout_results_json_raises_through_harbor_env(self):
    """`invalid_timeout=True` raises RuntimeError; `False` returns 0.0."""
    with tempfile.TemporaryDirectory() as tmp:
      invalid_flag = [True]

      class _StubVerifier:
        """Minimal Harbor verifier stub writing `results.json`."""

        def __init__(self, *, task, trial_paths, environment, logger):
          del task, environment, logger
          self._trial_paths = trial_paths

        async def verify(self):
          (self._trial_paths.verifier_dir / "results.json").write_text(
              json.dumps(
                  {"timeout_info": {"invalid_timeout": invalid_flag[0]}}
              ),
              encoding="utf-8",
          )
          return types.SimpleNamespace(rewards={"reward": 0.0})

      env = _env()
      env.episode = self._make_episode(pathlib.Path(tmp) / "trial1")
      with mock.patch.object(
          adapter.sandbox_env.verifier_lib, "Verifier", _StubVerifier
      ):
        with self.assertRaisesRegex(
            RuntimeError, "infra.*Verifier reported invalid timeout"
        ):
          env.final_reward_fn()

        invalid_flag[0] = False
        env.episode = self._make_episode(pathlib.Path(tmp) / "trial2")
        self.assertEqual(env.final_reward_fn(), 0.0)

  def test_inner_verify_timeout_fires_before_outer_headroom(self):
    """Inner verify cap fires before `_LOOP.run` and records `verify_result`."""
    with tempfile.TemporaryDirectory() as tmp:

      class _SlowVerifier:
        """Harbor verifier stub that hangs until cancelled."""

        def __init__(self, *, task, trial_paths, environment, logger):
          del task, trial_paths, environment, logger

        async def verify(self):
          await asyncio.Event().wait()

      env = _env(verify_timeout_sec=0.05)
      env.episode = self._make_episode(
          pathlib.Path(tmp) / "trial",
          verify_timeout_sec=env.config.verify_timeout_sec,
      )
      with mock.patch.object(
          adapter.sandbox_env.verifier_lib, "Verifier", _SlowVerifier
      ):
        with self.assertRaisesRegex(
            RuntimeError,
            r"Invalid verifier result \(infra\): "
            r"TimeoutError: verifier timed out after 0\.05 s",
        ):
          env.final_reward_fn()
      self.assertIsNotNone(env.verify_result)
      self.assertEqual(env.verify_result.fault, async_env.Fault.INFRA)
      self.assertIn("verify", env.verify_result.timings)

  def test_multi_tool_calls_hitting_max_steps_early_ends_immediately(self):
    """Multi-tool `openhands_tunix` truncation before max_steps returns done."""

    class _StubSandbox:
      """Minimal sandbox stub for `OpenHandsTunixHarness`."""

      async def exec(self, command, **_kwargs):
        del command
        return types.SimpleNamespace(return_code=0, stdout="", stderr="")

    class _HarnessEpisode:
      """Episode wrapper driving a real harness through `HarborEnv`."""

      def __init__(self, task_dir, *, trial_dir, harness, **_kwargs):
        del task_dir, trial_dir
        self.harness = harness

      async def reset(self):
        return await self.harness.reset(_StubSandbox(), "task")

      async def step(self, text):
        return await self.harness.step(text)

      async def close(self):
        await self.harness.close()

    reply = (
        "<tool_call><function=think><parameter=thought>a</parameter>"
        "</function></tool_call>"
        "<tool_call><function=think><parameter=thought>b</parameter>"
        "</function></tool_call>"
    )
    with (
        mock.patch.dict(
            os.environ, {"OPENHANDS_MULTI_TOOL_CALLS": "true"}, clear=False
        ),
        mock.patch.object(
            adapter.sandbox_env, "HarborSandboxEnv", _HarnessEpisode
        ),
    ):
      env = _env(harness="openhands_tunix", max_steps=2)
      env.reset()
      obs, reward, done, info = env.step(reply)
      env.close()
    self.assertEqual(obs, {"messages": []})
    self.assertEqual(reward, 0.0)
    self.assertTrue(done)
    self.assertTrue(info["truncated"])
    self.assertEqual(env.step_count, 1)

  def test_require_finish_for_reward_with_openhands_harness(self):
    """OpenHands finish on max_steps grades; hitting max_steps scores 0.0."""

    class _StubSandbox:
      """Minimal sandbox stub for `OpenHandsTunixHarness`."""

      async def exec(self, command, **_kwargs):
        del command
        return types.SimpleNamespace(return_code=0, stdout="", stderr="")

    verify_calls = [0]

    class _HarnessEpisode:
      """Episode wrapper driving a real harness through `HarborEnv`."""

      def __init__(self, task_dir, *, trial_dir, harness, **_kwargs):
        del task_dir, trial_dir
        self.harness = harness

      async def reset(self):
        return await self.harness.reset(_StubSandbox(), "task")

      async def step(self, text):
        return await self.harness.step(text)

      async def verify(self):
        verify_calls[0] += 1
        return async_env.VerifyResult(rewards={"reward": 1.0}, is_valid=True)

      async def close(self):
        await self.harness.close()

    think_reply = (
        "<tool_call><function=think><parameter=thought>a</parameter>"
        "</function></tool_call>"
    )
    finish_reply = (
        "<tool_call><function=finish><parameter=message>done</parameter>"
        "</function></tool_call>"
    )
    with mock.patch.object(
        adapter.sandbox_env, "HarborSandboxEnv", _HarnessEpisode
    ):
      # Calling finish on turn 2 of max_steps=2 still grades normally.
      env_ok = _env(
          harness="openhands_tunix",
          max_steps=2,
          require_finish_for_reward=True,
      )
      env_ok.reset()
      _, _, done1, _ = env_ok.step(think_reply)
      _, _, done2, info2 = env_ok.step(finish_reply)
      self.assertFalse(done1)
      self.assertTrue(done2)
      self.assertNotIn("truncated", info2)
      self.assertEqual(env_ok.final_reward_fn(), 1.0)
      self.assertEqual(verify_calls[0], 1)
      env_ok.close()

      # Reaching turn 2 without finish skips verify() and returns 0.0.
      env_trunc = _env(
          harness="openhands_tunix",
          max_steps=2,
          require_finish_for_reward=True,
      )
      env_trunc.reset()
      env_trunc.step(think_reply)
      _, _, done_t, info_t = env_trunc.step(think_reply)
      self.assertFalse(done_t)
      self.assertTrue(info_t["truncated"])
      self.assertEqual(env_trunc.final_reward_fn(), 0.0)
      self.assertEqual(verify_calls[0], 1)  # verify() was not called again
      self.assertIsNotNone(env_trunc.verify_result)
      self.assertEqual(env_trunc.verify_result.fault, async_env.Fault.AGENT)
      env_trunc.close()


class TunixRegistryImportTest(unittest.TestCase):
  """Verifies `harbor_env.adapters.tunix` registry import fallback order."""

  def _make_registry_module(self, name: str) -> tuple[Any, Any, Any]:
    """Creates a minimal fake Tunix registry module for import tests."""

    class _Registry:

      def __init__(self):
        self.entries: dict[str, Any] = {}

      def register(self, key: str):
        def _decorator(cls):
          self.entries[key] = cls
          return cls

        return _decorator

    envs, agents = _Registry(), _Registry()
    mod = types.ModuleType(name)
    mod.ENV_REGISTRY, mod.AGENT_REGISTRY = envs, agents
    mod.register_env, mod.register_agent = envs.register, agents.register
    return mod, envs, agents

  def _exec_tunix_adapter(self, extra_modules: dict[str, Any]) -> Any:
    path = pathlib.Path(adapter.__file__)
    spec = importlib.util.spec_from_file_location(
        "_harbor_env_tunix_import_probe", path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {mod.__name__: mod, **extra_modules}):
      spec.loader.exec_module(mod)
    return mod

  def test_prefers_tunix_rl_common_registry(self):
    """Imports `tunix.rl.common.registry` first when present."""
    reg, envs, agents = self._make_registry_module("tunix.rl.common.registry")
    common = types.ModuleType("tunix.rl.common")
    common.registry = reg
    rl_pkg = types.ModuleType("tunix.rl")
    rl_pkg.common = common
    rl_pkg.agentic = sys.modules["tunix.rl.agentic"]
    tunix_pkg = types.ModuleType("tunix")
    tunix_pkg.rl = rl_pkg
    self._exec_tunix_adapter({
        "tunix": tunix_pkg,
        "tunix.rl": rl_pkg,
        "tunix.rl.common": common,
        "tunix.rl.common.registry": reg,
        "tunix.dist_rl": None,
        "tunix.dist_rl.common": None,
        "tunix.dist_rl.common.registry": None,
    })
    self.assertIn(adapter.ENV_NAME, envs.entries)
    self.assertIn(adapter.AGENT_NAME, agents.entries)

  def test_falls_back_to_dist_rl_registry_only(self):
    """Falls back to `tunix.dist_rl` and does not use `tunix.experimental`."""
    # Pre-reorg Tunix has `tunix/rl/common.py` as a plain module (not a
    # package), so `tunix.rl.common` imports while `tunix.rl.common.registry`
    # does not.
    rl_common_file_mod = types.ModuleType("tunix.rl.common")
    dist_reg, dist_envs, dist_agents = self._make_registry_module(
        "tunix.dist_rl.common.registry"
    )
    dist_common = types.ModuleType("tunix.dist_rl.common")
    dist_common.registry = dist_reg
    dist_rl = types.ModuleType("tunix.dist_rl")
    dist_rl.common = dist_common
    self._exec_tunix_adapter({
        "tunix.rl.common": rl_common_file_mod,
        "tunix.rl.common.registry": None,
        "tunix.dist_rl": dist_rl,
        "tunix.dist_rl.common": dist_common,
        "tunix.dist_rl.common.registry": dist_reg,
    })
    self.assertIn(adapter.ENV_NAME, dist_envs.entries)
    self.assertIn(adapter.AGENT_NAME, dist_agents.entries)

    exp_reg, exp_envs, exp_agents = self._make_registry_module(
        "tunix.experimental.rl.agentic.registry"
    )
    exp_agentic = types.ModuleType("tunix.experimental.rl.agentic")
    exp_agentic.registry = exp_reg
    exp_rl = types.ModuleType("tunix.experimental.rl")
    exp_rl.agentic = exp_agentic
    exp = types.ModuleType("tunix.experimental")
    exp.rl = exp_rl
    with self.assertRaises(ModuleNotFoundError):
      self._exec_tunix_adapter({
          "tunix.rl.common": rl_common_file_mod,
          "tunix.rl.common.registry": None,
          "tunix.dist_rl": None,
          "tunix.dist_rl.common": None,
          "tunix.dist_rl.common.registry": None,
          "tunix.experimental": exp,
          "tunix.experimental.rl": exp_rl,
          "tunix.experimental.rl.agentic": exp_agentic,
          "tunix.experimental.rl.agentic.registry": exp_reg,
      })
    self.assertEqual(exp_envs.entries, {})
    self.assertEqual(exp_agents.entries, {})

  @contextlib.contextmanager
  def _isolated_tunix_tree(self, files: dict[str, str]):
    """Mounts a temporary `tunix` package tree on `sys.path` hermetically."""
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      for rel_path, content in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
      saved_tunix = {
          k: sys.modules.pop(k)
          for k in list(sys.modules)
          if k == "tunix" or k.startswith("tunix.")
      }
      old_path = list(sys.path)
      sys.path.insert(0, str(root))
      importlib.invalidate_caches()
      try:
        yield root
      finally:
        for k in list(sys.modules):
          if k == "tunix" or k.startswith("tunix."):
            sys.modules.pop(k, None)
        sys.modules.update(saved_tunix)
        sys.path[:] = old_path
        importlib.invalidate_caches()

  def _minimal_agentic_stubs(self) -> dict[str, str]:
    """Minimal on-disk `tunix.rl.agentic` modules imported by `tunix.py`."""
    return {
        "tunix/__init__.py": "",
        "tunix/rl/__init__.py": "",
        "tunix/rl/agentic/__init__.py": "",
        "tunix/rl/agentic/agents/__init__.py": "",
        "tunix/rl/agentic/agents/agent_types.py": (
            "class Step: pass\nclass Action: pass\n"
        ),
        "tunix/rl/agentic/agents/base_agent.py": (
            "class ConversationAgentBase: pass\n"
        ),
        "tunix/rl/agentic/environments/__init__.py": "",
        "tunix/rl/agentic/environments/base_environment.py": (
            "class BaseTaskEnv: pass\n"
        ),
    }

  def _registry_module_source(self) -> str:
    """Minimal on-disk Tunix registry module source."""
    return (
        "ENV_REGISTRY = {}\n"
        "AGENT_REGISTRY = {}\n"
        "def register_env(name):\n"
        "  def dec(cls):\n"
        "    ENV_REGISTRY[name] = cls\n"
        "    return cls\n"
        "  return dec\n"
        "def register_agent(name):\n"
        "  def dec(cls):\n"
        "    AGENT_REGISTRY[name] = cls\n"
        "    return cls\n"
        "  return dec\n"
    )

  def test_skips_non_package_tunix_rl_common_file_without_executing_it(self):
    """Skips pre-reorg `tunix/rl/common.py` (which imports flax/jax) on disk."""
    files = {
        **self._minimal_agentic_stubs(),
        "tunix/rl/common.py": (
            "raise ModuleNotFoundError(\"No module named 'flax'\","
            ' name="flax")\n'
        ),
        "tunix/dist_rl/common/registry.py": self._registry_module_source(),
    }
    with self._isolated_tunix_tree(files):
      mod = self._exec_tunix_adapter({})
      self.assertEqual(mod.registry.__name__, "tunix.dist_rl.common.registry")
      self.assertNotIn("tunix.rl.common", sys.modules)
      self.assertIn(adapter.ENV_NAME, mod.registry.ENV_REGISTRY)
      self.assertIn(adapter.AGENT_NAME, mod.registry.AGENT_REGISTRY)

  def test_propagates_internal_missing_dependency_without_fallback(self):
    """Does not swallow an internal missing dependency inside `tunix.rl`."""
    files = {
        **self._minimal_agentic_stubs(),
        "tunix/rl/common/__init__.py": "",
        "tunix/rl/common/registry.py": (
            "raise ModuleNotFoundError(\"No module named 'internal_dep'\","
            ' name="internal_dep")\n'
        ),
        "tunix/dist_rl/common/registry.py": self._registry_module_source(),
    }
    with self._isolated_tunix_tree(files):
      with self.assertRaisesRegex(ModuleNotFoundError, "internal_dep"):
        self._exec_tunix_adapter({})
      self.assertNotIn("tunix.dist_rl.common.registry", sys.modules)


if __name__ == "__main__":
  unittest.main()
