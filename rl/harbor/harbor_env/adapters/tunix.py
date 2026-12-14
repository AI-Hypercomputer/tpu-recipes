"""Runs harbor_env Harbor episodes in Tunix distributed RL rollout workers.

Configure it in a Tunix YAML recipe with
`registry_module=harbor_env.adapters.tunix`, `env_class_path=harbor_env`, and
`agent_class_path=harbor_agent`. Each rollout request's
`metadata["env_config"]` names the task and harness (see `HarborEnvConfig`), so
one run can mix tasks and harnesses.

How the pieces map:
- Tunix's `TrajectoryCollectEngine` owns sampling and the token stream. It
  calls the env synchronously from executor threads; `HarborEnv` runs each
  `HarborSandboxEnv` call on one background event loop shared by the
  worker's episodes, with its own timeout (Tunix's timeout cannot stop a
  running executor thread).
- `HarborAgent` keeps the chat messages Tunix tokenizes: the harness's
  initial messages, then per turn the model's reply (assistant) and the
  harness's observation. Tunix's later-turn prompts are the first prompt plus
  every recorded reply and observation, so this list must only grow.
- A reply the harness left out of its own history (`info["reply_dropped"]`,
  stock mini-swe-agent format errors) stays in the stream, followed by the
  harness's error message: the previous prompt already ends with the
  assistant header, so it cannot be removed without changing Tunix.
- Turn limit: a harness that ends the episode itself at its turn limit
  (`openhands_tunix`, `terminus2` at `max_turns`, `mini_swe_agent` on
  `LimitsExceeded`) reports `info["truncated"]`. When `step_count` has
  reached `max_steps`, `step()` returns done=False (and keeps `truncated`), so
  Tunix ends the episode with its own `max_steps` check and records it as
  `MAX_STEPS_REACHED` even on versions without `truncated` handling (which
  would record done=True as `SUCCEEDED`). When the harness hits its limit
  earlier (`step_count < max_steps`, e.g. `multi_tool_calls` spent `max_steps`
  tool calls in fewer turns or `harness_options["max_steps"] < max_steps`),
  `step()` returns done=True immediately with `info["truncated"]` so Tunix
  stops instead of sampling an extra turn after an empty observation; any
  subsequent `step()` call still returns done=True with no observation. Either
  way the episode is still graded, unless Tunix's `overlong_filter` masks
  truncated trajectories out or `require_finish_for_reward` scores unfinished
  episodes 0.0 directly.
- Reward: Tunix calls `final_reward_fn` after the episode, which runs the
  task's verifier (or returns 0.0 immediately when `require_finish_for_reward`
  is True and the agent did not finish). A valid result returns its `reward`; an
  invalid one (infra fault, verifier error, verifier timeout) raises
  `RuntimeError` (never `TimeoutError`), so Tunix marks the trajectory failed
  rather than scoring the agent 0.

Works with both `tunix.rl` (google3 head) and `tunix.dist_rl` (pinned pre-reorg
images).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Mapping
import concurrent.futures
import dataclasses
import importlib.util
import logging
import pathlib
import sys
import threading
from typing import Any
import uuid

from harbor_env.core import async_env
from harbor_env.harbor import sandbox_env
from tunix.rl.agentic.agents import agent_types  # pyrefly: ignore[missing-import]
from tunix.rl.agentic.agents import base_agent  # pyrefly: ignore[missing-import]
from tunix.rl.agentic.environments import base_environment  # pyrefly: ignore[missing-import]


def _is_missing_module(err: ModuleNotFoundError, module_name: str) -> bool:
  """Returns True when `err` reports `module_name` (or a parent) is absent."""
  missing = err.name
  return bool(missing) and (
      module_name == missing or module_name.startswith(f"{missing}.")
  )


def _has_module_spec(module_name: str) -> bool:
  """Checks if `module_name` exists without loading non-package parents."""
  if module_name in sys.modules:
    return sys.modules[module_name] is not None
  parts = module_name.split(".")
  for i in range(1, len(parts)):
    parent = ".".join(parts[:i])
    if parent in sys.modules:
      mod = sys.modules[parent]
      if mod is None or not hasattr(mod, "__path__"):
        return False
      continue
    try:
      spec = importlib.util.find_spec(parent)
    except ModuleNotFoundError as err:
      if _is_missing_module(err, parent):
        return False
      raise
    except ValueError:
      return False
    if spec is None or spec.submodule_search_locations is None:
      return False
  try:
    return importlib.util.find_spec(module_name) is not None
  except ModuleNotFoundError as err:
    if _is_missing_module(err, module_name):
      return False
    raise
  except ValueError:
    return False


# pylint: disable=g-import-not-at-top,consider-using-from-import
if _has_module_spec("tunix.rl.common.registry"):
  import tunix.rl.common.registry as registry  # pyrefly: ignore[missing-import]
else:
  import tunix.dist_rl.common.registry as registry  # pyrefly: ignore[missing-import]
# pylint: enable=g-import-not-at-top,consider-using-from-import

ENV_NAME = "harbor_env"
AGENT_NAME = "harbor_agent"
# step() waits this much longer than the harness's own step timeout, so the
# harness reports its timeout (HarnessFailedError) before this one fires.
_STEP_TIMEOUT_HEADROOM_SEC = 30.0
# _verify() waits this much longer than HarborSandboxEnv's verify timeout, so
# HarborSandboxEnv returns a VerifyResult with fault="infra" and timings before
# _LOOP.run cancels it (still below Tunix's final_reward_timeout).
_VERIFY_TIMEOUT_HEADROOM_SEC = 30.0
# `AgentSandboxEnvironment` keyword arguments the rollout worker sets at
# start-up for every episode (e.g. `owner_pod`, which only the worker knows);
# they override the request's.
WORKER_ENVIRONMENT_KWARGS: dict[str, Any] = {}


def _make_terminus2(**options: Any) -> async_env.Harness:
  from harbor_env.harnesses import terminus2  # pylint: disable=g-import-not-at-top

  return terminus2.Terminus2Harness(**options)


def _make_mini_swe_agent(**options: Any) -> async_env.Harness:
  from harbor_env.harnesses import mini_swe_agent  # pylint: disable=g-import-not-at-top

  return mini_swe_agent.MiniSweAgentHarness(**options)


def _make_openhands_tunix(**options: Any) -> async_env.Harness:
  from harbor_env.harnesses import openhands  # pylint: disable=g-import-not-at-top

  return openhands.OpenHandsTunixHarness(**options)


HARNESSES: dict[str, Callable[..., async_env.Harness]] = {
    "terminus2": _make_terminus2,
    "mini_swe_agent": _make_mini_swe_agent,
    "openhands_tunix": _make_openhands_tunix,
}


@dataclasses.dataclass(frozen=True)
class HarborEnvConfig:
  """One episode's settings, from `metadata["env_config"]`.

  Attributes:
    task_dir: Harbor task directory on the rollout worker.
    harness: Harness name, a key of `HARNESSES`.
    harness_options: Keyword arguments for the harness.
    environment_kwargs: `AgentSandboxEnvironment` keyword arguments (cluster,
      registry, manifest, ...), as for Harbor's `--ek`.
    trial_root: Directory for per-episode trial outputs.
    trial_upload_uri: If set, each trial directory (transcript, verifier output)
      is copied under this fsspec URI (e.g. `gs://BUCKET/trials`) when the
      episode closes, since rollout workers' disks do not outlive them. Needs
      `fsspec` (and `gcsfs` for `gs://`).
    max_steps: Most model turns per episode; also the `openhands_tunix`
      harness's `max_steps` unless `harness_options` sets it.
    reply_end_markers: End-of-turn markers removed from the end of a reply
      before the harness sees it. Tunix's samplers decode with special tokens,
      so a reply ends with e.g. `<|im_end|>`; a harness (or a stock agent's
      parser) would otherwise see it as text. The trainer's tokens are not
      affected.
    strip_think_blocks: When True, removes leading reasoning text up through the
      last `</think>` marker and any immediately following whitespace before
      passing a reply to the harness. Matches thinking chat templates where the
      prompt opens `<think>` (with a newline) and the completion closes
      reasoning with `</think>`. The agent's recorded chat completions are not
      affected.
    reset_timeout_sec: Longest sandbox start + harness setup. If Tunix calls
      `close()` while `reset()` is still running, the reset releases whatever
      sandbox it started (see `HarborSandboxEnv.reset`).
    step_timeout_sec: Longest single turn (tool execution); also the harness's
      `step_timeout_sec` unless `harness_options` sets it.
    verify_timeout_sec: Longest grading; below Tunix's own reward timeout (3600
      s at google3 head) so this one fires first.
    save_final_diff: Save the agent's final git diff before grading (see
      `HarborSandboxEnv`), e.g. to re-grade an eval with stock Harbor.
    require_finish_for_reward: When True, `_verify()` skips running the task
      verifier and scores 0.0 (`Fault.AGENT`) unless the agent ended the episode
      normally (`done=True` without `info["truncated"]`, `info["agent_finished"]
      is False`, or a step fault such as an agent-caused sandbox OOM kill). With
      Tunix's `overlong_filter=False`, unfinished trajectories
      (`MAX_STEPS_REACHED`, `MAX_CONTEXT_LIMIT_REACHED`) stay valid in the GRPO
      group and receive negative advantage alongside failed finished episodes
      rather than being masked out with zero gradient.
  """

  task_dir: str
  harness: str
  harness_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
  environment_kwargs: Mapping[str, Any] = dataclasses.field(
      default_factory=dict
  )
  trial_root: str = "/tmp/harbor_env_trials"
  trial_upload_uri: str = ""
  max_steps: int = 100
  reply_end_markers: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
  strip_think_blocks: bool = False
  reset_timeout_sec: float = 1800.0
  step_timeout_sec: float = 900.0
  verify_timeout_sec: float = 1800.0
  save_final_diff: bool = False
  require_finish_for_reward: bool = False

  def __post_init__(self):
    if self.harness not in HARNESSES:
      raise ValueError(
          f"Unknown harness {self.harness!r}; choose from {sorted(HARNESSES)}"
      )
    if self.max_steps < 1:
      raise ValueError("max_steps must be at least 1")
    if self.verify_timeout_sec <= 0:
      raise ValueError("verify_timeout_sec must be positive")


class _BackgroundLoop:
  """An event loop on a daemon thread, shared by a worker's episodes."""

  def __init__(self):
    self._lock = threading.Lock()
    self._loop: asyncio.AbstractEventLoop | None = None

  def _get(self) -> asyncio.AbstractEventLoop:
    with self._lock:
      if self._loop is None:
        loop = asyncio.new_event_loop()
        threading.Thread(
            target=loop.run_forever, name="harbor-env-loop", daemon=True
        ).start()
        self._loop = loop
      return self._loop

  def run(self, coro: Coroutine[Any, Any, Any], timeout: float) -> Any:
    """Runs `coro` on the loop; cancels it if it takes over `timeout` s."""
    future = asyncio.run_coroutine_threadsafe(coro, self._get())
    try:
      return future.result(timeout)
    except concurrent.futures.TimeoutError as e:
      future.cancel()
      raise TimeoutError(f"no result within {timeout:g} s") from e


_LOOP = _BackgroundLoop()


@registry.register_env(ENV_NAME)
class HarborEnv(base_environment.BaseTaskEnv):
  """A Harbor task episode (`HarborSandboxEnv` + harness) as a Tunix env."""

  def __init__(
      self,
      *,
      task_dir: str,
      harness: str,
      harness_options: Mapping[str, Any] | None = None,
      environment_kwargs: Mapping[str, Any] | None = None,
      group_index: int = 0,
      policy_version: int | None = None,
      **kwargs: Any,
  ):
    """Stores the settings; the sandbox starts in `reset()`.

    Tunix builds the env on its event-loop thread, so this does no I/O.

    Args:
      task_dir: Harbor task directory on the worker.
      harness: Harness name (see `HARNESSES`).
      harness_options: Keyword arguments for the harness.
      environment_kwargs: `AgentSandboxEnvironment` keyword arguments.
      group_index: Index of this episode in its GRPO group (from Tunix).
      policy_version: Policy version of the sampler (from Tunix).
      **kwargs: Other `HarborEnvConfig` fields, and Tunix's own keys (e.g.
        `num_generations`), which are kept in `extra_kwargs`.
    """
    names = {f.name for f in dataclasses.fields(HarborEnvConfig)}
    config_kwargs = {k: v for k, v in kwargs.items() if k in names}
    tunix_kwargs = {k: v for k, v in kwargs.items() if k not in names}
    self.config = HarborEnvConfig(
        task_dir=task_dir,
        harness=harness,
        harness_options=dict(harness_options or {}),
        environment_kwargs={
            **(environment_kwargs or {}),
            **WORKER_ENVIRONMENT_KWARGS,
        },
        **config_kwargs,
    )
    task = {"task_dir": task_dir, "harness": harness}
    if policy_version is not None:
      task["policy_version"] = policy_version
    super().__init__(
        task=task,
        max_steps=self.config.max_steps,
        group_index=group_index,
        **tunix_kwargs,
    )
    self.final_reward_fn = self._verify
    self.episode: sandbox_env.HarborSandboxEnv | None = None
    self.verify_result: async_env.VerifyResult | None = None
    # Set when the harness stopped at its turn limit (see the module doc).
    self._truncated = False
    # Set when the agent ended the episode itself (done=True without
    # truncation, non-completion, or a step fault).
    self._finished = False
    self._unfinished_reason: str | None = None

  def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
    """Starts the sandbox and harness; returns the initial messages."""
    if self.episode is not None:
      raise RuntimeError("HarborEnv runs one episode; Tunix builds a new one")
    task_name = pathlib.Path(self.config.task_dir).name
    options = {
        "step_timeout_sec": self.config.step_timeout_sec,
        **self.config.harness_options,
    }
    if self.config.harness == "openhands_tunix":
      # The only harness that ends episodes itself (Tunix `max_steps`).
      options.setdefault("max_steps", self.config.max_steps)
    self.episode = sandbox_env.HarborSandboxEnv(
        self.config.task_dir,
        trial_dir=(
            pathlib.Path(self.config.trial_root)
            / f"{task_name}-{uuid.uuid4().hex[:12]}"
        ),
        harness=HARNESSES[self.config.harness](**options),
        environment_kwargs=self.config.environment_kwargs,
        save_final_diff=self.config.save_final_diff,
        verify_timeout_sec=self.config.verify_timeout_sec,
    )
    messages = _LOOP.run(self.episode.reset(), self.config.reset_timeout_sec)
    self.step_count = 0
    return {"messages": messages}, {}

  def step(
      self, action: Any
  ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    """Passes the model's reply to the harness; returns its observation."""
    if self.episode is None:
      raise RuntimeError("Call reset() first")
    if self._truncated:
      # Defensive guard if a caller invokes step() again after the harness
      # already truncated the episode.
      self.step_count += 1
      return {"messages": []}, 0.0, True, {"truncated": True}
    text = str(action)
    for marker in self.config.reply_end_markers:
      if marker and text.endswith(marker):
        text = text[: -len(marker)]
        break
    if self.config.strip_think_blocks:
      think_end = "</think>"
      think_idx = text.rfind(think_end)
      if think_idx != -1:
        text = text[think_idx + len(think_end) :].lstrip()
    try:
      result = _LOOP.run(
          self.episode.step(text),
          self.config.step_timeout_sec + _STEP_TIMEOUT_HEADROOM_SEC,
      )
    except TimeoutError as e:
      # Not TimeoutError: Tunix ends that step as ENV_TIMEOUT and may still
      # grade the episode; any other error fails the trajectory.
      raise RuntimeError(f"Step timed out: {e}") from e
    self.step_count += 1
    info = dict(result.info)
    if result.done and info.get("truncated"):
      self._truncated = True
      # Defer to Tunix's own `max_steps` check only when already at
      # `config.max_steps`, so Tunix breaks before another model call (even on
      # versions that ignore `truncated`). If the harness hit its limit earlier
      # (e.g. `multi_tool_calls` consumed `max_steps` tool calls in fewer turns,
      # or a lower `harness_options["max_steps"]`), end immediately with
      # done=True so Tunix does not sample an extra turn after an empty
      # observation.
      at_env_limit = self.step_count >= self.config.max_steps
      return {"messages": result.observation}, 0.0, not at_env_limit, info
    if result.done:
      fault = info.get("fault")
      has_fault = fault not in (None, "", async_env.Fault.NONE)
      if has_fault or not info.get("agent_finished", True):
        if end_reason := info.get("end_reason"):
          self._unfinished_reason = str(end_reason)
      else:
        self._finished = True
    return {"messages": result.observation}, 0.0, result.done, info

  def _verify(self) -> float:
    """Grades the episode; Tunix calls this once after the last turn."""
    if self.episode is None:
      raise RuntimeError("No episode to verify")
    if self.config.require_finish_for_reward and not self._finished:
      error = "Episode ended without agent finish"
      if self._unfinished_reason:
        error = f"{error} ({self._unfinished_reason})"
      self.verify_result = async_env.VerifyResult(
          rewards={"reward": 0.0},
          is_valid=True,
          fault=async_env.Fault.AGENT,
          error=error,
      )
      return 0.0
    try:
      result = _LOOP.run(
          self.episode.verify(),
          self.config.verify_timeout_sec + _VERIFY_TIMEOUT_HEADROOM_SEC,
      )
    except TimeoutError as e:
      # Not TimeoutError: Tunix classifies that as TIMEOUT instead of FAILED.
      raise RuntimeError(f"Verifier timed out: {e}") from e
    self.verify_result = result
    if not result.is_valid or result.reward is None:
      raise RuntimeError(
          f"Invalid verifier result ({result.fault}): {result.error}"
      )
    return result.reward

  def close(self) -> None:
    """Stops the harness, deletes the sandbox and uploads the trial."""
    if self.episode is None:
      return
    try:
      _LOOP.run(self.episode.close(), self.config.reset_timeout_sec)
    finally:
      if self.config.trial_upload_uri:
        self._upload_trial()

  def _upload_trial(self) -> None:
    """Copies the trial directory; a failure only loses the copy."""
    local = self.episode.trial_dir
    if not local.exists():
      return
    remote = f"{self.config.trial_upload_uri.rstrip('/')}/{local.name}"
    try:
      import fsspec  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

      fs, path = fsspec.core.url_to_fs(remote)
      fs.put(str(local), path, recursive=True)
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Uploading %s to %s failed: %s", local, remote, e)


@registry.register_agent(AGENT_NAME)
class HarborAgent(base_agent.ConversationAgentBase):
  """Keeps the conversation Tunix tokenizes; the harness owns the prompts."""

  def __init__(self, **kwargs: Any):
    del kwargs  # The harness renders every prompt.
    super().__init__(system_prompt="")

  def _init_messages(self, system_prompt: str) -> None:
    del system_prompt  # The harness's first messages come from reset().
    self._messages = []

  def _observation_to_messages(
      self, observation: Any, reward: float, done: bool, info: Any
  ) -> None:
    del reward, done, info
    for message in observation["messages"]:
      role = message["role"]
      # Tunix tokenizes only user/tool messages after the first turn.
      if self._messages and role == "system":
        role = "user"
      self._messages.append(
          {"role": role, "content": str(message.get("content") or "")}
      )

  def update_from_model(self, response: str, **kwargs: Any) -> Any:
    """Records one turn: the reply goes to the env as the action."""
    del kwargs
    self._trajectory.steps.append(
        agent_types.Step(model_response=response, action=response)
    )
    self._messages.append({"role": "assistant", "content": response})
    return agent_types.Action(action=response)
