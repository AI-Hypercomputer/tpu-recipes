"""Framework-free async environment protocol for Trellis RL and eval.

An episode is `reset()` → `step()` until `done` → `verify()` → `close()`. The
environment owns the sandbox and grading; a `Harness` owns the agent loop
(prompt rendering, parsing model output, running tools). Trainers and eval
runners drive both through `AsyncEnv` only, so the same environment serves
RL rollouts and standalone evals.

Messages are chat messages (`{"role": ..., "content": ...}`); each step's
observation is appended to the conversation as-is (append-only history).
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Any, Protocol, runtime_checkable

Message = dict[str, str]


@dataclasses.dataclass(frozen=True)
class StepResult:
  """Outcome of one model turn.

  Attributes:
    observation: Messages to append to the conversation after the model's turn
      (e.g. tool output); empty when there is nothing to add.
    done: Whether the episode is over (the agent finished or a limit was hit).
    info: Harness-specific details (e.g. parse errors, tool timings).
      `info["reply_dropped"]` is True when the harness left the model's reply
      out of the conversation (stock mini-swe-agent does this for a reply it
      cannot parse); then `observation` follows the previous request directly.
      `info["truncated"]` is True on the last step when the harness ended the
      episode only because it hit its turn limit, not because the agent
      finished; trainers report such episodes as truncated (Tunix:
      `MAX_STEPS_REACHED`). They are still graded. `info["agent_finished"]` is
      False on the last step when the harness ended normally without hitting its
      turn limit and without an explicit agent finish or submission (e.g. a dead
      tmux session in Terminus-2).
  """

  observation: list[Message]
  done: bool
  info: dict[str, Any] = dataclasses.field(default_factory=dict)


class Fault(enum.StrEnum):
  """Why an episode did not end with a normal verifier result."""

  NONE = "none"
  # The agent's own outcome, e.g. it broke the task so the verifier wrote no
  # reward. The result stays valid and scores 0.
  AGENT = "agent"
  # The sandbox, the cluster, a transfer or the verifier itself failed
  # (including a verifier timeout). The result is invalid; retrying may help.
  INFRA = "infra"


@dataclasses.dataclass(frozen=True)
class VerifyResult:
  """Grading result of one episode.

  Attributes:
    rewards: All rewards the verifier reported (`reward.json` keys, or
      `{"reward": x}` from `reward.txt`); `{"reward": 0}` for an agent fault;
      empty if invalid.
    is_valid: Whether `rewards` can be used. False results must not be counted
      as an agent score of 0.
    fault: `Fault.NONE` for a normal result, else why it is not.
    error: Exception type and message when `fault` is not `NONE`.
    timings: Seconds spent per phase (e.g. `"verify"`).
  """

  rewards: dict[str, float | int]
  is_valid: bool
  fault: Fault = Fault.NONE
  error: str | None = None
  timings: dict[str, float] = dataclasses.field(default_factory=dict)

  @property
  def reward(self) -> float | None:
    """The scalar `"reward"`, or None if invalid or not reported."""
    value = self.rewards.get("reward") if self.is_valid else None
    return None if value is None else float(value)


@runtime_checkable
class AsyncEnv(Protocol):
  """One episode of an agentic task in a sandbox."""

  async def reset(self) -> list[Message]:
    """Starts the sandbox and returns the initial prompt messages."""
    ...

  async def step(self, model_text: str) -> StepResult:
    """Applies one model turn and returns what to append to the history."""
    ...

  async def verify(self) -> VerifyResult:
    """Grades the sandbox's final state."""
    ...

  async def close(self) -> None:
    """Releases the sandbox. Safe to call more than once, or after errors."""
    ...


@runtime_checkable
class Harness(Protocol):
  """An agent loop driven one model turn at a time.

  `environment` is the started sandbox (for Harbor environments, a
  `harbor.environments.base.BaseEnvironment`); the harness runs its tools
  there and must not touch grading files (`/tests`, `/logs/verifier`).
  """

  async def reset(self, environment: Any, instruction: str) -> list[Message]:
    """Prepares the sandbox (e.g. tmux) and returns the initial prompt."""
    ...

  async def step(self, model_text: str) -> StepResult:
    """Parses one model turn, runs its actions and returns the observation."""
    ...

  async def close(self) -> None:
    """Stops harness processes. Safe to call more than once."""
    ...
