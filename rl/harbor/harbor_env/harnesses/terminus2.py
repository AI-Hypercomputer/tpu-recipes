"""Harbor's Terminus-2 as a turn-by-turn harness.

`Terminus2Harness` runs the stock `harbor.agents.terminus_2.Terminus2` loop
(prompt templates, JSON parser, tmux session, output limits, completion
confirmation) unchanged. Only its model client is replaced: Terminus-2 calls
the model through Harbor's pluggable `BaseLLM` (`Chat.chat` ->
`BaseLLM.call(prompt, message_history=...)`), and `_BrokerLLM` forwards each
call to the trainer via `runtime.ModelCallBroker`.

Locked options, so the conversation only grows and nothing extra runs:
`enable_summarize=False` (summarization rewrites history),
`record_terminal_session=False` (no asciinema), `interleaved_thinking=False`
(assistant messages are the reply text only).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.base import BaseLLM
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from harbor_env.harnesses import runtime

LOCKED_OPTIONS: Mapping[str, Any] = {
    "enable_summarize": False,
    "record_terminal_session": False,
    "interleaved_thinking": False,
}
# Options that select or configure another model client.
_MODEL_CLIENT_OPTIONS = frozenset({
    "llm_backend",
    "api_base",
    "llm_kwargs",
    "llm_call_kwargs",
    "model_info",
    "use_responses_api",
    "collect_rollout_details",
    "logs_dir",
})


class _BrokerLLM(BaseLLM):
  """`BaseLLM` that hands every model call to a `ModelCallBroker`."""

  def __init__(
      self,
      broker: runtime.ModelCallBroker,
      *,
      context_limit: int,
      output_limit: int | None,
  ):
    super().__init__()
    self._broker = broker
    self._context_limit = context_limit
    self._output_limit = output_limit

  async def call(
      self,
      prompt: str,
      message_history: list[dict[str, Any]] | None = None,
      **kwargs: Any,
  ) -> LLMResponse:
    del kwargs  # Sampling settings belong to the trainer.
    messages = [*(message_history or []), {"role": "user", "content": prompt}]
    reply = await self._broker.call(messages)
    return LLMResponse(content=reply.text)

  def get_model_context_limit(self) -> int:
    return self._context_limit

  def get_model_output_limit(self) -> int | None:
    return self._output_limit


class _BrokeredTerminus2(Terminus2):
  """Stock Terminus-2 whose model client is a `_BrokerLLM`."""

  def __init__(self, *, llm: _BrokerLLM, **kwargs: Any):
    self._trellis_llm = llm
    self.task_completed = False
    self.llm_turns = 0
    super().__init__(**kwargs)

  def _init_llm(self, **kwargs: Any) -> BaseLLM:
    del kwargs
    return self._trellis_llm

  def _reset_per_run_state(self) -> None:
    super()._reset_per_run_state()
    self.task_completed = False
    self.llm_turns = 0

  async def _handle_llm_interaction(
      self, *args: Any, **kwargs: Any
  ) -> tuple[Any, ...]:
    self.llm_turns += 1
    result = await super()._handle_llm_interaction(*args, **kwargs)
    _, is_task_complete, feedback, *_ = result
    self.task_completed = bool(
        is_task_complete
        and not (feedback and "ERROR:" in feedback)
        and self._pending_completion
    )
    return result


class Terminus2Harness(runtime.InterceptedHarness):
  """Terminus-2 driven one model turn at a time."""

  def __init__(
      self,
      *,
      model_name: str = "policy",
      context_limit: int = 65536,
      output_limit: int | None = None,
      step_timeout_sec: float = runtime.DEFAULT_STEP_TIMEOUT_SEC,
      **terminus_options: Any,
  ):
    """Initializes the harness.

    Args:
      model_name: Model label recorded in Terminus-2's trajectory.
      context_limit: The trainer's context window, reported to Terminus-2.
      output_limit: The trainer's per-turn output limit, if any.
      step_timeout_sec: Longest tool execution between two model calls.
      **terminus_options: Other `Terminus2` options (e.g. `parser_name`,
        `max_turns`, `tmux_pane_width`). Locked options may only be passed with
        their locked values; model client options are rejected.

    Raises:
      ValueError: On a model client option or a changed locked option.
    """
    super().__init__(step_timeout_sec=step_timeout_sec)
    bad = sorted(set(terminus_options) & _MODEL_CLIENT_OPTIONS)
    changed = sorted(
        k
        for k, v in terminus_options.items()
        if k in LOCKED_OPTIONS and v != LOCKED_OPTIONS[k]
    )
    if bad or changed:
      raise ValueError(
          f"Terminus2Harness sets the model client and {sorted(LOCKED_OPTIONS)}"
          f" itself; got {bad + changed}"
      )
    self._model_name = model_name
    self._context_limit = context_limit
    self._output_limit = output_limit
    self._options = {**terminus_options, **LOCKED_OPTIONS}
    self.agent: _BrokeredTerminus2 | None = None
    self.context = AgentContext()
    self.exit_status: str | None = None

  async def run_loop(self, environment: Any, instruction: str) -> None:
    """Sets up tmux and runs Terminus-2's own loop in `environment`."""
    self.agent = _BrokeredTerminus2(
        llm=_BrokerLLM(
            self.broker,
            context_limit=self._context_limit,
            output_limit=self._output_limit,
        ),
        logs_dir=environment.trial_paths.agent_dir,
        model_name=self._model_name,
        **self._options,
    )
    await self.agent.setup(environment)
    await self.agent.run(instruction, environment, self.context)
    if self.agent.task_completed:
      self.exit_status = "finished"
      return
    self.agent_finished = False
    # `_n_episodes` increments before `is_session_alive()`; `llm_turns`
    # increments inside `_handle_llm_interaction`. Equal counts mean the loop
    # exhausted `max_turns`; fewer LLM turns means the tmux session died before
    # the next turn.
    n_episodes = (self.context.metadata or {}).get("n_episodes", 0)
    if self.agent.llm_turns >= n_episodes:
      self.exit_status = "max_turns"
      self.turn_limit_reached = True
    else:
      self.exit_status = "session_ended"
