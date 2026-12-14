"""Stock OpenHands (agent-server in the sandbox) driven one model turn at a time.

`OpenHandsSdkHarness` runs the unmodified OpenHands agent loop where OpenHands
runs it in production: inside the task sandbox, in the software-agent-sdk
agent-server. Only the model endpoint changes: the agent's `LLM` points at a
`ChatCompletionsProxy` on the driver, so each model call becomes a broker call
answered by the trainer.

Per episode:

1. Start the agent-server in the sandbox (the binary must already be there,
   e.g. copied into the pod by an init container) and wait for `/health`.
2. Start the proxy on the driver; the sandbox reaches it at the driver's pod
   IP, the driver reaches the agent-server at the sandbox's pod IP.
3. Create a `RemoteConversation` with the stock `Agent` (no condenser; text
   tool calls, `native_tool_calling=False`; no stop words, so the trainer's
   reply is the whole message), send the instruction and run it until the
   agent finishes (its `finish` tool or a reply without a tool call), hits
   `max_iterations`, or fails.

The episode ends cleanly (graded) when the run ends with any status other than
`error` or `stuck`; those, and HTTP errors, raise, so `InterceptedHarness`
reports a harness failure instead of grading a broken run. With agent-server
1.0.0a6, hitting `max_iterations` ends the run normally (status `running`).
Model calls can wait a long time on batched RL sampling, so the agent's model
calls and the run request get long timeouts (`model_timeout_sec`).

OpenHands parses each reply into a tool call and renders the call again when
it sends the history back. The proxy restores the trainer's own text in place
of each re-rendered reply (`restore_replies`), so the conversation the trainer
sees is append-only; `rerendered_replies` counts the changed ones. A reply
naming an unknown tool is dropped by OpenHands (only an error message is
appended); `step()` then reports `info["reply_dropped"]`.

The OpenHands SDK client (`openhands-sdk`, same version as the agent-server)
must be importable in the driver; it is imported when the loop starts.
"""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import socket
from typing import Any, Sequence

from harbor_env.harnesses import chat_proxy
from harbor_env.harnesses import runtime

DEFAULT_SERVER_COMMAND = "/oh/openhands-agent-server"
DEFAULT_TOOLS = ("bash", "file_editor", "task_tracker")
_SERVER_LOG = "/tmp/openhands-agent-server.log"


class OpenHandsSdkHarness(runtime.InterceptedHarness):
  """Stock OpenHands agent-server loop with model calls sent to the trainer."""

  # A reply naming an unknown tool is left out of the history; only an error
  # message is appended (seen with agent-server 1.0.0a6).
  DROPS_INVALID_REPLIES = True

  def __init__(
      self,
      *,
      server_command: str = DEFAULT_SERVER_COMMAND,
      server_port: int = 8000,
      working_dir: str = "/testbed",
      tools: Sequence[str] = DEFAULT_TOOLS,
      max_iterations: int = 100,
      model: str = "openai/trellis",
      proxy_host: str | None = None,
      server_start_timeout_sec: int = 120,
      model_timeout_sec: int = 6 * 3600,
      step_timeout_sec: float = runtime.DEFAULT_STEP_TIMEOUT_SEC,
  ):
    """Initializes the harness.

    Args:
      server_command: Agent-server executable in the sandbox.
      server_port: Port the agent-server listens on in the sandbox.
      working_dir: The agent's workspace directory in the sandbox.
      tools: Agent-server tool names to enable.
      max_iterations: Most agent steps per episode (`max_iteration_per_run`).
      model: Model name sent to the proxy (LiteLLM `provider/name`; the provider
        must speak the OpenAI chat API).
      proxy_host: Address the sandbox uses to reach the driver; default is this
        host's IP.
      server_start_timeout_sec: Longest wait for the agent-server's health.
      model_timeout_sec: HTTP timeout of the agent's model calls (waiting on the
        trainer). The run request itself has no client timeout; the trainer's
        own timeouts end a stuck episode.
      step_timeout_sec: Longest tool execution between two model calls.
    """
    super().__init__(step_timeout_sec=step_timeout_sec)
    self._server_command = server_command
    self._server_port = server_port
    self._working_dir = working_dir
    self._tools = tuple(tools)
    self._max_iterations = max_iterations
    self._model = model
    self._proxy_host = proxy_host
    self._server_start_timeout_sec = server_start_timeout_sec
    self._model_timeout_sec = model_timeout_sec
    self.proxy: chat_proxy.ChatCompletionsProxy | None = None
    self.conversation_id: str | None = None
    self.final_status: str | None = None

  async def start_server(self, environment: Any) -> str:
    """Starts the agent-server in the sandbox; returns its base URL."""
    port = self._server_port
    tries = self._server_start_timeout_sec * 2
    result = await environment.exec(
        f"cd / && (setsid nohup {shlex.quote(self._server_command)} --host"
        f" 0.0.0.0 --port {port} > {_SERVER_LOG} 2>&1 &); for i in $(seq"
        f" {tries}); do curl -sf localhost:{port}/health > /dev/null && exit"
        f" 0; sleep 0.5; done; tail -c 2000 {_SERVER_LOG}; exit 1",
        timeout_sec=self._server_start_timeout_sec + 30,
    )
    if result.return_code != 0:
      raise RuntimeError(
          f"agent-server did not become healthy: {result.stdout}"
          f" {result.stderr}"
      )
    ip = await environment.exec("hostname -i")
    return f"http://{ip.stdout.split()[0]}:{port}"

  async def run_loop(self, environment: Any, instruction: str) -> None:
    """Runs one stock OpenHands conversation in the sandbox."""
    # pylint: disable=g-import-not-at-top
    from openhands.sdk import Agent
    from openhands.sdk import Conversation
    from openhands.sdk import LLM
    from openhands.sdk import RemoteWorkspace
    from openhands.sdk import Tool
    from pydantic import SecretStr
    # pylint: enable=g-import-not-at-top

    server_url = await self.start_server(environment)
    self.proxy = chat_proxy.ChatCompletionsProxy(
        self.broker, restore_replies=True
    )
    port = await self.proxy.start()
    workspace = None
    conversation = None
    try:
      host = (
          self._proxy_host
          or socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)[0][
              4
          ][0]
      )
      llm = LLM(
          model=self._model,
          base_url=f"http://{host}:{port}/v1",
          api_key=SecretStr("trellis"),
          native_tool_calling=False,
          disable_stop_word=True,
          caching_prompt=False,
          num_retries=0,
          timeout=self._model_timeout_sec,
          usage_id="agent",
      )
      agent = Agent(llm=llm, tools=[Tool(name=name) for name in self._tools])
      workspace = RemoteWorkspace(
          host=server_url, working_dir=self._working_dir
      )
      conversation = await asyncio.to_thread(
          Conversation,
          agent=agent,
          workspace=workspace,
          max_iteration_per_run=self._max_iterations,
          stuck_detection=False,
          visualize=False,
      )
      self.conversation_id = str(conversation.id)
      await asyncio.to_thread(conversation.send_message, instruction)
      # `conversation.run()` in 1.0.0a6 gives up after 1800 s, which a long
      # episode can exceed; post the (blocking) run request without one.
      await asyncio.to_thread(self._run, workspace.client)
      info = await asyncio.to_thread(self._status, workspace.client)
      self.final_status = str(
          info.get("execution_status", info.get("agent_status"))
      )
      if self.final_status in ("error", "stuck"):
        raise RuntimeError(
            f"OpenHands run ended with status {self.final_status!r}"
        )
    finally:
      await self._close(workspace, conversation)

  def _run(self, client: Any) -> None:
    response = client.post(
        f"/api/conversations/{self.conversation_id}/run", timeout=None
    )
    if response.status_code != 409:  # 409: already running.
      response.raise_for_status()

  def _status(self, client: Any) -> dict[str, Any]:
    response = client.get(f"/api/conversations/{self.conversation_id}")
    response.raise_for_status()
    return response.json()

  async def _close(self, workspace: Any, conversation: Any) -> None:
    """Closes the proxy and the agent-server client; never masks an error."""
    if self.proxy is not None:
      with contextlib.suppress(Exception):
        await self.proxy.close()
    # In 1.0.0a6, closing the conversation also closes the workspace's HTTP
    # client (they share it); close the client directly if there is none.
    if conversation is not None:
      with contextlib.suppress(Exception):
        await asyncio.to_thread(conversation.close)
    elif workspace is not None:
      with contextlib.suppress(Exception):
        await asyncio.to_thread(workspace.client.close)
