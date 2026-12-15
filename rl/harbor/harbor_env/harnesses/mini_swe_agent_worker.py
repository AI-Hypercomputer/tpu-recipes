"""Worker process running the stock mini-swe-agent loop for MiniSweAgentHarness.

`harbor_env.harnesses.mini_swe_agent.MiniSweAgentHarness` starts it as
`PYTHON mini_swe_agent_worker.py --socket-fd FD`, where PYTHON has
`mini-swe-agent` installed (the driver's own Python, or a separate venv when
mini-swe-agent's dependencies conflict with the image's). The two talk over a
socket with length-prefixed JSON frames:

  harness -> worker  {"type": "start", "instruction", "config", "platform",
                      "output_path"}
  worker -> harness  {"type": "model", "messages"}
                       -> {"type": "model_result", "content"}
                     {"type": "exec", "command", "cwd", "timeout", "env"}
                       -> {"type": "exec_result", "result"}
                     {"type": "done", "exit_status", "submission"}
                     or {"type": "failed", "error"}

The worker runs mini-swe-agent's `DefaultAgent` with its text-based config
(`mini_textbased`) unchanged: prompts, action parsing, format errors, limits
and submission detection are mini-swe-agent's own. Only two things are
replaced, as in mini-swe-agent's own host-side integrations:
- the model client: `_BrokerModel` is `LitellmTextbasedModel` whose
  `_query` sends the API-ready messages to the harness instead of calling an
  API, so the trainer makes every model call;
- the command runner: `_SandboxEnvironment` is `LocalEnvironment` whose
  `execute` sends each command to the harness, which runs it in the sandbox.

Module level imports only the standard library, so the harness can import the
framing helpers without mini-swe-agent installed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import struct
import sys
import traceback
from typing import Any

MAX_FRAME_BYTES = 64 * 1024 * 1024
_HEADER = struct.Struct("!I")


class ProtocolError(RuntimeError):
  """A frame was malformed or too large."""


def encode_frame(message: dict[str, Any]) -> bytes:
  """Encodes `message` as a length-prefixed JSON frame."""
  payload = json.dumps(message, separators=(",", ":")).encode()
  if len(payload) > MAX_FRAME_BYTES:
    raise ProtocolError(f"frame of {len(payload)} bytes is too large")
  return _HEADER.pack(len(payload)) + payload


def _decode(payload: bytes) -> dict[str, Any]:
  message = json.loads(payload)
  if not isinstance(message, dict):
    raise ProtocolError("a frame must hold a JSON object")
  return message


def _check_size(size: int) -> int:
  if size > MAX_FRAME_BYTES:
    raise ProtocolError(f"frame of {size} bytes is too large")
  return size


def send_frame(sock: socket.socket, message: dict[str, Any]) -> None:
  """Sends one frame on a blocking socket."""
  sock.sendall(encode_frame(message))


def recv_frame(sock: socket.socket) -> dict[str, Any]:
  """Receives one frame from a blocking socket; EOFError if it closed."""

  def read(n: int) -> bytes:
    chunks = []
    while n:
      chunk = sock.recv(n)
      if not chunk:
        raise EOFError("socket closed")
      chunks.append(chunk)
      n -= len(chunk)
    return b"".join(chunks)

  (size,) = _HEADER.unpack(read(_HEADER.size))
  return _decode(read(_check_size(size)))


async def send_frame_async(
    sock: socket.socket, message: dict[str, Any]
) -> None:
  """Sends one frame on a non-blocking socket."""
  await asyncio.get_running_loop().sock_sendall(sock, encode_frame(message))


async def recv_frame_async(sock: socket.socket) -> dict[str, Any]:
  """Receives one frame from a non-blocking socket; EOFError if it closed."""
  loop = asyncio.get_running_loop()

  async def read(n: int) -> bytes:
    chunks = []
    while n:
      chunk = await loop.sock_recv(sock, n)
      if not chunk:
        raise EOFError("socket closed")
      chunks.append(chunk)
      n -= len(chunk)
    return b"".join(chunks)

  (size,) = _HEADER.unpack(await read(_HEADER.size))
  return _decode(await read(_check_size(size)))


class HarnessGoneError(RuntimeError):
  """The harness closed the socket (episode closed or cancelled)."""


def _request(
    sock: socket.socket, message: dict[str, Any], reply_type: str
) -> dict[str, Any]:
  """Sends `message` and returns the harness's reply of `reply_type`."""
  try:
    send_frame(sock, message)
    reply = recv_frame(sock)
  except (EOFError, OSError) as e:
    raise HarnessGoneError(str(e)) from e
  if reply.get("type") != reply_type:
    raise ProtocolError(f"expected {reply_type!r}, got {reply.get('type')!r}")
  return reply


def _run(sock: socket.socket, start: dict[str, Any]) -> dict[str, Any]:
  """Runs mini-swe-agent's DefaultAgent; returns its exit message's `extra`."""
  # pylint: disable=g-import-not-at-top
  import litellm
  from minisweagent.agents.default import DefaultAgent
  from minisweagent.config import get_config_from_spec
  from minisweagent.environments.local import LocalEnvironment
  from minisweagent.models.litellm_model import LitellmModel
  from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
  from minisweagent.utils.serialize import recursive_merge
  # pylint: enable=g-import-not-at-top

  class _BrokerModel(LitellmTextbasedModel):
    """`LitellmTextbasedModel` whose API call goes to the harness."""

    # Not retried: the episode is over.
    abort_exceptions = [*LitellmModel.abort_exceptions, HarnessGoneError]

    def _query(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
      del kwargs  # Sampling settings belong to the trainer.
      reply = _request(
          sock, {"type": "model", "messages": messages}, "model_result"
      )
      return litellm.ModelResponse(
          model=self.config.model_name,
          choices=[
              litellm.Choices(
                  index=0,
                  finish_reason="stop",
                  message=litellm.Message(
                      role="assistant", content=reply["content"]
                  ),
              )
          ],
      )

  class _SandboxEnvironment(LocalEnvironment):
    """`LocalEnvironment` whose commands run in the harness's sandbox."""

    def __init__(self, *, platform: dict[str, str], **kwargs: Any):
      super().__init__(**kwargs)
      self._platform = platform

    def execute(
        self,
        action: dict[str, Any],
        cwd: str = "",
        *,
        timeout: int | None = None,
    ) -> dict[str, Any]:
      result = _request(
          sock,
          {
              "type": "exec",
              "command": action.get("command", ""),
              "cwd": cwd or self.config.cwd,
              "timeout": timeout or self.config.timeout,
              "env": self.config.env,
          },
          "exec_result",
      )["result"]
      self._check_finished(result)
      return result

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
      # The sandbox's platform, not this host's (or its environment).
      return recursive_merge(self.config.model_dump(), self._platform, kwargs)

  config = recursive_merge(
      get_config_from_spec("mini_textbased"), start.get("config") or {}
  )
  model = _BrokerModel(**config.get("model", {}))
  environment = _SandboxEnvironment(
      platform=start["platform"], **config.get("environment", {})
  )
  agent_config = dict(config.get("agent", {}))
  agent_config["output_path"] = start.get("output_path")
  agent = DefaultAgent(model, environment, **agent_config)
  return agent.run(start["instruction"])


def main(argv: list[str] | None = None) -> int:
  """Serves one episode over the inherited socket."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--socket-fd", type=int, required=True)
  args = parser.parse_args(argv)
  sock = socket.socket(fileno=args.socket_fd)
  try:
    start = recv_frame(sock)
    if start.get("type") != "start":
      raise ProtocolError(f"expected 'start', got {start.get('type')!r}")
    extra = _run(sock, start)
    send_frame(
        sock,
        {
            "type": "done",
            "exit_status": extra.get("exit_status", ""),
            "submission": extra.get("submission", ""),
        },
    )
    return 0
  except HarnessGoneError:
    return 1
  except Exception:  # pylint: disable=broad-exception-caught
    try:
      send_frame(sock, {"type": "failed", "error": traceback.format_exc()})
    except OSError:
      pass
    return 1
  finally:
    sock.close()


if __name__ == "__main__":
  sys.exit(main())
