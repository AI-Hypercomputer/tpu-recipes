"""OpenAI-compatible chat endpoint that hands each call to a `ModelCallBroker`.

Harnesses whose loop runs inside the sandbox (stock OpenHands agent-server,
CLI agents) call the model over HTTP. `ChatCompletionsProxy` serves
`POST .../chat/completions` (non-streaming) on the driver: each request's
messages go to `broker.call()`, and the trainer's reply text comes back as the
assistant message. The proxy samples nothing; token ids and logprobs stay with
the trainer.

Harnesses with text tool calls may re-render an assistant reply before
sending it back (stock OpenHands parses the reply into a tool call and renders
the call again, e.g. with a different separator before `<function=`). With
`restore_replies`, the proxy puts the trainer's own reply text back in place of
the k-th assistant message of each request, so the conversation the trainer
sees is append-only and matches its token record; `rerendered_replies` counts
how many replies the harness had changed. A reply the harness dropped (e.g. an
unknown tool name answered only by an error message) is left out, as the
harness did.

Only text messages are supported: message content is flattened to a string,
and requests that carry native tool calls (`tools`, `tool_calls`) or ask for
streaming are rejected, so the harness must use prompt-based (text) tool
calling.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
import uuid

from harbor_env.harnesses import runtime

_MAX_BODY_BYTES = 64 << 20


class ProxyRequestError(ValueError):
  """A request the proxy can't serve (HTTP 400)."""


def _text(content: Any) -> str:
  """Flattens OpenAI message content (string or parts) to a string."""
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    texts = []
    for part in content:
      if not isinstance(part, dict) or part.get("type") != "text":
        raise ProxyRequestError(f"Unsupported content part: {part!r}")
      texts.append(str(part.get("text", "")))
    return "".join(texts)
  raise ProxyRequestError(f"Unsupported content: {content!r}")


def request_messages(body: dict[str, Any]) -> list[dict[str, str]]:
  """Returns the request's messages as `{"role", "content"}` text messages."""
  if body.get("stream"):
    raise ProxyRequestError("Streaming is not supported")
  if body.get("tools"):
    raise ProxyRequestError(
        "Native tool calling is not supported; use text tool calls"
    )
  messages = []
  for m in body.get("messages") or []:
    if m.get("tool_calls") or m.get("role") == "tool":
      raise ProxyRequestError("Native tool messages are not supported")
    messages.append(
        {"role": str(m["role"]), "content": _text(m.get("content"))}
    )
  if not messages:
    raise ProxyRequestError("Request has no messages")
  return messages


def completion_body(model: str, text: str) -> dict[str, Any]:
  """An OpenAI chat.completion response carrying `text`."""
  return {
      "id": f"chatcmpl-{uuid.uuid4().hex}",
      "object": "chat.completion",
      "created": int(time.time()),
      "model": model,
      "choices": [{
          "index": 0,
          "message": {"role": "assistant", "content": text},
          "finish_reason": "stop",
      }],
      # The trainer owns token accounting.
      "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
  }


class ChatCompletionsProxy:
  """Serves `POST */chat/completions` by asking a `ModelCallBroker`.

  Attributes:
    requests: Every request body received, in order (for inspection).
    rerendered_replies: Assistant messages that differed from the reply sent for
      them (restored when `restore_replies` is set).
  """

  def __init__(
      self,
      broker: runtime.ModelCallBroker,
      *,
      host: str = "0.0.0.0",
      port: int = 0,
      restore_replies: bool = False,
  ):
    self._broker = broker
    self._host = host
    self._port = port
    self._server: asyncio.base_events.Server | None = None
    self._handlers: set[asyncio.Task[None]] = set()
    self._restore_replies = restore_replies
    self._replies: list[str] = []
    self._last_messages: list[dict[str, str]] | None = None
    # The previous request as the harness sent it, before restoring.
    self._last_wire_messages: list[dict[str, str]] | None = None
    self.requests: list[dict[str, Any]] = []
    self.rerendered_replies = 0

  @property
  def port(self) -> int:
    """The port the proxy listens on (after `start()`)."""
    assert self._server is not None, "start() first"
    return self._server.sockets[0].getsockname()[1]

  async def start(self) -> int:
    """Starts listening; returns the port."""
    self._server = await asyncio.start_server(
        self._serve, self._host, self._port
    )
    return self.port

  async def close(self) -> None:
    """Stops listening and drops open connections (and pending calls)."""
    if self._server is not None:
      self._server.close()
      for task in list(self._handlers):
        task.cancel()
      await asyncio.gather(*self._handlers, return_exceptions=True)
      await self._server.wait_closed()
      self._server = None

  async def _serve(
      self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
  ) -> None:
    """Handles HTTP/1.1 requests on one connection (keep-alive)."""
    task = asyncio.current_task()
    assert task is not None
    self._handlers.add(task)
    try:
      while True:
        line = await reader.readline()
        if not line:
          return
        method, path, _ = line.decode("latin-1").split(" ", 2)
        headers = {}
        while (h := await reader.readline()) not in (b"\r\n", b"\n", b""):
          k, _, v = h.decode("latin-1").partition(":")
          headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length > _MAX_BODY_BYTES:
          await self._respond(writer, 413, {"error": "body too large"})
          return
        raw = await reader.readexactly(length) if length else b""
        status, body = await self._handle(method, path, raw)
        await self._respond(writer, status, body)
        if headers.get("connection", "").lower() == "close":
          return
    except (asyncio.IncompleteReadError, ConnectionError, ValueError):
      return
    finally:
      self._handlers.discard(task)
      writer.close()

  async def _handle(
      self, method: str, path: str, raw: bytes
  ) -> tuple[int, dict[str, Any]]:
    """Returns the HTTP status and JSON body for one request."""
    path = path.split("?", 1)[0].rstrip("/")
    if method == "GET" and path.endswith("/models"):
      return 200, {
          "object": "list",
          "data": [{"id": "trellis", "object": "model"}],
      }
    if method != "POST" or not path.endswith("/chat/completions"):
      return 404, {"error": {"message": f"No route {method} {path}"}}
    try:
      body = json.loads(raw)
      self.requests.append(body)
      messages = request_messages(body)
    except (ProxyRequestError, ValueError, KeyError, TypeError) as e:
      return 400, {"error": {"message": str(e), "type": "invalid_request"}}
    messages = self._restore(messages)
    reply = await self._broker.call(messages)
    self._replies.append(reply.text)
    return 200, completion_body(str(body.get("model", "")), reply.text)

  def _restore(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Counts (and, if enabled, undoes) a re-rendered last reply.

    Each request should extend the previous one. An earlier assistant message
    gets the (restored) text it had in the previous request, but only if the
    harness sent it unchanged since then: a message the harness rewrote (e.g.
    summarized) is left as is, so `InterceptedHarness` still sees the rewrite.
    A new assistant message right after the previous request is the reply to
    it. A harness that dropped the reply (it appended only an error message)
    has no such message, so nothing is restored for that reply.

    Args:
      messages: The request's messages; changed in place.

    Returns:
      `messages`.
    """
    prev = self._last_messages
    prev_wire = self._last_wire_messages
    wire = [dict(m) for m in messages]
    if prev is not None and prev_wire is not None and self._replies:
      for m, p, w in zip(messages, prev, prev_wire):
        if (
            self._restore_replies
            and m["role"] == p["role"] == "assistant"
            and m == w
        ):
          m["content"] = p["content"]
      if (
          len(messages) > len(prev)
          and messages[len(prev)]["role"] == "assistant"
      ):
        reply = messages[len(prev)]
        if reply["content"] != self._replies[-1]:
          self.rerendered_replies += 1
          if self._restore_replies:
            reply["content"] = self._replies[-1]
    self._last_wire_messages = wire
    self._last_messages = [dict(m) for m in messages]
    return messages

  @staticmethod
  async def _respond(
      writer: asyncio.StreamWriter, status: int, body: dict[str, Any]
  ) -> None:
    data = json.dumps(body).encode()
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "")
    writer.write(
        f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(data)}\r\n\r\n".encode()
        + data
    )
    await writer.drain()
