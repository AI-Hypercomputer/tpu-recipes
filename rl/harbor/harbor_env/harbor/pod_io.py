"""Binary-safe, exit-code-checked file transfer and exec on a sandbox pod.

Harbor 0.24.0's `GKEEnvironment` moves files over Kubernetes exec streams in
ways that lose data or hide failures:

  * downloads open the stream in text mode, so the client decodes the tar
    stream as UTF-8 with `errors="replace"` and every non-UTF-8 byte of a
    binary file is lost; the read loop also runs on the event loop and blocks
    every other trial while it reads;
  * `download_file` ignores tar's exit status: a missing file "downloads"
    without error;
  * uploads write the archive on the event loop, wait at most one second and
    never check tar's exit status;
  * `exec()` turns Kubernetes API errors into `return_code=1`, so an API blip
    while the verifier runs reads as a failed test (reward 0) instead of an
    infrastructure fault.

The helpers here open streams with `binary=True`, run every blocking stream
call in a worker thread, read the command's exit status from the error
channel, retry only failures to open a stream (when the command has not
started), and raise `SandboxInfraError` for anything else that goes wrong in
transport.

Two more guards:

  * Exit status line (`guarded`): kube-apiserver reports exit status 0 when
    its stream to the kubelet ends without an error, even if the command never
    finished. A guarded command prints its real exit status on stderr, tagged
    with a random per-exec token; exit 0 without that line is a transport
    fault.
  * Output cap (`max_output_bytes`): a command that prints gigabytes keeps
    the start and the end of each stream, not all of it in driver memory.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import dataclasses
import io
import logging
import os
import posixpath
import re
import secrets
import shlex
import socket
import tarfile
import time
from typing import Any

logger = logging.getLogger(__name__)

# Statuses and messages of a failed exec-stream handshake worth retrying.
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_MARKERS = (
    "handshake status 429",
    "handshake status 500",
    "handshake status 502",
    "handshake status 503",
    "handshake status 504",
    "no agent available",
    "error dialing backend",
    "connection reset by peer",
)
_POD_NOT_FOUND_MARKERS = ("handshake status 404", '"reason":"notfound"')
_MISSING_PATH_MARKERS = (
    "no such file or directory",
    "cannot stat",
    "can't cd",
    "cannot cd",
)
_STDIN_CHUNK_BYTES = 1 << 20
# Same keepalive interval as GKEEnvironment's exec reader.
_PING_INTERVAL_SEC = 30.0
# How often `read_stream` checks the pod of a running command.
POD_LIVENESS_INTERVAL_SEC = 60.0
# After a command is killed, `read_stream` checks the pod this many times,
# this far apart: the kubelet reports a killed or restarted container a few
# seconds after the kill (seen on GKE after an out-of-memory kill).
_KILLED_CHECKS = 5
_KILLED_CHECK_DELAY_SEC = 2.0
_STATUS_MARKER = "__trellis_exit_status_"
_STATUS_VALUE = re.compile(rb"(\d+)\n?")
# Bytes kept from the end of a stream that went over the cap.
_TAIL_BYTES = 64 << 10


class SandboxInfraError(RuntimeError):
  """The sandbox pod or the Kubernetes API failed, not the command itself."""


class PodNotFoundError(SandboxInfraError):
  """The sandbox pod no longer exists, or can no longer run commands."""

  # Why, when a pod check found it (see `PodEnd`).
  end: PodEnd | None = None


class StreamDeadlineError(SandboxInfraError):
  """The command was still running when the stream's deadline passed."""


# `PodEnd.reason` of the one pod end that is the agent's fault.
OOM_KILLED = "oom_killed"


@dataclasses.dataclass(frozen=True)
class PodEnd:
  """Why a sandbox pod can no longer run commands.

  Attributes:
    reason: Stable code. `OOM_KILLED`: the sandbox container went over its own
      memory limit and was killed, which is the agent's fault (its commands or
      the tests it changed used the memory). Every other code is an infra
      fault: "not_found", "deleted", "evicted", "preempted", "node_lost",
        "node_oom" (killed for memory with no limit of its own), "failed",
        "container_terminated", "container_restarted", "replaced" (the pod was
        recreated under the same name, as a fresh copy of the image).
    detail: The pod status behind it, for logs.
  """

  reason: str
  detail: str

  @property
  def agent_fault(self) -> bool:
    """Whether the agent caused it (an out-of-memory kill at the limit)."""
    return self.reason == OOM_KILLED


class SandboxOOMError(RuntimeError):
  """The sandbox container was killed for going over its memory limit.

  Not a `SandboxInfraError`: the agent caused it, so it is graded (reward 0),
  not retried or masked.
  """

  def __init__(self, message: str, end: PodEnd):
    super().__init__(message)
    self.end = end


def pod_end_error(end: PodEnd, message: str) -> Exception:
  """The error for a command that `end` stopped."""
  if end.agent_fault:
    return SandboxOOMError(f"{message}: {end.detail}", end)
  error = PodNotFoundError(f"{message}: {end.reason}: {end.detail}")
  error.end = end
  return error


@dataclasses.dataclass(frozen=True)
class StreamResult:
  """A command's output and exit status.

  Attributes:
    stdout: Its stdout.
    stderr: Its stderr.
    return_code: Its exit status.
    killed: A `guarded` command ended without its status line and with a nonzero
      status: its shell was killed (e.g. SIGKILL when the pod is deleted), so
        the status is not the command's own.
  """

  stdout: bytes
  stderr: bytes
  return_code: int
  killed: bool = False


def new_status_token() -> str:
  """Returns a random token for one `guarded` command."""
  return secrets.token_hex(8)


def guarded(argv: list[str], token: str) -> list[str]:
  """Wraps `argv` so it prints its exit status, tagged with `token`, to stderr.

  Use with `run_stream(..., status_token=token)`, which removes the line. The
  random token keeps command output from faking the status line.

  Args:
    argv: Command to run.
    token: From `new_status_token()`.

  Returns:
    The wrapped exec argv.
  """
  return [
      "sh",
      "-c",
      (
          f"{shlex.join(argv)}\n"
          f"__rc=$?; printf '\\n{_STATUS_MARKER}{token}=%d\\n' \"$__rc\""
          ' >&2; exit "$__rc"'
      ),
  ]


def _split_status(stderr: bytes, token: str) -> tuple[bytes, int | None]:
  """Removes the status line `guarded` printed; returns stderr and status.

  The line need not be last: processes the command left behind (e.g. Python's
  multiprocessing resource tracker) can still write to stderr after it.

  Args:
    stderr: The command's stderr.
    token: The token passed to `guarded`.

  Returns:
    stderr without the status line, and the status (None if there is none).
  """
  marker = f"{_STATUS_MARKER}{token}=".encode()
  pos = stderr.rfind(marker)
  if pos < 0:
    return stderr, None
  match = _STATUS_VALUE.match(stderr, pos + len(marker))
  if match is None:
    return stderr, None
  start = pos - 1 if pos and stderr[pos - 1 : pos] == b"\n" else pos
  return stderr[:start] + stderr[match.end() :], int(match.group(1))


class _CappedBuffer:
  """Keeps all of a stream up to `cap` bytes, else its start and its end."""

  def __init__(self, cap: int | None):
    self._cap = cap
    self._head = bytearray()
    self._tail = bytearray()
    self._dropped = 0

  def add(self, data: bytes) -> None:
    """Appends `data`, dropping bytes between the start and the end."""
    if self._cap is None:
      self._head += data
      return
    head_cap = max(self._cap - _TAIL_BYTES, 0)
    room = head_cap - len(self._head)
    if room > 0:
      self._head += data[:room]
      data = data[room:]
    self._tail += data
    excess = len(self._tail) - min(_TAIL_BYTES, self._cap)
    if excess > 0:
      del self._tail[:excess]
      self._dropped += excess

  def value(self) -> bytes:
    if not self._dropped:
      return bytes(self._head + self._tail)
    note = f"\n[harbor_env: {self._dropped} bytes of output dropped]\n"
    return bytes(self._head) + note.encode() + bytes(self._tail)


def _error_text(exc: BaseException) -> str:
  parts = [str(getattr(exc, "reason", "") or ""), str(getattr(exc, "body", ""))]
  return " ".join(parts + [str(exc)]).lower()


def is_pod_not_found(exc: BaseException) -> bool:
  if getattr(exc, "status", None) == 404:
    return True
  text = _error_text(exc)
  return any(m in text for m in _POD_NOT_FOUND_MARKERS)


def is_transient(exc: BaseException) -> bool:
  """Whether a failed stream open may succeed when retried."""
  if getattr(exc, "status", None) in _TRANSIENT_STATUSES:
    return True
  text = _error_text(exc)
  return any(m in text for m in _TRANSIENT_MARKERS)


def is_missing_path(stderr: bytes) -> bool:
  text = stderr.decode("utf-8", errors="replace").lower()
  return any(m in text for m in _MISSING_PATH_MARKERS)


# GNU tar's create-mode warnings for files that change while it reads them. It
# still writes a complete archive but exits 1 (Harbor's sync_trajectory.py also
# accepts exit 1). BusyBox tar exits 1 on real errors too, so exit 1 counts as
# success only if every stderr line is one of these.
_TAR_CHANGED_WHILE_READ = (
    "file changed as we read it",
    "File removed before we read it",
    "File shrank by",
)


def is_tar_changed_while_read(result: StreamResult) -> bool:
  """Whether `tar c` exited 1 only because files changed while it read them."""
  lines = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
  return (
      result.return_code == 1
      and bool(lines)
      and all(any(m in line for m in _TAR_CHANGED_WHILE_READ) for line in lines)
  )


async def open_stream(
    open_fn: Callable[[], Any],
    *,
    what: str,
    attempts: int = 8,
    base_delay_sec: float = 1.0,
    max_delay_sec: float = 4.0,
) -> Any:
  """Opens an exec stream in a worker thread, retrying transient failures.

  A failed open means the command never started, so retrying is safe.

  Args:
    open_fn: Opens and returns the stream (blocking).
    what: Description for errors and logs.
    attempts: Total attempts for transient failures.
    base_delay_sec: First backoff; doubles per retry up to `max_delay_sec`.
    max_delay_sec: Upper bound on retry backoff delay in seconds.

  Returns:
    The open stream.

  Raises:
    PodNotFoundError: The pod is gone.
    SandboxInfraError: The stream could not be opened.
  """
  for attempt in range(1, attempts + 1):
    try:
      return await asyncio.to_thread(open_fn)
    except Exception as e:  # pylint: disable=broad-exception-caught
      if is_pod_not_found(e):
        raise PodNotFoundError(f"{what}: pod not found ({e})") from e
      if attempt < attempts and is_transient(e):
        delay = min(base_delay_sec * 2 ** (attempt - 1), max_delay_sec)
        logger.warning(
            "%s: exec stream open failed (%s); retry %d/%d in %.0fs",
            what,
            e,
            attempt,
            attempts - 1,
            delay,
        )
        await asyncio.sleep(delay)
        continue
      raise SandboxInfraError(f"{what}: could not open exec stream: {e}") from e
  raise AssertionError("unreachable")


async def read_stream(
    resp: Any,
    *,
    pod_lost: Callable[[], Awaitable[PodEnd | None]] | None = None,
    liveness_interval_sec: float = POD_LIVENESS_INTERVAL_SEC,
    **kwargs: Any,
) -> StreamResult:
  """`run_stream` in a worker thread, checking the pod while it runs.

  A pod lost with its node can leave the exec stream open (the API server
  still answers keepalive pings) until the command's own deadline, or forever
  without one. So every `liveness_interval_sec` this asks `pod_lost`; once it
  returns a `PodEnd`, the stream is aborted and `pod_end_error` raised. A
  deleted pod's commands are instead killed when its grace period ends, which
  reads as exit 137 (`StreamResult.killed`); `pod_lost` is asked then too (a
  few times, as the pod's status lags the kill), so that is an infra fault
  rather than the command's failure. A container killed for going over its
  memory limit is `SandboxOOMError` instead (the agent's fault).

  Args:
    resp: Open binary exec stream.
    pod_lost: Returns why the pod can no longer run the command, or None while
      it can (e.g. on a transient API error). None skips the checks.
    liveness_interval_sec: Seconds between checks; 0 or less skips all checks.
    **kwargs: `run_stream` arguments.

  Returns:
    The command's output and exit status.

  Raises:
    PodNotFoundError: `pod_lost` found the pod gone (an infra fault).
    SandboxOOMError: `pod_lost` found the container killed for memory.
    SandboxInfraError: As `run_stream`.
  """
  read = asyncio.ensure_future(asyncio.to_thread(run_stream, resp, **kwargs))
  # A read abandoned below (cancelled, or after a lost pod) still finishes in
  # its thread; retrieve its outcome so it is not logged as unhandled.
  read.add_done_callback(lambda f: f.cancelled() or f.exception())
  if liveness_interval_sec <= 0:
    pod_lost = None
  interval = liveness_interval_sec if pod_lost is not None else 0
  try:
    while not read.done():
      await asyncio.wait({read}, timeout=interval if interval > 0 else None)
      if read.done():
        break
      assert pod_lost is not None
      end = await pod_lost()
      if end is not None:
        raise pod_end_error(end, "pod lost while the command ran")
  finally:
    if not read.done():
      # E.g. lost pod or cancelled: abort wakes the reader thread without
      # blocking the event loop or taking websocket-client's locks.
      _abort_stream(resp)
  result = read.result()
  if result.killed and pod_lost is not None:
    for check in range(_KILLED_CHECKS):
      if check:
        await asyncio.sleep(_KILLED_CHECK_DELAY_SEC)
      end = await pod_lost()
      if end is not None:
        raise pod_end_error(end, f"command killed (exit {result.return_code})")
  return result


def run_stream(
    resp: Any,
    *,
    stdin: bytes | None = None,
    timeout_sec: float | None = None,
    status_token: str | None = None,
    max_output_bytes: int | None = None,
) -> StreamResult:
  """Feeds `stdin`, reads stdout/stderr until exit and returns the status.

  Blocking; call it in a worker thread. `resp` must be a binary stream
  (`binary=True`).

  Args:
    resp: Open `kubernetes.stream.ws_client.WSClient`.
    stdin: Bytes to write to the command's stdin, in 1 MiB frames.
    timeout_sec: Overall deadline.
    status_token: The command was wrapped with `guarded(..., status_token)`:
      take the exit status from its status line, and treat exit 0 without one as
      a lost stream.
    max_output_bytes: Most bytes kept per stream (start and end); None keeps
      everything.

  Returns:
    The command's output and exit status.

  Raises:
    StreamDeadlineError: The deadline passed.
    SandboxInfraError: The stream broke or closed without an exit status.
  """
  deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
  stdout = _CappedBuffer(max_output_bytes)
  stderr = _CappedBuffer(max_output_bytes)
  last_ping = time.monotonic()
  read_error = None
  try:
    if stdin:
      view = memoryview(stdin)
      for start in range(0, len(view), _STDIN_CHUNK_BYTES):
        resp.write_stdin(bytes(view[start : start + _STDIN_CHUNK_BYTES]))
    while resp.is_open():
      if deadline is not None and time.monotonic() > deadline:
        raise StreamDeadlineError(f"exec stream timed out after {timeout_sec}s")
      try:
        resp.update(timeout=1)
        _drain(resp, stdout, stderr)
      except Exception as e:  # pylint: disable=broad-exception-caught
        # The socket can close right after the last frames arrive; what was
        # already received may still hold the output and the exit status.
        read_error = e
        break
      now = time.monotonic()
      if now - last_ping >= _PING_INTERVAL_SEC and resp.is_open():
        try:
          resp.sock.ping()
        except Exception:  # pylint: disable=broad-exception-caught
          pass  # Keep reading: the remaining frames may already be buffered.
        last_ping = now
  except SandboxInfraError:
    _close_quietly(resp)
    raise
  except Exception as e:  # pylint: disable=broad-exception-caught
    _close_quietly(resp)
    raise SandboxInfraError(f"exec stream failed: {e}") from e
  _close_quietly(resp)
  try:
    _drain(resp, stdout, stderr)
    return_code = resp.returncode
  except Exception:  # pylint: disable=broad-exception-caught
    return_code = None
  if return_code is None:
    if read_error is not None:
      raise SandboxInfraError(
          f"exec stream failed: {read_error}"
      ) from read_error
    raise SandboxInfraError("exec stream closed without an exit status")
  # The capped buffers always keep the end, where the status line is.
  err = stderr.value()
  killed = False
  if status_token is not None:
    err, status = _split_status(err, status_token)
    if status is None:
      if int(return_code) == 0:
        raise SandboxInfraError(
            "exec stream reported exit 0 without the command's status line"
            " (stream lost before the command finished)"
        )
      killed = True
    else:
      return_code = status
  return StreamResult(stdout.value(), err, int(return_code), killed)


def _drain(resp: Any, stdout: _CappedBuffer, stderr: _CappedBuffer) -> None:
  """Moves output the stream already received into the buffers."""
  if resp.peek_stdout():
    stdout.add(_as_bytes(resp.read_stdout()))
  if resp.peek_stderr():
    stderr.add(_as_bytes(resp.read_stderr()))


def _close_quietly(resp: Any) -> None:
  try:
    resp.close()
  except Exception:  # pylint: disable=broad-exception-caught
    pass


def _abort_stream(resp: Any) -> None:
  """Wakes a worker thread blocked on `resp` without blocking or WS locks."""
  ws = getattr(resp, "sock", None)
  raw_sock = getattr(ws, "sock", None)
  if isinstance(raw_sock, socket.socket):
    try:
      ws.abort()
    except Exception:  # pylint: disable=broad-exception-caught
      try:
        raw_sock.shutdown(socket.SHUT_RDWR)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    return
  _close_quietly(resp)  # Non-socket test doubles.


def _as_bytes(data: bytes | str) -> bytes:
  return data if isinstance(data, bytes) else data.encode("utf-8")


def upload_command(size: int, target_dir: str) -> list[str]:
  """Extracts exactly `size` stdin bytes into `target_dir`.

  `head -c` ends tar's input after the archive, since an exec stream cannot
  close stdin on every server version.

  Args:
    size: Archive size in bytes.
    target_dir: Existing directory to extract into.

  Returns:
    The exec argv.
  """
  return ["sh", "-c", f"head -c {int(size)} | tar xf - -C {_quote(target_dir)}"]


def stdin_script_command(size: int, path: str, script: str) -> list[str]:
  """Saves `size` stdin bytes to `path`, then runs `script` (which runs it).

  For commands too long for exec arguments: they travel in the stream's
  request URL, and inside the pod one argument may not exceed 128 KiB. The
  command goes to a file instead, which `script` runs with stdin from
  /dev/null; `head -c` ends the read, as in `upload_command`. The file is
  readable by all, so `script` may switch user, and is removed afterwards.

  Args:
    size: Command size in bytes.
    path: File for the command.
    script: Short command line that runs `path`.

  Returns:
    The exec argv; its exit status is `script`'s.
  """
  q = _quote(path)
  return [
      "sh",
      "-c",
      f"head -c {int(size)} > {q} && chmod 644 {q} &&"
      f" sh -c {shlex.quote(script)} < /dev/null;"
      f' __rc=$?; rm -f {q}; exit "$__rc"',
  ]


def download_dir_command(source_dir: str) -> list[str]:
  return ["sh", "-c", f"cd {_quote(source_dir)} && tar cf - ."]


def download_file_command(source_path: str) -> list[str]:
  parent, name = posixpath.split(posixpath.normpath(source_path))
  return ["tar", "cf", "-", "-C", parent or "/", name]


def file_tar(source: str | os.PathLike[str], arcname: str) -> bytes:
  """Packs the local file `source` as `arcname` into an uncompressed tar."""
  buffer = io.BytesIO()
  with tarfile.open(fileobj=buffer, mode="w") as tar:
    tar.add(str(source), arcname=arcname)
  return buffer.getvalue()


def extract_single_file(
    archive: bytes, name: str, target_path: str | os.PathLike[str]
) -> None:
  """Writes the regular file `name` from `archive` to `target_path`."""
  with tarfile.open(fileobj=io.BytesIO(archive), mode="r") as tar:
    member = next((m for m in tar.getmembers() if m.name == name), None)
    if member is None or not member.isfile():
      raise SandboxInfraError(
          f"archive has no regular file {name!r}: "
          f"{[m.name for m in tar.getmembers()]}"
      )
    data = tar.extractfile(member)
    assert data is not None
    with open(target_path, "wb") as out:
      out.write(data.read())


def _quote(path: str) -> str:
  return "'" + path.replace("'", "'\"'\"'") + "'"
