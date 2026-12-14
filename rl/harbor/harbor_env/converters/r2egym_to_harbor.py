r"""Processes R2E-Gym-Subset dataset rows for conversion into Harbor tasks.

Reads R2E-Gym dataset rows and converts each row into a Harbor task directory:

  1. Derive a Harbor-safe task identifier from the row's repository name and
     commit hash.
  2. Extract the issue prompt from `[ISSUE]...[/ISSUE]` tags for the
     agent-facing `instruction.md`.
  3. Reconstruct the unified git diff of non-test source edits from the parsed
     commit payload for `solution/solution.diff`, excluding test-file changes
     so holdout tests are never leaked.
  4. Extract the holdout `r2e_tests/` files and test runner command (from the
     OCI container image layers or offline row metadata) into `tests/` so
     Harbor stages them only during verification.
  5. Parse `pytest` summary output and compare per-test statuses against
     `expected_output_json` via `tests/score.py` to compute R2E-Gym's binary
     (`1.0` or `0.0`) verifier reward.
  6. Write `task.toml`, `solution/solve.sh`, `tests/test.sh`, and an
     `environment/Dockerfile` that strips `/r2e_tests`, `run_tests.sh`, and
     future git history from the agent-visible container image:

    <output_dir>/<instance_id>/
    ├── task.toml               # Harbor TaskConfig + task provenance [metadata]
    ├── instruction.md          # Issue prompt ([ISSUE]...[/ISSUE] unwrapped)
    ├── environment/
    │   └── Dockerfile          # Removes /r2e_tests, run_tests.sh & future git
    ├── solution/
    │   ├── solve.sh            # Applies solution.diff in /testbed
    │   └── solution.diff       # Non-test unified diff from parsed_commit
    └── tests/
        ├── test.sh             # Stages r2e_tests & runs /tests/score.py
        ├── score.py            # R2E-Gym pytest log & expected_output scorer
        ├── expected_output.json
        ├── run_tests.sh        # Task test command executed from /testbed
        └── r2e_tests/          # Holdout tests staged only at grading time

Usage:
  python -m harbor_env.converters.r2egym_to_harbor \
    --input rows.jsonl --output-dir ./harbor_tasks
"""

from __future__ import annotations

import argparse
from collections.abc import Collection, Iterable, Mapping, Sequence
import contextlib
import dataclasses
import gzip
import hashlib
import hmac
import http.client
import importlib.util
import io
import ipaddress
import json
import logging
import pathlib
import posixpath
import re
import shutil
import socket
import sys
import tarfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

if __name__ == "__main__" and importlib.util.find_spec("harbor_env") is None:
  _ENV_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
  if _ENV_ROOT not in sys.path:
    sys.path.append(_ENV_ROOT)

# pylint: disable=g-import-not-at-top
from harbor.models.task import config as task_config
from harbor_env.converters import r2egym_score

# pylint: enable=g-import-not-at-top

_LOG = logging.getLogger(__name__)

SCHEMA_VERSION = "1.4"
DEFAULT_TASK_ORG = "r2e-gym"
DEFAULT_TASK_VERSION = "1.0.0"
DEFAULT_VERIFIER_TIMEOUT_SEC = 330.0
_VERIFIER_TIMEOUT_HEADROOM_SEC = 30
_VERIFIER_KILL_AFTER_SEC = 10
DEFAULT_AGENT_TIMEOUT_SEC = 3000.0
DEFAULT_BUILD_TIMEOUT_SEC = 1800.0
DEFAULT_CPUS = 2
DEFAULT_MEMORY_MB = 4096
DEFAULT_STORAGE_MB = 10240
DEFAULT_WORKDIR = "/testbed"

_READ_CHUNK_BYTES = 64 * 1024
_MAX_OCI_METADATA_BYTES = 1 * 1024 * 1024
_MAX_OCI_LAYER_BYTES = 10 * 1024 * 1024
_MAX_OCI_UNCOMPRESSED_LAYER_BYTES = 50 * 1024 * 1024
_MAX_OCI_EXTRACTED_BYTES = 50 * 1024 * 1024
_MAX_FALLBACK_LAYER_BYTES = 5 * 1024 * 1024
_DOCKER_HUB_HOSTS = frozenset({
    "docker.io",
    "index.docker.io",
    "registry-1.docker.io",
})
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_OCI_WHITEOUT_PREFIX = ".wh."
_OCI_OPAQUE_WHITEOUT = ".wh..wh..opq"
_R2E_TESTS_PREFIXES = ("r2e_tests/", "root/r2e_tests/", "testbed/r2e_tests/")
_RUN_TESTS_SH_PATHS = frozenset({
    "run_tests.sh",
    "testbed/run_tests.sh",
    "root/run_tests.sh",
})
_MANIFEST_ACCEPT = (
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json, "
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json"
)
_ISSUE_TAG_RE = re.compile(r"\[ISSUE\](.*)\[/ISSUE\]", re.DOTALL)
_WWW_AUTH_PARAM_RE = re.compile(r'([a-zA-Z_]+)="([^"]*)"')
_OCI_SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_OCI_TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
_OCI_REPO_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:[._-]+[a-z0-9]+)*$")
_TASK_NAME_INVALID_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_TEST_DIR_NAMES = frozenset({"tests", "Tests", "test", "Test"})
_GIT_REGULAR_MODE_RE = re.compile(r"^100[0-7]{3}$")
_GIT_SKIPPED_MODE_RE = re.compile(r"^(?:120000|160000)$")
_GIT_MODE_LINE_RE = re.compile(
    r"^(?:old|new|deleted file|new file) mode (100[0-7]{3}|120000|160000)$"
)
_GIT_HASH_RE = re.compile(r"^[0-9a-fA-F]+$")
_HARBOR_TASK_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


@dataclasses.dataclass(frozen=True)
class R2ETestAssets:
  """Holdout grading script and test files rescued for one R2E-Gym task.

  Captures `run_tests.sh` and `r2e_tests/` so they can be saved into Harbor's
  host-side `tests/` folder before getting wiped from the Docker image.

  Attributes:
    run_tests_sh: Shell script content that executes the task's test suite from
      `/testbed`.
    r2e_tests_files: Mapping from relative POSIX file path inside `r2e_tests/`
      (for example `'test_1.py'`) to raw file bytes.
  """

  run_tests_sh: str
  r2e_tests_files: Mapping[str, bytes]


@dataclasses.dataclass(frozen=True)
class ConversionOptions:
  """Configuration options for converting R2E-Gym rows into Harbor tasks.

  Attributes:
    org: Harbor package organization prefix in `[task].name` (`<org>/<id>`).
    verifier_timeout_sec: Outer Harbor verifier timeout in seconds (reserves
      30s headroom over the inner `run_tests.sh` timeout).
    agent_timeout_sec: Timeout in seconds for the agent phase.
    build_timeout_sec: Timeout in seconds for building `environment/Dockerfile`.
    cpus: Container vCPU count in `task.toml`.
    memory_mb: Container memory limit in MiB in `task.toml`.
    storage_mb: Container disk limit in MiB in `task.toml`.
    overwrite: Whether to replace an existing output task directory.
    fetch_from_registry: Whether to fetch `run_tests.sh` and `/r2e_tests` layers
      from the OCI container registry when `test_assets` is not supplied.
    registry_timeout_sec: Per-request HTTP timeout for OCI registry calls.
  """

  org: str = DEFAULT_TASK_ORG
  verifier_timeout_sec: float = DEFAULT_VERIFIER_TIMEOUT_SEC
  agent_timeout_sec: float = DEFAULT_AGENT_TIMEOUT_SEC
  build_timeout_sec: float = DEFAULT_BUILD_TIMEOUT_SEC
  cpus: int = DEFAULT_CPUS
  memory_mb: int = DEFAULT_MEMORY_MB
  storage_mb: int = DEFAULT_STORAGE_MB
  overwrite: bool = False
  fetch_from_registry: bool = True
  registry_timeout_sec: float = 30.0


def _unwrap_value(value: Any) -> Any:
  """Recursively unwraps `.tolist()` arrays and UTF-8 `bytes` wrappers."""
  if isinstance(value, (bytes, bytearray)):
    return bytes(value).decode("utf-8")
  if hasattr(value, "tolist") and callable(value.tolist):
    converted = value.tolist()
    if converted is not value:
      return _unwrap_value(converted)
  if isinstance(value, Mapping):
    return {_unwrap_value(k): _unwrap_value(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_unwrap_value(item) for item in value]
  return value


def _coerce_value(value: Any) -> Any:
  """Converts numpy/bytes scalar wrappers into plain Python values."""
  unwrapped = _unwrap_value(value)
  while isinstance(unwrapped, list) and len(unwrapped) == 1:
    unwrapped = unwrapped[0]
  return unwrapped


def _row_str(row: Mapping[str, Any], *keys: str) -> str:
  """Returns the first non-empty stripped string among `keys` in `row`."""
  for key in keys:
    raw = row.get(key)
    if raw is None:
      continue
    coerced = _coerce_value(raw)
    if coerced is None or (
        isinstance(coerced, Sequence)
        and not isinstance(coerced, str)
        and not coerced
    ):
      continue
    text = str(coerced).strip()
    if text:
      return text
  return ""


def _as_json_object(raw: Any, field_name: str) -> dict[str, Any]:
  """Parses a dict or JSON-encoded dict field from an R2E-Gym row."""
  value = _coerce_value(raw)
  if isinstance(value, Mapping):
    return dict(value)
  if isinstance(value, str) and value.strip():
    parsed = json.loads(value)
    if isinstance(parsed, Mapping):
      return dict(parsed)
  raise ValueError(f"{field_name} must be a JSON object or mapping.")


def _as_str_list(raw: Any) -> list[str]:
  """Normalizes a list or JSON-encoded list field into `list[str]`."""
  value = _unwrap_value(raw)
  if value is None:
    return []
  if isinstance(value, str):
    stripped = value.strip()
    if not stripped:
      return []
    try:
      parsed = json.loads(stripped)
    except json.JSONDecodeError:
      return [value]
    if isinstance(parsed, Sequence) and not isinstance(parsed, str):
      return [
          "" if item is None else str(_unwrap_value(item)) for item in parsed
      ]
    return [value]
  if isinstance(value, Sequence):
    return ["" if item is None else str(_unwrap_value(item)) for item in value]
  return [str(value)]


def task_instance_id(row: Mapping[str, Any]) -> str:
  """Creates harbor task folder name using R2E-Gym repo_name and commit_hash."""
  explicit = _row_str(row, "instance_id")
  if explicit:
    raw_id = explicit
  else:
    repo_name = _row_str(row, "repo_name", "repo")
    commit_hash = _row_str(row, "commit_hash", "base_commit")
    if not repo_name or not commit_hash:
      raise ValueError(
          "R2E-Gym row must provide 'instance_id' or both 'repo_name' and"
          " 'commit_hash'."
      )
    raw_id = f"{repo_name.replace('/', '__')}__{commit_hash}"
  if ".." in raw_id:
    raise ValueError(f"Cannot derive valid Harbor task name from {raw_id!r}.")
  sanitized = _TASK_NAME_INVALID_RE.sub("_", raw_id).lstrip("._-")
  if not _HARBOR_TASK_NAME_RE.match(sanitized) or ".." in sanitized:
    raise ValueError(f"Cannot derive valid Harbor task name from {raw_id!r}.")
  return sanitized


def extract_instruction(problem_statement: str) -> str:
  """Unwraps `[ISSUE]...[/ISSUE]` tags like `DockerRuntime.get_task_instruction`.

  Args:
    problem_statement: Raw `problem_statement` string from an R2E-Gym row.

  Returns:
    Instruction markdown ending with a trailing newline (or empty string if
    blank).
  """
  match = _ISSUE_TAG_RE.search(problem_statement)
  body = (
      match.group(1).strip() if match is not None else problem_statement.strip()
  )
  return f"{body}\n" if body else ""


def _is_test_path(path: str) -> bool:
  """Matches `FileDiff.is_test_file` in `r2egym.commit_models.diff_classes`."""
  parts = path.split("/")
  return (
      path.endswith("_test.py")
      or path.startswith("test_")
      or parts[-1].startswith("test_")
      or any(part in _TEST_DIR_NAMES for part in parts)
  )


def _check_single_line(value: Any, field_name: str) -> str:
  """Returns `str(value)` after rejecting embedded newlines or NUL bytes."""
  text = str(value)
  if "\n" in text or "\r" in text or "\x00" in text:
    raise ValueError(f"Control character in diff field {field_name!r}.")
  return text


def _check_hunk_text(value: Any, field_name: str) -> str:
  r"""Validates hunk/section text, preserving optional CRLF trailing `\r`."""
  text = str(value)
  if "\n" in text or "\x00" in text or "\r" in text.removesuffix("\r"):
    raise ValueError(f"Control character in diff field {field_name!r}.")
  return text


def _validate_misc_lines(misc_line: Any) -> tuple[str, bool]:
  """Validates `header.misc_line` and flags symlink/gitlink modes to skip."""
  raw_text = str(misc_line)
  if "\x00" in raw_text:
    raise ValueError("Control character in diff field 'header.misc_line'.")
  mode_lines: list[str] = []
  skip_non_regular = False
  for line in raw_text.split("\n"):
    cleaned = line.removesuffix("\r")
    match = _GIT_MODE_LINE_RE.match(cleaned)
    if match is None:
      raise ValueError(
          f"Unsupported git mode header in header.misc_line: {misc_line!r}"
      )
    if _GIT_SKIPPED_MODE_RE.match(match.group(1)):
      skip_non_regular = True
    mode_lines.append(cleaned)
  return ("\n".join(mode_lines), skip_non_regular)


def _validate_repo_path(raw_path: str, field_name: str) -> str:
  """Validates a relative POSIX repository path inside a git diff."""
  text = _check_single_line(raw_path, field_name)
  if (
      not text
      or text.startswith("/")
      or "\\" in text
      or ".." in pathlib.PurePosixPath(text).parts
  ):
    raise ValueError(f"Unsafe repository path in {field_name}: {raw_path!r}")
  normalized = posixpath.normpath(text)
  if normalized in ("", ".") or ".." in pathlib.PurePosixPath(normalized).parts:
    raise ValueError(f"Unsafe repository path in {field_name}: {raw_path!r}")
  return normalized


def _resolve_diff_endpoints(
    file_diff: Mapping[str, Any],
) -> tuple[str | None, str | None, bool]:
  """Validates `minus_file`/`plus_file` paths and flags test-file renames."""
  minus_file = file_diff.get("minus_file")
  plus_file = file_diff.get("plus_file")
  if not (isinstance(minus_file, Mapping) and isinstance(plus_file, Mapping)):
    return None, None, False
  raw_minus = minus_file.get("path")
  raw_plus = plus_file.get("path")
  if not (raw_minus and raw_plus):
    return None, None, False

  minus_str = _check_single_line(
      str(raw_minus).removesuffix("\r"), "minus_file.path"
  )
  if minus_str == "/dev/null":
    minus_out = "/dev/null"
  else:
    minus_rel = _validate_repo_path(
        minus_str.removeprefix("a/"), "minus_file.path"
    )
    if _is_test_path(minus_rel):
      return None, None, True
    minus_out = f"a/{minus_rel}"

  plus_str = _check_single_line(
      str(raw_plus).removesuffix("\r"), "plus_file.path"
  )
  if plus_str == "/dev/null":
    plus_out = "/dev/null"
  else:
    plus_rel = _validate_repo_path(
        plus_str.removeprefix("b/"), "plus_file.path"
    )
    if _is_test_path(plus_rel):
      return None, None, True
    plus_out = f"b/{plus_rel}"

  return minus_out, plus_out, False


def extract_solution_diff(
    parsed_commit_content: str | Mapping[str, Any],
    *,
    only_python: bool = False,
) -> str:
  """Reconstructs the `solution.diff` from `parsed_commit_content`.

  Harbor applies `solution.diff` during `-a oracle` sanity checks to verify the
  converted task is solvable. It is never shown to the agent or used during
  `pytest` grading.
  Skips test files and rebuilds the standard git headers, turning each JSON
  line object back into a diff line.

  Args:
    parsed_commit_content: Dict or JSON string of R2E-Gym's `ParsedCommit`.
    only_python: If True, restrict the patch to `.py` files.

  Returns:
    Unified git diff string suitable for `git apply` in `/testbed`.
  """
  commit = _as_json_object(parsed_commit_content, "parsed_commit_content")
  chunks: list[str] = []
  for file_diff in commit.get("file_diffs", []):
    if not isinstance(file_diff, Mapping) or file_diff.get("is_binary_file"):
      continue
    header = file_diff.get("header") or {}
    file_info = header.get("file") or {}
    raw_path = file_info.get("path")
    if not raw_path:
      continue
    path = _validate_repo_path(
        str(raw_path).removesuffix("\r"), "header.file.path"
    )
    if _is_test_path(path):
      continue
    if only_python and not path.endswith(".py"):
      continue
    minus_out, plus_out, skip_test_endpoint = _resolve_diff_endpoints(file_diff)
    if skip_test_endpoint:
      continue

    lines = [f"diff --git a/{path} b/{path}\n"]
    misc_line = header.get("misc_line")
    if misc_line:
      validated_misc, skip_non_regular = _validate_misc_lines(misc_line)
      if skip_non_regular:
        continue
      lines.append(f"{validated_misc}\n")
    index_line = file_diff.get("index_line")
    if isinstance(index_line, Mapping):
      old_hash = _check_single_line(
          index_line.get("old_commit_hash", ""), "index_line.old_commit_hash"
      )
      new_hash = _check_single_line(
          index_line.get("new_commit_hash", ""), "index_line.new_commit_hash"
      )
      mode = _check_single_line(index_line.get("mode", ""), "index_line.mode")
      if old_hash or new_hash or mode:
        if not (_GIT_HASH_RE.match(old_hash) and _GIT_HASH_RE.match(new_hash)):
          raise ValueError(
              "Invalid git commit hash in index_line:"
              f" {old_hash!r}..{new_hash!r}"
          )
        if mode:
          if _GIT_SKIPPED_MODE_RE.match(mode):
            continue
          if not _GIT_REGULAR_MODE_RE.match(mode):
            raise ValueError(
                f"Unsupported git file mode in index_line: {mode!r}"
            )
        mode_suffix = f" {mode}" if mode else ""
        lines.append(f"index {old_hash}..{new_hash}{mode_suffix}\n")

    if minus_out and plus_out:
      lines.append(f"--- {minus_out}\n+++ {plus_out}\n")

    for hunk in file_diff.get("hunks", []):
      if not isinstance(hunk, Mapping):
        continue
      descriptor = hunk.get("descriptor") or {}
      old_range = descriptor.get("old_range") or {}
      new_range = descriptor.get("new_range") or {}
      old_str = _check_single_line(old_range.get("start", 0), "old_range.start")
      if old_range.get("length") is not None:
        old_len = _check_single_line(old_range["length"], "old_range.length")
        old_str += f",{old_len}"
      new_str = _check_single_line(new_range.get("start", 0), "new_range.start")
      if new_range.get("length") is not None:
        new_len = _check_single_line(new_range["length"], "new_range.length")
        new_str += f",{new_len}"
      section = _check_hunk_text(
          descriptor.get("section") or "", "descriptor.section"
      ).removesuffix("\r")
      section_suffix = f" {section}" if section else ""
      lines.append(f"@@ -{old_str} +{new_str} @@{section_suffix}\n")

      line_group = hunk.get("line_group") or {}
      for line in line_group.get("all_lines", []):
        if not isinstance(line, Mapping):
          continue
        line_type = line.get("type")
        content = _check_hunk_text(line.get("content", ""), "line.content")
        if line_type == "context":
          lines.append(f" {content}\n")
        elif line_type == "added":
          lines.append(f"+{content}\n")
        elif line_type == "deleted":
          lines.append(f"-{content}\n")
        elif line_type == "note":
          lines.append(f"\\ {content}\n")
    chunks.append("".join(lines))
  return "".join(chunks)


def _validate_oci_digest(digest: Any, label: str) -> str:
  """Validates an OCI `sha256:<64 hex>` digest before URL interpolation."""
  if not isinstance(digest, str) or not _OCI_SHA256_DIGEST_RE.fullmatch(digest):
    raise ValueError(f"Invalid OCI {label} digest: {digest!r}")
  return digest


def _validate_registry_host(host: str) -> str:
  """Validates an OCI registry `host[:port]` authority against SSRF/injection."""
  if not host or any(c in host for c in ("/", "?", "#", "@", "\\")):
    raise ValueError(f"Invalid registry host: {host!r}")
  parsed = _validate_https_url(f"https://{host}", "registry")
  if parsed.path or parsed.query or parsed.netloc != host:
    raise ValueError(f"Invalid registry host: {host!r}")
  return host


def _parse_image_reference(image: str) -> tuple[str, str, str]:
  """Splits `[registry/]repository[:tag][@sha256:...]` into `(host, repo, ref)`."""
  cleaned = image.strip()
  if not cleaned:
    raise ValueError("docker_image must be non-empty.")
  if any(c.isspace() or ord(c) < 32 for c in cleaned) or any(
      c in cleaned for c in ("?", "#", "\\")
  ):
    raise ValueError(f"Malformed docker_image reference: {image!r}")

  ref = "latest"
  is_digest_ref = False
  if "@" in cleaned:
    name_part, ref = cleaned.split("@", 1)
    is_digest_ref = True
    if "@" in ref:
      raise ValueError(f"Malformed docker_image reference: {image!r}")
    last_slash = name_part.rfind("/")
    colon_idx = name_part.rfind(":")
    if colon_idx > last_slash:
      name_part = name_part[:colon_idx]
  else:
    last_slash = cleaned.rfind("/")
    colon_idx = cleaned.rfind(":")
    if colon_idx > last_slash:
      name_part, ref = cleaned[:colon_idx], cleaned[colon_idx + 1 :]
    else:
      name_part = cleaned

  parts = name_part.split("/")
  if len(parts) == 1:
    host = "registry-1.docker.io"
    repository = f"library/{parts[0]}"
  elif "." in parts[0] or ":" in parts[0] or parts[0] == "localhost":
    raw_host = parts[0]
    host = "registry-1.docker.io" if raw_host in _DOCKER_HUB_HOSTS else raw_host
    repository = "/".join(parts[1:])
  else:
    host = "registry-1.docker.io"
    repository = name_part

  if not repository or not ref:
    raise ValueError(f"Malformed docker_image reference: {image!r}")
  _validate_registry_host(host)
  repo_segments = repository.split("/")
  if not all(_OCI_REPO_SEGMENT_RE.fullmatch(seg) for seg in repo_segments):
    raise ValueError(f"Invalid OCI repository in docker_image: {image!r}")
  if is_digest_ref:
    _validate_oci_digest(ref, "image reference")
  elif not _OCI_TAG_RE.fullmatch(ref):
    raise ValueError(f"Invalid OCI tag in docker_image: {image!r}")
  return host, repository, ref


def _is_public_ip(raw_ip: str) -> bool:
  """Returns True only if `raw_ip` is a globally routable public unicast IP."""
  addr = ipaddress.ip_address(raw_ip)
  if isinstance(addr, ipaddress.IPv6Address):
    if addr.ipv4_mapped is not None:
      addr = addr.ipv4_mapped
    elif addr in _NAT64_WELL_KNOWN_PREFIX:
      addr = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
  return addr.is_global and not addr.is_multicast


def _resolve_public_addresses(
    hostname: str, port: int, label: str
) -> list[tuple[int, int, int, str, tuple[Any, ...]]]:
  """Resolves `hostname:port` and validates that every returned IP is public."""
  host = hostname.rstrip(".").lower()
  if (
      not host
      or any(c.isspace() or ord(c) < 32 for c in host)
      or host in ("localhost", "metadata", "metadata.google.internal")
      or host.endswith((".localhost", ".local", ".internal"))
  ):
    raise ValueError(f"Unsafe {label} host: {hostname!r}")
  try:
    addr = ipaddress.ip_address(host)
  except ValueError:
    addr = None
  if addr is not None:
    if not _is_public_ip(host):
      raise ValueError(f"Non-public {label} IP address: {hostname!r}")
    family = (
        socket.AF_INET6
        if isinstance(addr, ipaddress.IPv6Address)
        else socket.AF_INET
    )
    sockaddr = (host, port, 0, 0) if family == socket.AF_INET6 else (host, port)
    return [(family, socket.SOCK_STREAM, 0, "", sockaddr)]
  try:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
  except OSError as err:
    raise ValueError(
        f"Failed to resolve {label} host {hostname!r}: {err}"
    ) from err
  if not infos:
    raise ValueError(f"No DNS records returned for {label} host {hostname!r}")
  for info in infos:
    sockaddr = info[4]
    if not sockaddr:
      raise ValueError(
          f"Malformed DNS sockaddr for {label} host {hostname!r}: {info!r}"
      )
    resolved_ip = str(sockaddr[0]).split("%", 1)[0]
    if not _is_public_ip(resolved_ip):
      raise ValueError(
          f"Unsafe {label} host {hostname!r} resolves to non-public IP"
          f" {resolved_ip!r}"
      )
  return infos


def _validate_public_host(
    hostname: str, label: str, port: int = 443
) -> None:
  """Rejects loopback, private, link-local, metadata, and internal hosts."""
  _resolve_public_addresses(hostname, port, label)


def _validate_https_url(url: str, label: str) -> urllib.parse.SplitResult:
  """Validates that `url` is a public `https://` URL with no userinfo."""
  if any(c.isspace() or ord(c) < 32 for c in url):
    raise ValueError(f"Invalid {label} URL: {url!r}")
  parsed = urllib.parse.urlsplit(url)
  if parsed.scheme.lower() != "https" or not parsed.hostname:
    raise ValueError(f"Unsafe {label} URL (must be https://): {url!r}")
  if (
      parsed.username is not None
      or parsed.password is not None
      or parsed.fragment
  ):
    raise ValueError(f"Unsafe {label} URL authority/fragment: {url!r}")
  port = parsed.port
  if port is not None and not 1 <= port <= 65535:
    raise ValueError(f"Invalid {label} URL port: {url!r}")
  _validate_public_host(parsed.hostname, label, port=port or 443)
  return parsed


class _SafeHTTPSConnection(http.client.HTTPSConnection):
  """HTTPSConnection that resolves DNS once and connects to a validated IP."""

  def connect(self) -> None:
    if self._tunnel_host:
      raise ValueError("HTTP CONNECT proxy tunneling is not permitted.")
    infos = _resolve_public_addresses(self.host, self.port, "HTTPS target")
    last_err: OSError | None = None
    sock: socket.socket | None = None
    for af, socktype, proto, _, sockaddr in infos:
      candidate: socket.socket | None = None
      try:
        candidate = socket.socket(af, socktype, proto)
        if self.timeout is None or isinstance(self.timeout, (int, float)):
          candidate.settimeout(self.timeout)
        if self.source_address:
          candidate.bind(self.source_address)
        candidate.connect(sockaddr)
        sock = candidate
        break
      except OSError as err:
        if candidate is not None:
          candidate.close()
        last_err = err
    if sock is None:
      raise last_err or OSError(f"Could not connect to {self.host}:{self.port}")
    try:
      self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
    except Exception:
      sock.close()
      raise


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
  """HTTPSHandler that routes requests through `_SafeHTTPSConnection`."""

  def https_open(self, req: urllib.request.Request):
    return self.do_open(_SafeHTTPSConnection, req, context=self._context)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Validates redirect targets and strips Authorization cross-origin."""

  def http_error_302(self, req, fp, code, msg, headers):
    raw_location = headers.get("location") or headers.get("uri")
    if raw_location is not None:
      scheme = urllib.parse.urlsplit(raw_location.strip()).scheme.lower()
      if scheme not in ("https", ""):
        fp.close()
        raise ValueError(f"Unsafe redirect URL scheme: {raw_location!r}")
    return super().http_error_302(req, fp, code, msg, headers)

  http_error_301 = http_error_303 = http_error_307 = http_error_308 = (
      http_error_302
  )

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    resolved_url = urllib.parse.urljoin(req.full_url, newurl)
    try:
      new_parsed = _validate_https_url(resolved_url, "redirect")
    except ValueError:
      fp.close()
      raise
    old_parsed = urllib.parse.urlsplit(req.full_url)
    redirected = super().redirect_request(
        req, fp, code, msg, headers, resolved_url
    )
    if redirected is None:
      return None
    old_origin = (
        old_parsed.scheme.lower(),
        (old_parsed.hostname or "").rstrip(".").lower(),
        old_parsed.port or 443,
    )
    new_origin = (
        new_parsed.scheme.lower(),
        (new_parsed.hostname or "").rstrip(".").lower(),
        new_parsed.port or 443,
    )
    if old_origin != new_origin:
      for hdr in list(redirected.headers):
        if hdr.lower() == "authorization":
          del redirected.headers[hdr]
      for hdr in list(redirected.unredirected_hdrs):
        if hdr.lower() == "authorization":
          del redirected.unredirected_hdrs[hdr]
    return redirected


def _build_safe_opener() -> urllib.request.OpenerDirector:
  """Builds an HTTPS-only opener (no proxy/file/http/ftp/data) with pinning."""
  opener = urllib.request.OpenerDirector()
  for handler in (
      urllib.request.ProxyHandler({}),
      urllib.request.UnknownHandler(),
      _SafeHTTPSHandler(),
      urllib.request.HTTPDefaultErrorHandler(),
      _SafeRedirectHandler(),
      urllib.request.HTTPErrorProcessor(),
  ):
    opener.add_handler(handler)
  return opener


_SAFE_OPENER = _build_safe_opener()


def _read_bounded(stream: Any, max_bytes: int, label: str) -> bytes:
  """Reads at most `max_bytes` from `stream` in chunks, raising if exceeded."""
  chunks: list[bytes] = []
  total = 0
  while True:
    to_read = min(_READ_CHUNK_BYTES, max_bytes - total + 1)
    chunk = stream.read(to_read)
    if not chunk:
      break
    total += len(chunk)
    if total > max_bytes:
      raise ValueError(
          f"{label} exceeded maximum size of {max_bytes} bytes."
      )
    chunks.append(chunk)
  return b"".join(chunks)


class _BoundedReader:
  """Binary stream wrapper that aborts once total bytes read exceed a cap."""

  def __init__(self, stream: Any, max_bytes: int, label: str) -> None:
    self._stream = stream
    self._max_bytes = max_bytes
    self._label = label
    self._total = 0

  def read(self, size: int = -1) -> bytes:
    remaining = self._max_bytes - self._total
    to_read = remaining + 1 if size < 0 else min(size, remaining + 1)
    chunk = self._stream.read(to_read)
    self._total += len(chunk)
    if self._total > self._max_bytes:
      raise ValueError(
          f"{self._label} exceeded maximum size of {self._max_bytes} bytes."
      )
    return chunk


def _fetch_bearer_token(www_authenticate: str, timeout_sec: float) -> str:
  """Exchanges an OCI `WWW-Authenticate: Bearer ...` header for a pull token."""
  params = dict(_WWW_AUTH_PARAM_RE.findall(www_authenticate))
  realm = params.pop("realm", "")
  if not realm:
    raise ValueError(
        f"Unsupported registry WWW-Authenticate challenge: {www_authenticate!r}"
    )
  parsed_realm = _validate_https_url(realm, "registry auth realm")
  merged_params = [
      *urllib.parse.parse_qsl(parsed_realm.query, keep_blank_values=True),
      *params.items(),
  ]
  token_url = urllib.parse.urlunsplit((
      "https",
      parsed_realm.netloc,
      parsed_realm.path,
      urllib.parse.urlencode(merged_params),
      "",
  ))
  req = urllib.request.Request(token_url, headers={"User-Agent": "harbor-env"})
  with _SAFE_OPENER.open(req, timeout=timeout_sec) as resp:
    token_bytes = _read_bounded(
        resp, _MAX_OCI_METADATA_BYTES, "OCI bearer token response"
    )
    payload = json.loads(token_bytes.decode("utf-8"))
  token = payload.get("token") or payload.get("access_token")
  if not token:
    raise ValueError(f"Registry auth response missing token from {realm!r}")
  return str(token)


class _RegistryClient:
  """Minimal stdlib OCI v2 pull client for reading small layer tarballs."""

  def __init__(self, host: str, repository: str, timeout_sec: float) -> None:
    """Initializes the instance."""
    self._host = host
    self._repository = repository
    self._timeout_sec = timeout_sec
    self._token: str | None = None

  def get_bytes(
      self,
      path: str,
      accept: str,
      *,
      max_bytes: int | None = None,
  ) -> bytes:
    """Fetches `https://<host>/v2/<repository>/<path>` with bearer auth."""
    limit = _MAX_OCI_METADATA_BYTES if max_bytes is None else max_bytes
    url = f"https://{self._host}/v2/{self._repository}/{path}"
    for attempt in range(2):
      headers = {"Accept": accept, "User-Agent": "harbor-env"}
      if self._token is not None:
        headers["Authorization"] = f"Bearer {self._token}"
      req = urllib.request.Request(url, headers=headers)
      try:
        with _SAFE_OPENER.open(req, timeout=self._timeout_sec) as resp:
          return _read_bounded(resp, limit, f"OCI response for {path}")
      except urllib.error.HTTPError as err:
        auth_header = err.headers.get("WWW-Authenticate", "")
        if (
            err.code == 401
            and attempt == 0
            and auth_header.lower().startswith("bearer ")
        ):
          err.close()
          self._token = _fetch_bearer_token(auth_header, self._timeout_sec)
          continue
        raise
    raise RuntimeError(f"Unreachable retry exhaustion fetching {url}")


def _has_unsafe_path_chars(path: str) -> bool:
  """Returns True if `path` contains backslashes or NUL/newline control chars."""
  return "\\" in path or "\x00" in path or "\n" in path or "\r" in path


def _parse_r2e_prefix_and_rel(member_name: str) -> tuple[str, str] | None:
  """Returns `(prefix, rel_path)` inside `r2e_tests/`, or None if outside."""
  normalized = posixpath.normpath(member_name.lstrip("/"))
  if normalized in (
      "",
      ".",
      "r2e_tests",
      "root/r2e_tests",
      "testbed/r2e_tests",
  ):
    return None
  for prefix in _R2E_TESTS_PREFIXES:
    if normalized.startswith(prefix):
      if _has_unsafe_path_chars(member_name):
        raise ValueError(f"Unsafe tar path in r2e_tests layer: {member_name!r}")
      rel = normalized.removeprefix(prefix)
      parts = pathlib.PurePosixPath(rel).parts
      if not parts or ".." in parts:
        raise ValueError(f"Unsafe tar path in r2e_tests layer: {member_name!r}")
      return prefix, rel
  return None


def _apply_layer_whiteouts(
    run_tests_sh_by_path: dict[str, str],
    r2e_tests_by_prefix: dict[str, dict[str, bytes]],
    whiteout_norm_paths: Sequence[str],
) -> None:
  """Applies OCI `.wh.<name>` and `.wh..wh..opq` markers to prior-layer state."""
  for norm_name in whiteout_norm_paths:
    parts = pathlib.PurePosixPath(norm_name).parts
    if not parts:
      continue
    basename = parts[-1]
    parent_parts = parts[:-1]
    if any(part.startswith(_OCI_WHITEOUT_PREFIX) for part in parent_parts):
      continue
    parent = "/".join(parent_parts)

    if basename == _OCI_OPAQUE_WHITEOUT:
      if not parent:
        run_tests_sh_by_path.clear()
        r2e_tests_by_prefix.clear()
        continue
      dir_prefix = f"{parent}/"
      for path in list(run_tests_sh_by_path):
        if path.startswith(dir_prefix):
          del run_tests_sh_by_path[path]
      for r2e_prefix, files in list(r2e_tests_by_prefix.items()):
        if r2e_prefix == dir_prefix or r2e_prefix.startswith(dir_prefix):
          files.clear()
        elif dir_prefix.startswith(r2e_prefix):
          sub_prefix = dir_prefix.removeprefix(r2e_prefix)
          for rel in list(files):
            if rel.startswith(sub_prefix):
              del files[rel]
      continue

    if not basename.startswith(_OCI_WHITEOUT_PREFIX) or basename.startswith(
        ".wh..wh."
    ):
      continue
    target_name = basename.removeprefix(_OCI_WHITEOUT_PREFIX)
    if not target_name or target_name in (".", ".."):
      continue
    target = f"{parent}/{target_name}" if parent else target_name
    target_dir_prefix = f"{target}/"

    for path in list(run_tests_sh_by_path):
      if path == target or path.startswith(target_dir_prefix):
        del run_tests_sh_by_path[path]
    for r2e_prefix, files in list(r2e_tests_by_prefix.items()):
      if r2e_prefix == target_dir_prefix or r2e_prefix.startswith(
          target_dir_prefix
      ):
        files.clear()
      elif target.startswith(r2e_prefix):
        target_rel = target.removeprefix(r2e_prefix)
        target_rel_prefix = f"{target_rel}/"
        for rel in list(files):
          if rel == target_rel or rel.startswith(target_rel_prefix):
            del files[rel]


def _verify_oci_digest(data: bytes, expected_digest: str, label: str) -> None:
  """Verifies that `data` matches `expected_digest` (`sha256:<64 hex>`)."""
  expected = _validate_oci_digest(expected_digest, label)
  actual = f"sha256:{hashlib.sha256(data).hexdigest()}"
  if not hmac.compare_digest(actual, expected):
    raise ValueError(
        f"OCI {label} digest mismatch: expected {expected}, got {actual}"
    )


def _select_manifest(
    client: _RegistryClient, manifest_or_index: Mapping[str, Any]
) -> Mapping[str, Any]:
  """Resolves a multi-arch manifest index to `linux/amd64` when needed."""
  if "layers" in manifest_or_index:
    return manifest_or_index
  manifests = manifest_or_index.get("manifests") or []
  for entry in manifests:
    platform = entry.get("platform") or {}
    if (
        platform.get("os") == "linux"
        and platform.get("architecture") == "amd64"
    ):
      digest = _validate_oci_digest(entry.get("digest"), "manifest index entry")
      raw = client.get_bytes(f"manifests/{digest}", _MANIFEST_ACCEPT)
      _verify_oci_digest(raw, digest, "platform manifest")
      resolved = json.loads(raw.decode("utf-8"))
      if isinstance(resolved, Mapping):
        return resolved
  if manifests:
    digest = _validate_oci_digest(
        manifests[0].get("digest"), "manifest index entry"
    )
    raw = client.get_bytes(f"manifests/{digest}", _MANIFEST_ACCEPT)
    _verify_oci_digest(raw, digest, "platform manifest")
    resolved = json.loads(raw.decode("utf-8"))
    if isinstance(resolved, Mapping):
      return resolved
  raise ValueError("OCI manifest contains neither 'layers' nor 'manifests'.")


def fetch_oci_test_assets(
    docker_image: str, *, timeout_sec: float = 30.0
) -> R2ETestAssets:
  """Extracts `run_tests.sh` and `r2e_tests/` from an R2E-Gym OCI image.

  Inspects the image's OCI config `history` to download only the tiny layers
  that copy `run_tests.sh` and `r2e_tests/`, avoiding pulling multi-hundred-MB
  base/repository layers or requiring a local Docker daemon.

  Args:
    docker_image: Image reference from `row['docker_image']`.
    timeout_sec: Per-request HTTP timeout in seconds.

  Returns:
    Extracted `R2ETestAssets`.

  Raises:
    ValueError: If `run_tests.sh` or `r2e_tests/` cannot be found in the image.
  """
  host, repository, ref = _parse_image_reference(docker_image)
  client = _RegistryClient(host, repository, timeout_sec)
  manifest_bytes = client.get_bytes(f"manifests/{ref}", _MANIFEST_ACCEPT)
  if ref.startswith("sha256:"):
    _verify_oci_digest(manifest_bytes, ref, "manifest")
  raw_manifest = json.loads(manifest_bytes.decode("utf-8"))
  manifest = _select_manifest(client, raw_manifest)
  layers = manifest.get("layers") or []
  config_digest = (manifest.get("config") or {}).get("digest")
  if not config_digest:
    raise ValueError(f"OCI manifest for {docker_image!r} has no config digest.")
  config_digest = _validate_oci_digest(config_digest, "config")

  config_bytes = client.get_bytes(f"blobs/{config_digest}", "application/json")
  _verify_oci_digest(config_bytes, config_digest, "config")
  config = json.loads(config_bytes.decode("utf-8"))
  non_empty_history = [
      entry
      for entry in config.get("history", [])
      if isinstance(entry, Mapping) and not entry.get("empty_layer", False)
  ]

  candidate_indices: list[int] = []
  if len(non_empty_history) == len(layers):
    for idx, entry in enumerate(non_empty_history):
      created_by = str(entry.get("created_by") or "")
      if "run_tests.sh" in created_by or "r2e_tests" in created_by:
        candidate_indices.append(idx)

  if not candidate_indices:
    candidate_indices = [
        idx
        for idx, layer in enumerate(layers)
        if int(layer.get("size") or 0) <= _MAX_FALLBACK_LAYER_BYTES
    ]

  run_tests_sh_by_path: dict[str, str] = {}
  r2e_tests_by_prefix: dict[str, dict[str, bytes]] = {}
  total_extracted_bytes = 0

  for idx in candidate_indices:
    layer = layers[idx]
    media_type = str(layer.get("mediaType") or "")
    layer_digest = _validate_oci_digest(layer.get("digest"), "layer")
    declared_size = int(layer.get("size") or 0)
    if declared_size > _MAX_OCI_LAYER_BYTES:
      raise ValueError(
          f"OCI layer {layer_digest} declared size {declared_size} exceeds"
          f" maximum {_MAX_OCI_LAYER_BYTES} bytes."
      )
    blob = client.get_bytes(
        f"blobs/{layer_digest}",
        "application/octet-stream",
        max_bytes=_MAX_OCI_LAYER_BYTES,
    )
    _verify_oci_digest(blob, layer_digest, "layer")
    raw_bio = io.BytesIO(blob)
    is_gzip = "gzip" in media_type or blob[:2] == b"\x1f\x8b"
    stream_ctx = (
        gzip.GzipFile(fileobj=raw_bio, mode="rb")
        if is_gzip
        else contextlib.nullcontext(raw_bio)
    )
    layer_whiteouts: list[str] = []
    layer_run_tests_sh: dict[str, str] = {}
    layer_r2e_by_prefix: dict[str, dict[str, bytes]] = {}
    with stream_ctx as raw_stream:
      bounded_stream = _BoundedReader(
          raw_stream,
          _MAX_OCI_UNCOMPRESSED_LAYER_BYTES,
          f"OCI layer {layer_digest} stream",
      )
      with tarfile.open(fileobj=bounded_stream, mode="r|") as archive:
        for member in archive:
          if not member.isfile():
            continue
          norm_name = posixpath.normpath(member.name.lstrip("/"))
          norm_parts = pathlib.PurePosixPath(norm_name).parts
          if any(part.startswith(_OCI_WHITEOUT_PREFIX) for part in norm_parts):
            _parse_r2e_prefix_and_rel(member.name)
            layer_whiteouts.append(norm_name)
            continue
          if norm_name in _RUN_TESTS_SH_PATHS:
            extracted = archive.extractfile(member)
            if extracted is not None:
              remaining = _MAX_OCI_EXTRACTED_BYTES - total_extracted_bytes
              data = _read_bounded(
                  extracted, remaining, "extracted OCI test assets"
              )
              total_extracted_bytes += len(data)
              layer_run_tests_sh[norm_name] = data.decode("utf-8")
            continue
          r2e_match = _parse_r2e_prefix_and_rel(member.name)
          if r2e_match is not None:
            prefix, rel_test_path = r2e_match
            extracted = archive.extractfile(member)
            if extracted is not None:
              remaining = _MAX_OCI_EXTRACTED_BYTES - total_extracted_bytes
              data = _read_bounded(
                  extracted, remaining, "extracted OCI test assets"
              )
              total_extracted_bytes += len(data)
              layer_r2e_by_prefix.setdefault(prefix, {})[rel_test_path] = data

    if layer_whiteouts:
      _apply_layer_whiteouts(
          run_tests_sh_by_path, r2e_tests_by_prefix, layer_whiteouts
      )
    for path, script in layer_run_tests_sh.items():
      run_tests_sh_by_path.pop(path, None)
      run_tests_sh_by_path[path] = script
    for prefix, files in layer_r2e_by_prefix.items():
      r2e_tests_by_prefix.setdefault(prefix, {}).update(files)

  run_tests_sh = next(reversed(run_tests_sh_by_path.values()), None)
  r2e_tests_files: dict[str, bytes] = {}
  for files in r2e_tests_by_prefix.values():
    r2e_tests_files.update(files)

  if run_tests_sh is None:
    raise ValueError(f"No run_tests.sh found in OCI image {docker_image!r}.")
  if not r2e_tests_files:
    raise ValueError(
        f"No /r2e_tests files found in OCI image {docker_image!r}."
    )
  if not run_tests_sh.endswith("\n"):
    run_tests_sh += "\n"
  return R2ETestAssets(
      run_tests_sh=run_tests_sh,
      r2e_tests_files=r2e_tests_files,
  )


def extract_row_test_assets(row: Mapping[str, Any]) -> R2ETestAssets:
  """Reconstructs `R2ETestAssets` from an explicit `execution_result_content`.

  Standard R2E-Gym dataset splits omit `run_tests.sh` and auxiliary test
  helpers (such as `r2e_tests/helper.py` in `pillow`) from
  `execution_result_content`, so production conversions should extract
  `R2ETestAssets` from the task's OCI image. This helper supports offline
  fixtures and custom rows that explicitly embed `run_tests_sh` alongside
  `test_file_names` and `test_file_codes`, failing loudly when `run_tests_sh`
  is absent rather than synthesizing an incomplete runner command.

  Args:
    row: R2E-Gym dataset row mapping.

  Returns:
    Reconstructed `R2ETestAssets`.

  Raises:
    ValueError: If `execution_result_content` lacks valid test files or an
      explicit `run_tests_sh` command.
  """
  exec_result = _as_json_object(
      row.get("execution_result_content"), "execution_result_content"
  )
  names = _as_str_list(exec_result.get("test_file_names"))
  codes = _as_str_list(exec_result.get("test_file_codes"))
  if not names or len(names) != len(codes):
    raise ValueError(
        "execution_result_content must contain matching non-empty"
        " 'test_file_names' and 'test_file_codes'."
    )
  files: dict[str, bytes] = {"__init__.py": b""}
  for name, code in zip(names, codes, strict=True):
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or "\n" in name
        or "\r" in name
    ):
      raise ValueError(f"Unsafe test_file_name in row: {name!r}")
    raw_stripped = name.lstrip("/")
    if not raw_stripped or ".." in pathlib.PurePosixPath(raw_stripped).parts:
      raise ValueError(f"Unsafe test_file_name in row: {name!r}")
    rel = posixpath.normpath(raw_stripped)
    if rel.startswith("r2e_tests/"):
      rel = rel.removeprefix("r2e_tests/")
    if rel in ("", ".", "r2e_tests") or (
        ".." in pathlib.PurePosixPath(rel).parts
    ):
      raise ValueError(f"Unsafe test_file_name in row: {name!r}")
    text = code if code.endswith("\n") else f"{code}\n"
    files[rel] = text.encode("utf-8")

  explicit_run_sh = _coerce_value(exec_result.get("run_tests_sh"))
  if explicit_run_sh is None or (
      isinstance(explicit_run_sh, Sequence)
      and not isinstance(explicit_run_sh, str)
      and not explicit_run_sh
  ):
    explicit_run_str = ""
  else:
    explicit_run_str = str(explicit_run_sh)
  if not explicit_run_str.strip():
    raise ValueError(
        "execution_result_content has no 'run_tests_sh'; extract '/r2e_tests'"
        " and 'run_tests.sh' from the task OCI image instead."
    )
  run_tests_sh = (
      explicit_run_str
      if explicit_run_str.endswith("\n")
      else f"{explicit_run_str}\n"
  )
  return R2ETestAssets(run_tests_sh=run_tests_sh, r2e_tests_files=files)


def render_dockerfile(docker_image: str) -> str:
  """Renders `environment/Dockerfile` stripping `/r2e_tests` & future git refs."""
  if not docker_image.strip() or any(c in docker_image for c in ("\n", "\r")):
    raise ValueError(f"Invalid docker_image: {docker_image!r}")
  return "\n".join([
      f"FROM {docker_image.strip()}",
      "",
      "ENTRYPOINT []",
      f"WORKDIR {DEFAULT_WORKDIR}",
      (
          'ENV PATH="/root/.venv/bin:/testbed/.venv/bin:'
          '/root/.local/bin:/root/.cargo/bin:${PATH}"'
      ),
      "",
      "# 1. Match DockerRuntime.setup_env venv symlinks, chardet, & cleanup.",
      "# 2. Remove /r2e_tests, run_tests.sh and metadata files from the image.",
      "# 3. Prune git refs/commits beyond HEAD while keeping ancestor tags.",
      "RUN mkdir -p /root/.local/bin /logs/verifier \\",
      "    && if [ -d /testbed/.venv ]; then \\",
      "         ln -sfn /testbed/.venv /root/.venv && \\",
      (
          "         ln -sfn /testbed/.venv/bin/python"
          " /root/.local/bin/python && \\"
      ),
      (
          "         ln -sfn /testbed/.venv/bin/python"
          " /root/.local/bin/python3 && \\"
      ),
      "         find /testbed/.venv/bin -type f -executable \\",
      "           -exec ln -sfn {} /root/.local/bin/ \\; && \\",
      '         (/testbed/.venv/bin/python -c "import chardet" 2>/dev/null \\',
      (
          "           || uv pip install --python /testbed/.venv/bin/python"
          " chardet \\"
      ),
      (
          "           || /testbed/.venv/bin/python -m pip install"
          " --no-cache-dir chardet); \\"
      ),
      "       fi \\",
      "    && (find /testbed -name '*.pyc' -delete 2>/dev/null || true) \\",
      (
          "    && (find /testbed -name '__pycache__'"
          " -exec rm -rf {} + 2>/dev/null || true) \\"
      ),
      "    && rm -rf \\",
      "         /r2e_tests /root/r2e_tests /testbed/r2e_tests \\",
      "         /run_tests.sh /root/run_tests.sh /testbed/run_tests.sh \\",
      (
          "         /syn_issue.json /root/syn_issue.json"
          " /testbed/syn_issue.json \\"
      ),
      "         /expected_test_output.json /root/expected_test_output.json \\",
      "         /testbed/expected_test_output.json \\",
      "         /execution_result.json /root/execution_result.json \\",
      "         /testbed/execution_result.json \\",
      "         /parsed_commit.json /root/parsed_commit.json \\",
      "         /testbed/parsed_commit.json \\",
      "         /modified_files.json /root/modified_files.json \\",
      "         /testbed/modified_files.json \\",
      "         /modified_entities.json /root/modified_entities.json \\",
      "         /testbed/modified_entities.json \\",
      "    && if [ -d /testbed/.git ]; then \\",
      "         git -C /testbed checkout --detach HEAD && \\",
      "         git -C /testbed for-each-ref --format='%(refname)' \\",
      "           refs/heads refs/remotes | \\",
      "           while IFS= read -r ref; do \\",
      '             [ -n "$ref" ] && git -C /testbed update-ref -d "$ref"; \\',
      "           done && \\",
      "         git -C /testbed for-each-ref --format='%(refname)' \\",
      "           refs/tags | \\",
      "           while IFS= read -r ref; do \\",
      '             if [ -n "$ref" ] && ! git -C /testbed merge-base \\',
      (
          '                 --is-ancestor "${ref}^{commit}" HEAD'
          " 2>/dev/null; then \\"
      ),
      '               git -C /testbed update-ref -d "$ref"; \\',
      "             fi; \\",
      "           done && \\",
      "         git -C /testbed checkout -B main && \\",
      "         git -C /testbed reflog expire --expire=now --all && \\",
      "         git -C /testbed gc --prune=now --quiet; \\",
      "       fi",
      "",
  ])


def render_solve_sh() -> str:
  """Renders `solution/solve.sh` applying `solution.diff` in `/testbed`."""
  return "\n".join([
      "#!/bin/bash",
      "set -euo pipefail",
      "",
      'SOLUTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
      f'TESTBED_DIR="${{HARBOR_TESTBED:-{DEFAULT_WORKDIR}}}"',
      'cd "$TESTBED_DIR"',
      "",
      'if [ ! -s "$SOLUTION_DIR/solution.diff" ]; then',
      "  exit 0",
      "fi",
      "",
      'if git apply --check "$SOLUTION_DIR/solution.diff" 2>/dev/null; then',
      '  git apply "$SOLUTION_DIR/solution.diff"',
      (
          "elif git apply --check --whitespace=fix"
          ' "$SOLUTION_DIR/solution.diff" 2>/dev/null; then'
      ),
      '  git apply --whitespace=fix "$SOLUTION_DIR/solution.diff"',
      "else",
      '  patch --batch --fuzz=5 -p1 -i "$SOLUTION_DIR/solution.diff"',
      "fi",
      "",
  ])


def render_test_sh(verifier_timeout_sec: float) -> str:
  """Renders `tests/test.sh` staging `r2e_tests` and calling `/tests/score.py`."""
  timeout_int = max(1, int(verifier_timeout_sec))
  inner_timeout_int = max(1, timeout_int - _VERIFIER_TIMEOUT_HEADROOM_SEC)
  docker_path = (
      "/root/.venv/bin:/testbed/.venv/bin:/root/.local/bin:/root/.cargo/bin:"
      "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
  )
  return "\n".join([
      "#!/bin/bash",
      "set -uo pipefail",
      "",
      'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
      'if [ -f "/tests/score.py" ]; then',
      '  TESTS_DIR="/tests"',
      '  SCORE_PY="/tests/score.py"',
      "else",
      '  TESTS_DIR="$SCRIPT_DIR"',
      '  SCORE_PY="$SCRIPT_DIR/score.py"',
      "fi",
      "",
      f'TESTBED_DIR="${{HARBOR_TESTBED:-{DEFAULT_WORKDIR}}}"',
      'ALT_ROOT="${R2E_ALT_ROOT:-/root}"',
      'VERIFIER_DIR="${HARBOR_VERIFIER_DIR:-/logs/verifier}"',
      'mkdir -p "$VERIFIER_DIR" "$ALT_ROOT"',
      "",
      f'export PATH="{docker_path}"',
      "",
      "# Restore clean r2e_tests from /tests (like DockerRuntime.setup_env).",
      'rm -rf "$ALT_ROOT/r2e_tests" "$TESTBED_DIR/r2e_tests"',
      'cp -r "$TESTS_DIR/r2e_tests" "$ALT_ROOT/r2e_tests"',
      "find \"$ALT_ROOT/r2e_tests\" -name '*.pyc' -delete 2>/dev/null || true",
      (
          "find \"$ALT_ROOT/r2e_tests\" -name '__pycache__'"
          " -exec rm -rf {} + 2>/dev/null || true"
      ),
      'ln -s "$ALT_ROOT/r2e_tests" "$TESTBED_DIR/r2e_tests"',
      "",
      'cd "$TESTBED_DIR"',
      'TEST_LOG="$(mktemp)"',
      (
          'trap \'rm -f "$TEST_LOG";'
          ' rm -rf "$TESTBED_DIR/r2e_tests" "$ALT_ROOT/r2e_tests"\' EXIT'
      ),
      "",
      (
          f"timeout -k {_VERIFIER_KILL_AFTER_SEC} {inner_timeout_int}"
          ' bash "$TESTS_DIR/run_tests.sh" > "$TEST_LOG" 2>&1'
      ),
      "run_exit_code=$?",
      'cat "$TEST_LOG"',
      "",
      (
          "# Match DockerRuntime.run: timeout (124/137) discards partial"
          " test output."
      ),
      'if [ "$run_exit_code" -eq 124 ] || [ "$run_exit_code" -eq 137 ]; then',
      (
          '  printf "The command took too long to execute'
          f' (>{inner_timeout_int}s)\\n" > "$TEST_LOG"'
      ),
      "fi",
      "",
      'PYTHON_BIN=""',
      (
          'for candidate in "${HARBOR_PYTHON_BIN:-}" python3'
          " /testbed/.venv/bin/python python; do"
      ),
      (
          '  if [ -n "$candidate" ] &&'
          ' command -v "$candidate" >/dev/null 2>&1; then'
      ),
      '    PYTHON_BIN="$candidate"',
      "    break",
      "  fi",
      "done",
      'if [ -z "$PYTHON_BIN" ]; then',
      '  echo "No Python interpreter found for score.py" >&2',
      '  echo 0 > "$VERIFIER_DIR/reward.txt"',
      "  exit 1",
      "fi",
      "",
      (
          '"$PYTHON_BIN" "$SCORE_PY" "$TEST_LOG"'
          ' "$TESTS_DIR/expected_output.json" "$VERIFIER_DIR/reward.txt"'
      ),
      "",
  ])


def _build_task_toml(
    row: Mapping[str, Any],
    *,
    instance_id: str,
    docker_image: str,
    parsed_commit: Mapping[str, Any] | None,
    options: ConversionOptions,
) -> str:
  """Builds and validates `task.toml` using Harbor's `TaskConfig` model."""
  repo_name = _row_str(row, "repo_name", "repo")
  commit_hash = _row_str(row, "commit_hash", "base_commit")
  base_commit = _row_str(row, "base_commit")
  if not base_commit and parsed_commit is not None:
    base_commit = str(parsed_commit.get("old_commit_hash") or "").strip()

  metadata: dict[str, Any] = {
      "source_dataset": "r2e-gym",
      "instance_id": instance_id,
      "repo_name": repo_name,
      "commit_hash": commit_hash,
      "source_docker_image": docker_image,
  }
  if base_commit:
    metadata["base_commit"] = base_commit

  cfg = task_config.TaskConfig(
      schema_version=SCHEMA_VERSION,
      task=task_config.PackageInfo(
          name=f"{options.org}/{instance_id}",
          version=DEFAULT_TASK_VERSION,
          description=(
              f"R2E-Gym debugging task ({repo_name} @ {commit_hash[:12]})."
          ),
          authors=[task_config.Author(name="R2E-Gym")],
          keywords=["r2e-gym", "swe", "debugging"],
      ),
      metadata=metadata,
      verifier=task_config.VerifierConfig(
          timeout_sec=options.verifier_timeout_sec,
      ),
      agent=task_config.AgentConfig(
          timeout_sec=options.agent_timeout_sec,
      ),
      environment=task_config.EnvironmentConfig(
          build_timeout_sec=options.build_timeout_sec,
          os=task_config.TaskOS.LINUX,
          workdir=DEFAULT_WORKDIR,
          cpus=options.cpus,
          memory_mb=options.memory_mb,
          storage_mb=options.storage_mb,
          network_mode=task_config.NetworkMode.NO_NETWORK,
      ),
  )
  toml_text = cfg.model_dump_toml()
  task_config.TaskConfig.model_validate_toml(toml_text)
  return toml_text


def convert_task(
    row: Mapping[str, Any],
    output_dir: str | pathlib.Path,
    *,
    options: ConversionOptions | None = None,
    test_assets: R2ETestAssets | None = None,
) -> pathlib.Path:
  """Converts a single R2E-Gym dataset row into a Harbor task directory.

  Args:
    row: Mapping with R2E-Gym task columns (`docker_image`, `problem_statement`,
      `parsed_commit_content`, `expected_output_json`, `repo_name`,
      `commit_hash`).
    output_dir: Parent directory under which `<instance_id>/` is created.
    options: Conversion knobs; uses `ConversionOptions()` defaults when None.
    test_assets: Pre-fetched `R2ETestAssets`; when None, pulls OCI layers when
      `options.fetch_from_registry` is True or reconstructs test files from
      `row['execution_result_content']` when False.

  Returns:
    Path to the created `<output_dir>/<instance_id>` Harbor task directory.

  Raises:
    FileExistsError: If `<output_dir>/<instance_id>` exists and
      `options.overwrite` is False.
    ValueError: If required R2E-Gym fields or test assets are missing/invalid.
  """
  opts = ConversionOptions() if options is None else options
  instance_id = task_instance_id(row)
  docker_image = _row_str(row, "docker_image", "image_name")
  if not docker_image:
    raise ValueError(f"Task {instance_id!r} has no 'docker_image'.")
  if "swebench" in docker_image or "swesmith" in docker_image:
    raise ValueError(
        f"Task {instance_id!r} uses SWE-bench/SWE-smith image {docker_image!r};"
        " use Harbor's native swebench/swesmith adapter instead."
    )

  expected_map = _as_json_object(
      row.get("expected_output_json"), "expected_output_json"
  )
  raw_problem = _row_str(row, "problem_statement")
  if not raw_problem:
    raise ValueError(f"Task {instance_id!r} has empty 'problem_statement'.")
  instruction_md = extract_instruction(raw_problem)

  coerced_commit = _coerce_value(row.get("parsed_commit_content"))
  parsed_commit: dict[str, Any] | None = None
  solution_diff = ""
  if isinstance(coerced_commit, Mapping) or (
      isinstance(coerced_commit, str) and coerced_commit.strip()
  ):
    parsed_commit = _as_json_object(coerced_commit, "parsed_commit_content")
    solution_diff = extract_solution_diff(parsed_commit)

  if test_assets is None:
    if opts.fetch_from_registry:
      test_assets = fetch_oci_test_assets(
          docker_image, timeout_sec=opts.registry_timeout_sec
      )
    else:
      test_assets = extract_row_test_assets(row)

  if not test_assets.r2e_tests_files:
    raise ValueError(f"Task {instance_id!r} has no r2e_tests files.")
  if not test_assets.run_tests_sh.strip():
    raise ValueError(f"Task {instance_id!r} has empty run_tests.sh.")

  validated_test_files: list[tuple[tuple[str, ...], bytes]] = []
  for rel_path, content_bytes in sorted(test_assets.r2e_tests_files.items()):
    if (
        not rel_path
        or _has_unsafe_path_chars(rel_path)
        or rel_path.startswith("/")
    ):
      raise ValueError(f"Unsafe relative path in r2e_tests_files: {rel_path!r}")
    parts = pathlib.PurePosixPath(rel_path).parts
    if not parts or ".." in parts:
      raise ValueError(f"Unsafe relative path in r2e_tests_files: {rel_path!r}")
    validated_test_files.append((parts, content_bytes))

  task_toml_text = _build_task_toml(
      row,
      instance_id=instance_id,
      docker_image=docker_image,
      parsed_commit=parsed_commit,
      options=opts,
  )
  dockerfile_text = render_dockerfile(docker_image)
  solve_sh_text = render_solve_sh()
  test_sh_text = render_test_sh(opts.verifier_timeout_sec)
  expected_json_text = json.dumps(expected_map, indent=2, sort_keys=True) + "\n"
  run_tests_text = test_assets.run_tests_sh
  if not run_tests_text.endswith("\n"):
    run_tests_text += "\n"

  task_dir = pathlib.Path(output_dir) / instance_id
  if task_dir.exists():
    if not opts.overwrite:
      raise FileExistsError(
          f"Task directory {task_dir} already exists (pass overwrite=True to"
          " replace)."
      )
    shutil.rmtree(task_dir)

  env_dir = task_dir / "environment"
  solution_dir = task_dir / "solution"
  tests_dir = task_dir / "tests"
  r2e_tests_dir = tests_dir / "r2e_tests"
  for directory in (env_dir, solution_dir, r2e_tests_dir):
    directory.mkdir(parents=True, exist_ok=True)

  (task_dir / "instruction.md").write_text(instruction_md, encoding="utf-8")
  (task_dir / "task.toml").write_text(task_toml_text, encoding="utf-8")
  (env_dir / "Dockerfile").write_text(dockerfile_text, encoding="utf-8")

  (solution_dir / "solution.diff").write_text(solution_diff, encoding="utf-8")
  solve_path = solution_dir / "solve.sh"
  solve_path.write_text(solve_sh_text, encoding="utf-8")
  solve_path.chmod(0o755)

  (tests_dir / "expected_output.json").write_text(
      expected_json_text, encoding="utf-8"
  )
  score_path = tests_dir / "score.py"
  shutil.copyfile(pathlib.Path(r2egym_score.__file__), score_path)
  score_path.chmod(0o755)

  run_tests_path = tests_dir / "run_tests.sh"
  run_tests_path.write_text(run_tests_text, encoding="utf-8")
  run_tests_path.chmod(0o755)

  for parts, content_bytes in validated_test_files:
    dest = r2e_tests_dir.joinpath(*parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content_bytes)

  test_sh_path = tests_dir / "test.sh"
  test_sh_path.write_text(test_sh_text, encoding="utf-8")
  test_sh_path.chmod(0o755)

  _LOG.info("Converted R2E-Gym task %s -> %s", instance_id, task_dir)
  return task_dir


def _load_parquet_file(path: pathlib.Path) -> list[dict[str, Any]]:
  """Reads rows from a Parquet file via optional `pyarrow.parquet`."""
  try:
    import pyarrow.parquet as pq  # pylint: disable=g-import-not-at-top
  except ImportError as err:
    raise RuntimeError(
        "Reading .parquet inputs requires 'pyarrow' to be installed; convert"
        " to .jsonl or install pyarrow."
    ) from err
  return pq.ParquetFile(path).read().to_pylist()


def _load_arrow_file(path: pathlib.Path) -> list[dict[str, Any]]:
  """Reads rows from a Hugging Face `.arrow` IPC file via optional `pyarrow`."""
  try:
    import pyarrow as pa  # pylint: disable=g-import-not-at-top
    import pyarrow.ipc as pa_ipc  # pylint: disable=g-import-not-at-top
  except ImportError as err:
    raise RuntimeError(
        "Reading .arrow inputs requires 'pyarrow' to be installed; convert"
        " to .jsonl or install pyarrow."
    ) from err
  with pa.memory_map(str(path), "r") as source:
    try:
      return pa_ipc.open_stream(source).read_all().to_pylist()
    except pa.ArrowInvalid:
      source.seek(0)
      return pa_ipc.open_file(source).read_all().to_pylist()


def _resolve_within(
    base: pathlib.Path, candidate: pathlib.Path, label: str
) -> pathlib.Path:
  """Resolves `candidate` and verifies it stays within `base`."""
  resolved = candidate.resolve()
  if not resolved.is_relative_to(base):
    raise ValueError(
        f"Unsafe symlink or path outside dataset directory in {label}:"
        f" {candidate}"
    )
  return resolved


def _load_rows(
    path: pathlib.Path,
    *,
    root_dir: pathlib.Path | None,
    visited_dirs: set[pathlib.Path],
) -> Sequence[Mapping[str, Any]]:
  """Internal helper for `load_rows` with root confinement & cycle detection."""
  if not path.exists():
    raise FileNotFoundError(f"Input path does not exist: {path}")
  if path.is_dir():
    base = path.resolve()
    confinement_root = base if root_dir is None else root_dir
    if not base.is_relative_to(confinement_root):
      raise ValueError(
          "Unsafe symlink or path outside dataset directory:"
          f" {path}"
      )
    if base in visited_dirs:
      raise ValueError(
          f"Cycle or duplicate split directory detected while loading {path}"
      )
    visited_dirs.add(base)

    dataset_dict_file = base / "dataset_dict.json"
    if dataset_dict_file.is_file():
      resolved_dict = _resolve_within(
          confinement_root, dataset_dict_file, "dataset_dict.json"
      )
      dict_meta = _as_json_object(
          resolved_dict.read_text(encoding="utf-8"), str(resolved_dict)
      )
      splits = _as_str_list(dict_meta.get("splits"))
      if not splits:
        raise ValueError(f"No splits listed in {resolved_dict}")
      rows: list[Mapping[str, Any]] = []
      for split in splits:
        rel_split = _validate_repo_path(split, "dataset_dict.splits")
        split_dir = _resolve_within(
            confinement_root, base / rel_split, "dataset_dict.splits"
        )
        if not split_dir.is_dir():
          raise ValueError(
              f"Split {split!r} in {resolved_dict} is not a directory:"
              f" {split_dir}"
          )
        rows.extend(
            _load_rows(
                split_dir,
                root_dir=confinement_root,
                visited_dirs=visited_dirs,
            )
        )
      return rows

    state_file = base / "state.json"
    if state_file.is_file():
      resolved_state = _resolve_within(
          confinement_root, state_file, "state.json"
      )
      state = _as_json_object(
          resolved_state.read_text(encoding="utf-8"), str(resolved_state)
      )
      data_files = state.get("_data_files") or []
      if not isinstance(data_files, Sequence) or not data_files:
        raise ValueError(f"No _data_files listed in {resolved_state}")
      rows = []
      for entry in data_files:
        if not isinstance(entry, Mapping) or not entry.get("filename"):
          raise ValueError(f"Malformed _data_files entry in {resolved_state}")
        rel_file = _validate_repo_path(
            str(entry["filename"]), "state._data_files.filename"
        )
        shard_path = _resolve_within(
            base, base / rel_file, "state._data_files.filename"
        )
        if not shard_path.is_file():
          raise ValueError(
              f"Shard {rel_file!r} in {resolved_state} is not a regular file:"
              f" {shard_path}"
          )
        rows.extend(_load_arrow_file(shard_path))
      return rows

    arrow_shards = sorted(base.glob("*.arrow"))
    if arrow_shards:
      rows = []
      for shard in arrow_shards:
        resolved_shard = _resolve_within(base, shard, "arrow shard")
        if not resolved_shard.is_file():
          raise ValueError(
              f"Arrow shard in {path} is not a regular file: {resolved_shard}"
          )
        rows.extend(_load_arrow_file(resolved_shard))
      return rows

    parquet_shards = sorted(base.glob("*.parquet"))
    if parquet_shards:
      rows = []
      for shard in parquet_shards:
        resolved_shard = _resolve_within(base, shard, "parquet shard")
        if not resolved_shard.is_file():
          raise ValueError(
              f"Parquet shard in {path} is not a regular file: {resolved_shard}"
          )
        rows.extend(_load_parquet_file(resolved_shard))
      return rows
    raise ValueError(
        f"No Hugging Face .arrow or .parquet files found in directory {path}"
    )

  suffix = path.suffix.lower()
  if suffix == ".arrow":
    return _load_arrow_file(path)
  if suffix == ".parquet":
    return _load_parquet_file(path)
  if suffix == ".jsonl":
    rows = []
    with path.open(encoding="utf-8") as handle:
      for lineno, line in enumerate(handle, start=1):
        stripped = line.strip()
        if stripped:
          try:
            rows.append(_as_json_object(stripped, f"{path}:{lineno}"))
          except json.JSONDecodeError as err:
            raise ValueError(
                f"Invalid JSON in {path}:{lineno}: {err}"
            ) from err
    return rows
  if suffix == ".json":
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(parsed, Mapping):
      return [dict(parsed)]
    if isinstance(parsed, list):
      return [_as_json_object(item, str(path)) for item in parsed]
    raise ValueError(
        f"Unsupported JSON root in {path}: {type(parsed).__name__}"
    )
  raise ValueError(
      f"Unsupported input file extension {path.suffix!r}; expected .json,"
      " .jsonl, .parquet, or .arrow."
  )


def load_rows(input_path: str | pathlib.Path) -> Sequence[Mapping[str, Any]]:
  """Loads R2E-Gym rows from `.json`, `.jsonl`, `.parquet`, or `.arrow`."""
  return _load_rows(pathlib.Path(input_path), root_dir=None, visited_dirs=set())


def convert_dataset(
    rows: Iterable[Mapping[str, Any]],
    output_dir: str | pathlib.Path,
    *,
    options: ConversionOptions | None = None,
    limit: int | None = None,
    task_ids: Collection[str] | None = None,
) -> Sequence[pathlib.Path]:
  """Converts an iterable of R2E-Gym rows into Harbor task directories."""
  if limit is not None and limit <= 0:
    raise ValueError(f"limit must be positive, got {limit}")
  opts = ConversionOptions() if options is None else options
  requested: set[str] | None = None
  if task_ids is not None:
    if isinstance(task_ids, (str, bytes)):
      raise TypeError(
          "task_ids must be a collection of task ID strings, not str/bytes."
      )
    requested = {tid.strip() for tid in task_ids if tid.strip()}
    if not requested:
      raise ValueError("task_ids must contain at least one non-empty ID.")
  seen_ids: set[str] = set()
  created: list[pathlib.Path] = []
  hit_limit = False
  for row in rows:
    tid = task_instance_id(row)
    if requested is not None and tid not in requested:
      continue
    if tid in seen_ids:
      raise ValueError(f"Duplicate task ID in input: {tid!r}")
    seen_ids.add(tid)
    created.append(convert_task(row, output_dir, options=opts))
    if limit is not None and len(created) >= limit:
      hit_limit = True
      break
  if requested is not None and not hit_limit:
    missing = sorted(requested - seen_ids)
    if missing:
      raise ValueError(f"Requested task ID(s) not found in input: {missing}")
  return tuple(created)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses CLI flags for `python -m harbor_env.converters.r2egym_to_harbor`."""
  parser = argparse.ArgumentParser(
      prog="python -m harbor_env.converters.r2egym_to_harbor",
      description="Convert R2E-Gym tasks into Harbor task directories.",
  )
  parser.add_argument(
      "--input",
      required=True,
      help=(
          "Input .json, .jsonl, .parquet, or .arrow file, or Hugging Face"
          " save_to_disk / Parquet directory."
      ),
  )
  parser.add_argument(
      "--output-dir",
      required=True,
      help="Destination directory for converted Harbor task folders.",
  )
  parser.add_argument(
      "--org",
      default=DEFAULT_TASK_ORG,
      help="Organization prefix in [task].name (default: %(default)s).",
  )
  parser.add_argument(
      "--limit",
      type=int,
      default=None,
      help="Maximum number of tasks to convert.",
  )
  parser.add_argument(
      "--task-id",
      action="append",
      default=None,
      dest="task_ids",
      help=(
          "Convert only the specified Harbor task ID(s) (`<repo>__<commit>`)."
          " Repeatable."
      ),
  )
  parser.add_argument(
      "--verifier-timeout-sec",
      type=float,
      default=DEFAULT_VERIFIER_TIMEOUT_SEC,
      help="Verifier timeout in seconds (default: %(default)s).",
  )
  parser.add_argument(
      "--agent-timeout-sec",
      type=float,
      default=DEFAULT_AGENT_TIMEOUT_SEC,
      help="Agent timeout in seconds (default: %(default)s).",
  )
  parser.add_argument(
      "--no-fetch-registry",
      action="store_true",
      help=(
          "Reconstruct r2e_tests offline from execution_result_content instead"
          " of fetching OCI image layers."
      ),
  )
  parser.add_argument(
      "--overwrite",
      action="store_true",
      help="Overwrite existing Harbor task directories.",
  )
  return parser.parse_args(sys.argv[1:] if argv is None else argv)


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point; returns process exit code."""
  args = _parse_args(argv)
  if args.limit is not None and args.limit <= 0:
    raise ValueError(f"--limit must be positive, got {args.limit}")
  options = ConversionOptions(
      org=args.org,
      verifier_timeout_sec=args.verifier_timeout_sec,
      agent_timeout_sec=args.agent_timeout_sec,
      fetch_from_registry=not args.no_fetch_registry,
      overwrite=args.overwrite,
  )
  rows = load_rows(args.input)
  written = convert_dataset(
      rows,
      args.output_dir,
      options=options,
      limit=args.limit,
      task_ids=args.task_ids,
  )
  print(f"Converted {len(written)} R2E-Gym task(s) into {args.output_dir}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
