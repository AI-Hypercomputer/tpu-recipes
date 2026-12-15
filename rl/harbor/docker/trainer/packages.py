"""Package helpers for the prebuilt trainer image (see Dockerfile).

  python3 packages.py snapshot OUT.json
      Writes {name: version} of every installed distribution.
  python3 packages.py missing LOCK [UPGRADE_NAME...]
      Prints the entries of a hash-pinned requirements LOCK whose package is
      not installed, or is named in UPGRADE_NAME and installed at an older
      version than the lock, for `pip install --require-hashes --no-deps`.
  python3 packages.py check BEFORE.json [ALLOWED_NAME...]
      Fails if a package in BEFORE.json was removed or changed version, unless
      its name is in ALLOWED_NAME; prints what was added and changed.

Uses only the standard library, so it runs on the base image's own Python.
"""

from collections.abc import Mapping, Set as AbstractSet
import importlib.metadata
import json
import re
import sys
import types

_ENTRY_START = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?==([^\s\\]+)"
)
_PEP440_VERSION = re.compile(
    r"^(?:(?P<epoch>\d+)!)?"
    r"(?P<release>\d+(?:\.\d+)*)"
    r"(?:[._-]?(?P<pre_l>a|alpha|b|beta|c|pre|preview|rc)[._-]?(?P<pre_n>\d*))?"
    r"(?:[._-]?post[._-]?(?P<post_n>\d*))?"
    r"(?:[._-]?dev(?P<dev_n>\d*))?"
    r"(?:\+.*)?$",
    re.IGNORECASE,
)
_PRE_RANK = types.MappingProxyType({
    "a": 0,
    "alpha": 0,
    "b": 1,
    "beta": 1,
    "c": 2,
    "pre": 2,
    "preview": 2,
    "rc": 2,
})


def canonical(name: str) -> str:
  """Returns the PEP 503 normalized form of a distribution name."""
  return re.sub(r"[-_.]+", "-", name).lower()


def installed() -> dict[str, str]:
  """Returns {canonical name: version} of the installed distributions."""
  return {
      canonical(d.metadata["Name"]): d.version
      for d in importlib.metadata.distributions()
  }


def lock_entries(text: str) -> list[tuple[str, str]]:
  """Splits a `--generate-hashes` lock into (canonical name, entry text)."""
  entries: list[tuple[str, str]] = []
  for line in text.splitlines():
    match = _ENTRY_START.match(line)
    if match:
      entries.append((canonical(match.group(1)), line))
    elif entries and line.startswith(" ") and "--hash=" in line:
      name, entry = entries[-1]
      entries[-1] = (name, entry + "\n" + line)
  return entries


def _version_key(
    version: str,
) -> (
    tuple[
        int,
        tuple[int, ...],
        tuple[int, int, int],
        tuple[int, int],
        tuple[int, int],
    ]
    | None
):
  """Returns a PEP 440 ordering key for `version`, or None if unparseable."""
  match = _PEP440_VERSION.match(version.strip())
  if not match:
    return None
  epoch = int(match.group("epoch") or 0)
  release = [int(part) for part in match.group("release").split(".")]
  while len(release) > 1 and release[-1] == 0:
    release.pop()
  pre_l = match.group("pre_l")
  pre_n = match.group("pre_n")
  post_n = match.group("post_n")
  dev_n = match.group("dev_n")
  if pre_l is None and post_n is None and dev_n is not None:
    pre_key = (0, 0, 0)
  elif pre_l is None:
    pre_key = (2, 0, 0)
  else:
    pre_key = (1, _PRE_RANK[pre_l.lower()], int(pre_n or 0))
  post_key = (0, 0) if post_n is None else (1, int(post_n or 0))
  dev_key = (1, 0) if dev_n is None else (0, int(dev_n or 0))
  return (epoch, tuple(release), pre_key, post_key, dev_key)


def _needs_upgrade(installed_version: str, lock_version: str) -> bool:
  """Returns True when `installed_version` is older than `lock_version`."""
  if installed_version == lock_version:
    return False
  inst_key = _version_key(installed_version)
  lock_key = _version_key(lock_version)
  if inst_key is not None and lock_key is not None:
    return inst_key < lock_key
  return True


def _entry_version(entry: str) -> str:
  """Returns the pinned version from a lock entry's first line."""
  match = _ENTRY_START.match(entry)
  return match.group(3) if match else ""


def missing(
    text: str,
    present: Mapping[str, str] | AbstractSet[str],
    upgrade: frozenset[str] = frozenset(),
) -> str:
  """Returns lock entries absent from `present`, or older if in `upgrade`.

  When `present` maps canonical names to installed versions, an `upgrade` entry
  is emitted only if the installed version is older than the lock version (never
  downgrading or reinstalling an equal or newer version). When `present` is a
  set of names without versions, every `upgrade` entry is emitted.

  Args:
    text: Hash-pinned requirements lock contents.
    present: Installed canonical package names, or `{name: version}` mapping.
    upgrade: Canonical package names eligible for upgrade to the lock pin.

  Returns:
    Concatenated lock entries to install, each terminated with a newline.
  """
  out: list[str] = []
  for name, entry in lock_entries(text):
    if name not in present:
      out.append(entry + "\n")
    elif name in upgrade:
      if not isinstance(present, Mapping) or _needs_upgrade(
          present[name], _entry_version(entry)
      ):
        out.append(entry + "\n")
  return "".join(out)


def changes(
    before: dict[str, str], after: dict[str, str], allowed: set[str]
) -> tuple[list[str], list[str], list[str]]:
  """Returns (added, allowed changes, forbidden changes or removals)."""
  added = sorted(f"{n}=={v}" for n, v in after.items() if n not in before)
  ok, bad = [], []
  for name, version in sorted(before.items()):
    new = after.get(name)
    if new == version:
      continue
    line = f"{name}: {version} -> {new or 'removed'}"
    (ok if name in allowed and new else bad).append(line)
  return added, ok, bad


def main(argv: list[str]) -> int:
  """Runs one subcommand; returns the exit code."""
  if len(argv) == 2 and argv[0] == "snapshot":
    with open(argv[1], "w", encoding="utf-8") as f:
      json.dump(installed(), f, indent=1, sort_keys=True)
    return 0
  if len(argv) >= 2 and argv[0] == "missing":
    with open(argv[1], encoding="utf-8") as f:
      sys.stdout.write(
          missing(
              f.read(),
              installed(),
              frozenset(canonical(n) for n in argv[2:]),
          )
      )
    return 0
  if len(argv) >= 2 and argv[0] == "check":
    with open(argv[1], encoding="utf-8") as f:
      before = json.load(f)
    added, ok, bad = changes(
        before, installed(), {canonical(n) for n in argv[2:]}
    )
    for line in added:
      print("added", line)
    for line in ok:
      print("changed (allowed)", line)
    for line in bad:
      print("CHANGED", line)
    return 1 if bad else 0
  print(__doc__, file=sys.stderr)
  return 2


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
