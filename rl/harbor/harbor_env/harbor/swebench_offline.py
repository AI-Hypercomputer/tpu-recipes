r"""Make SWE-bench Verified graders run without network.

The grader of Harbor's SWE-bench tasks (`parser.py`, written by
`tests/test.sh`) calls swebench's `make_test_spec`, which also builds the
Docker environment install script for the task. For repositories installed
from a `requirements.txt` or `environment.yml` (django, matplotlib, xarray,
pylint, flask: 298 of the 500 SWE-bench Verified tasks with swebench 4.0.3)
that downloads the file from raw.githubusercontent.com, so grading fails in a
sandbox without network. Grading itself reads only the test spec's repo,
version, instance id and test lists, never that script.

`patch_task` adds two lines to `parser.py` before `make_test_spec` that make
swebench's `get_requirements` and `get_environment_yml` return "", so the
grader needs no network and grades the same. Apply it to the task directories
before `harbor_env.harbor.datasets stage`:

  python -m harbor_env.harbor.swebench_offline TASKS_DIR
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import pathlib
import sys

from harbor_env.harbor import prewarm

_MARKER = "# harbor_env: grade offline (swebench_offline.py)"
_CALL = "test_spec   = make_test_spec(datum)"
# test.sh writes parser.py with an unquoted heredoc, so no `$` or backticks.
_STUBS = (
    f"{_MARKER}\n"
    "import swebench.harness.test_spec.python as _swe_py\n"
    "_swe_py.get_requirements = lambda instance: ''\n"
    "_swe_py.get_environment_yml = lambda instance, env_name: ''\n"
)


def patch_task(task_dir: pathlib.Path) -> bool:
  """Patches the task's grader in place.

  Args:
    task_dir: A Harbor SWE-bench task directory.

  Returns:
    True if patched, False if it already was.

  Raises:
    ValueError: If `tests/test.sh` has no single `make_test_spec` call.
  """
  path = task_dir / "tests" / "test.sh"
  text = path.read_text(encoding="utf-8")
  if _MARKER in text:
    return False
  if text.count(_CALL) != 1:
    raise ValueError(f"{path}: expected one {_CALL!r}")
  path.write_text(text.replace(_CALL, _STUBS + _CALL), encoding="utf-8")
  return True


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the CLI; returns the process exit code."""
  parser = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.swebench_offline",
      description="Make SWE-bench graders run without network.",
  )
  parser.add_argument("path", help="A task directory or a directory of tasks.")
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)
  task_dirs = prewarm.discover_task_dirs([args.path])
  patched = sum(patch_task(d) for d in task_dirs)
  print(f"Patched {patched} of {len(task_dirs)} tasks.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
