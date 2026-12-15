"""Task images that grade offline: the verifier's downloads, staged at build.

Many Harbor verifiers download their tools while grading. Terminal-Bench 2's
`tests/test.sh` runs `apt-get install curl`, the uv installer and `uvx -w
pytest==...`; SWE-smith's runs `apt-get` and `uv add`; SWE-bench Verified's
`uv run parser.py` fetches its PEP 723 dependencies. In a sandbox without
network these steps fail and the task scores 0.

`write_build_context` turns a task image into one that grades offline. A
throwaway build stage runs the task's own `tests/test.sh` once (it fails, as
nothing is solved, but its downloads land in the caches), and the final image
gets only those caches on top of the task image:

- uv: `~/.cache/uv`, `~/.local/share/uv` (managed Pythons) and the uv binaries
  in `~/.local/bin`, plus `UV_OFFLINE=1`, so `uvx` / `uv run` / `uv add`
  resolve from the cache and the installer's failed download is harmless.
- apt: `/var/lib/apt/lists` and the downloaded `.deb` files, so
  `apt-get install` works without a download, and an empty
  `/etc/apt/apt.conf.d/docker-clean` (Debian/Ubuntu images' hook that deletes
  downloaded .deb files after `apt-get update` or an install).

Nothing is installed in the final image, so the agent sees the task image as
before, apart from these caches. Not covered: `pip install` (pip needs its
index), and other downloads (`curl -o model.pt ...`). Such tasks still need
network to grade; the Oracle/Nop admission check finds them.
"""

from __future__ import annotations

import hashlib
import pathlib
import shutil

from harbor.environments import definition

# Changes to the build recipe below must change this, so images get new tags.
RECIPE_VERSION = "1"

_STAGE = "trellis_task"
_WARM_STAGE = "trellis_grader_warm"
_CONTEXT_DIR = ".trellis_grader"
_WARM_TIMEOUT_SEC = 1800

_WARM_SCRIPT = f"""\
#!/bin/sh
# Runs the task's verifier once so its downloads fill the caches, then copies
# the caches to /trellis_grader_bundle for the final image. Never fails.
set +e
mkdir -p /logs/verifier /logs/agent /logs/artifacts /trellis_grader_bundle
if [ -d /etc/apt/apt.conf.d ]; then
  if [ -f /etc/apt/apt.conf.d/docker-clean ]; then
    # The final image starts from the task image again, whose docker-clean
    # deletes the staged .deb files on the grader's first `apt-get update`
    # (even a failed one) or install. An empty copy in the bundle replaces it.
    mkdir -p /trellis_grader_bundle/etc/apt/apt.conf.d
    : > /trellis_grader_bundle/etc/apt/apt.conf.d/docker-clean
  fi
  rm -f /etc/apt/apt.conf.d/docker-clean
  echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' \\
    > /etc/apt/apt.conf.d/99trellis-keep-debs
fi
limit=""
if command -v timeout >/dev/null 2>&1; then
  limit="timeout {_WARM_TIMEOUT_SEC}"
fi
$limit bash /tests/test.sh > /trellis_grader_warm.log 2>&1
echo "tests/test.sh exit code: $?" >> /trellis_grader_warm.log
tail -n 20 /trellis_grader_warm.log
for p in "$HOME/.cache/uv" "$HOME/.local/share/uv" "$HOME/.local/bin/uv" \\
    "$HOME/.local/bin/uvx" "$HOME/.local/bin/env" /var/lib/apt/lists \\
    /var/cache/apt/archives; do
  if [ -e "$p" ]; then
    tar -cf - "$p" 2>/dev/null | tar -C /trellis_grader_bundle -xf -
  fi
done
rm -f /trellis_grader_bundle/var/cache/apt/archives/lock \\
  /trellis_grader_bundle/var/lib/apt/lists/lock
exit 0
"""

_STAGES = f"""
# --- harbor_env: offline grading (harbor_env/harbor/grader_deps.py) ---
FROM {_STAGE} AS {_WARM_STAGE}
USER root
COPY {_CONTEXT_DIR}/tests/ /tests/
COPY {_CONTEXT_DIR}/warm.sh /{_CONTEXT_DIR}/warm.sh
RUN sh /{_CONTEXT_DIR}/warm.sh

FROM {_STAGE}
COPY --from={_WARM_STAGE} /trellis_grader_bundle/ /
ENV UV_OFFLINE=1
"""


def tests_dir_for(environment_dir: pathlib.Path) -> pathlib.Path | None:
  """The task's `tests/` directory if `environment_dir` is its `environment/`.

  Args:
    environment_dir: The directory an image is built from.

  Returns:
    `<task>/tests` if it has `test.sh` and `environment_dir` is
    `<task>/environment`; None otherwise (e.g. a separate verifier image built
    from `tests/` itself).
  """
  if environment_dir.name != "environment":
    return None
  tests_dir = environment_dir.parent / "tests"
  return tests_dir if (tests_dir / "test.sh").is_file() else None


def image_tag(base_image: str, tests_dir: pathlib.Path) -> str:
  """The image tag: the task image, the tests and the recipe, hashed."""
  digest = hashlib.sha256(
      "\n".join([
          RECIPE_VERSION,
          base_image,
          definition.environment_content_hash(tests_dir, truncate=64),
          _WARM_SCRIPT,
          _STAGES,
      ]).encode("utf-8")
  ).hexdigest()
  return f"og-{digest[:32]}"


def write_build_context(
    dest: pathlib.Path, *, tests_dir: pathlib.Path, base_image: str
) -> pathlib.Path:
  """Writes a Docker build context for the offline-grading image.

  The context holds only the tests and the warm-up script, used by the
  throwaway stage; the final stage copies nothing from it, so the tests never
  reach the image.

  Args:
    dest: Empty directory to write the context to.
    tests_dir: The task's `tests/`.
    base_image: The task image: its prebuilt `docker_image`, or the image built
      from its `environment/`.

  Returns:
    `dest`.
  """
  context = dest / _CONTEXT_DIR
  shutil.copytree(tests_dir, context / "tests")
  (context / "warm.sh").write_text(_WARM_SCRIPT, encoding="utf-8")
  (dest / "Dockerfile").write_text(
      f"FROM {base_image} AS {_STAGE}\n{_STAGES}", encoding="utf-8"
  )
  return dest
