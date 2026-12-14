"""Tests for the prebuilt trainer image inputs (docker/trainer/)."""

import ast
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from unittest import mock

# Not resolve(): under Blaze that follows runfiles symlinks out of the tree.
_ENV_ROOT = pathlib.Path(os.path.abspath(__file__)).parent.parent
_TRAINER = _ENV_ROOT / "docker" / "trainer"
_SPEC = importlib.util.spec_from_file_location(
    "trainer_packages", _TRAINER / "packages.py"
)
packages = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(packages)

_LOCK = """\
# comment
aiohttp==3.14.5 \\
    --hash=sha256:aa \\
    --hash=sha256:bb
    # via harbor
Harbor[gke]==0.24.0 \\
    --hash=sha256:cc
pyyaml==6.0.3 \\
    --hash=sha256:dd
"""


_BASE = "reg/b@sha256:" + "0" * 64


class PackagesTest(unittest.TestCase):
  """Tests for docker/trainer/packages.py."""

  def test_lock_entries_keep_their_hashes(self):
    entries = packages.lock_entries(_LOCK)
    self.assertEqual([n for n, _ in entries], ["aiohttp", "harbor", "pyyaml"])
    self.assertEqual(
        entries[0][1],
        "aiohttp==3.14.5 \\\n    --hash=sha256:aa \\\n    --hash=sha256:bb",
    )

  def test_missing_skips_installed_packages_whatever_their_version(self):
    out = packages.missing(_LOCK, {"pyyaml", "aiohttp"})
    self.assertEqual(out, "Harbor[gke]==0.24.0 \\\n    --hash=sha256:cc\n")

  def test_missing_includes_installed_packages_to_upgrade(self):
    out = packages.missing(_LOCK, {"pyyaml", "aiohttp"}, frozenset({"pyyaml"}))
    self.assertEqual(
        out,
        "Harbor[gke]==0.24.0 \\\n    --hash=sha256:cc\n"
        "pyyaml==6.0.3 \\\n    --hash=sha256:dd\n",
    )

  def test_missing_upgrades_only_when_installed_version_is_older(self):
    """Upgrades only older pins and never downgrades equal or newer ones."""
    upgrade = frozenset({"pyyaml"})
    # Older installed version is upgraded to the lock pin.
    older = packages.missing(
        _LOCK,
        {"aiohttp": "3.14.5", "harbor": "0.24.0", "pyyaml": "5.4.1"},
        upgrade,
    )
    self.assertEqual(older, "pyyaml==6.0.3 \\\n    --hash=sha256:dd\n")
    # Equal or newer installed version is kept (never downgraded).
    for version in ("6.0.3", "6.0.3.post1", "6.1.0"):
      with self.subTest(version=version):
        self.assertEqual(
            packages.missing(
                _LOCK,
                {"aiohttp": "3.14.5", "harbor": "0.24.0", "pyyaml": version},
                upgrade,
            ),
            "",
        )
    # Pre-releases and dev releases of the lock version still upgrade.
    for version in ("6.0.3rc1", "6.0.3a1", "6.0.3.dev0"):
      with self.subTest(version=version):
        self.assertEqual(
            packages.missing(
                _LOCK,
                {"aiohttp": "3.14.5", "harbor": "0.24.0", "pyyaml": version},
                upgrade,
            ),
            "pyyaml==6.0.3 \\\n    --hash=sha256:dd\n",
        )
    # Trailing-zero normalized versions match (e.g. 2.16.2 vs 2.16.3 / 2.5.2).
    pydantic_lock = "pydantic-settings==2.16.2 \\\n    --hash=sha256:ee\n"
    self.assertEqual(
        packages.missing(
            pydantic_lock,
            {"pydantic-settings": "2.5.2"},
            frozenset({"pydantic-settings"}),
        ),
        pydantic_lock,
    )
    self.assertEqual(
        packages.missing(
            pydantic_lock,
            {"pydantic-settings": "2.16.3"},
            frozenset({"pydantic-settings"}),
        ),
        "",
    )
    # Unparseable non-matching versions fall back to upgrading.
    self.assertEqual(
        packages.missing(
            _LOCK,
            {"aiohttp": "3.14.5", "harbor": "0.24.0", "pyyaml": "custom"},
            upgrade,
        ),
        "pyyaml==6.0.3 \\\n    --hash=sha256:dd\n",
    )

  def test_main_missing_passes_installed_versions(self):
    """Verifies the CLI `missing` subcommand checks installed versions."""
    with tempfile.TemporaryDirectory() as tmp:
      lock_path = os.path.join(tmp, "requirements.lock")
      with open(lock_path, "w", encoding="utf-8") as f:
        f.write(_LOCK)
      buf = io.StringIO()
      with (
          mock.patch.object(
              packages,
              "installed",
              return_value={
                  "aiohttp": "3.14.5",
                  "harbor": "0.24.0",
                  "pyyaml": "6.1.0",
              },
          ),
          contextlib.redirect_stdout(buf),
      ):
        self.assertEqual(packages.main(["missing", lock_path, "pyyaml"]), 0)
      self.assertEqual(buf.getvalue(), "")

  def test_changes(self):
    before = {"jax": "0.11.0", "k8s-agent-sandbox": "1.0.5", "uv": "0.12"}
    after = {"jax": "0.11.0", "k8s-agent-sandbox": "1.1.0", "harbor": "0.24.0"}
    added, ok, bad = packages.changes(before, after, {"k8s-agent-sandbox"})
    self.assertEqual(added, ["harbor==0.24.0"])
    self.assertEqual(ok, ["k8s-agent-sandbox: 1.0.5 -> 1.1.0"])
    self.assertEqual(bad, ["uv: 0.12 -> removed"])

  def test_check_fails_on_a_changed_package(self):
    with tempfile.TemporaryDirectory() as tmp:
      before = os.path.join(tmp, "before.json")
      with open(before, "w") as f:
        json.dump({"jax": "0.10.0"}, f)
      with mock.patch.object(
          packages, "installed", return_value={"jax": "0.11.0"}
      ):
        self.assertEqual(packages.main(["check", before]), 1)
        self.assertEqual(packages.main(["check", before, "JAX"]), 0)

  def test_driver_lock_parses_completely(self):
    """Every pin of the real lock is an entry with at least one hash."""
    text = (_ENV_ROOT / "docker" / "driver" / "requirements.lock").read_text()
    entries = packages.lock_entries(text)
    pins = re.findall(r"(?m)^[A-Za-z0-9][A-Za-z0-9._-]*==", text)
    self.assertEqual(len(entries), len(pins))
    for _, entry in entries:
      self.assertIn("--hash=sha256:", entry)

  def test_dockerfile_allows_only_agent_sandbox_to_change(self):
    dockerfile = (_TRAINER / "Dockerfile").read_text()
    self.assertRegex(
        dockerfile,
        r"packages\.py check before\.json \\\n\s+k8s-agent-sandbox"
        r" agent-sandbox-rl \$\{UPGRADE_PACKAGES\} \\\n",
    )
    self.assertIn("--require-hashes --no-deps", dockerfile)
    self.assertIn("unset PIP_CONSTRAINT UV_CONSTRAINT", dockerfile)

  def test_build_script_dry_run(self):
    """The trainer build tags by input hash and needs a digest-pinned base."""
    script = str(_ENV_ROOT / "scripts" / "build_image.sh")
    out = subprocess.run(
        ["bash", script, "--dry-run", "trainer", "p", "reg/p/repo", _BASE],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    commit = re.search(
        r'AGENT_SANDBOX_COMMIT = "([0-9a-f]{40})"',
        (_ENV_ROOT / "harbor_env" / "harbor" / "fleet.py").read_text(),
    ).group(1)
    self.assertRegex(
        out,
        r"^would build reg/p/repo/harbor-env-trainer:[0-9a-f]{16}"
        rf" \(base {re.escape(_BASE)}, agent-sandbox {commit}\)$",
    )
    # The trainer image needs an explicit base.
    missing_base = subprocess.run(
        ["bash", script, "--dry-run", "trainer", "p", "reg/p/repo"],
        stderr=subprocess.DEVNULL,
        check=False,
    )
    self.assertEqual(missing_base.returncode, 2)
    # A moving tag (e.g. :lkg) would keep returning an image on an old base.
    tagged = subprocess.run(
        [
            "bash",
            script,
            "--dry-run",
            "trainer",
            "p",
            "reg/p/repo",
            "reg/b:lkg",
        ],
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    self.assertEqual(tagged.returncode, 2)
    self.assertIn("pinned by digest", tagged.stderr)

  def test_build_script_tags_by_wheel(self):
    """With a harbor_env wheel, the tag also hashes the wheel."""
    script = str(_ENV_ROOT / "scripts" / "build_image.sh")
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    wheel = pathlib.Path(tmp.name, "harbor_env-0.1.0-py3-none-any.whl")

    def dry_run(*extra):
      return subprocess.run(
          ["bash", script, "--dry-run", "trainer", "p", "reg/p/repo", _BASE]
          + list(extra),
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
          text=True,
          check=False,
      )

    tag = lambda out: re.search(r":([0-9a-f]{16}) ", out).group(1)
    without = dry_run()
    wheel.write_bytes(b"one")
    first = dry_run(str(wheel))
    wheel.write_bytes(b"two")
    second = dry_run(str(wheel))
    self.assertEqual(first.returncode, 0, first.stderr)
    self.assertIn("harbor_env-0.1.0-py3-none-any.whl", first.stdout)
    self.assertEqual(
        len({tag(without.stdout), tag(first.stdout), tag(second.stdout)}), 3
    )
    not_a_wheel = dry_run(str(_TRAINER / "Dockerfile"))
    self.assertEqual(not_a_wheel.returncode, 2)
    # Base packages to upgrade are part of the tag too.
    upgraded = subprocess.run(
        ["bash", script, "--dry-run", "trainer", "p", "reg/p/repo", _BASE],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        env={**os.environ, "UPGRADE_PACKAGES": "pydantic-settings"},
    ).stdout
    self.assertIn("upgrades pydantic-settings", upgraded)
    self.assertNotEqual(tag(upgraded), tag(without.stdout))

  def test_build_script_rejects_empty_or_missing_wheel_arg(self):
    """Explicit empty or missing 5th WHEEL arg fails fast."""
    script = str(_ENV_ROOT / "scripts" / "build_image.sh")
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    missing_wheel = str(
        pathlib.Path(tmp.name, "harbor_env-0.1.0-py3-none-any.whl")
    )

    empty_wheel = subprocess.run(
        ["bash", script, "--dry-run", "trainer", "p", "reg/p/repo", _BASE, ""],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    self.assertEqual(empty_wheel.returncode, 2)
    self.assertEqual(empty_wheel.stdout, "")
    self.assertIn("WHEEL is empty", empty_wheel.stderr)

    missing = subprocess.run(
        [
            "bash",
            script,
            "--dry-run",
            "trainer",
            "p",
            "reg/p/repo",
            _BASE,
            missing_wheel,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    self.assertEqual(missing.returncode, 2)
    self.assertEqual(missing.stdout, "")
    self.assertIn("WHEEL must be a harbor_env-*.whl file", missing.stderr)

    driver_extra = subprocess.run(
        ["bash", script, "--dry-run", "driver", "p", "reg/p/repo", "", ""],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    self.assertEqual(driver_extra.returncode, 2)
    self.assertEqual(driver_extra.stdout, "")

    omitted_wheel = subprocess.run(
        ["bash", script, "--dry-run", "trainer", "p", "reg/p/repo", _BASE],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    self.assertEqual(omitted_wheel.returncode, 0, omitted_wheel.stderr)

  def test_build_script_kaniko_and_python(self):
    """kaniko and a non-default Python get their own tags; defaults keep theirs."""
    script = str(_ENV_ROOT / "scripts" / "build_image.sh")

    def dry_run(*options, **env):
      return subprocess.run(
          [
              "bash",
              script,
              "--dry-run",
              *options,
              "trainer",
              "p",
              "reg/p/repo",
              _BASE,
          ],
          stdout=subprocess.PIPE,
          text=True,
          check=True,
          env={**os.environ, **env},
      ).stdout

    tag = lambda out: re.search(r":([0-9a-f]{16}) ", out).group(1)
    default = dry_run()
    kaniko = dry_run("--kaniko")
    python = dry_run(TRAINER_PYTHON="/opt/venv/bin/python")
    self.assertTrue(default.rstrip().endswith(")"))
    self.assertNotIn("kaniko", default)
    self.assertIn(", kaniko)", kaniko)
    self.assertIn(", /opt/venv/bin/python)", python)
    self.assertEqual(len({tag(default), tag(kaniko), tag(python)}), 3)
    self.assertEqual(tag(dry_run(TRAINER_PYTHON="python3")), tag(default))
    # Empty or whitespace-only EXTRA_TRAINER_PYTHONS preserves existing tags.
    self.assertEqual(tag(dry_run(EXTRA_TRAINER_PYTHONS="")), tag(default))
    self.assertEqual(tag(dry_run(EXTRA_TRAINER_PYTHONS="   ")), tag(default))
    self.assertEqual(dry_run(EXTRA_TRAINER_PYTHONS=""), default)
    # Non-empty EXTRA_TRAINER_PYTHONS gets its own tag (distinct from setting
    # TRAINER_PYTHON to the same path) and normalizes whitespace.
    extra = dry_run(EXTRA_TRAINER_PYTHONS="/opt/venv/bin/python")
    extra_multi = dry_run(
        EXTRA_TRAINER_PYTHONS="  /opt/venv/bin/python   /opt/extra/bin/python "
    )
    self.assertIn(", extra-pythons=/opt/venv/bin/python)", extra)
    self.assertIn(
        ", extra-pythons=/opt/venv/bin/python /opt/extra/bin/python)",
        extra_multi,
    )
    self.assertEqual(
        len({tag(default), tag(python), tag(extra), tag(extra_multi)}), 4
    )

  def test_build_script_rejects_invalid_and_glob_extra_pythons(self):
    """Globs, leading hyphens, and YAML/shell chars in EXTRA_TRAINER_PYTHONS fail."""
    script = str(_ENV_ROOT / "scripts" / "build_image.sh")
    bad_values = (
        "*",
        "/opt/*/bin/python",
        "python?",
        "-bad",
        '/opt/venv/bin/python"foo',
        "/opt/venv/bin/python,other",
        r"/opt/venv/bin/python\n",
        "$(id)",
    )
    for bad in bad_values:
      with self.subTest(bad=bad):
        res = subprocess.run(
            [
                "bash",
                script,
                "--dry-run",
                "trainer",
                "p",
                "reg/p/repo",
                _BASE,
            ],
            cwd=str(_TRAINER),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            env={**os.environ, "EXTRA_TRAINER_PYTHONS": bad},
        )
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("invalid EXTRA_TRAINER_PYTHONS entry", res.stderr)

  def test_dockerfile_bootstraps_pip_and_loops_over_extra_pythons(self):
    """Verifies the trainer Dockerfile loops over PYTHON and EXTRA_PYTHONS."""
    dockerfile = (_TRAINER / "Dockerfile").read_text()
    self.assertIn('ARG EXTRA_PYTHONS=""', dockerfile)
    self.assertIn('for py in "${PYTHON}" ${EXTRA_PYTHONS}; do', dockerfile)
    self.assertIn('"${py}" -m ensurepip', dockerfile)
    # cd /tmp/trainer runs inside the loop so every iteration finds packages.py.
    loop_pos = dockerfile.index('for py in "${PYTHON}" ${EXTRA_PYTHONS}; do')
    cd_pos = dockerfile.index("cd /tmp/trainer", loop_pos)
    done_pos = dockerfile.index("done", loop_pos)
    link_pos = dockerfile.index('ln -s "$("${PYTHON}" -c "import os, tunix;')
    self.assertLess(loop_pos, cd_pos)
    self.assertLess(cd_pos, done_pos)
    self.assertLess(done_pos, link_pos)

  def test_dockerfile_run_fails_when_any_python_fails(self):
    """A failing PYTHON or EXTRA_PYTHONS entry fails the RUN, not just the last.

    Runs the Dockerfile's install `RUN` under `sh` with fake Pythons, one of
    which fails `packages.py check` (package drift).
    """
    dockerfile = (_TRAINER / "Dockerfile").read_text()
    start = dockerfile.index("RUN set -eu")
    end = dockerfile.index("rm -rf /tmp/trainer", start)
    script = dockerfile[start + len("RUN ") : end + len("rm -rf /tmp/trainer")]
    script = script.replace("\\\n", " ")
    tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    trainer = tmp / "trainer"
    script = script.replace("/tmp/trainer", str(trainer))
    for name, check_rc in (("good", 0), ("bad", 1)):
      fake = tmp / name
      fake.write_text(
          "#!/bin/sh\n"
          f'[ "$1" = packages.py ] && [ "$2" = check ] && exit {check_rc}\n'
          f'[ "$1" = -c ] && echo "{tmp}"\n'
          "exit 0\n"
      )
      fake.chmod(0o755)
    for python, extra, want_rc in (
        ("good", "good", 0),
        ("bad", "good", 1),  # Swallowed before `|| exit 1`.
        ("good", "bad good", 1),
        ("good", "bad", 1),
    ):
      with self.subTest(python=python, extra=extra):
        trainer.mkdir(exist_ok=True)
        (trainer / "kubectl").write_text("#!/bin/sh\nexit 0\n")
        kubectl_dir = tmp / f"bin-{python}-{extra.replace(' ', '-')}"
        workdir = tmp / f"work-{python}-{extra.replace(' ', '-')}"
        workdir.mkdir()
        res = subprocess.run(
            ["sh", "-c", script],
            cwd=workdir,
            env={
                **os.environ,
                "PYTHON": str(tmp / python),
                "EXTRA_PYTHONS": " ".join(str(tmp / e) for e in extra.split()),
                "UPGRADE_PACKAGES": "",
                "KUBECTL_DIR": str(kubectl_dir),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, want_rc, res.stdout + res.stderr)
        self.assertEqual((workdir / "tunix").is_symlink(), want_rc == 0)

  def test_dockerfile_installs_pinned_kubectl_when_missing(self):
    """Installs SHA-256-verified kubectl only if the base image lacks one."""
    dockerfile = (_TRAINER / "Dockerfile").read_text()
    self.assertRegex(dockerfile, r"ARG KUBECTL_VERSION=v\d+\.\d+\.\d+")
    self.assertRegex(dockerfile, r"ARG KUBECTL_SHA256_AMD64=[0-9a-f]{64}")
    self.assertRegex(dockerfile, r"ARG KUBECTL_SHA256_ARM64=[0-9a-f]{64}")
    self.assertIn("https://dl.k8s.io/release/", dockerfile)
    self.assertIn("hashlib.sha256", dockerfile)
    self.assertIn(
        "COPY --from=agent-sandbox-wheels /kubectl /tmp/trainer/kubectl",
        dockerfile,
    )
    py_match = re.search(
        r"RUN python -c '(.*?)'\n", dockerfile, flags=re.DOTALL
    )
    self.assertIsNotNone(py_match)
    ast.parse(py_match.group(1).replace("\\\n", " "))

    start = dockerfile.index("RUN set -eu")
    end = dockerfile.index("rm -rf /tmp/trainer", start)
    script = dockerfile[start + len("RUN ") : end + len("rm -rf /tmp/trainer")]
    script = script.replace("\\\n", " ")

    tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    trainer = tmp / "trainer"
    script = script.replace("/tmp/trainer", str(trainer))
    fake_py = tmp / "py"
    fake_py.write_text(f'#!/bin/sh\n[ "$1" = -c ] && echo "{tmp}"\nexit 0\n')
    fake_py.chmod(0o755)
    # Build a PATH containing standard POSIX utilities (mkdir, cp, chmod, rm,
    # ln, grep) but excluding any host kubectl so both branches are tested.
    clean_bin = tmp / "clean_bin"
    clean_bin.mkdir()
    for tool in ("chmod", "cp", "grep", "ln", "ls", "mkdir", "rm", "sh"):
      for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = pathlib.Path(directory) / tool
        if candidate.is_file() and os.access(candidate, os.X_OK):
          (clean_bin / tool).symlink_to(candidate)
          break

    # Branch 1: base image has no kubectl -> copies from /tmp/trainer/kubectl.
    trainer.mkdir()
    (trainer / "kubectl").write_text("#!/bin/sh\necho bundled\n")
    work_missing = tmp / "work-missing"
    work_missing.mkdir()
    kubectl_dir = tmp / "installed_bin"
    res = subprocess.run(
        ["sh", "-c", script],
        cwd=work_missing,
        env={
            "PATH": str(clean_bin),
            "PYTHON": str(fake_py),
            "EXTRA_PYTHONS": "",
            "UPGRADE_PACKAGES": "",
            "KUBECTL_DIR": str(kubectl_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
    installed = kubectl_dir / "kubectl"
    self.assertTrue(installed.is_file())
    self.assertTrue(os.access(installed, os.X_OK))
    self.assertEqual(installed.read_text(), "#!/bin/sh\necho bundled\n")
    self.assertFalse(trainer.exists())

    # Branch 2: base image already ships kubectl -> leaves it untouched.
    trainer.mkdir()
    (trainer / "kubectl").write_text("#!/bin/sh\necho bundled\n")
    base_bin = tmp / "base_bin"
    base_bin.mkdir()
    base_kubectl = base_bin / "kubectl"
    base_kubectl.write_text("#!/bin/sh\necho existing\n")
    base_kubectl.chmod(0o755)
    work_present = tmp / "work-present"
    work_present.mkdir()
    kubectl_dir2 = tmp / "installed_bin_2"
    res = subprocess.run(
        ["sh", "-c", script],
        cwd=work_present,
        env={
            "PATH": f"{base_bin}{os.pathsep}{clean_bin}",
            "PYTHON": str(fake_py),
            "EXTRA_PYTHONS": "",
            "UPGRADE_PACKAGES": "",
            "KUBECTL_DIR": str(kubectl_dir2),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
    self.assertFalse((kubectl_dir2 / "kubectl").exists())
    self.assertEqual(base_kubectl.read_text(), "#!/bin/sh\necho existing\n")

  def test_dockerfile_installs_the_wheel_and_links_tunix(self):
    dockerfile = (_TRAINER / "Dockerfile").read_text()
    self.assertIn("COPY trainer/harbor_env_wheel/", dockerfile)
    self.assertRegex(
        dockerfile,
        r"pip install --no-cache-dir --no-deps --force-reinstall \\\n"
        r"\s+/tmp/trainer/harbor_env_wheel/harbor_env-\*\.whl",
    )
    self.assertIn('ln -s "$("${PYTHON}" -c "import os, tunix;', dockerfile)

  def test_build_script_passes_extra_pythons_to_docker_and_kaniko(self):
    """Both docker and kaniko configs quote EXTRA_PYTHONS as a build-arg."""
    script = str(_ENV_ROOT / "scripts" / "build_image.sh")
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    fake_bin = pathlib.Path(tmp.name, "bin")
    fake_bin.mkdir()
    captured = pathlib.Path(tmp.name, "cloudbuild.yaml")
    state = pathlib.Path(tmp.name, "built")
    gcloud = fake_bin / "gcloud"
    gcloud.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'if [[ "$1" == artifacts ]]; then\n'
        f'  if [[ -f "{state}" ]]; then\n'
        '    echo "sha256:'
        + "b" * 64
        + '"\n'
        "    exit 0\n"
        "  fi\n"
        "  exit 1\n"
        "fi\n"
        'if [[ "$1" == builds ]]; then\n'
        "  for ((i=1; i<=$#; i++)); do\n"
        '    if [[ "${!i}" == --config ]]; then\n'
        "      j=$((i + 1))\n"
        f'      cp "${{!j}}" "{captured}"\n'
        "    fi\n"
        "  done\n"
        f'  touch "{state}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n"
    )
    os.chmod(gcloud, 0o755)
    extra = "/opt/rollout-venv/bin/python /opt/aux-venv/bin/python"
    for mode, extra_args, expected_arg in (
        ("docker", [], f'"EXTRA_PYTHONS={extra}"'),
        ("kaniko", ["--kaniko"], f'"--build-arg=EXTRA_PYTHONS={extra}"'),
    ):
      with self.subTest(mode=mode):
        state.unlink(missing_ok=True)
        captured.unlink(missing_ok=True)
        res = subprocess.run(
            ["bash", script, *extra_args, "trainer", "p", "reg/p/repo", _BASE],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "EXTRA_TRAINER_PYTHONS": extra,
            },
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(expected_arg, captured.read_text())

  def test_build_script_handles_readonly_context_and_stale_wheel(self):
    """Copies a 0555 tree cleanly, replaces stale wheels, and leaves no tmp."""
    tmp = tempfile.TemporaryDirectory()
    root = pathlib.Path(tmp.name, "env")

    def cleanup():
      for dirpath, _, _ in os.walk(root):
        os.chmod(dirpath, 0o755)
      tmp.cleanup()

    self.addCleanup(cleanup)
    (root / "scripts").mkdir(parents=True)
    (root / "docker" / "driver").mkdir(parents=True)
    (root / "docker" / "trainer" / "harbor_env_wheel").mkdir(parents=True)
    (root / "harbor_env" / "harbor").mkdir(parents=True)
    for rel in (
        "scripts/build_image.sh",
        "docker/driver/requirements.lock",
        "docker/trainer/Dockerfile",
        "docker/trainer/packages.py",
        "harbor_env/harbor/fleet.py",
    ):
      (root / rel).write_bytes((_ENV_ROOT / rel).read_bytes())
    stale = (
        root
        / "docker"
        / "trainer"
        / "harbor_env_wheel"
        / "harbor_env-0.0.0-py3-none-any.whl"
    )
    stale.write_bytes(b"stale")
    # Make docker/ subdirectories read-only (0555), like Piper snapshots.
    for d in (
        root / "docker" / "trainer" / "harbor_env_wheel",
        root / "docker" / "trainer",
        root / "docker" / "driver",
        root / "docker",
    ):
      os.chmod(d, 0o555)

    wheel = pathlib.Path(tmp.name, "harbor_env-0.1.0-py3-none-any.whl")
    wheel.write_bytes(b"fresh")
    fake_bin = pathlib.Path(tmp.name, "bin")
    fake_bin.mkdir()
    submitted = pathlib.Path(tmp.name, "submitted.txt")
    state = pathlib.Path(tmp.name, "built")
    gcloud = fake_bin / "gcloud"
    gcloud.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'if [[ "$1" == artifacts ]]; then\n'
        f'  if [[ -f "{state}" ]]; then\n'
        '    echo "sha256:'
        + "a" * 64
        + '"\n'
        "    exit 0\n"
        "  fi\n"
        "  exit 1\n"
        "fi\n"
        'if [[ "$1" == builds ]]; then\n'
        '  ctx="${@: -1}"\n'
        f'  ls -1 "${{ctx}}/trainer/harbor_env_wheel" > "{submitted}"\n'
        f'  touch "{state}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n"
    )
    os.chmod(gcloud, 0o755)
    work_tmp = pathlib.Path(tmp.name, "work_tmp")
    work_tmp.mkdir()
    res = subprocess.run(
        [
            "bash",
            str(root / "scripts" / "build_image.sh"),
            "trainer",
            "p",
            "reg/p/repo",
            _BASE,
            str(wheel),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
            "TMPDIR": str(work_tmp),
        },
    )
    self.assertEqual(res.returncode, 0, res.stderr)
    self.assertEqual(
        res.stdout.strip(), "reg/p/repo/harbor-env-trainer@sha256:" + "a" * 64
    )
    self.assertEqual(
        submitted.read_text().splitlines(),
        ["harbor_env-0.1.0-py3-none-any.whl"],
    )
    # The EXIT trap removed both the temp config and the copied build context.
    self.assertEqual(list(work_tmp.iterdir()), [])


if __name__ == "__main__":
  unittest.main()
