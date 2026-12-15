"""Unit tests for harbor_env.harbor.prewarm."""

# Tests compare against the image URL of a real trial environment.
# pylint: disable=protected-access

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

_ENV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
if (
    importlib.util.find_spec("harbor_env") is None
    and _ENV_ROOT not in sys.path
):
  sys.path.append(_ENV_ROOT)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
  sys.path.append(_TESTS_DIR)

# pylint: disable=g-import-not-at-top
import fake_kubernetes

# Must run before harbor.environments.gke is first imported.
fake_kubernetes.install()

from harbor_env.harbor import agent_sandbox_env
from harbor_env.harbor import fleet as fleet_lib
from harbor_env.harbor import prewarm

# pylint: enable=g-import-not-at-top

_ENV_KWARGS = {
    "cluster_name": "sandbox-cluster",
    "region": "us-central1",
    "namespace": "harbor-env",
    "registry_location": "us-central1",
    "registry_name": "trellis-tasks",
    "project_id": "test-project",
    "run_id": "run-1",
}


def _write_task(
    root: pathlib.Path,
    dirname: str,
    *,
    name: str | None = None,
    dockerfile: str | None = "FROM python:3.12-slim\n",
    compose: bool = False,
    docker_image: str | None = None,
    verifier_dockerfile: str | None = None,
) -> pathlib.Path:
  """Writes a minimal Harbor task directory and returns it."""
  task_dir = root / dirname
  (task_dir / "environment").mkdir(parents=True)
  (task_dir / "tests").mkdir()
  (task_dir / "instruction.md").write_text("Say hello.\n")
  (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
  if dockerfile is not None:
    (task_dir / "environment" / "Dockerfile").write_text(dockerfile)
  if compose:
    (task_dir / "environment" / "docker-compose.yaml").write_text(
        "services: {}\n"
    )
  (task_dir / "task.toml").write_text(
      'schema_version = "1.4"\n\n'
      f'[task]\nname = "trellis-test/{name or dirname}"\n\n'
      "[environment]\ncpus = 1\nmemory_mb = 1024\nstorage_mb = 1024\n"
      + (f'docker_image = "{docker_image}"\n' if docker_image else "")
      + (
          '\n[verifier]\nenvironment_mode = "separate"\n'
          if verifier_dockerfile
          else ""
      )
  )
  if verifier_dockerfile:
    (task_dir / "tests" / "Dockerfile").write_text(verifier_dockerfile)
  return task_dir


class DiscoverTaskDirsTest(unittest.TestCase):
  """Tests for discover_task_dirs."""

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

  def test_task_dir_and_parent_dir(self):
    a = _write_task(self.root / "set", "a")
    b = _write_task(self.root / "set", "b")
    (self.root / "set" / "not-a-task").mkdir()
    single = _write_task(self.root, "single")
    self.assertEqual(
        prewarm.discover_task_dirs([self.root / "set", single, a]),
        sorted([a.resolve(), b.resolve(), single.resolve()]),
    )

  def test_errors(self):
    with self.assertRaisesRegex(ValueError, "not a directory"):
      prewarm.discover_task_dirs([self.root / "missing"])
    (self.root / "empty").mkdir()
    with self.assertRaisesRegex(ValueError, "no Harbor tasks"):
      prewarm.discover_task_dirs([self.root / "empty"])


class SelectByJobConfigTest(unittest.TestCase):
  """Tests for select_by_job_config."""

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.dirs = [
        _write_task(self.root, n) for n in ("a-1", "a-2", "b-1", "b-2")
    ]

  def _config(self, text: str) -> pathlib.Path:
    path = self.root / "job.yaml"
    path.write_text(text)
    return path

  def test_selects_listed_and_globbed_tasks_minus_excludes(self):
    config = self._config(
        "datasets:\n"
        "  - name: d\n"
        "    task_names: [a-1, 'b-*']\n"
        "    exclude_task_names: [b-2]\n"
    )
    selected = prewarm.select_by_job_config(self.dirs, config)
    self.assertEqual([d.name for d in selected], ["a-1", "b-1"])

  def test_dataset_without_task_names_selects_all(self):
    config = self._config("datasets:\n  - name: d\n")
    self.assertEqual(prewarm.select_by_job_config(self.dirs, config), self.dirs)

  def test_matches_directory_names_like_harbor(self):
    """`[task].name` may differ from the directory name Harbor filters on."""
    renamed = _write_task(self.root, "c-1", name="swebench-verified__c-1")
    dirs = [*self.dirs, renamed]
    selected = prewarm.select_by_job_config(
        dirs, self._config("datasets:\n  - name: d\n    task_names: [c-1]\n")
    )
    self.assertEqual(selected, [renamed])
    excluded = prewarm.select_by_job_config(
        dirs,
        self._config(
            "datasets:\n  - name: d\n    exclude_task_names: [c-1, 'a-*']\n"
        ),
    )
    self.assertEqual([d.name for d in excluded], ["b-1", "b-2"])

  def test_package_tasks_also_match_org_name(self):
    # _write_task names tasks `trellis-test/<name>`.
    pkg = _write_task(self.root, "x", name="pkg-task")
    selected = prewarm.select_by_job_config(
        [*self.dirs, pkg],
        self._config(
            "datasets:\n  - name: org/ds\n"
            "    task_names: [trellis-test/pkg-task]\n"
        ),
    )
    self.assertEqual(selected, [pkg])

  def test_duplicate_short_names_reach_build_manifest(self):
    """Selection keeps every directory, so build_manifest's check fires."""
    a = _write_task(self.root / "x", "a", name="same")
    b = _write_task(self.root / "y", "b", name="same")
    config = self._config("datasets:\n  - name: d\n")
    self.assertEqual(prewarm.select_by_job_config([a, b], config), [a, b])

  def test_errors(self):
    """Missing tasks, empty selections and unsupported features fail."""
    cases = {
        "not found": "datasets:\n  - name: d\n    task_names: [c-1]\n",
        "no datasets": "{}\n",
        "selects no tasks": "datasets:\n  - name: d\n    task_names: ['z-*']\n",
        "exactly one dataset": "datasets:\n  - name: d\n  - name: e\n",
        "no top-level tasks": (
            "datasets:\n  - name: d\ntasks:\n  - path: /tmp/t\n"
        ),
        "n_tasks": "datasets:\n  - name: d\n    n_tasks: 2\n",
    }
    for message, text in cases.items():
      with self.subTest(message=message):
        with self.assertRaisesRegex(ValueError, message):
          prewarm.select_by_job_config(self.dirs, self._config(text))


class ParseEnvKwargsTest(unittest.TestCase):
  """Tests for parse_env_kwargs."""

  def test_parses_like_harbor(self):
    """Values parse as JSON when possible, else as stripped strings."""
    self.assertEqual(
        prewarm.parse_env_kwargs([
            "namespace=ns",
            "max_concurrent=64",
            'node_selector={"a": "b"}',
            "run_id= run-1 ",
            "in_cluster=true",
            "url=a=b",
        ]),
        {
            "namespace": "ns",
            "max_concurrent": 64,
            "node_selector": {"a": "b"},
            "run_id": "run-1",
            "in_cluster": True,
            "url": "a=b",
        },
    )
    self.assertEqual(prewarm.parse_env_kwargs(None), {})
    with self.assertRaisesRegex(ValueError, "key=value"):
      prewarm.parse_env_kwargs(["novalue"])


class BuildManifestTest(unittest.IsolatedAsyncioTestCase):
  """Tests for build_manifest with image checks and builds stubbed."""

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.work = self.root / "work"
    self.work.mkdir()
    # Building must never create or touch a fleet.
    fleet_lib.set_factories_for_testing(
        mock.Mock(side_effect=AssertionError("fleet created")),
        mock.Mock(side_effect=AssertionError("task created")),
    )
    self.addCleanup(fleet_lib.set_factories_for_testing)
    cls = agent_sandbox_env.AgentSandboxEnvironment
    self.image_exists = self.enterContext(
        mock.patch.object(cls, "_image_exists", autospec=True)
    )
    self.build = self.enterContext(
        mock.patch.object(cls, "_build_and_push_image", autospec=True)
    )

  async def test_builds_only_missing_images(self):
    """Only tasks whose image is missing are built; all get manifest rows."""
    tasks = [
        _write_task(self.root / "set", n, dockerfile=f"FROM img-{n}\n")
        for n in ("a", "b", "c")
    ]
    built = []

    async def exists(env):
      return env.environment_name != "b"

    async def build(env):
      built.append(env.environment_name)

    self.image_exists.side_effect = exists
    self.build.side_effect = build

    result = await prewarm.build_manifest(
        tasks, _ENV_KWARGS, work_dir=self.work, parallelism=2
    )

    self.assertEqual(built, ["b"])
    self.assertEqual(list(result.manifest), ["a", "b", "c"])
    for name, image in result.manifest.items():
      self.assertTrue(
          image.startswith(
              f"us-central1-docker.pkg.dev/test-project/trellis-tasks/{name}:"
          ),
          image,
      )
    # Content-hash tags: different Dockerfiles give different images.
    self.assertEqual(len(set(result.manifest.values())), 3)
    self.assertEqual(result.skipped, {})
    self.assertEqual(result.failed, {})

  async def test_image_url_matches_the_trial_environment(self):
    """The manifest image equals the one a real trial would claim."""
    (task,) = [_write_task(self.root, "a")]
    self.image_exists.return_value = True
    result = await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work
    )
    trial_paths = prewarm.TrialPaths(trial_dir=self.root / "trial")
    trial_paths.mkdir()
    harbor_task = prewarm.Task(task)
    env = agent_sandbox_env.AgentSandboxEnvironment(
        environment_dir=harbor_task.paths.environment_dir,
        environment_name=harbor_task.short_name,
        session_id="a__real-trial",
        trial_paths=trial_paths,
        task_env_config=harbor_task.config.environment,
        **_ENV_KWARGS,
    )
    self.assertEqual(result.manifest["a"], env._get_image_url())

  async def test_force_build_rebuilds(self):
    task = _write_task(self.root, "a")
    await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work, force_build=True
    )
    self.build.assert_awaited_once()

  async def test_force_build_over_docker_image_warns(self):
    """--force-build picks the Dockerfile, so the run must force builds too."""
    task = _write_task(self.root, "both", docker_image="docker.io/org/img:1")
    with self.assertLogs(prewarm._LOG, "WARNING") as logs:
      result = await prewarm.build_manifest(
          [task], _ENV_KWARGS, work_dir=self.work, force_build=True
      )
    self.build.assert_awaited_once()
    self.assertNotEqual(result.manifest["both"], "docker.io/org/img:1")
    self.assertIn("must also use --force-build", logs.output[0])
    self.image_exists.assert_not_awaited()

  async def test_prebuilt_images_are_listed_not_built(self):
    """A docker_image task gets its image verbatim if it is in the registry."""
    image = (
        "us-central1-docker.pkg.dev/test-project/mirror/sweb@sha256:" + "b" * 64
    )
    task = _write_task(self.root, "pre", dockerfile=None, docker_image=image)
    self.image_exists.return_value = True
    result = await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work
    )
    self.assertEqual(result.manifest, {"pre": image})
    self.build.assert_not_awaited()

  async def test_missing_prebuilt_images_fail_without_a_build(self):
    task = _write_task(
        self.root, "pre", dockerfile=None, docker_image="docker.io/org/img:1"
    )
    self.image_exists.return_value = False
    result = await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work
    )
    self.assertEqual(result.manifest, {})
    self.assertIn("docker.io/org/img:1", result.failed["pre"])
    self.assertIn("copy it there first", result.failed["pre"])
    self.build.assert_not_awaited()

  async def test_separate_verifier_image_is_built_and_listed(self):
    """A tests/Dockerfile verifier gets its own `<task>__verifier` entry."""
    task = _write_task(
        self.root, "sep", verifier_dockerfile="FROM verifier-base\n"
    )
    self.image_exists.return_value = False
    built = []

    async def build(env):
      built.append(env.environment_dir.name)

    self.build.side_effect = build
    result = await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work
    )
    self.assertEqual(sorted(built), ["environment", "tests"])
    self.assertEqual(list(result.manifest), ["sep", "sep__verifier"])
    # Same environment_name (as Harbor creates it), different content hash.
    self.assertNotEqual(
        result.manifest["sep"], result.manifest["sep__verifier"]
    )
    for image in result.manifest.values():
      self.assertIn("/trellis-tasks/sep:", image)

  async def test_shared_verifier_needs_no_extra_image(self):
    task = _write_task(self.root, "shared")
    self.image_exists.return_value = True
    result = await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work
    )
    self.assertEqual(list(result.manifest), ["shared"])

  async def test_compose_tasks_are_skipped(self):
    task = _write_task(self.root, "multi", compose=True)
    result = await prewarm.build_manifest(
        [task], _ENV_KWARGS, work_dir=self.work
    )
    self.assertEqual(result.manifest, {})
    self.assertIn("docker-compose", result.skipped["multi"])
    self.image_exists.assert_not_awaited()

  async def test_build_failures_are_reported(self):
    """A failed build is reported and does not stop other tasks."""
    tasks = [_write_task(self.root / "set", n) for n in ("ok", "bad")]
    self.image_exists.return_value = False

    async def build(env):
      if env.environment_name == "bad":
        raise RuntimeError("Cloud Build quota exceeded")

    self.build.side_effect = build
    result = await prewarm.build_manifest(
        tasks, _ENV_KWARGS, work_dir=self.work
    )
    self.assertEqual(list(result.manifest), ["ok"])
    self.assertEqual(
        result.failed, {"bad": "RuntimeError: Cloud Build quota exceeded"}
    )

  async def test_duplicate_short_names_and_bad_parallelism_raise(self):
    a = _write_task(self.root / "x", "a", name="same")
    b = _write_task(self.root / "y", "b", name="same")
    with self.assertRaisesRegex(ValueError, "share the short name"):
      await prewarm.build_manifest([a, b], _ENV_KWARGS, work_dir=self.work)
    with self.assertRaisesRegex(ValueError, "parallelism"):
      await prewarm.build_manifest(
          [a], _ENV_KWARGS, work_dir=self.work, parallelism=0
      )


class MainTest(unittest.TestCase):
  """Tests for the CLI entry point."""

  def test_writes_manifest_and_exit_code(self):
    """main writes the manifest and exits 1 when any task failed."""
    root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    task = _write_task(root, "a")
    out = root / "manifest.json"
    ek = [f"--ek={k}={v}" for k, v in _ENV_KWARGS.items()]
    cls = agent_sandbox_env.AgentSandboxEnvironment
    with mock.patch.object(
        cls, "_image_exists", autospec=True, return_value=True
    ):
      self.assertEqual(
          prewarm.main(["-p", str(task), "--out", str(out), *ek]), 0
      )
    manifest = json.loads(out.read_text())
    self.assertEqual(list(manifest), ["a"])

    with mock.patch.object(
        cls,
        "_image_exists",
        autospec=True,
        side_effect=RuntimeError("gcloud missing"),
    ):
      self.assertEqual(
          prewarm.main(["-p", str(task), "--out", str(out), *ek]), 1
      )
    self.assertEqual(json.loads(out.read_text()), {})

  def test_quarantined_tasks_are_skipped(self):
    """--quarantine skips tasks the admission gate rejected."""
    root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    tasks = root / "tasks"
    for name in ("a", "b", "c"):
      _write_task(tasks, name)
    quarantine = root / "quarantine.json"
    quarantine.write_text(
        json.dumps({
            "admitted": ["a"],
            "quarantined": {
                "b": {"reason": "nop_pass", "oracle": [1], "nop": [1]}
            },
        })
    )
    out = root / "manifest.json"
    ek = [f"--ek={k}={v}" for k, v in _ENV_KWARGS.items()]
    cls = agent_sandbox_env.AgentSandboxEnvironment
    stdout = io.StringIO()
    with mock.patch.object(
        cls, "_image_exists", autospec=True, return_value=True
    ), contextlib.redirect_stdout(stdout):
      code = prewarm.main([
          "-p",
          str(tasks),
          "--out",
          str(out),
          "--quarantine",
          str(quarantine),
          *ek,
      ])
    self.assertEqual(code, 0)
    self.assertEqual(list(json.loads(out.read_text())), ["a"])
    self.assertIn("skipped b: quarantined (nop_pass)", stdout.getvalue())
    # Fail closed: a task the gate never judged is not built either.
    self.assertIn(
        "skipped c: not admitted (no Oracle/Nop result)", stdout.getvalue()
    )


if __name__ == "__main__":
  unittest.main()
