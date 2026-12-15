"""Unit tests for harbor_env.harbor.eval_jobset."""

# The reaper contract test calls cluster_reaper.py's own matching helpers.
# pylint: disable=protected-access

from __future__ import annotations

import base64
import importlib.util
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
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

# pylint: disable=g-import-not-at-top
from harbor_env.harbor import eval_jobset
from harbor_env.harbor import fleet as fleet_lib

# pylint: enable=g-import-not-at-top

_EK = {
    "cluster_name": "sandbox-cluster",
    "region": "us-central1",
    "project_id": "cluster-project",
    "image_project_id": "image-project",
    "registry_location": "us-central1",
    "registry_name": "trellis",
    "namespace": "trellis",
    "run_id": "gj-smoke",
    "max_concurrent": 64,
    "node_selector": {"cloud.google.com/gke-nodepool": "sandbox-pool"},
}


def _harbor_command(script: str) -> list[str]:
  """Returns the `harbor run` argv from a driver script."""
  (line,) = [
      l.strip()
      for l in script.splitlines()
      if l.strip().startswith(
          "/opt/harbor-venv/bin/python -m harbor_env.harbor.compat "
      )
  ]
  return shlex.split(line.removesuffix(" &"))


def _build(**overrides):
  """Builds the resources with test defaults, overridden by `overrides`."""
  kwargs = {
      "name_prefix": "gj-smoke",
      "namespace": "trellis",
      "image": "reg/driver:latest",
      "service_account": "workload-sa",
      "wheel_filename": "harbor_env-0.1.0-py3-none-any.whl",
      "wheel_bytes": b"PK\x03\x04wheel",
      "harbor_args": ["-d", "swebench-verified", "-a", "oracle", "-n", "50"],
      "env_kwargs": _EK,
      "manifest": {"task-a": "reg/img:1"},
  }
  kwargs.update(overrides)
  return eval_jobset.build_resources(**kwargs)


class BuildResourcesTest(unittest.TestCase):
  """Tests for the ConfigMap / JobSet manifests."""

  def test_jobset_follows_the_reaper_eval_convention(self):
    """JobSet `<prefix>-eval` and claims created-by `<prefix>-eval` match."""
    config_map, jobset = _build()
    self.assertEqual(jobset["metadata"]["name"], "gj-smoke-eval")
    self.assertEqual(jobset["apiVersion"], "jobset.x-k8s.io/v1alpha2")
    self.assertEqual(jobset["spec"]["failurePolicy"], {"maxRestarts": 0})
    (job,) = jobset["spec"]["replicatedJobs"]
    self.assertEqual(job["replicas"], 1)
    self.assertEqual(job["template"]["spec"]["backoffLimit"], 0)
    pod = job["template"]["spec"]["template"]["spec"]
    self.assertEqual(pod["serviceAccountName"], "workload-sa")
    self.assertEqual(pod["restartPolicy"], "Never")
    self.assertEqual(
        pod["volumes"][0]["configMap"]["name"], config_map["metadata"]["name"]
    )
    script = pod["containers"][0]["args"][0]
    self.assertIn("--ek created_by=gj-smoke-eval", script)
    self.assertIn("--ek in_cluster=true", script)

  def test_config_map_ships_wheel_and_manifest(self):
    config_map, _ = _build()
    self.assertEqual(config_map["metadata"]["name"], "gj-smoke-eval-files")
    self.assertEqual(
        base64.b64decode(
            config_map["binaryData"]["harbor_env-0.1.0-py3-none-any.whl"]
        ),
        b"PK\x03\x04wheel",
    )
    self.assertEqual(
        json.loads(config_map["data"]["manifest.json"]), {"task-a": "reg/img:1"}
    )

  def test_driver_script(self):
    """The script installs pinned deps in a venv and runs stock harbor run."""
    _, jobset = _build()
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    script = pod["spec"]["containers"][0]["args"][0]
    lines = script.strip().splitlines()
    self.assertEqual(lines[0], "set -euo pipefail")
    self.assertLess(
        lines.index("unset PYTHONPATH"),
        lines.index("python3 -m venv /opt/harbor-venv"),
    )
    self.assertIn("'harbor[gke]==0.24.0'", script)
    self.assertIn(
        f"agent-sandbox.git@{fleet_lib.AGENT_SANDBOX_COMMIT}"
        "#subdirectory=examples/agent-sandbox-rl",
        script,
    )
    self.assertIn(
        "--no-deps /harbor-env/harbor_env-0.1.0-py3-none-any.whl", script
    )
    harbor = _harbor_command(script)
    self.assertIn('==== $f"; cat "$f"', script)
    self.assertIn("jobs/*/*/result.json", script)
    self.assertIn(
        "/opt/harbor-venv/bin/python -m agent_sandbox_rl.reaper --in-cluster"
        " --namespace trellis --run-id gj-smoke ||",
        script,
    )
    self.assertEqual(lines[-1], 'exit "$rc"')
    self.assertEqual(
        harbor[:4],
        [
            "/opt/harbor-venv/bin/python",
            "-m",
            "harbor_env.harbor.compat",
            "run",
        ],
    )
    self.assertEqual(
        harbor[4:10], ["-d", "swebench-verified", "-a", "oracle", "-n", "50"]
    )
    self.assertEqual(harbor[-1], "-y")
    self.assertIn(
        "harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment", harbor
    )
    eks = [harbor[i + 1] for i, a in enumerate(harbor) if a == "--ek"]
    self.assertIn("image_project_id=image-project", eks)
    # Expanded by bash from the downward-API env at run time.
    self.assertIn(
        "owner_pod=${TRELLIS_DRIVER_POD_NAME}:${TRELLIS_DRIVER_POD_UID}", eks
    )
    self.assertIn("max_concurrent=64", eks)
    self.assertIn(
        'node_selector={"cloud.google.com/gke-nodepool":"sandbox-pool"}',
        eks,
    )
    self.assertIn("task_manifest=/harbor-env/manifest.json", eks)

  def test_keep_alive_sleeps_after_the_reaper(self):
    """keep_alive_sec keeps the pod up after reaping, then exits with rc."""
    _, jobset = _build(keep_alive_sec=600)
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    lines = pod["spec"]["containers"][0]["args"][0].strip().splitlines()
    reaper = next(
        i for i, l in enumerate(lines) if "agent_sandbox_rl.reaper" in l
    )
    self.assertEqual(
        lines.index(
            '[ "$stopping" -eq 1 ] || { sleep 600 & wait $! || true; }'
        ),
        reaper + 2,
    )
    self.assertEqual(lines[-1], 'exit "$rc"')
    _, default = _build()
    script = default["spec"]["replicatedJobs"][0]["template"]["spec"]
    self.assertNotIn(
        "sleep", script["template"]["spec"]["containers"][0]["args"][0]
    )

  def _signal_script(self, setup: str, harbor: str) -> str:
    """The driver script's trap and Harbor block with fakes for both steps.

    Args:
      setup: Shell line standing in for the venv and pip steps.
      harbor: Shell line standing in for `harbor run ... &`.

    Returns:
      A script that prints "after harbor rc=<rc>" at the end.
    """
    _, jobset = _build()
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertEqual(pod["spec"]["terminationGracePeriodSeconds"], 180)
    lines = pod["spec"]["containers"][0]["args"][0].splitlines()
    trap = lines[lines.index("stopping=0") : lines.index("stopping=0") + 3]
    self.assertTrue(trap[2].startswith("trap "))
    block = lines[lines.index("rc=0") : lines.index("fi") + 1]
    (i,) = [i for i, l in enumerate(block) if l.endswith(" &")]
    block[i] = f"  {harbor}"
    block.insert(block.index("  harbor_pid=$!") + 2, "  echo ready")
    return "\n".join(trap + [setup] + block + ['echo "after harbor rc=$rc"'])

  def _run_with_sigterm(self, script: str, wait_for: str) -> str:
    """Runs `script`, sends SIGTERM after it prints `wait_for`, returns output."""
    with subprocess.Popen(
        ["bash", "-c", script], stdout=subprocess.PIPE, text=True
    ) as proc:
      self.assertEqual(proc.stdout.readline(), f"{wait_for}\n")
      start_time = time.monotonic()
      proc.send_signal(signal.SIGTERM)
      out = proc.stdout.read()
      self.assertEqual(proc.wait(timeout=10), 0)
    self.assertLess(time.monotonic() - start_time, 10)
    return out

  def test_sigterm_stops_harbor_then_the_script_goes_on(self):
    """SIGTERM reaches Harbor at once, and the reaper step still runs."""
    script = self._signal_script(":", "sleep 60 &")
    out = self._run_with_sigterm(script, "ready")
    # 143 = killed by SIGTERM.
    self.assertEqual(out, "after harbor rc=143\n")

  def test_sigterm_during_setup_skips_harbor(self):
    """A SIGTERM during setup is kept, and Harbor never starts."""
    script = self._signal_script(
        "echo setup; sleep 1", "touch harbor-started; sleep 60 &"
    )
    with tempfile.TemporaryDirectory() as tmp:
      out = self._run_with_sigterm(f"cd {shlex.quote(tmp)}\n{script}", "setup")
      self.assertFalse(os.path.exists(os.path.join(tmp, "harbor-started")))
    self.assertEqual(
        out,
        "SIGTERM during setup; not starting Harbor\nafter harbor rc=143\n",
    )

  def test_dataset_snapshot_is_fetched_checked_and_run_with_p(self):
    """--dataset-uri: install gcsfs, fetch + check, then harbor run -p."""
    uri = "gs://b/datasets/harbor/swev/1.0"
    _, jobset = _build(dataset_uri=uri, harbor_args=["-a", "oracle"])
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    lines = pod["spec"]["containers"][0]["args"][0].splitlines()
    fetch = lines.index(
        "/opt/harbor-venv/bin/python -m harbor_env.harbor.datasets fetch"
        f" {uri} /tmp/trellis-tasks"
    )
    self.assertIn('pip install --quiet gcsfs "fsspec==$(', lines[fetch - 1])
    self.assertIn("print(fsspec.__version__)", lines[fetch - 1])
    self.assertLess(fetch, lines.index('echo "driver ready after ${SECONDS}s"'))
    harbor = _harbor_command(pod["spec"]["containers"][0]["args"][0])
    self.assertEqual(harbor[4:8], ["-p", "/tmp/trellis-tasks", "-a", "oracle"])
    self.assertNotIn("-c", harbor)

  def test_prebuilt_image_reads_gcs_snapshots_without_installing(self):
    """The prebuilt image has gcsfs, so gs:// needs no install and no index."""
    uri = "gs://b/datasets/harbor/swev/1.0"
    _, jobset = _build(dataset_uri=uri, prebuilt_image=True)
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    script = pod["spec"]["containers"][0]["args"][0]
    lines = script.splitlines()
    self.assertNotIn("gcsfs", script)
    self.assertEqual(
        [l for l in lines if " -m pip install " in l],
        [
            "/opt/harbor-venv/bin/python -m pip install --quiet --no-deps"
            " /harbor-env/harbor_env-0.1.0-py3-none-any.whl"
        ],
    )
    self.assertIn(
        "/opt/harbor-venv/bin/python -m harbor_env.harbor.datasets fetch"
        f" {uri} /tmp/trellis-tasks",
        lines,
    )
    args = eval_jobset._parse_args([
        "--name-prefix",
        "gj-smoke",
        "--namespace",
        "trellis",
        "--image",
        "img",
        "--service-account",
        "sa",
        "--wheel",
        "harbor_env-0.1.0-py3-none-any.whl",
        "--prebuilt-image",
        "--dataset-uri",
        uri,
        "--",
        "-a",
        "oracle",
    ])
    self.assertTrue(args.prebuilt_image)
    self.assertEqual(args.dataset_uri, uri)

  def test_dataset_snapshot_and_job_config_are_exclusive(self):
    with self.assertRaisesRegex(ValueError, "not both"):
      _build(dataset_uri="gs://b/ds/1.0", job_config="datasets: []\n")
    _, plain = _build()
    self.assertNotIn(
        "harbor_env.harbor.datasets",
        plain["spec"]["replicatedJobs"][0]["template"]["spec"]["template"][
            "spec"
        ]["containers"][0]["args"][0],
    )

  def test_run_id_and_namespace_default_for_the_reaper(self):
    """Without --ek run_id / namespace, the prefix and namespace are used."""
    ek = {k: v for k, v in _EK.items() if k not in ("run_id", "namespace")}
    _, jobset = _build(env_kwargs=ek, name_prefix="gj-other")
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    script = pod["spec"]["containers"][0]["args"][0]
    eks = [
        a
        for i, a in enumerate(_harbor_command(script))
        if i and _harbor_command(script)[i - 1] == "--ek"
    ]
    self.assertIn("run_id=gj-other", eks)
    self.assertIn("namespace=trellis", eks)
    self.assertIn("--namespace trellis --run-id gj-other", script)

  def test_ek_values_round_trip_through_harbor_parsing(self):
    """Values reach harbor in a form Harbor's --ek parser reads back."""
    _, jobset = _build()
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    harbor = _harbor_command(pod["spec"]["containers"][0]["args"][0])
    eks = [harbor[i + 1] for i, a in enumerate(harbor) if a == "--ek"]
    parsed = eval_jobset.prewarm.parse_env_kwargs(eks)
    for key, value in _EK.items():
      self.assertEqual(parsed[key], value, key)

  def test_no_manifest(self):
    config_map, jobset = _build(manifest=None)
    self.assertNotIn("data", config_map)
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertNotIn("task_manifest", pod["spec"]["containers"][0]["args"][0])

  def test_quarantine_is_mounted_as_admitted_tasks(self):
    """--quarantine ships the gate file; only its admitted tasks may start."""
    config_map, jobset = _build(admission='{"admitted": [], "quarantined": {}}')
    self.assertIn("admission.json", config_map["data"])
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    harbor = _harbor_command(pod["spec"]["containers"][0]["args"][0])
    self.assertIn("admitted_tasks=/harbor-env/admission.json", harbor)
    _, no_gate = _build()
    pod = no_gate["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertNotIn("admitted_tasks", pod["spec"]["containers"][0]["args"][0])

  def test_job_config_is_mounted_and_passed_first(self):
    """A job config ships in the ConfigMap and comes before harbor_args."""
    config_map, jobset = _build(
        job_config="datasets: []\n", harbor_args=["-a", "nop"]
    )
    self.assertEqual(config_map["data"]["job.yaml"], "datasets: []\n")
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    harbor = _harbor_command(pod["spec"]["containers"][0]["args"][0])
    self.assertEqual(harbor[4:8], ["-c", "/harbor-env/job.yaml", "-a", "nop"])

  def test_cli_accepts_job_config_without_harbor_args(self):
    """The CLI needs --job-config or harbor arguments, not both."""
    root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    (root / "w.whl").write_bytes(b"PK")
    (root / "job.yaml").write_text("datasets: []\n")
    args = [
        "--name-prefix",
        "gj-x",
        "--namespace",
        "ns",
        "--image",
        "img",
        "--service-account",
        "sa",
        "--wheel",
        str(root / "w.whl"),
    ]
    with self.assertRaises(SystemExit):
      eval_jobset._parse_args(args)  # pylint: disable=protected-access
    parsed = eval_jobset._parse_args(  # pylint: disable=protected-access
        [*args, "--job-config", str(root / "job.yaml")]
    )
    self.assertEqual(parsed.harbor_args, [])

  def test_driver_placement(self):
    """Driver node selector, tolerations and resources reach the pod spec."""
    _, jobset = _build(
        node_selector={"pool": "cpu"},
        tolerations=[{"key": "k", "operator": "Exists"}],
        cpu="2",
        memory="8Gi",
    )
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertEqual(pod["spec"]["nodeSelector"], {"pool": "cpu"})
    self.assertEqual(
        pod["spec"]["tolerations"], [{"key": "k", "operator": "Exists"}]
    )
    self.assertEqual(
        pod["spec"]["containers"][0]["resources"],
        {"requests": {"cpu": "2", "memory": "8Gi"}},
    )

  def test_validation(self):
    """Bad prefixes, reserved --ek keys and bad wheel names are rejected."""
    for prefix in ("Bad", "a" * 31, "-x", "x-", "run-eval", "run-orch"):
      with self.subTest(prefix=prefix):
        with self.assertRaisesRegex(ValueError, "name_prefix"):
          _build(name_prefix=prefix)
    for key in ("created_by", "in_cluster", "task_manifest", "owner_pod"):
      with self.subTest(key=key):
        with self.assertRaisesRegex(ValueError, "launcher sets them"):
          _build(env_kwargs={**_EK, key: "x"})
    for wheel in ("../evil.whl", "harbor_env-0.1.0+g1-py3-none-any.whl"):
      with self.subTest(wheel=wheel):
        with self.assertRaisesRegex(ValueError, "wheel file name"):
          _build(wheel_filename=wheel)

  def test_driver_pod_gets_its_name_and_uid(self):
    """The downward API feeds owner_pod, so fleet resources die with the pod."""
    _, jobset = _build()
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    env = {
        e["name"]: e["valueFrom"]["fieldRef"]["fieldPath"]
        for e in pod["spec"]["containers"][0]["env"]
    }
    self.assertEqual(
        env,
        {
            "TRELLIS_DRIVER_POD_NAME": "metadata.name",
            "TRELLIS_DRIVER_POD_UID": "metadata.uid",
        },
    )

  def test_ek_namespace_must_match(self):
    """--ek namespace may repeat --namespace but never differ from it."""
    _build(env_kwargs={**_EK, "namespace": "trellis"})
    with self.assertRaisesRegex(ValueError, "must equal --namespace"):
      _build(env_kwargs={**_EK, "namespace": "other"})

  def test_oversized_config_map_is_rejected_before_anything_is_created(self):
    with self.assertRaisesRegex(ValueError, "ConfigMap"):
      _build(wheel_bytes=b"x" * 800_000)


_REAPER_REL = pathlib.Path(
    "experimental", "sandbox-monitor", "cluster_reaper.py"
)


def _find_reaper() -> pathlib.Path | None:
  """Locates cluster_reaper.py in the source tree if present."""
  here = pathlib.Path(__file__)
  candidates = [
      here.parent.parent.parent / _REAPER_REL,
      here.resolve().parents[2] / _REAPER_REL,
  ]
  return next((c for c in candidates if c.is_file()), None)


_REAPER = _find_reaper()


class PrebuiltImageTest(unittest.TestCase):
  """Tests for `--prebuilt-image` and the driver image inputs."""

  def _lock(self) -> str:
    return pathlib.Path(
        _ENV_ROOT, "docker", "driver", "requirements.lock"
    ).read_text(encoding="utf-8")

  def test_script_installs_only_the_wheel_without_an_index(self):
    """The pod installs just the wheel, with no deps and no package index."""
    _, jobset = _build(prebuilt_image=True)
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    script = pod["spec"]["containers"][0]["args"][0]
    lines = script.splitlines()
    self.assertNotIn("python3 -m venv /opt/harbor-venv", lines)
    self.assertNotIn("git+", script)
    self.assertNotIn("harbor[gke]", script)
    installs = [l for l in lines if " -m pip install " in l]
    self.assertEqual(
        installs,
        [
            "/opt/harbor-venv/bin/python -m pip install --quiet --no-deps"
            " /harbor-env/harbor_env-0.1.0-py3-none-any.whl"
        ],
    )
    self.assertLess(
        lines.index("export PIP_NO_INDEX=1"), lines.index(installs[0])
    )
    self.assertLess(
        lines.index('echo "driver ready after ${SECONDS}s"'),
        lines.index("rc=0"),
    )
    self.assertEqual(_harbor_command(script)[3], "run")

  def test_version_check_pins_harbor(self):
    """The start-up check fails on an image with another Harbor version."""
    version = eval_jobset.HARBOR_REQUIREMENT.split("==")[1]
    self.assertIn(
        f'm.version("harbor") == "{version}"', eval_jobset._CHECK_PREBUILT
    )
    compile(eval_jobset._CHECK_PREBUILT, "<check>", "exec")

  def test_cli_flag(self):
    """`--prebuilt-image` reaches the driver script."""
    with tempfile.TemporaryDirectory() as tmp:
      wheel = pathlib.Path(tmp, "harbor_env-0.1.0-py3-none-any.whl")
      wheel.write_bytes(b"wheel")
      with mock.patch.object(eval_jobset, "create_resources") as create:
        eval_jobset.main([
            "--name-prefix",
            "gj-smoke",
            "--namespace",
            "trellis",
            "--image",
            "img",
            "--service-account",
            "sa",
            "--wheel",
            str(wheel),
            "--prebuilt-image",
            "--",
            "-a",
            "nop",
        ])
    _, jobset = create.call_args.args
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertIn("PIP_NO_INDEX=1", pod["spec"]["containers"][0]["args"][0])

  def test_lock_pins_everything_with_hashes(self):
    """Every pin has a hash, so `pip install --require-hashes` accepts it."""
    pins = re.findall(
        r"^([A-Za-z0-9_.-]+)==\S+((?: \\\n +--hash=sha256:[0-9a-f]{64})+)",
        self._lock(),
        re.M,
    )
    entries = re.findall(r"^[A-Za-z0-9_.-]+[=<>!~]", self._lock(), re.M)
    self.assertGreater(len(pins), 50)
    self.assertEqual(len(pins), len(entries))

  def test_lock_matches_requirements_and_harbor_pin(self):
    """The lock pins every requirements.in entry and eval_jobset's Harbor."""
    lock = self._lock()
    harbor = eval_jobset.HARBOR_REQUIREMENT.split("==")[1]
    self.assertRegex(lock, rf"(?m)^harbor=={re.escape(harbor)} ")
    self.assertRegex(lock, r"(?m)^mini-swe-agent==2\.4\.6 ")
    requirements = pathlib.Path(
        _ENV_ROOT, "docker", "driver", "requirements.in"
    ).read_text(encoding="utf-8")
    pinned = {
        re.sub(r"[-_.]+", "-", n).lower()
        for n in re.findall(r"(?m)^([A-Za-z0-9_.-]+)==", lock)
    }
    for line in requirements.splitlines():
      if line and not line.startswith("#"):
        name = re.match(r"[A-Za-z0-9_.-]+", line).group(0)
        self.assertIn(re.sub(r"[-_.]+", "-", name).lower(), pinned, line)

  def test_build_script_dry_run(self):
    """The build script tags by input hash and uses fleet's commit."""
    out = subprocess.run(
        [
            "bash",
            os.path.join(_ENV_ROOT, "scripts", "build_image.sh"),
            "--dry-run",
            "driver",
            "build-project",
            "region-docker.pkg.dev/build-project/repo/",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    self.assertRegex(
        out,
        r"^would build region-docker\.pkg\.dev/build-project/repo/"
        r"harbor-env-driver:[0-9a-f]{16} \(base python:3\.12-slim,"
        rf" agent-sandbox {fleet_lib.AGENT_SANDBOX_COMMIT}\)$",
    )


@unittest.skipIf(
    _REAPER is None and "TEST_SRCDIR" not in os.environ,
    "cluster_reaper.py is only available in the Trellis source tree",
)
class ReaperContractTest(unittest.TestCase):
  """Checks the naming against cluster_reaper.py's own ownership rules."""

  def setUp(self):
    super().setUp()
    # Under Blaze the file is a declared data dependency; never skip there.
    self.assertIsNotNone(_REAPER, "cluster_reaper.py missing from runfiles")
    spec = importlib.util.spec_from_file_location("cluster_reaper_ut", _REAPER)
    self.reaper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(self.reaper)

  def _owner(self, created_by: str) -> str:
    claim = {"metadata": {"labels": {self.reaper.CREATED_BY_LABEL: created_by}}}
    return self.reaper.owner_run_prefix(claim)

  def test_reaper_keeps_claims_of_the_eval_jobset(self):
    """Claims labelled by the driver belong to its active JobSet."""
    name = eval_jobset.jobset_name("gj-smoke")
    active = {self.reaper.extract_run_prefix(name)}
    self.assertTrue(self.reaper._is_owner_active(self._owner(name), active))

  def test_default_label_has_no_owning_jobset(self):
    """Without created_by, claims would be reaped in a watched namespace."""
    active = {self.reaper.extract_run_prefix(eval_jobset.jobset_name("gj"))}
    self.assertFalse(
        self.reaper._is_owner_active(self._owner("harbor-env"), active)
    )


class CreateResourcesTest(unittest.TestCase):
  """Tests for create_resources with fake Kubernetes APIs."""

  def test_creates_jobset_then_owned_config_map(self):
    """The ConfigMap is owned by the created JobSet so it is GC'd with it."""
    config_map, jobset = _build()
    custom = mock.Mock()
    custom.create_namespaced_custom_object.return_value = {
        "metadata": {"uid": "uid-123"}
    }
    core = mock.Mock()
    eval_jobset.create_resources(
        config_map, jobset, core_api=core, custom_api=custom
    )
    custom.create_namespaced_custom_object.assert_called_once_with(
        group="jobset.x-k8s.io",
        version="v1alpha2",
        namespace="trellis",
        plural="jobsets",
        body=jobset,
    )
    body = core.create_namespaced_config_map.call_args.kwargs["body"]
    self.assertEqual(
        body["metadata"]["ownerReferences"],
        [{
            "apiVersion": "jobset.x-k8s.io/v1alpha2",
            "kind": "JobSet",
            "name": "gj-smoke-eval",
            "uid": "uid-123",
            "controller": True,
        }],
    )
    self.assertNotIn("ownerReferences", config_map["metadata"])

  def test_failed_config_map_deletes_the_jobset(self):
    """A JobSet without its ConfigMap would never start or be reaped."""
    config_map, jobset = _build()
    custom = mock.Mock()
    custom.create_namespaced_custom_object.return_value = {
        "metadata": {"uid": "uid-123"}
    }
    core = mock.Mock()
    core.create_namespaced_config_map.side_effect = RuntimeError("409")
    for delete_error in (None, RuntimeError("api down")):
      with self.subTest(delete_error=delete_error):
        custom.delete_namespaced_custom_object.reset_mock()
        custom.delete_namespaced_custom_object.side_effect = delete_error
        with self.assertRaisesRegex(RuntimeError, "409"):
          eval_jobset.create_resources(
              config_map, jobset, core_api=core, custom_api=custom
          )
        custom.delete_namespaced_custom_object.assert_called_once_with(
            group="jobset.x-k8s.io",
            version="v1alpha2",
            namespace="trellis",
            plural="jobsets",
            name="gj-smoke-eval",
        )


class MainTest(unittest.TestCase):
  """Tests for the CLI entry point."""

  def setUp(self):
    super().setUp()
    self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
    self.wheel = self.tmp / "harbor_env-0.1.0-py3-none-any.whl"
    self.wheel.write_bytes(b"wheel")
    self.manifest = self.tmp / "m.json"
    self.manifest.write_text('{"task-a": "reg/img:1"}')

  def _argv(self, *extra):
    return [
        "--name-prefix",
        "gj-smoke",
        "--namespace",
        "trellis",
        "--image",
        "img",
        "--service-account",
        "sa",
        "--wheel",
        str(self.wheel),
        "--manifest",
        str(self.manifest),
        "--ek",
        "namespace=trellis",
        "--ek",
        "max_concurrent=8",
        "--driver-node-selector",
        "pool=cpu",
        *extra,
        "--",
        "-d",
        "swebench-verified",
        "-a",
        "nop",
    ]

  def test_dry_run_prints_resources(self):
    with mock.patch("sys.stdout") as stdout:
      self.assertEqual(eval_jobset.main(self._argv("--dry-run")), 0)
    printed = "".join(c.args[0] for c in stdout.write.call_args_list)
    items = json.loads(printed)["items"]
    self.assertEqual([i["kind"] for i in items], ["ConfigMap", "JobSet"])
    pod = items[1]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertEqual(pod["spec"]["nodeSelector"], {"pool": "cpu"})
    self.assertIn("-a nop", pod["spec"]["containers"][0]["args"][0])

  def test_create(self):
    with mock.patch.object(eval_jobset, "create_resources") as create:
      self.assertEqual(eval_jobset.main(self._argv("--kube-context", "ctx")), 0)
    _, jobset = create.call_args.args
    self.assertEqual(jobset["metadata"]["name"], "gj-smoke-eval")
    self.assertEqual(create.call_args.kwargs, {"kube_context": "ctx"})

  def test_requires_harbor_args(self):
    with self.assertRaises(SystemExit):
      eval_jobset.main(self._argv()[:-4])

  def test_driver_tolerations_and_kueue_queue(self):
    """`--driver-tolerations` and `--kueue-queue` reach the JobSet."""
    with mock.patch.object(eval_jobset, "create_resources") as create:
      self.assertEqual(
          eval_jobset.main(
              self._argv(
                  "--driver-tolerations",
                  "workload=sandbox:NoSchedule,dedicated:NoExecute",
                  "--kueue-queue",
                  "default",
              )
          ),
          0,
      )
    config_map, jobset = create.call_args.args
    self.assertEqual(
        jobset["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "default"
    )
    self.assertNotIn(
        "kueue.x-k8s.io/queue-name", config_map["metadata"]["labels"]
    )
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertNotIn("kueue.x-k8s.io/queue-name", pod["metadata"]["labels"])
    self.assertEqual(
        pod["spec"]["tolerations"],
        [
            {
                "key": "workload",
                "operator": "Equal",
                "value": "sandbox",
                "effect": "NoSchedule",
            },
            {
                "key": "dedicated",
                "operator": "Exists",
                "effect": "NoExecute",
            },
        ],
    )

  def test_driver_tolerations_accepts_json_and_rejects_invalid(self):
    """`--driver-tolerations` accepts a JSON list and rejects malformed specs."""
    raw = json.dumps([{
        "key": "gpu",
        "operator": "Equal",
        "value": "true",
        "effect": "NoExecute",
        "tolerationSeconds": 300,
    }])
    with mock.patch.object(eval_jobset, "create_resources") as create:
      self.assertEqual(
          eval_jobset.main(self._argv("--driver-tolerations", raw)), 0
      )
    _, jobset = create.call_args.args
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertEqual(pod["spec"]["tolerations"], json.loads(raw))
    self.assertNotIn("kueue.x-k8s.io/queue-name", jobset["metadata"]["labels"])
    with self.assertRaisesRegex(ValueError, "Invalid toleration"):
      eval_jobset.main(
          self._argv("--driver-tolerations", "missing-effect", "--dry-run")
      )
    for bad_tol in (
        "",
        "   ",
        ",,,",
        "k=v:noschedule",
        "k=a:b",
        json.dumps([{"key": "gpu", "operator": "Equals"}]),
        json.dumps([{"key": "gpu", "operator": "Exists", "value": "1"}]),
        json.dumps([{"key": "gpu", "tolerationSeconds": "300"}]),
        json.dumps([{"key": "gpu", "tolerationSeconds": True}]),
        json.dumps([{"key": 123, "operator": "Exists"}]),
    ):
      with self.subTest(bad_tol=bad_tol):
        with self.assertRaises(ValueError):
          eval_jobset.main(
              self._argv("--driver-tolerations", bad_tol, "--dry-run")
          )

  def test_driver_tolerations_strips_spaces_and_validates_kueue_queue(self):
    """Whitespace around shorthand tokens is trimmed; invalid queues fail."""
    with mock.patch.object(eval_jobset, "create_resources") as create:
      self.assertEqual(
          eval_jobset.main(
              self._argv(
                  "--driver-tolerations",
                  " workload = sandbox : NoSchedule ",
                  "--kueue-queue",
                  " team.queue-1 ",
              )
          ),
          0,
      )
    _, jobset = create.call_args.args
    self.assertEqual(
        jobset["metadata"]["labels"]["kueue.x-k8s.io/queue-name"],
        "team.queue-1",
    )
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertEqual(
        pod["spec"]["tolerations"],
        [{
            "key": "workload",
            "operator": "Equal",
            "value": "sandbox",
            "effect": "NoSchedule",
        }],
    )
    for bad_queue in (
        "",
        "   ",
        "bad queue",
        "a/b",
        "My_Queue",
        "my_queue",
        "MyQueue",
        "a..b",
        "a.-b",
        "-bad",
        "bad-",
        "a" * 64,
    ):
      with self.subTest(bad_queue=bad_queue):
        with self.assertRaises(ValueError):
          eval_jobset.main(
              self._argv(f"--kueue-queue={bad_queue}", "--dry-run")
          )


class RedactHarborCmdTest(unittest.TestCase):
  """Tests for provenance redaction in `redact_harbor_cmd`."""

  def test_preserves_llm_token_sizing_and_pricing_keys(self):
    """LLM token sizing/pricing keys stay readable in provenance."""
    model_info = json.dumps({
        "max_tokens": 8192,
        "max_input_tokens": 131072,
        "max_output_tokens": 8192,
        "max_completion_tokens": 4096,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "cache_read_input_token_cost": 0.0,
        "cache_creation_input_token_cost": 0.0,
        "tokenizer_path": "/models/qwen",
        "api_key": "sk-secret",
        "access_token": "tok-secret",
    })
    cmd = [
        "harbor",
        "run",
        "--ak",
        f"model_info={model_info}",
        "--ak",
        "max_input_tokens=131072",
        "--ak=max_tokens=8192",
    ]
    redacted = eval_jobset.redact_harbor_cmd(cmd)
    self.assertEqual(redacted[5], "max_input_tokens=131072")
    self.assertEqual(redacted[6], "--ak=max_tokens=8192")
    parsed = json.loads(redacted[3].split("=", 1)[1])
    self.assertEqual(
        parsed,
        {
            "max_tokens": 8192,
            "max_input_tokens": 131072,
            "max_output_tokens": 8192,
            "max_completion_tokens": 4096,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
            "tokenizer_path": "/models/qwen",
            "api_key": "<redacted>",
            "access_token": "<redacted>",
        },
    )

  def test_redacts_credential_tokens_and_compound_secret_keys(self):
    """Credential tokens, compound secrets and `--ae` values stay redacted."""
    payload = json.dumps({
        "token": "t0",
        "tokens": ["t1"],
        "api_token": "t2",
        "bearer_token": "t3",
        "hf_token": "t4",
        "read_token": "t4a",
        "write_token": "t4a2",
        "read_tokens": "t4a3",
        "write_tokens": "t4a4",
        "cache_token": "t4a5",
        "creation_token": "t4a6",
        "context_token": "t4a7",
        "cache_read_token": "t4a8",
        "input_access_token": "t4b",
        "tokenizer_token": "t4c",
        "max_secret_tokens": "t5",
        "input_api_key_tokens": "t6",
        "auth_cost_per_token": "t7",
        "tokenizer_api_key": "t8",
        "max_tokens": {"nested_token": "t9", "limit": 10},
    })
    cmd = [
        "harbor",
        "run",
        "--ae",
        "OPENAI_API_BASE=http://svc/v1",
        "--ae",
        "HF_TOKEN=hf-live",
        "--ae",
        "MAX_TOKENS=99",
        "--ak",
        "api_token=ak-tok",
        "--ak",
        f"cfg={payload}",
        "--ek",
        "cluster_name=c1",
        "--ek",
        "auth_token=ek-tok",
        "--ek=api_key=ek-key",
    ]
    redacted = eval_jobset.redact_harbor_cmd(cmd)
    self.assertEqual(redacted[3], "OPENAI_API_BASE=http://svc/v1")
    self.assertEqual(redacted[5], "HF_TOKEN=<redacted>")
    self.assertEqual(redacted[7], "MAX_TOKENS=<redacted>")
    self.assertEqual(redacted[9], "api_token=<redacted>")
    self.assertEqual(redacted[13], "cluster_name=c1")
    self.assertEqual(redacted[15], "auth_token=<redacted>")
    self.assertEqual(redacted[16], "--ek=api_key=<redacted>")
    parsed = json.loads(redacted[11].split("=", 1)[1])
    self.assertEqual(
        parsed,
        {
            "token": "<redacted>",
            "tokens": "<redacted>",
            "api_token": "<redacted>",
            "bearer_token": "<redacted>",
            "hf_token": "<redacted>",
            "read_token": "<redacted>",
            "write_token": "<redacted>",
            "read_tokens": "<redacted>",
            "write_tokens": "<redacted>",
            "cache_token": "<redacted>",
            "creation_token": "<redacted>",
            "context_token": "<redacted>",
            "cache_read_token": "<redacted>",
            "input_access_token": "<redacted>",
            "tokenizer_token": "<redacted>",
            "max_secret_tokens": "<redacted>",
            "input_api_key_tokens": "<redacted>",
            "auth_cost_per_token": "<redacted>",
            "tokenizer_api_key": "<redacted>",
            "max_tokens": {"nested_token": "<redacted>", "limit": 10},
        },
    )

  def test_redacts_json_arrays_whitespace_json_and_all_harbor_flags(self):
    """JSON arrays, leading-whitespace JSON, and all Harbor env/kwarg flags."""
    cmd = [
        "harbor",
        "run",
        "--ek",
        'endpoints=[{"api_key": "sk-arr", "url": "http://x"}]',
        "--ak",
        'llm_kwargs= {"api_key": "sk-ws", "temperature": 0.1}',
        "--ve",
        "VERIFIER_KEY=v-secret",
        "--verifier-env=VERIFIER_URL=http://ok",
        "--verifier-kwarg",
        'cfg={"token": "vk-tok", "timeout": 30}',
        "--uk",
        'llm_kwargs={"api_key": "uk-secret"}',
        "--bk=auth_token=bk-tok",
        "--pk",
        "secret_val=pk-sec",
    ]
    redacted = eval_jobset.redact_harbor_cmd(cmd)
    joined = " ".join(redacted)
    for secret in ("sk-arr", "sk-ws", "v-secret", "vk-tok", "uk-secret",
                   "bk-tok", "pk-sec"):
      self.assertNotIn(secret, joined)
    self.assertEqual(
        json.loads(redacted[3].split("=", 1)[1]),
        [{"api_key": "<redacted>", "url": "http://x"}],
    )
    self.assertEqual(
        json.loads(redacted[5].split("=", 1)[1]),
        {"api_key": "<redacted>", "temperature": 0.1},
    )
    self.assertEqual(redacted[7], "VERIFIER_KEY=<redacted>")
    self.assertEqual(redacted[8], "--verifier-env=VERIFIER_URL=http://ok")
    self.assertEqual(
        json.loads(redacted[10].split("=", 1)[1]),
        {"token": "<redacted>", "timeout": 30},
    )
    self.assertEqual(
        json.loads(redacted[12].split("=", 1)[1]),
        {"api_key": "<redacted>"},
    )
    self.assertEqual(redacted[13], "--bk=auth_token=<redacted>")
    self.assertEqual(redacted[15], "secret_val=<redacted>")


if __name__ == "__main__":
  unittest.main()
