r"""Launches a Harbor eval as an in-cluster JobSet on agent-sandbox warm pools.

Namespaces shared with Trellis RL runs run `cluster_reaper.py`
(`experimental/sandbox-monitor/`), which deletes any SandboxClaim older
than five minutes unless its `app.kubernetes.io/created-by` label names an
active JobSet in the namespace. A `harbor run` driven from a workstation has no
JobSet, so its claims would be deleted mid-trial. This tool runs the driver
the way Trellis RL runs do: as a JobSet named `<prefix>-eval`, whose
`AgentSandboxEnvironment` labels its claims `created-by=<prefix>-eval`.

The driver pod installs PyPI `harbor[gke]`, agent-sandbox at the pinned commit
and the given `:harbor_env_wheel` (shipped in a ConfigMap) into a venv, then
runs `harbor run` with `in_cluster=true`, so it needs neither a kubeconfig nor
`gcloud`. With `--prebuilt-image`, `--image` is the image built from
docker/driver/Dockerfile (`scripts/build_image.sh driver`), which already has
everything but the wheel, so the pod downloads nothing. Build the task images first with `harbor_env.harbor.prewarm` and
pass its manifest; manifest images are trusted as built.

Tasks come from Harbor's registry (`-- -d NAME@VERSION`, or a `--job-config`
that names a dataset), or with `--dataset-uri` from a dataset snapshot written
by `harbor_env.harbor.datasets stage` (e.g. in GCS): the driver copies it,
checks every task's hash against the snapshot's manifest, and runs
`harbor run -p` on the copy. The two modes are never mixed in one run.

Example:

  python -m harbor_env.harbor.eval_jobset --name-prefix swev-smoke \
    --namespace NAMESPACE --service-account SA --image IMAGE \
    --wheel harbor_env-0.1.0-py3-none-any.whl --manifest manifest.json \
    --ek cluster_name=CLUSTER --ek region=REGION --ek project_id=PROJECT \
    --ek image_project_id=IMAGE_PROJECT \
    --ek registry_location=REGION --ek registry_name=REPO \
    --ek run_id=swev-smoke \
    --ek node_selector=cloud.google.com/gke-nodepool=SANDBOX_POOL \
    --ek sandbox_service_account=SANDBOX_SA \
    --ek metadata_guard_image=GUARD_IMAGE \
    -- -d swebench-verified -a oracle -n 50

Use `--dry-run` to print the ConfigMap and JobSet without creating them. With
`--job-config JOB.yaml` (a Harbor JobConfig, e.g. under `configs/`), the file
is mounted and passed as `harbor run -c`; arguments after `--` still override
it (e.g. `-- -a nop`).
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import json
import logging
import pathlib
import re
import shlex
import sys
from typing import Any

from harbor_env.harbor import fleet as fleet_lib
from harbor_env.harbor import prewarm

JOBSET_GROUP = "jobset.x-k8s.io"
JOBSET_VERSION = "v1alpha2"
JOBSET_PLURAL = "jobsets"
KUEUE_QUEUE_LABEL = "kueue.x-k8s.io/queue-name"
HARBOR_REQUIREMENT = "harbor[gke]==0.24.0"
_AGENT_SANDBOX_REPO = "https://github.com/kubernetes-sigs/agent-sandbox.git"
_ENV_IMPORT_PATH = (
    "harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment"
)
_FILES_MOUNT = "/harbor-env"
_MANIFEST_FILE = "manifest.json"
_ADMISSION_FILE = "admission.json"
_JOB_CONFIG_FILE = "job.yaml"
# Where the driver copies a `--dataset-uri` snapshot.
_TASKS_DIR = "/tmp/trellis-tasks"
# Kubernetes names derived from the JobSet name (Jobs, pods, headless
# services) must stay within 63 characters; JobSet appends several suffixes.
_MAX_PREFIX_LEN = 30
_PREFIX_RE = re.compile(r"^[a-z]([-a-z0-9]*[a-z0-9])?$")
# Keywords the launcher sets itself; a caller-provided value would break the
# reaper contract or the in-pod file layout.
_RESERVED_ENV_KWARGS = (
    "in_cluster",
    "created_by",
    "task_manifest",
    "owner_pod",
    "admitted_tasks",
)
# Wheel file names double as ConfigMap keys ([-._a-zA-Z0-9]+).
_WHEEL_FILENAME_RE = re.compile(r"[A-Za-z0-9_.-]+\.whl")
# Kueue LocalQueue names are lowercase DNS-1123 subdomains (<= 63-char label
# value).
_MAX_LABEL_VALUE_LEN = 63
_KUEUE_QUEUE_RE = re.compile(
    r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$"
)
# Kubernetes rejects objects over 1 MiB; leave room for metadata.
_MAX_CONFIG_MAP_BYTES = 1_000_000
# Driver pod grace period: Harbor stops, then the reaper sweeps the run.
_TERMINATION_GRACE_SEC = 180
# Prints the versions of a prebuilt image and fails if its Harbor is not the
# one HARBOR_REQUIREMENT pins.
_CHECK_PREBUILT = f"""\
import importlib.metadata as m
names = ("harbor", "k8s-agent-sandbox", "agent-sandbox-rl", "mini-swe-agent",
         "harbor-env")
print("prebuilt image:", ", ".join(f"{{n}}=={{m.version(n)}}" for n in names))
assert m.version("harbor") == "{HARBOR_REQUIREMENT.split("==")[1]}", (
    "image has harbor " + m.version("harbor"))
"""
# Prints one line per trial: task, rewards and exception type.
_TRIAL_SUMMARY = """\
import glob, json
for path in sorted(glob.glob("jobs/*/*/result.json")):
  r = json.load(open(path))
  e = r.get("exception_info") or {}
  print("trial", r["trial_name"], "rewards",
        (r.get("verifier_result") or {}).get("rewards"),
        "exception", e.get("exception_type"))
"""


def jobset_name(name_prefix: str) -> str:
  """Returns the JobSet name, `<prefix>-eval` (the reaper's eval convention)."""
  return f"{name_prefix}-eval"


def _validate_prefix(name_prefix: str) -> None:
  if not _PREFIX_RE.match(name_prefix) or len(name_prefix) > _MAX_PREFIX_LEN:
    raise ValueError(
        f"name_prefix {name_prefix!r} must be a lowercase DNS label of at most"
        f" {_MAX_PREFIX_LEN} characters"
    )
  if name_prefix.endswith(("-orch", "-eval", "-train", "-roll")):
    raise ValueError(
        f"name_prefix {name_prefix!r} must not end in a JobSet role suffix"
    )


def _agent_sandbox_requirement(subdirectory: str, commit: str) -> str:
  return f"git+{_AGENT_SANDBOX_REPO}@{commit}#subdirectory={subdirectory}"


def driver_script(
    *,
    name_prefix: str,
    wheel_filename: str,
    harbor_args: Sequence[str],
    env_kwargs: Mapping[str, Any],
    has_manifest: bool,
    has_job_config: bool = False,
    has_admission: bool = False,
    agent_sandbox_commit: str = fleet_lib.AGENT_SANDBOX_COMMIT,
    keep_alive_sec: int = 0,
    prebuilt_image: bool = False,
    dataset_uri: str | None = None,
    results_uri: str | None = None,
) -> str:
  """Returns the bash script the driver container runs.

  After `harbor run` the script reaps the run's fleet resources, because
  agent-sandbox-rl's exit-time teardown cannot use its thread pool once the
  interpreter is shutting down and then leaves warm pools behind.

  Args:
    name_prefix: Run prefix; fleet resources get `created_by=<prefix>-eval`.
    wheel_filename: File name of the mounted `:harbor_env_wheel`.
    harbor_args: `harbor run` arguments.
    env_kwargs: `AgentSandboxEnvironment` keyword arguments. Must include
      `namespace` and `run_id` (`build_resources` defaults them), which the
      reaper step uses.
    has_manifest: Whether a prewarm manifest is mounted.
    has_job_config: Whether a Harbor JobConfig is mounted; it is passed as `-c`
      before `harbor_args`, so those still override it.
    has_admission: Whether an admission gate file is mounted; it becomes
      `admitted_tasks`, so only its admitted tasks may start.
    agent_sandbox_commit: kubernetes-sigs/agent-sandbox commit to install.
    keep_alive_sec: Seconds to keep the pod running after the run, so its
      `jobs/` directory can be copied out; 0 exits right away.
    prebuilt_image: Whether the image already has `/opt/harbor-venv` with Harbor
      and agent-sandbox (docker/driver/Dockerfile). Then only the wheel is
      installed, without dependencies or a package index.
    dataset_uri: Dataset snapshot (`harbor_env.harbor.datasets`) to copy, check
      and pass to `harbor run -p`; None leaves the task source to `harbor_args`
      or the job config.
    results_uri: Directory URL (e.g. gs://...) for `summary.json` and
      `jobs.tar.gz` (`harbor_env.harbor.summary`), written after the run; None
      writes nothing.
  """
  ek_items = [f"{k}={_format_ek_value(v)}" for k, v in env_kwargs.items()]
  ek_items += ["in_cluster=true", f"created_by={jobset_name(name_prefix)}"]
  if has_manifest:
    ek_items.append(f"task_manifest={_FILES_MOUNT}/{_MANIFEST_FILE}")
  if has_admission:
    ek_items.append(f"admitted_tasks={_FILES_MOUNT}/{_ADMISSION_FILE}")
  # `harbor run` with the Harbor fixes PyPI releases lack (compat.py).
  harbor_cmd = [
      "/opt/harbor-venv/bin/python",
      "-m",
      "harbor_env.harbor.compat",
      "run",
      *(["-c", f"{_FILES_MOUNT}/{_JOB_CONFIG_FILE}"] if has_job_config else []),
      *(["-p", _TASKS_DIR] if dataset_uri else []),
      *harbor_args,
      "--env",
      _ENV_IMPORT_PATH,
  ]
  for item in ek_items:
    harbor_cmd += ["--ek", item]
  # The driver pod owns the run's fleet resources, so they are deleted with it
  # (see harbor_env.harbor.ownership). Its name and uid come from the
  # downward API at run time, hence the unquoted shell expansion.
  owner_ek = (
      ' --ek "owner_pod=${TRELLIS_DRIVER_POD_NAME}:${TRELLIS_DRIVER_POD_UID}"'
  )
  pip = "/opt/harbor-venv/bin/python -m pip install --quiet"
  requirements = [
      HARBOR_REQUIREMENT,
      _agent_sandbox_requirement(
          "clients/python/agentic-sandbox-client", agent_sandbox_commit
      ),
      _agent_sandbox_requirement(
          "examples/agent-sandbox-rl", agent_sandbox_commit
      ),
  ]
  lines = [
      "set -euo pipefail",
      # bash is PID 1 and has no default SIGTERM action, so without a trap a
      # SIGTERM (JobSet or pod deletion) is dropped: during setup Harbor would
      # still start and create the whole warm fleet, and while Harbor runs it
      # would keep creating claims until SIGKILL, which are never owned or
      # reaped. Install the trap first; it records the signal and forwards it
      # to Harbor once Harbor runs (bash runs it after the current setup step).
      "stopping=0",
      "harbor_pid=",
      (
          'trap \'stopping=1; [ -z "$harbor_pid" ]'
          ' || kill -TERM "$harbor_pid" 2>/dev/null || true\' TERM INT'
      ),
      # Keep the image's own Python packages out of the driver venv.
      "unset PYTHONPATH",
      "export PIP_DISABLE_PIP_VERSION_CHECK=1",
  ]
  if prebuilt_image:
    lines += [
        # Fail instead of downloading anything the image lacks.
        "export PIP_NO_INDEX=1",
        f"{pip} --no-deps {shlex.quote(f'{_FILES_MOUNT}/{wheel_filename}')}",
        f"/opt/harbor-venv/bin/python -c {shlex.quote(_CHECK_PREBUILT)}",
    ]
  else:
    lines += [
        "python3 -m venv /opt/harbor-venv",
        f"{pip} {' '.join(shlex.quote(r) for r in requirements)}",
        f"{pip} --no-deps {shlex.quote(f'{_FILES_MOUNT}/{wheel_filename}')}",
    ]
  if not prebuilt_image and any(
      (u or "").startswith("gs://") for u in (dataset_uri, results_uri)
  ):
    # fsspec's GCS backend. fsspec stays at the version resolved for
    # Harbor: newer gcsfs releases require a newer fsspec, so pip picks the
    # newest gcsfs that works with it. The prebuilt image's lock already
    # has gcsfs.
    lines.append(
        f'{pip} gcsfs "fsspec==$(/opt/harbor-venv/bin/python -c'
        " 'import fsspec; print(fsspec.__version__)')\""
    )
  if dataset_uri:
    lines.append(
        " ".join(
            shlex.quote(part)
            for part in (
                "/opt/harbor-venv/bin/python",
                "-m",
                "harbor_env.harbor.datasets",
                "fetch",
                dataset_uri,
                _TASKS_DIR,
            )
        )
    )
  lines += [
      'echo "driver ready after ${SECONDS}s"',
      "rc=0",
      'if [ "$stopping" -eq 0 ]; then',
      "  "
      + " ".join(shlex.quote(part) for part in harbor_cmd)
      + owner_ek
      + " -y &",
      "  harbor_pid=$!",
      # A signal between the check above and here was not forwarded.
      '  [ "$stopping" -eq 0 ] || kill -TERM "$harbor_pid" 2>/dev/null || true',
      '  wait "$harbor_pid" || rc=$?',
      # A trapped signal interrupts `wait`; wait again until Harbor exits.
      '  while kill -0 "$harbor_pid" 2>/dev/null; do',
      '    wait "$harbor_pid" || rc=$?',
      "  done",
      "else",
      '  echo "SIGTERM during setup; not starting Harbor"',
      "  rc=143",
      "fi",
      # The pod's log is the run's only record, so print each trial's reward
      # and each failed trial's exception (Harbor's summary shows only counts).
      f"/opt/harbor-venv/bin/python -c {shlex.quote(_TRIAL_SUMMARY)} || true",
      # Warm-hit rate and acquire latency over all claims of the run.
      (
          "/opt/harbor-venv/bin/python -m harbor_env.harbor.claim_stats jobs"
          " || true"
      ),
      *_summary_lines(
          results_uri,
          harbor_command=" ".join(
              shlex.quote(p) for p in redact_harbor_cmd(harbor_cmd)
          )
          + owner_ek
          + " -y",
          dataset_ref=dataset_uri or _registry_dataset(harbor_args),
      ),
      "for f in jobs/*/*/exception.txt; do",
      '  [ -e "$f" ] && { echo "==== $f"; cat "$f"; }',
      "done",
      " ".join(
          shlex.quote(part)
          for part in (
              "/opt/harbor-venv/bin/python",
              "-m",
              "agent_sandbox_rl.reaper",
              "--in-cluster",
              "--namespace",
              str(env_kwargs["namespace"]),
              "--run-id",
              str(env_kwargs["run_id"]),
          )
      )
      + ' || { echo "reaper failed"; [ "$rc" -ne 0 ] || rc=1; }',
  ]
  if keep_alive_sec > 0:
    lines += [
        f'echo "keeping the pod alive {keep_alive_sec}s; jobs dir: $PWD/jobs"',
        # Not after a SIGTERM (kubelet sends it once, so the pod would sleep
        # until SIGKILL); in the background, so a later SIGTERM ends the wait.
        (
            f'[ "$stopping" -eq 1 ] || {{ sleep {int(keep_alive_sec)} & wait'
            " $! || true; }"
        ),
    ]
  lines.append('exit "$rc"')
  return "\n".join(lines) + "\n"


_ALWAYS_SECRET_KEY_RE = re.compile(
    r"(?:key|secret|password|passwd|auth|credential)", re.I
)
_TOKEN_KEY_RE = re.compile(r"token", re.I)
# LLM sizing/pricing keys contain "token" but are never credentials; match the
# whole key from a narrow vocabulary so credential names stay fail-closed.
_LLM_TOKEN_PARAM_RE = re.compile(
    r"(?:(?:max|min|num|total|prompt|completion|input|output|context|"
    r"thinking|reasoning|cached|batched|cache(?:_(?:read|write|creation))?)_)+"
    r"(?:tokens|token_cost|cost_per_token|per_token)"
    r"|tokenizer(?:_(?:path|name|id|model|type))?",
    re.I,
)


def _is_secret_key(key: str) -> bool:
  if _ALWAYS_SECRET_KEY_RE.search(key):
    return True
  return bool(
      _TOKEN_KEY_RE.search(key) and not _LLM_TOKEN_PARAM_RE.fullmatch(key)
  )


def _redact_json_secrets(value: Any) -> Any:
  if isinstance(value, Mapping):
    return {
        k: "<redacted>" if _is_secret_key(str(k)) else _redact_json_secrets(v)
        for k, v in value.items()
    }
  if isinstance(value, list):
    return [_redact_json_secrets(v) for v in value]
  return value


_ENV_FLAGS = frozenset({"--ae", "--agent-env", "--ve", "--verifier-env"})
_ENV_FLAG_PREFIXES = tuple(f"{flag}=" for flag in sorted(_ENV_FLAGS))
_KWARG_FLAGS = frozenset({
    "--ak",
    "--agent-kwarg",
    "--bk",
    "--bridge-kwarg",
    "--ek",
    "--environment-kwarg",
    "--pk",
    "--plugin-kwarg",
    "--uk",
    "--user-agent-kwarg",
    "--verifier-kwarg",
})
_KWARG_FLAG_PREFIXES = tuple(f"{flag}=" for flag in sorted(_KWARG_FLAGS))


def _redact_kv(item: str, *, is_env: bool) -> str:
  key, sep, val = item.partition("=")
  if not sep:
    return "<redacted>" if is_env else item
  key_stripped = key.strip()
  if (is_env and not key_stripped.endswith(("_BASE", "_URL", "_HOST"))) or (
      _is_secret_key(key_stripped)
  ):
    return f"{key}=<redacted>"
  stripped = val.lstrip()
  if stripped.startswith(("{", "[")):
    try:
      parsed = json.loads(stripped)
    except ValueError:
      return item
    return f"{key}={json.dumps(_redact_json_secrets(parsed))}"
  return item


def redact_harbor_cmd(cmd: Sequence[str]) -> list[str]:
  """Redacts Harbor env values and secret-like kwarg keys before logging."""
  out: list[str] = []
  i = 0
  while i < len(cmd):
    arg = cmd[i]
    if arg in _ENV_FLAGS and i + 1 < len(cmd):
      out += [arg, _redact_kv(cmd[i + 1], is_env=True)]
      i += 2
    elif arg.startswith(_ENV_FLAG_PREFIXES):
      flag, _, kv = arg.partition("=")
      out.append(f"{flag}={_redact_kv(kv, is_env=True)}")
      i += 1
    elif arg in _KWARG_FLAGS and i + 1 < len(cmd):
      out += [arg, _redact_kv(cmd[i + 1], is_env=False)]
      i += 2
    elif arg.startswith(_KWARG_FLAG_PREFIXES):
      flag, _, kv = arg.partition("=")
      out.append(f"{flag}={_redact_kv(kv, is_env=False)}")
      i += 1
    else:
      out.append(arg)
      i += 1
  return out


def _registry_dataset(harbor_args: Sequence[str]) -> str | None:
  """Returns the `-d/--dataset NAME@VERSION` value of `harbor_args`, if any."""
  for i, arg in enumerate(harbor_args):
    if arg in ("-d", "--dataset") and i + 1 < len(harbor_args):
      return harbor_args[i + 1]
    if arg.startswith("--dataset="):
      return arg.split("=", 1)[1]
  return None


def _summary_lines(
    results_uri: str | None, *, harbor_command: str, dataset_ref: str | None
) -> list[str]:
  """Driver lines that write the run summary (and jobs dir) to results_uri."""
  if not results_uri:
    return []
  parts = [
      "/opt/harbor-venv/bin/python",
      "-m",
      "harbor_env.harbor.summary",
      "jobs",
      "--out",
      results_uri,
      "--upload-jobs",
      "--harbor-command",
      harbor_command,
  ]
  if dataset_ref:
    parts += ["--dataset-ref", dataset_ref]
  # A failed upload fails the run, so a missing summary is never silent.
  return [
      " ".join(shlex.quote(p) for p in parts)
      + ' || { echo "summary upload failed"; [ "$rc" -ne 0 ] || rc=1; }'
  ]


def _format_ek_value(value: Any) -> str:
  """Formats a parsed `--ek` value so Harbor parses it back the same way."""
  if isinstance(value, str):
    return value
  return json.dumps(value, separators=(",", ":"))


def build_resources(
    *,
    name_prefix: str,
    namespace: str,
    image: str,
    service_account: str,
    wheel_filename: str,
    wheel_bytes: bytes,
    harbor_args: Sequence[str],
    env_kwargs: Mapping[str, Any],
    manifest: Mapping[str, str] | None = None,
    job_config: str | None = None,
    admission: str | None = None,
    node_selector: Mapping[str, str] | None = None,
    tolerations: Sequence[Mapping[str, Any]] = (),
    kueue_queue: str | None = None,
    cpu: str = "4",
    memory: str = "16Gi",
    agent_sandbox_commit: str = fleet_lib.AGENT_SANDBOX_COMMIT,
    keep_alive_sec: int = 0,
    prebuilt_image: bool = False,
    dataset_uri: str | None = None,
    results_uri: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
  """Returns the (ConfigMap, JobSet) that run one Harbor eval in the cluster.

  Args:
    name_prefix: Run prefix; the JobSet is `<prefix>-eval`.
    namespace: Namespace for the JobSet, ConfigMap and sandbox claims.
    image: Driver image with Python >= 3.12, venv support and git, or the
      prebuilt driver image (see `prebuilt_image`).
    service_account: Service account allowed to manage agent-sandbox claims,
      templates and warm pools in `namespace`.
    wheel_filename: File name of the `:harbor_env_wheel` to install.
    wheel_bytes: Contents of that wheel.
    harbor_args: `harbor run` arguments (dataset, agent, model, concurrency).
    env_kwargs: `AgentSandboxEnvironment` keyword arguments, as for `--ek`.
      `in_cluster`, `created_by` and `task_manifest` are set by this tool;
      `namespace` defaults to `namespace` and `run_id` to `name_prefix`.
    manifest: Task id -> image manifest from `prewarm`, mounted in the pod.
    job_config: Text of a Harbor JobConfig (YAML or JSON), mounted in the pod
      and passed to `harbor run -c`.
    admission: Text of an admission gate file (`harbor_env.harbor.admission`),
      mounted in the pod; tasks it does not admit fail to start.
    node_selector: Node selector for the driver pod.
    tolerations: Tolerations for the driver pod.
    kueue_queue: Optional Kueue LocalQueue name; when set, labels the JobSet
      with `kueue.x-k8s.io/queue-name`.
    cpu: Driver CPU request.
    memory: Driver memory request.
    agent_sandbox_commit: kubernetes-sigs/agent-sandbox commit to install.
    keep_alive_sec: Seconds to keep the driver pod running after the run.
    prebuilt_image: Whether `image` is the prebuilt driver image
      (docker/driver/Dockerfile); see `driver_script`.
    dataset_uri: Dataset snapshot to run with `harbor run -p` (see
      `driver_script`); not combined with `job_config`.
    results_uri: Where the driver writes the run summary (see `driver_script`).

  Returns:
    The ConfigMap and JobSet manifests as dicts.

  Raises:
    ValueError: On an invalid prefix or wheel name, a reserved `--ek` key, an
      `--ek namespace` other than `namespace`, or a ConfigMap over the size
      limit.
  """
  _validate_prefix(name_prefix)
  if dataset_uri and job_config is not None:
    raise ValueError(
        "Pass either a dataset snapshot or a job config, not both: with -p,"
        " harbor run replaces the config's datasets (and its task_names)"
    )
  reserved = sorted(set(env_kwargs) & set(_RESERVED_ENV_KWARGS))
  if reserved:
    raise ValueError(
        f"Do not pass {reserved} with --ek; the launcher sets them"
    )
  if env_kwargs.get("namespace", namespace) != namespace:
    raise ValueError(
        f"--ek namespace={env_kwargs['namespace']!r} must equal --namespace"
        f" {namespace!r}: cluster_reaper.py keeps claims only for JobSets in"
        " their own namespace"
    )
  if not _WHEEL_FILENAME_RE.fullmatch(wheel_filename):
    raise ValueError(
        f"Unexpected wheel file name {wheel_filename!r}; it is used as a"
        " ConfigMap key, so only letters, digits, '-', '_' and '.' are allowed"
    )
  if kueue_queue is not None:
    kueue_queue = kueue_queue.strip()
    if (
        not kueue_queue
        or len(kueue_queue) > _MAX_LABEL_VALUE_LEN
        or not _KUEUE_QUEUE_RE.fullmatch(kueue_queue)
    ):
      raise ValueError(
          f"Invalid kueue_queue {kueue_queue!r}; must be a non-empty lowercase"
          f" DNS-1123 subdomain (<= {_MAX_LABEL_VALUE_LEN} chars)"
      )
  # The run id names the fleet's resources; the driver reaps them by it.
  env_kwargs = {"namespace": namespace, "run_id": name_prefix, **env_kwargs}
  name = jobset_name(name_prefix)
  files_name = f"{name}-files"
  labels = {
      "app.kubernetes.io/part-of": "harbor-env",
      "app.kubernetes.io/created-by": name,
  }
  config_map: dict[str, Any] = {
      "apiVersion": "v1",
      "kind": "ConfigMap",
      "metadata": {
          "name": files_name,
          "namespace": namespace,
          "labels": dict(labels),
      },
      "binaryData": {
          wheel_filename: base64.b64encode(wheel_bytes).decode("ascii")
      },
  }
  data: dict[str, str] = {}
  if manifest is not None:
    data[_MANIFEST_FILE] = json.dumps(dict(manifest), indent=2)
  if job_config is not None:
    data[_JOB_CONFIG_FILE] = job_config
  if admission is not None:
    data[_ADMISSION_FILE] = admission
  if data:
    config_map["data"] = data
  size = len(json.dumps(config_map))
  if size > _MAX_CONFIG_MAP_BYTES:
    raise ValueError(
        f"The wheel and manifest need a {size}-byte ConfigMap; Kubernetes"
        f" allows about {_MAX_CONFIG_MAP_BYTES} bytes"
    )
  pod_spec: dict[str, Any] = {
      "restartPolicy": "Never",
      # Time for Harbor to stop and the reaper to run after SIGTERM.
      "terminationGracePeriodSeconds": _TERMINATION_GRACE_SEC,
      "serviceAccountName": service_account,
      "volumes": [{"name": "harbor-env", "configMap": {"name": files_name}}],
      "containers": [{
          "name": "harbor",
          "image": image,
          "command": ["bash", "-c"],
          "args": [
              driver_script(
                  name_prefix=name_prefix,
                  wheel_filename=wheel_filename,
                  harbor_args=harbor_args,
                  env_kwargs=env_kwargs,
                  has_manifest=manifest is not None,
                  has_job_config=job_config is not None,
                  has_admission=admission is not None,
                  agent_sandbox_commit=agent_sandbox_commit,
                  keep_alive_sec=keep_alive_sec,
                  prebuilt_image=prebuilt_image,
                  dataset_uri=dataset_uri,
                  results_uri=results_uri,
              )
          ],
          "resources": {"requests": {"cpu": cpu, "memory": memory}},
          "env": [
              {
                  "name": "TRELLIS_DRIVER_POD_NAME",
                  "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
              },
              {
                  "name": "TRELLIS_DRIVER_POD_UID",
                  "valueFrom": {"fieldRef": {"fieldPath": "metadata.uid"}},
              },
          ],
          "volumeMounts": [{
              "name": "harbor-env",
              "mountPath": _FILES_MOUNT,
              "readOnly": True,
          }],
      }],
  }
  if node_selector:
    pod_spec["nodeSelector"] = dict(node_selector)
  if tolerations:
    pod_spec["tolerations"] = [dict(t) for t in tolerations]
  jobset_labels = dict(labels)
  if kueue_queue:
    jobset_labels[KUEUE_QUEUE_LABEL] = kueue_queue
  jobset = {
      "apiVersion": f"{JOBSET_GROUP}/{JOBSET_VERSION}",
      "kind": "JobSet",
      "metadata": {
          "name": name,
          "namespace": namespace,
          "labels": jobset_labels,
      },
      "spec": {
          "failurePolicy": {"maxRestarts": 0},
          "replicatedJobs": [{
              "name": "driver",
              "replicas": 1,
              "template": {
                  "spec": {
                      "backoffLimit": 0,
                      "completions": 1,
                      "parallelism": 1,
                      "template": {
                          "metadata": {"labels": dict(labels)},
                          "spec": pod_spec,
                      },
                  }
              },
          }],
      },
  }
  return config_map, jobset


def create_resources(
    config_map: dict[str, Any],
    jobset: dict[str, Any],
    *,
    kube_context: str | None = None,
    core_api: Any = None,
    custom_api: Any = None,
) -> None:
  """Creates the JobSet, then its ConfigMap owned by the JobSet (for GC).

  If the ConfigMap cannot be created, the JobSet is deleted again: its driver
  pod would wait for the ConfigMap volume forever, and cluster_reaper.py never
  removes a JobSet that is not terminal.

  Args:
    config_map: ConfigMap from `build_resources`.
    jobset: JobSet from `build_resources`.
    kube_context: Kubeconfig context; None uses the current one.
    core_api: CoreV1Api to use (default: a new one from the kubeconfig).
    custom_api: CustomObjectsApi to use (default: a new one).
  """
  if core_api is None or custom_api is None:
    from kubernetes import client as k8s_client  # pylint: disable=g-import-not-at-top
    from kubernetes import config as k8s_config  # pylint: disable=g-import-not-at-top

    k8s_config.load_kube_config(context=kube_context)
    core_api = core_api or k8s_client.CoreV1Api()
    custom_api = custom_api or k8s_client.CustomObjectsApi()
  namespace = jobset["metadata"]["namespace"]
  created = custom_api.create_namespaced_custom_object(
      group=JOBSET_GROUP,
      version=JOBSET_VERSION,
      namespace=namespace,
      plural=JOBSET_PLURAL,
      body=jobset,
  )
  owned = json.loads(json.dumps(config_map))
  owned["metadata"]["ownerReferences"] = [{
      "apiVersion": jobset["apiVersion"],
      "kind": "JobSet",
      "name": jobset["metadata"]["name"],
      "uid": created["metadata"]["uid"],
      "controller": True,
  }]
  try:
    core_api.create_namespaced_config_map(namespace=namespace, body=owned)
  except Exception:
    try:
      custom_api.delete_namespaced_custom_object(
          group=JOBSET_GROUP,
          version=JOBSET_VERSION,
          namespace=namespace,
          plural=JOBSET_PLURAL,
          name=jobset["metadata"]["name"],
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logging.exception(
          "Could not delete JobSet %s/%s after its ConfigMap failed; delete"
          " it by hand",
          namespace,
          jobset["metadata"]["name"],
      )
    raise


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
  """Parses the CLI arguments; `harbor run` arguments follow `--`."""
  parser = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.eval_jobset",
      description="Run a Harbor eval as an in-cluster JobSet.",
  )
  parser.add_argument("--name-prefix", required=True)
  parser.add_argument("--namespace", required=True)
  parser.add_argument("--image", required=True, help="Driver image.")
  parser.add_argument("--service-account", required=True)
  parser.add_argument(
      "--wheel",
      required=True,
      help="Path of the :harbor_env_wheel to install.",
  )
  parser.add_argument("--manifest", help="prewarm manifest JSON.")
  parser.add_argument(
      "--job-config",
      help="Harbor JobConfig (YAML/JSON) to pass to harbor run -c.",
  )
  parser.add_argument(
      "--dataset-uri",
      help=(
          "Dataset snapshot (harbor_env.harbor.datasets stage), e.g."
          " gs://BUCKET/datasets/harbor/NAME/VERSION: copied, checked and run"
          " with harbor run -p. Not combined with --job-config."
      ),
  )
  parser.add_argument(
      "--results-uri",
      help=(
          "Directory URL (e.g. gs://BUCKET/eval_results/RUN) for summary.json"
          " and jobs.tar.gz, written after the run"
          " (harbor_env.harbor.summary)."
      ),
  )
  parser.add_argument(
      "--quarantine",
      help=(
          "Admission gate output (harbor_env.harbor.admission); only its"
          " admitted tasks may start."
      ),
  )
  parser.add_argument(
      "--ek",
      action="append",
      default=[],
      help="AgentSandboxEnvironment kwarg key=value.",
  )
  parser.add_argument(
      "--driver-node-selector",
      default=None,
      help="Driver pod node selector, key=value[,key=value].",
  )
  parser.add_argument(
      "--driver-tolerations",
      default=None,
      help=(
          "Driver pod tolerations, key=value:Effect[,key:Effect] or a JSON"
          " list of Kubernetes toleration dicts."
      ),
  )
  parser.add_argument(
      "--kueue-queue",
      default=None,
      help=(
          "Kueue LocalQueue name (sets kueue.x-k8s.io/queue-name on the"
          " JobSet)."
      ),
  )
  parser.add_argument("--driver-cpu", default="4")
  parser.add_argument("--driver-memory", default="16Gi")
  parser.add_argument("--kube-context", default=None)
  parser.add_argument(
      "--keep-alive-sec",
      type=int,
      default=0,
      help=(
          "Keep the driver pod running this many seconds after the run so its"
          " jobs/ directory can be copied out (pods/exec)."
      ),
  )
  parser.add_argument(
      "--prebuilt-image",
      action="store_true",
      help=(
          "--image is the prebuilt driver image (docker/driver/Dockerfile):"
          " install nothing but the wheel, with no package index."
      ),
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Print the resources as JSON; create nothing.",
  )
  parser.add_argument(
      "harbor_args",
      nargs=argparse.REMAINDER,
      help="-- followed by harbor run arguments.",
  )
  args = parser.parse_args(argv)
  if args.harbor_args[:1] == ["--"]:
    args.harbor_args = args.harbor_args[1:]
  if args.dataset_uri and args.job_config:
    parser.error("pass --dataset-uri or --job-config, not both")
  if not args.harbor_args and not args.job_config:
    parser.error(
        "pass --job-config or harbor run arguments after --, e.g. -- -d"
        " DATASET -a oracle"
    )
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the CLI; returns the process exit code."""
  args = _parse_args(sys.argv[1:] if argv is None else argv)
  wheel = pathlib.Path(args.wheel)
  manifest = (
      fleet_lib.load_task_manifest(args.manifest) if args.manifest else None
  )
  node_selector = None
  if args.driver_node_selector:
    node_selector = dict(
        p.split("=", 1) for p in args.driver_node_selector.split(",") if p
    )
  tolerations: tuple[dict[str, Any], ...] = ()
  if args.driver_tolerations is not None:
    if not args.driver_tolerations.strip():
      raise ValueError("--driver-tolerations must not be empty")
    tolerations = fleet_lib.parse_tolerations(args.driver_tolerations)
  config_map, jobset = build_resources(
      name_prefix=args.name_prefix,
      namespace=args.namespace,
      image=args.image,
      service_account=args.service_account,
      wheel_filename=wheel.name,
      wheel_bytes=wheel.read_bytes(),
      harbor_args=args.harbor_args,
      env_kwargs=prewarm.parse_env_kwargs(args.ek),
      manifest=manifest,
      job_config=(
          pathlib.Path(args.job_config).read_text(encoding="utf-8")
          if args.job_config
          else None
      ),
      admission=(
          pathlib.Path(args.quarantine).read_text(encoding="utf-8")
          if args.quarantine
          else None
      ),
      node_selector=node_selector,
      tolerations=tolerations,
      kueue_queue=args.kueue_queue,
      cpu=args.driver_cpu,
      memory=args.driver_memory,
      keep_alive_sec=args.keep_alive_sec,
      prebuilt_image=args.prebuilt_image,
      dataset_uri=args.dataset_uri,
      results_uri=args.results_uri,
  )
  if args.dry_run:
    print(
        json.dumps(
            {"apiVersion": "v1", "kind": "List", "items": [config_map, jobset]},
            indent=2,
        )
    )
    return 0
  create_resources(config_map, jobset, kube_context=args.kube_context)
  name = jobset["metadata"]["name"]
  print(
      f"Created JobSet {args.namespace}/{name}. Follow it with:\n  kubectl -n"
      f" {args.namespace} logs -f -l jobset.sigs.k8s.io/jobset-name={name}"
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
