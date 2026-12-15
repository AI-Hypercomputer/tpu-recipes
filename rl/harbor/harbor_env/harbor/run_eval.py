r"""Runs a stock `harbor run` eval against an OpenAI-compatible endpoint.

A thin front end for `harbor_env.harbor.eval_jobset`: it turns a few
eval-level choices (dataset, agent, endpoint, model, tasks, concurrency) into
the `harbor run` arguments and the eval_jobset flags, takes the cluster
settings from a JSON file, and asks the driver to write a results summary
(`harbor_env.harbor.summary`) to `--results-uri`.

Agents:
  terminus-2      Harbor's host-side agent: the driver calls the model, the
                  sandbox only runs commands.
  mini-swe-agent  Harbor's installed agent: it installs mini-swe-agent in the
                  sandbox and calls the model from there, so sandboxes get
                  network (`egress_enforced=false`; the metadata server stays
                  blocked by `metadata_guard_image`).

Cluster config (JSON), e.g.:

  {"namespace": "NAMESPACE", "service_account": "SA",
   "image": "DRIVER_IMAGE", "prebuilt_image": true,
   "driver_node_selector": "cloud.google.com/gke-nodepool=POOL",
   "results_root": "gs://BUCKET/eval_results",
   "ek": {"cluster_name": "CLUSTER", "region": "REGION", ...}}

Example:

  python -m harbor_env.harbor.run_eval --config cluster.json \
      --name-prefix tb2-run1 --wheel harbor_env-0.1.0-py3-none-any.whl \
      --dataset-uri gs://BUCKET/datasets/harbor/terminal-bench-2/1.0 \
      --manifest manifest.json --agent terminus-2 \
      --api-base http://SERVER:8000/v1 --model MODEL --concurrency 32

Arguments after `--` are appended to `harbor run` as-is.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
import pathlib
import shlex
import sys
from typing import Any
import urllib.parse

from harbor_env.harbor import eval_jobset

AGENTS = ("terminus-2", "mini-swe-agent")

# Defaults used for the Qwen3.5-397B endpoint (64K context); see README.
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_INPUT_TOKENS = 65536
DEFAULT_MAX_OUTPUT_TOKENS = 8192
DEFAULT_MAX_TURNS = 100
# LiteLLM request timeout; the first requests of a new shape can take minutes
# while a TPU server compiles.
DEFAULT_REQUEST_TIMEOUT_SEC = 1800
# Infra failures Harbor re-runs from scratch (it deletes the failed attempt):
# a dropped Kubernetes exec stream (an installed agent runs in one exec that
# lasts the whole episode; all of them broke at once in one API-server blip)
# or a sandbox that did not start.
# A dropped exec stream while copying the verifier's output back from a
# separate verifier sandbox surfaces as DownloadVerifierDirError, and a sandbox
# pod lost mid-command as PodNotFoundError (Harbor matches exact class names).
INFRA_RETRY_EXCEPTIONS = (
    "SandboxInfraError",
    "PodNotFoundError",
    "EnvironmentStartTimeoutError",
    "DownloadVerifierDirError",
)
DEFAULT_INFRA_RETRIES = 2
# Placeholder key: local OpenAI-compatible servers ignore it, LiteLLM needs one.
_API_KEY = "EMPTY"


def _parse_bool(value: Any) -> bool:
  if isinstance(value, bool):
    return value
  if isinstance(value, str) and value.lower() in ("true", "1", "yes"):
    return True
  if isinstance(value, str) and value.lower() in ("false", "0", "no", ""):
    return False
  raise ValueError(f"Expected a boolean, got {value!r}")


def _model_info(max_input: int, max_output: int) -> dict[str, Any]:
  return {
      "max_input_tokens": max_input,
      "max_output_tokens": max_output,
      "input_cost_per_token": 0,
      "output_cost_per_token": 0,
  }


def agent_args(
    *,
    agent: str,
    api_base: str,
    model: str,
    api_key: str = _API_KEY,
    temperature: float = DEFAULT_TEMPERATURE,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> list[str]:
  """Returns the `harbor run` agent and model arguments."""
  litellm_model = f"openai/{model}"
  if agent == "terminus-2":
    llm_kwargs = {
        "api_key": api_key,
        "top_p": DEFAULT_TOP_P,
        "max_tokens": max_output_tokens,
        "timeout": DEFAULT_REQUEST_TIMEOUT_SEC,
    }
    return [
        "-a", "terminus-2", "-m", litellm_model,
        "--ak", f"api_base={api_base}",
        "--ak", f"temperature={temperature}",
        "--ak", f"max_turns={max_turns}",
        "--ak", "enable_summarize=false",
        "--ak", f"llm_kwargs={json.dumps(llm_kwargs)}",
        "--ak", "model_info="
        + json.dumps(_model_info(max_input_tokens, max_output_tokens)),
    ]  # fmt: skip
  if agent == "mini-swe-agent":
    registry = {
        litellm_model: {
            **_model_info(max_input_tokens, max_output_tokens),
            "litellm_provider": "openai",
            "mode": "chat",
        }
    }
    return [
        "-a", "mini-swe-agent", "-m", litellm_model,
        # Read by the agent inside the sandbox (Harbor's ModelConnectionSpec).
        "--ae", f"OPENAI_API_BASE={api_base}",
        "--ae", f"MSWEA_API_KEY={api_key}",
        # LiteLLM's OpenAI client in the sandbox reads this one.
        "--ae", f"OPENAI_API_KEY={api_key}",
        "--ak", f"max_tokens={max_output_tokens}",
        "--ak", f"litellm_model_registry={json.dumps(registry)}",
    ]  # fmt: skip
  raise ValueError(f"agent must be one of {AGENTS}, got {agent!r}")


def task_args(
    tasks: Sequence[str],
    n_tasks: int | None,
    concurrency: int,
    attempts: int,
    infra_retries: int = DEFAULT_INFRA_RETRIES,
) -> list[str]:
  """Returns the task selection, concurrency and retry arguments."""
  args = []
  for task in tasks:
    args += ["-i", task]
  if n_tasks:
    args += ["-l", str(n_tasks)]
  args += ["-n", str(concurrency)]
  if attempts != 1:
    args += ["-k", str(attempts)]
  if infra_retries:
    args += ["-r", str(infra_retries)]
    for name in INFRA_RETRY_EXCEPTIONS:
      args += ["--retry-include", name]
  return args


def env_kwargs(
    config_ek: Mapping[str, Any],
    *,
    agent: str,
    concurrency: int,
    egress_enforced: bool = False,
    dynamic_network_policy: bool = False,
) -> dict[str, Any]:
  """Returns the AgentSandboxEnvironment kwargs for this run."""
  ek = dict(config_ek)
  ek.setdefault("max_concurrent", concurrency)
  if egress_enforced:
    ek["egress_enforced"] = True
  if dynamic_network_policy:
    ek["dynamic_network_policy"] = True
  # Warm only the images of the next `concurrency` tasks, not the whole
  # manifest at fleet start (hundreds of pods for SWE-bench Verified).
  ek.setdefault("warm_window", concurrency)
  if agent == "mini-swe-agent" and not dynamic_network_policy:
    if _parse_bool(ek.get("egress_enforced", False)):
      raise ValueError(
          "mini-swe-agent installs itself and calls the model from the"
          " sandbox, so it cannot run with egress_enforced=true"
      )
    ek["egress_enforced"] = False
  return ek


def network_args(*, agent: str, api_base: str) -> list[str]:
  """`harbor run` arguments for tasks with their own network policies.

  mini-SWE-agent calls the model from inside the sandbox, so the model host is
  added to the agent phase's allowlist (a task whose agent phase has no
  network then reaches only the model). Terminus-2 calls the model from the
  driver and needs nothing.

  Args:
    agent: One of AGENTS.
    api_base: The model endpoint URL.
  """
  if agent != "mini-swe-agent":
    return []
  host = urllib.parse.urlsplit(api_base).hostname
  if not host:
    raise ValueError(f"--api-base has no host: {api_base!r}")
  return ["--allow-agent-host", host]


def eval_jobset_argv(
    *,
    config: Mapping[str, Any],
    name_prefix: str,
    wheel: str,
    harbor_args: Sequence[str],
    ek: Mapping[str, Any],
    dataset_uri: str | None,
    manifest: str | None,
    quarantine: str | None,
    results_uri: str | None,
    dry_run: bool,
) -> list[str]:
  """Returns the `harbor_env.harbor.eval_jobset` command line."""
  argv = [
      "--name-prefix", name_prefix,
      "--namespace", config["namespace"],
      "--image", config["image"],
      "--service-account", config["service_account"],
      "--wheel", wheel,
  ]  # fmt: skip
  if config.get("prebuilt_image"):
    argv.append("--prebuilt-image")
  for key, flag in (
      ("driver_node_selector", "--driver-node-selector"),
      ("driver_cpu", "--driver-cpu"),
      ("driver_memory", "--driver-memory"),
      ("keep_alive_sec", "--keep-alive-sec"),
  ):
    if config.get(key) is not None:
      argv += [flag, str(config[key])]
  for flag, value in (
      ("--dataset-uri", dataset_uri),
      ("--manifest", manifest),
      ("--quarantine", quarantine),
      ("--results-uri", results_uri),
  ):
    if value:
      argv += [flag, value]
  for key, value in ek.items():
    if not isinstance(value, str):
      value = json.dumps(value)
    argv += ["--ek", f"{key}={value}"]
  if dry_run:
    argv.append("--dry-run")
  return argv + ["--", *harbor_args]


def _read_tasks(task_file: str | None) -> list[str]:
  if not task_file:
    return []
  text = pathlib.Path(task_file).read_text(encoding="utf-8")
  return text.replace(",", " ").split()


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
  """Parses the CLI; arguments after `--` go to `harbor run`."""
  p = argparse.ArgumentParser(
      prog="python -m harbor_env.harbor.run_eval",
      description=__doc__.split("\n\n")[0],
  )
  p.add_argument("--config", required=True, help="Cluster settings JSON.")
  p.add_argument("--name-prefix", required=True)
  p.add_argument("--wheel", required=True, help="The :harbor_env_wheel.")
  source = p.add_mutually_exclusive_group(required=True)
  source.add_argument("--dataset-uri", help="Dataset snapshot URI.")
  source.add_argument("--dataset", help="Harbor registry NAME@VERSION.")
  p.add_argument("--manifest", help="prewarm manifest (task -> image).")
  p.add_argument(
      "--quarantine", help="Admission output; only admitted tasks may start."
  )
  p.add_argument("--agent", required=True, choices=AGENTS)
  p.add_argument("--api-base", required=True, help="e.g. http://HOST:8000/v1")
  p.add_argument(
      "--api-key",
      default=None,
      help=(
          "Bearer token for --api-base (defaults to $OPENAI_API_KEY or EMPTY)."
      ),
  )
  p.add_argument("--model", required=True, help="Served model name.")
  p.add_argument("--task", action="append", default=[], help="Task to run.")
  p.add_argument("--task-file", help="File of task names (space/comma/line).")
  p.add_argument("--n-tasks", type=int, help="Run at most this many tasks.")
  p.add_argument("--concurrency", type=int, default=16)
  p.add_argument("--attempts", type=int, default=1)
  p.add_argument(
      "--infra-retries",
      type=int,
      default=DEFAULT_INFRA_RETRIES,
      help=f"Re-runs of a trial that failed with {INFRA_RETRY_EXCEPTIONS}.",
  )
  p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
  p.add_argument(
      "--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS
  )
  p.add_argument(
      "--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS
  )
  p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
  p.add_argument(
      "--results-uri",
      help="Where the summary goes (default: <results_root>/<name-prefix>).",
  )
  p.add_argument(
      "--egress-enforced",
      action="store_true",
      help=(
          "Block all sandbox network egress (for host-side agents on"
          " offline-prepared datasets)."
      ),
  )
  p.add_argument(
      "--dynamic-network-policy",
      action="store_true",
      help=(
          "Honor the tasks' per-phase network policies (e.g. no network for"
          " the agent and the verifier), letting mini-SWE-agent reach only the"
          " model; see AgentSandboxEnvironment's dynamic_network_policy."
      ),
  )
  p.add_argument("--dry-run", action="store_true")
  p.add_argument("harbor_extra", nargs=argparse.REMAINDER)
  args = p.parse_args(argv)
  if args.harbor_extra[:1] == ["--"]:
    args.harbor_extra = args.harbor_extra[1:]
  return args


def build(args: argparse.Namespace) -> list[str]:
  """Returns the eval_jobset argv for parsed `args`."""
  config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
  harbor_args = []
  if args.dataset:
    harbor_args += ["-d", args.dataset]
  api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or _API_KEY
  harbor_args += agent_args(
      agent=args.agent,
      api_base=args.api_base,
      model=args.model,
      api_key=api_key,
      temperature=args.temperature,
      max_input_tokens=args.max_input_tokens,
      max_output_tokens=args.max_output_tokens,
      max_turns=args.max_turns,
  )
  harbor_args += task_args(
      [*args.task, *_read_tasks(args.task_file)],
      args.n_tasks,
      args.concurrency,
      args.attempts,
      args.infra_retries,
  )
  if args.dynamic_network_policy:
    harbor_args += network_args(agent=args.agent, api_base=args.api_base)
  harbor_args += args.harbor_extra
  results_uri = args.results_uri
  if not results_uri and config.get("results_root"):
    results_uri = f"{config['results_root'].rstrip('/')}/{args.name_prefix}"
  return eval_jobset_argv(
      config=config,
      name_prefix=args.name_prefix,
      wheel=args.wheel,
      harbor_args=harbor_args,
      ek=env_kwargs(
          config.get("ek", {}),
          agent=args.agent,
          concurrency=args.concurrency,
          egress_enforced=args.egress_enforced,
          dynamic_network_policy=args.dynamic_network_policy,
      ),
      dataset_uri=args.dataset_uri,
      manifest=args.manifest,
      quarantine=args.quarantine,
      results_uri=results_uri,
      dry_run=args.dry_run,
  )


def main(argv: Sequence[str] | None = None) -> int:
  argv = build(parse_args(sys.argv[1:] if argv is None else argv))
  redacted = eval_jobset.redact_harbor_cmd(argv)
  print(
      "python -m harbor_env.harbor.eval_jobset "
      + " ".join(shlex.quote(a) for a in redacted),
      file=sys.stderr,
  )
  return eval_jobset.main(argv)


if __name__ == "__main__":
  sys.exit(main())
