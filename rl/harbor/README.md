# Harbor Environments

`harbor-env` provides a Harbor-first, framework-neutral async environment, agent
harness, and verification suite for RL post-training and standalone benchmark
evaluation.

## Directory Layout

*   `harbor_env/`: 3P-clean Python package (`>=3.12`).
    *   `core/`: Framework-free async environment protocol (`AsyncEnv`: `reset`,
        `step`, `verify`, `close`).
    *   `adapters/`: Thin runtime adapters for RL trainers (such as Tunix
        `BaseTaskEnv`).
    *   `harbor/`: Thin RL step adapter over Harbor `Task`, `BaseEnvironment`,
        and `Verifier`, plus GKE pod and warm-pool sandbox backends.
    *   `converters/`: Dataset and task converters (such as R2E-Gym to Harbor).
    *   `harnesses/`: Pluggable host-driven agent harnesses (Terminus-2,
        mini-SWE-agent, and OpenHands CodeAct) and optional proxy harnesses.
*   `tests/`: Unit, wheel purity, and conformance tests.
*   `wheelhouse.lock`: Pinned Harbor wheel lockfile (`harbor==0.24.0` with
    verified SHA-256). `pyproject.toml` declares the compatible range
    (`harbor>=0.24.0,<0.25`); the lockfile is the exact tested pin used for
    container installs.

## Packaging & Installation

*   **Wheel Build (GKE Eval & Rollout)**: Build the wheel with
    `python -m build --wheel` (producing
    `dist/harbor_env-0.1.0-py3-none-any.whl`) to ship to GKE containers:
    *   **Standalone Evaluation (`uv venv`)**: Install `wheelhouse.lock` and
        the built wheel into an isolated Python `>=3.12` virtual environment and
        run `pytest tests`.
    *   **In-Process TPU Rollout**: Install the built wheel, `harbor==0.24.0`,
        and minimal leaf wheels with `uv pip install --no-deps` so trainer and
        inference packages (`jax`, `tunix`, `vllm`) remain unmodified.
*   **Local Editable Development**:

```bash
pip install -e ".[harbor,dev]"
pytest
```

## Running Harbor Tasks on Agent-Sandbox Warm Pools

`harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment` is a Harbor
backend for stock `harbor run`. It subclasses Harbor's `GKEEnvironment` and
claims each trial's pod from the shared agent-sandbox-rl fleet (warm pools,
run isolation, teardown and reaper) instead of creating a bare pod. Image
builds (Cloud Build to Artifact Registry) and exec / upload / download are
Harbor's own.

`agent_sandbox_rl` is not on PyPI. Install it and its client from
kubernetes-sigs/agent-sandbox at the commit pinned in
`harbor_env/harbor/fleet.py` (`AGENT_SANDBOX_COMMIT`), next to
`harbor[gke]` and this package. The cluster needs the agent-sandbox
controller (v1.0.4 or later) and CRDs installed.

```bash
COMMIT=1b7d5336539b9acd44ec431a61f4e83700a0a392  # AGENT_SANDBOX_COMMIT
REPO=git+https://github.com/kubernetes-sigs/agent-sandbox.git@${COMMIT}
pip install "harbor[gke]==0.24.0" \
  "${REPO}#subdirectory=clients/python/agentic-sandbox-client" \
  "${REPO}#subdirectory=examples/agent-sandbox-rl"
pip install --no-deps .   # or dist/harbor_env-0.1.0-py3-none-any.whl
```

```bash
# 1. Build missing task images and write the warm-pool manifest.
python -m harbor_env.harbor.prewarm -p ./tasks --out manifest.json \
  --ek cluster_name=CLUSTER --ek region=REGION --ek project_id=PROJECT \
  --ek registry_location=REGION --ek registry_name=REPO \
  --ek namespace=SANDBOX_NAMESPACE --ek run_id=RUN_ID

# 2. Run with stock Harbor; the fleet warms the manifest's images at start.
harbor run -p ./tasks -a oracle -y \
  --env harbor_env.harbor.agent_sandbox_env:AgentSandboxEnvironment \
  --ek cluster_name=CLUSTER --ek region=REGION --ek project_id=PROJECT \
  --ek registry_location=REGION --ek registry_name=REPO \
  --ek namespace=SANDBOX_NAMESPACE --ek run_id=RUN_ID \
  --ek task_manifest=manifest.json
```

For large jobs, run `python -m harbor_env.harbor.compat run ...` instead of
`harbor run ...` (as `eval_jobset` drivers do). It applies two fixes where the
installed Harbor lacks them (a task that fails to start is recorded as that
trial's error instead of cancelling every other trial, harbor#2735; retries
back off with `wait_multiplier` 2.0 unless the job config sets it) and also
preserves failed retried attempts' `result.json` under
`<job>/retried_attempts/`.

When Cloud Build and Artifact Registry live in a different project from the
cluster, add `--ek image_project_id=IMAGE_PROJECT`. Put sandboxes on a
dedicated nodepool with `--ek node_selector=KEY=VALUE`; for a nodepool tainted
`workload=sandbox:NoSchedule`, also add
`--ek node_tolerations=workload=sandbox:NoSchedule`. In a namespace watched by
`cluster_reaper.py`, run Harbor from an in-cluster JobSet and pass
`--ek created_by=<jobset-prefix>`, or the reaper deletes the claims after its
grace period.

### Running in a Namespace Watched by `cluster_reaper.py`

`cluster_reaper.py` (`experimental/sandbox-monitor/`) deletes a
SandboxClaim older than five minutes unless its `app.kubernetes.io/created-by`
label names an active JobSet, which a workstation-driven `harbor run` does not
have. Run the driver in the cluster instead, like Trellis RL runs, with
`harbor_env.harbor.eval_jobset`. It creates a JobSet `<prefix>-eval` whose
pod installs `harbor[gke]`, agent-sandbox and the given wheel into a venv and
runs `harbor run` with `in_cluster=true` and `created_by=<prefix>-eval`:

```bash
python -m harbor_env.harbor.prewarm -p ./tasks --out manifest.json --ek ...
python -m harbor_env.harbor.eval_jobset --name-prefix RUN --namespace trellis \
  --image DRIVER_IMAGE --service-account SA \
  --wheel dist/harbor_env-0.1.0-py3-none-any.whl \
  --manifest manifest.json --ek ... \
  --dataset-uri gs://BUCKET/datasets/harbor/DATASET/VERSION -- -a oracle -n 50
```

To skip those installs, build the prebuilt driver image once with
`scripts/build_image.sh driver PROJECT REPO` (Cloud Build; Harbor,
agent-sandbox and the host-side harness packages from the hash-pinned
`docker/driver/requirements.lock`) and pass it as `--image IMAGE
--prebuilt-image`: the pod then installs only the wheel, with no package index,
and starts `harbor run` within seconds.

Manifest images are trusted as built, so the pod needs no `gcloud`. Use
`--dry-run` to print the resources first. The pod log lists each trial's
reward and failed trials' exceptions. To inspect full trial
directories, pass `--keep-alive-sec N`: the pod stays up for N seconds after
the run, so `jobs/` can be copied out with a `tar` exec before you delete the
JobSet. After `harbor run`, the pod reaps the
run's fleet resources by `run_id` (default: the prefix), because
agent-sandbox-rl's exit-time teardown can leave warm pools behind when more
than one image was warmed. For a workstation-driven run, do the same:

```bash
python -m agent_sandbox_rl.reaper --namespace SANDBOX_NAMESPACE --run-id RUN_ID
```

A task whose `task.toml` sets `[environment] docker_image` runs that image
as-is, with no build (unless the run forces builds and the task also has an
`environment/Dockerfile`), as in Harbor's other backends. `prewarm` lists it in
the manifest only if the image is in Artifact Registry: copy public images
there first with `scripts/mirror_images.sh` and point `docker_image` at the
copy, pinned by digest.

Many verifiers download their tools while grading (Terminal-Bench 2's
`tests/test.sh` installs curl, uv and pytest; SWE-bench Verified's
`uv run parser.py` fetches its dependencies), which fails without network.
With `--ek offline_grader_deps=true` (passed to `prewarm` and to the run alike),
each task image gets a grading variant: a throwaway build stage runs the task's
`tests/test.sh` once, and the final image adds only the uv and apt caches it
filled, plus `UV_OFFLINE=1`. Tasks with a prebuilt `docker_image` get the
variant built on top of it, so they need no copy in Artifact Registry. Not
covered: `pip install` and other downloads at grading time; the Oracle/Nop
check finds such tasks. See `harbor_env/harbor/grader_deps.py`.

To keep tasks whose reference solution fails (or whose empty attempt passes)
out of eval and training, run Oracle and Nop on them, then
`python -m harbor_env.harbor.admission --oracle ORACLE_JOB_DIR --nop
NOP_JOB_DIR --out quarantine.json` (repeat `--oracle` for flaky detection), and
keep `quarantine.json` next to the dataset snapshot. Only its `admitted` tasks
may run (fail closed: tasks the gate never judged are refused too):
`--ek admitted_tasks=quarantine.json` (or `eval_jobset --quarantine
quarantine.json`, or `admitted_tasks` in Tunix `environment_kwargs`) makes
other tasks fail to start with `TaskNotAdmittedError`, and `prewarm
--quarantine quarantine.json` builds only admitted tasks.

Multi-container (docker-compose) tasks are not supported on warm pools.

`--ek egress_enforced=true` gives every sandbox no network (default deny):
the guard init container (`--ek metadata_guard_image=...`, required) rejects
all of the pod's outgoing traffic except loopback, so no internet, cluster
services, DNS or metadata server, and incoming connections get no reply.
`kubectl exec` is not affected, and the sandbox container cannot undo the rules
(no NET_ADMIN or NET_RAW). Only then are no-network tasks accepted; without it
Harbor rejects them instead of running them with network access. Tasks that ask
for network also run without it, so combine it with `offline_grader_deps`.

`--ek dynamic_network_policy=true` instead honors each task's per-phase
network policies (`[agent]` / `[verifier]` `network_mode`, Harbor's
`--allow-agent-host`), as in DeepSWE, where setup may use the network but the
agent and the separate verifier get none. The guard init container still
blocks the metadata server, then routes all other egress through a policy
chain; a sidecar with NET_ADMIN, which only the driver execs into, switches it
atomically between public, no network and an allowlist (loopback, DNS, and the
allowed hosts' IPv4 addresses, resolved by the driver). A failed switch fails
the trial. With `run_eval --dynamic-network-policy`, mini-SWE-agent installs
itself during setup and then reaches only the model during the agent phase.

### Evaluating an OpenAI-Compatible Endpoint

`harbor_env.harbor.run_eval` is a thin front end for `eval_jobset`. It runs
stock `harbor run` with Terminus-2 or Harbor's installed mini-SWE-agent
against a served model (for example `vllm serve`). It takes the cluster
settings from a JSON file and the eval choices from flags:

```bash
python -m harbor_env.harbor.run_eval --config cluster.json --name-prefix RUN \
  --wheel harbor_env-0.1.0-py3-none-any.whl \
  --dataset-uri gs://BUCKET/datasets/harbor/DATASET/VERSION \
  --manifest manifest.json --quarantine quarantine.json --task-file tasks.txt \
  --agent terminus-2 --api-base http://SERVER:8000/v1 --model MODEL \
  --concurrency 32
```

*   **Agents.**
    *   Terminus-2 calls the model from the driver.
    *   mini-SWE-agent installs itself in the sandbox and calls the model from
        there, so its runs set `egress_enforced=false`. The metadata server
        stays blocked by `metadata_guard_image`.
*   **Defaults:** temperature 0.1, top_p 0.95, 8,192 output tokens, a 64K
    context (`--max-input-tokens`) and 100 turns.
*   **Selecting tasks.** With `--quarantine`, pass the admitted tasks with
    `--task-file`. Tasks the admission gate refused fail with
    `TaskNotAdmittedError`.
*   **Results.** The driver writes them to `--results-uri` (default
    `<results_root>/<name-prefix>`):
    *   `summary.json` from `harbor_env.harbor.summary`, with:
        *   per-trial reward and status;
        *   totals, where infra errors are counted apart from model errors
            (agent timeouts and context or output overflows count as reward
            0);
        *   phase timings;
        *   the exact `harbor run` command, the Harbor version and the
            dataset reference.
    *   `jobs.tar.gz` with Harbor's job directory.
    *   `eval_jobset --results-uri` does the same for any run.

`scripts/compare_eval_results.py` compares two runs of one benchmark task by
task (from `summary.json`, a Harbor job directory, or a directory of per-attempt
JSON files). It prints the overlap, per-task agreement, each solve rate with a
Wilson interval, the paired difference with Newcombe's interval, an exact
McNemar test, and the tasks where the runs disagree.

### Reproducing a Native Eval with Public Tools

The native evals are stock `harbor run` against stock `vllm serve`; our cluster
backend only supplies the sandboxes. Harbor's own Docker environment runs the
same eval on one machine. Replace `SERVER` (a host the Harbor process can reach)
and `MODEL_DIR`.

1.  **Harbor**: `pip install harbor==0.24.0` (Python 3.12) and Docker.

2.  **Tasks**, pinned:

    Benchmark                  | Harbor registry name    | Pinned by content digest
    -------------------------- | ----------------------- | ------------------------
    Terminal-Bench 2.0         | `terminal-bench@2.0`    | `terminal-bench/terminal-bench-2@sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b`
    SWE-bench Verified         | `swebench-verified@1.0` | none (see below)

    *   The registry names pin each task to a git commit:
        *   `laude-institute/terminal-bench-2` at `69671fba`;
        *   `laude-institute/harbor-datasets` at `86723674`.
    *   With the digest form, task names carry the org prefix (for example
        `-i terminal-bench/fix-git`). In a job config, write it as:

        ```yaml
        datasets:
          - name: terminal-bench/terminal-bench-2
            ref: sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b
        ```

    *   The Terminal-Bench digest has the same 89 tasks as `terminal-bench@2.0`,
        with the same files, timeouts, images and resources. Only the
        `task.toml` schema differs, and `install-windows-3.11` is named
        `install-windows-3-11` (checked Nov 17, 2026).
    *   For SWE-bench Verified, use `swebench-verified@1.0`. The digest-pinned
        `swe-bench/swe-bench-verified` (`sha256:b934b0cc…`) is a later
        revision: its `tests/test.sh`, `solution/solve.sh` and Dockerfiles
        differ in all 500 tasks (for example, the grader no longer runs
        `git clean -fd`), so its scores are not comparable.

3.  **Model server.** This is the Qwen3.5-397B-A17B server we used, on one TPU
    v5p slice with 16 chips (4 hosts joined with Ray):

    ```bash
    # vLLM 51da0ca66 + tpu-inference dbc73c36 (branch atwigg/mlperf of
    # github.com/vllm-project/tpu-inference).
    export MODEL_IMPL_TYPE=vllm NEW_MODEL_DESIGN=1 USE_MOE_EP_KERNEL=0 \
      RAGGED_GATHER_REDUCE_VERSION=v2 TPU_MULTIHOST_BACKEND=ray
    vllm serve MODEL_DIR --served-model-name qwen3.5-397b \
      --host 0.0.0.0 --port 8000 \
      --tensor-parallel-size 16 --enable-expert-parallel \
      --additional-config '{"sharding": {"sharding_strategy": {"enable_dp_attention": true}}}' \
      --language-model-only --max-model-len 65536 \
      --max-num-seqs 16 --max-num-batched-tokens 4096 \
      --block-size 256 --enable-prefix-caching --mamba-cache-mode align \
      --gpu-memory-utilization 0.85 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --default-chat-template-kwargs '{"enable_thinking": false}'
    ```

    *   **tpu-inference dbc73c36.** It has commit 56ff2625, which installs the
        hybrid KV-cache hooks in vLLM's engine process. Without it,
        multi-process `vllm serve` of Qwen3.5 (with GDN layers and prefix
        caching) gives long or concurrent prompts wrong answers or "!!!!".
        Attention DP also avoids this bug.
    *   **`RAGGED_GATHER_REDUCE_VERSION=v2`.** The default v3 MoE kernel is
        built for v7x and fails on v5p.
    *   **lm_head weights.** tpu-inference drops the untied `lm_head` of
        Qwen3.5, so every token decodes as "!". In the HF checkpoint, rename
        `lm_head.weight` to `language_model.lm_head.weight` (the same tensor).
        We also reorder the shards so each layer's MoE tensors are next to each
        other, which keeps host memory bounded while the model loads.
    *   **Attention DP and 64K.** Each attention-DP rank holds about 78K tokens
        of KV cache, and one request must fit in one rank.
    *   **Tool-call flags.** Harbor's mini-SWE-agent calls the model with
        tools. Without these flags the server returns HTTP 400.

    Check the server with `python3 scripts/check_openai_endpoint.py --base_url
    http://SERVER:8000/v1 --model qwen3.5-397b --lengths 4000,16000,32000,60000
    --concurrency 16`.

4.  **Run.** Each task keeps its own Harbor timeouts. The endpoint has no auth,
    so the API key is a dummy that LiteLLM requires.

    ```bash
    export OPENAI_API_KEY=EMPTY
    harbor run -d terminal-bench@2.0 --env docker -n 10 \
      -a terminus-2 -m openai/qwen3.5-397b \
      --ak api_base=http://SERVER:8000/v1 --ak temperature=0.1 \
      --ak max_turns=100 --ak enable_summarize=false \
      --ak 'llm_kwargs={"api_key": "EMPTY", "top_p": 0.95, "max_tokens": 8192, "timeout": 1800}' \
      --ak 'model_info={"max_input_tokens": 65536, "max_output_tokens": 8192, "input_cost_per_token": 0, "output_cost_per_token": 0}'
    ```

    For SWE-bench Verified we ran Harbor's mini-SWE-agent with the agent
    arguments below, but on our cluster, not with `--env docker`. It calls the
    model from inside the task container, so `SERVER` must be reachable from
    there:

    ```bash
    harbor run -d swebench-verified@1.0 ... -a mini-swe-agent -m openai/qwen3.5-397b \
      --ae OPENAI_API_BASE=http://SERVER:8000/v1 --ae OPENAI_API_KEY=EMPTY \
      --ae MSWEA_API_KEY=EMPTY --ak max_tokens=8192 \
      --ak 'litellm_model_registry={"openai/qwen3.5-397b": {"max_input_tokens": 65536, "max_output_tokens": 8192, "input_cost_per_token": 0, "output_cost_per_token": 0, "litellm_provider": "openai", "mode": "chat"}}'
    ```

### Datasets from a Snapshot

Runs read tasks from a versioned dataset snapshot rather than Harbor's public
registry or a workstation: a directory (any fsspec URL, e.g. GCS) with one
Harbor task directory per task and a `STAGING_MANIFEST.json` that records each
task's Harbor content hash and a digest of the whole dataset. Snapshots are
written once; publish changes as a new version.

```bash
harbor download swebench-verified@1.0 -o ./tasks
python -m harbor_env.harbor.datasets stage ./tasks/swebench-verified \
  gs://BUCKET/datasets/harbor/swebench-verified/1.0
# A subset, e.g. the tasks of a job config, is its own snapshot:
python -m harbor_env.harbor.datasets stage ./tasks/swebench-verified \
  gs://BUCKET/datasets/harbor/swebench-verified-smoke50/1.0 \
  --job-config configs/swebench_verified_smoke50.yaml
```

For SWE-bench (Verified) snapshots that are graded without network, first run
`python -m harbor_env.harbor.swebench_offline ./tasks/swebench-verified`: the
grader's `parser.py` otherwise downloads a requirements.txt / environment.yml
from GitHub that grading never uses (298 of the 500 SWE-bench Verified tasks).

`eval_jobset --dataset-uri URI` copies the tasks it needs, fails unless every
copied task has its manifest hash, and runs them (`harbor run -p` in the
driver). Build images with `prewarm` from the same task directories so the image
tags match. `gs://` needs `gcsfs`, which the driver installs (keeping its
`fsspec`); the prebuilt driver image has it in its lock, so it installs nothing.

### Running in Tunix Distributed RL

`harbor_env.adapters.tunix` registers a Tunix env and agent, so Tunix
rollout workers run `HarborSandboxEnv` episodes with Tunix's own sampler and
token bookkeeping (exact token continuity included). Configure it in a Tunix
YAML recipe with `registry_module=harbor_env.adapters.tunix`,
`env_class_path=harbor_env`, and `agent_class_path=harbor_agent`, and give each
request's `metadata["env_config"]` the task and harness, e.g.
`{"task_dir": "/data/tasks/<task>", "harness": "mini_swe_agent",
"environment_kwargs": {...}}` (see `HarborEnvConfig`). Harness names:
`terminus2` (Harbor's Terminus-2), `mini_swe_agent` (stock mini-swe-agent,
text-based) and `openhands_tunix` (the OpenHands CodeAct scaffold of Tunix's
DeepSWE recipe, `harbor_env.harnesses.openhands`). The verifier's reward is
the episode's final reward; an invalid verifier result fails the trajectory
instead of scoring 0.

For a rollout-only eval with a Tunix `deployment/launch/` (or legacy
`dist_rl/launch/`) YAML recipe (0 trainer
TPUs), use `harbor_env.adapters.tunix_eval_recipe` as the orchestrator and data
module (reusing `harbor_env.adapters.tunix_train_rollout` on rollout workers).
It writes one JSON result per attempt to `attempts/`, merges results into
`summary.json` and `passrates.jsonl`, and resumes on rerun. A trajectory whose
`status` is TIMEOUT, ENV_TIMEOUT or FAILED got no verifier run.

### Sandbox Identity

Code inside a sandbox can ask the metadata server (169.254.169.254) for a
token. On GKE nodes without the GKE metadata server it returns the node service
account's token to every pod; with it, the pod's service account decides (a
namespace's `default` account may be bound to a Google service account through
Workload Identity). Block the metadata server for sandbox pods with
`--ek metadata_guard_image=IMAGE`: an init container, the only one with
`NET_ADMIN`, adds `iptables` REJECT rules for 169.254.169.254 and
169.254.169.252 in the pod's network namespace, and the sandbox container drops
`NET_RAW` so it cannot send raw packets past those rules (tools that need raw
sockets, such as `ping`, then fail in the sandbox). Any image with `iptables`
works, e.g. one built from `docker/metadata_guard/Dockerfile`:

```bash
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/REPO/metadata-guard \
  docker/metadata_guard
```

Also run sandboxes as a dedicated service account with no cloud identity and no
RBAC bindings, created once per namespace:

```bash
kubectl apply -f - <<EOF
apiVersion: v1
kind: ServiceAccount
metadata:
  name: SANDBOX_SA
  namespace: SANDBOX_NAMESPACE
automountServiceAccountToken: false
EOF
```

Pass both `--ek metadata_guard_image=IMAGE` and
`--ek sandbox_service_account=SANDBOX_SA` to `prewarm`, `harbor run` and
`eval_jobset`. Without the guard the fleet logs a warning. The Kubernetes token
is never mounted in sandbox pods.
