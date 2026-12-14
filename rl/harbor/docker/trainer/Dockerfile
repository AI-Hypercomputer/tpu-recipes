# Prebuilt trainer image: a rollout/trainer image plus Harbor, agent-sandbox
# and the host-side harness packages, so harbor_env runs inside the trainer
# process and installs nothing from the network at start-up.
#
# The base image's own packages (jax, tunix, vllm, ...) must not change, so
# this installs from the driver lock (driver/requirements.lock, hash-pinned)
# only the packages the base lacks, without dependencies: versions the base
# already has are kept, even where Harbor declares a narrower range. The one
# allowed change is agent-sandbox, which is replaced by AGENT_SANDBOX_COMMIT,
# the commit harbor_env is tested against, plus the packages named in
# UPGRADE_PACKAGES (space-separated), which get the lock's version where a
# base's own one is older than the lock (e.g. pydantic-settings for litellm).
# The build fails if any other package changes or the imports below fail.
#
# With a harbor_env wheel in trainer/harbor_env_wheel/ (`build_image.sh
# trainer ... WHEEL`), it is installed too, without dependencies. Tunix's YAML
# recipe launcher passes the recipe's config file to the pods as a path
# relative to the Tunix repo, so if the working directory has no `tunix`, the
# installed Tunix package is linked there. A SHA-256-verified `kubectl` binary
# is also installed into /usr/local/bin if the base image lacks one, so
# `teardown_gang_on_exit` can delete sibling JobSets from the orchestrator pod.
#
# PYTHON is the base's primary Python; EXTRA_PYTHONS (space-separated, optional)
# lists additional Python executables in multi-venv bases (e.g. a separate
# rollout venv) that also need Harbor, agent-sandbox, harnesses and harbor_env.
# pip is bootstrapped (ensurepip) where an environment has none, e.g. a
# uv-created venv.
#
# Build context: the docker/ directory. Build with
# `scripts/build_image.sh trainer ...`, which passes BASE_IMAGE,
# AGENT_SANDBOX_COMMIT, UPGRADE_PACKAGES, PYTHON and EXTRA_PYTHONS.

ARG BASE_IMAGE
ARG WHEEL_BUILDER_IMAGE=python:3.12-slim

FROM ${WHEEL_BUILDER_IMAGE} AS agent-sandbox-wheels
ARG AGENT_SANDBOX_COMMIT
ARG KUBECTL_VERSION=v1.36.6
ARG KUBECTL_SHA256_AMD64=29818b6729dc9262b692307470d0558d027725e738be5dd47c760261868a2634
ARG KUBECTL_SHA256_ARM64=35507ef408c3d38849e5d3203e18f8e861db822aa664101a9ced0869edd06046
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
# A full clone (blobs fetched on demand) keeps the tags, so the client wheel
# gets its real version rather than 0.1.devN.
RUN test -n "${AGENT_SANDBOX_COMMIT}" \
    && git clone -q --filter=blob:none --no-checkout \
        https://github.com/kubernetes-sigs/agent-sandbox.git /src \
    && git -C /src checkout -q "${AGENT_SANDBOX_COMMIT}" \
    && cd /src \
    && python -m pip wheel --no-cache-dir --no-deps --wheel-dir /wheels \
        clients/python/agentic-sandbox-client examples/agent-sandbox-rl
# Pinned kubectl for gang teardown (`teardown_gang_on_exit`) in base images
# that do not ship it.
RUN python -c 'import hashlib, os, pathlib, platform, urllib.request; \
    arch, want = { \
        "x86_64": ("amd64", os.environ["KUBECTL_SHA256_AMD64"]), \
        "aarch64": ("arm64", os.environ["KUBECTL_SHA256_ARM64"]), \
    }[platform.machine()]; \
    ver = os.environ["KUBECTL_VERSION"]; \
    url = f"https://dl.k8s.io/release/{ver}/bin/linux/{arch}/kubectl"; \
    data = urllib.request.urlopen(url, timeout=120).read(); \
    got = hashlib.sha256(data).hexdigest(); \
    assert got == want, f"kubectl sha256 mismatch: {got} != {want}"; \
    pathlib.Path("/kubectl").write_bytes(data); \
    os.chmod("/kubectl", 0o755)'

FROM ${BASE_IMAGE}
# The base image's primary Python and optional extra venv Pythons.
ARG PYTHON=python3
ARG EXTRA_PYTHONS=""
ARG UPGRADE_PACKAGES=""
COPY driver/requirements.lock trainer/packages.py /tmp/trainer/
COPY --from=agent-sandbox-wheels /wheels/ /tmp/trainer/wheels/
COPY --from=agent-sandbox-wheels /kubectl /tmp/trainer/kubectl
COPY trainer/harbor_env_wheel/ /tmp/trainer/harbor_env_wheel/
# `set -e` does not stop on a failure inside an `&&` chain or a `for` loop,
# so each iteration ends with `|| exit 1`: a failure for any Python fails the
# build. Unset any base-image `PIP_CONSTRAINT` / `UV_CONSTRAINT` for this layer
# only so `UPGRADE_PACKAGES` and `agent-sandbox` wheels are not blocked by a
# base lockfile; `packages.py check before.json` enforces that no other base
# package changes version.
RUN set -eu \
    && unset PIP_CONSTRAINT UV_CONSTRAINT \
    && workdir="$(pwd)" \
    && for py in "${PYTHON}" ${EXTRA_PYTHONS}; do \
         { echo "=== installing harbor_env deps into ${py} ===" \
         && "${py}" --version \
         && cd /tmp/trainer \
         && { "${py}" -m pip --version >/dev/null 2>&1 \
              || "${py}" -m ensurepip; } \
         && "${py}" packages.py snapshot before.json \
         && "${py}" packages.py missing requirements.lock ${UPGRADE_PACKAGES} \
             > missing.txt \
         && echo "[${py}] installing $(grep -c '==' missing.txt || true) missing packages" \
         && if [ -s missing.txt ]; then \
              "${py}" -m pip install --no-cache-dir --require-hashes --no-deps \
                  --requirement missing.txt; \
            fi \
         && "${py}" -m pip install --no-cache-dir --no-deps --force-reinstall \
             wheels/*.whl \
         && "${py}" packages.py check before.json \
             k8s-agent-sandbox agent-sandbox-rl ${UPGRADE_PACKAGES} \
         && cd / \
         && "${py}" -c "import agent_sandbox_rl, harbor.agents.terminus_2, harbor.environments.gke, harbor.verifier.verifier, k8s_agent_sandbox, minisweagent, yaml" \
         && if ls /tmp/trainer/harbor_env_wheel/harbor_env-*.whl >/dev/null 2>&1; then \
              "${py}" -m pip install --no-cache-dir --no-deps --force-reinstall \
                  /tmp/trainer/harbor_env_wheel/harbor_env-*.whl \
              && "${py}" -c "import harbor_env.adapters.tunix, harbor_env.adapters.tunix_recipe"; \
            fi; } || exit 1; \
       done \
    && if [ ! -e "${workdir}/tunix" ]; then \
         ln -s "$("${PYTHON}" -c "import os, tunix; print(os.path.dirname(tunix.__file__))")" \
             "${workdir}/tunix"; \
       fi \
    && if ! command -v kubectl >/dev/null 2>&1; then \
         mkdir -p "${KUBECTL_DIR:-/usr/local/bin}" \
         && cp /tmp/trainer/kubectl "${KUBECTL_DIR:-/usr/local/bin}/kubectl" \
         && chmod 0755 "${KUBECTL_DIR:-/usr/local/bin}/kubectl"; \
       fi \
    && rm -rf /tmp/trainer
