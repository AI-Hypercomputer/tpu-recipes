# Prebuilt driver image for `harbor_env.harbor.eval_jobset --prebuilt-image`.
#
# Harbor, agent-sandbox and the host-side harness packages are installed when
# the image is built, so the driver pod installs nothing from the network at
# start-up (it only installs the `:harbor_env_wheel` it is given, without
# dependencies and without a package index).
#
# requirements.lock pins every PyPI package with hashes; see its header to
# regenerate it after editing requirements.in. agent-sandbox is not on PyPI: its
# two packages are built as wheels from AGENT_SANDBOX_COMMIT (the same commit
# as `harbor_env.harbor.fleet.AGENT_SANDBOX_COMMIT`) and installed without
# dependencies, which the lock already contains.
#
# Build with `scripts/build_image.sh driver`, which passes AGENT_SANDBOX_COMMIT
# and tags the image by the hash of its inputs.

ARG BASE_IMAGE=python:3.12-slim

FROM ${BASE_IMAGE} AS agent-sandbox-wheels
ARG AGENT_SANDBOX_COMMIT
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

FROM ${BASE_IMAGE}
ARG UV_VERSION=0.11.32
ENV PYTHONUNBUFFERED=1
# Harbor downloads registry datasets with git.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/driver/requirements.lock
COPY --from=agent-sandbox-wheels /wheels/ /tmp/driver/wheels/
RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}" \
    && python -m venv /opt/harbor-venv \
    && uv pip install --python /opt/harbor-venv/bin/python --no-cache \
        --require-hashes --no-deps --requirement /tmp/driver/requirements.lock \
    && uv pip install --python /opt/harbor-venv/bin/python --no-cache \
        --no-deps /tmp/driver/wheels/*.whl \
    && /opt/harbor-venv/bin/python -m pip check \
    && cd / \
    && /opt/harbor-venv/bin/python -c "import agent_sandbox_rl, gcsfs, harbor.environments.gke, k8s_agent_sandbox, minisweagent, yaml" \
    && rm -rf /tmp/driver
