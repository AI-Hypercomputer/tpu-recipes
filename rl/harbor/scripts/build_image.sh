#!/bin/bash
# Builds a prebuilt harbor_env image with Cloud Build.
#
# Usage:
#   scripts/build_image.sh [--dry-run] driver PROJECT REPO [BASE_IMAGE]
#   scripts/build_image.sh [--dry-run] [--kaniko] trainer PROJECT REPO BASE_IMAGE [WHEEL]
#
# driver: docker/driver/Dockerfile, the eval driver for
#   `eval_jobset --prebuilt-image`; BASE_IMAGE defaults to python:3.12-slim.
# trainer: docker/trainer/Dockerfile, BASE_IMAGE (a rollout/trainer image,
#   pinned by digest, IMAGE@sha256:...) plus Harbor, agent-sandbox and the
#   harnesses. A tag is refused: Trellis bases move under tags like :lkg, and
#   the image tag below hashes the BASE_IMAGE string, so a tag would keep
#   returning the image built on an older base. With WHEEL (a harbor_env
#   wheel), the image also has harbor_env itself, for launchers that cannot
#   install it when the pods start (Tunix's YAML recipe launcher), and the tag
#   hashes the wheel too, so each wheel gets its own image. UPGRADE_PACKAGES
#   (env, space-separated lock package names) replaces those base packages
#   with the driver lock's versions (see docker/trainer/Dockerfile).
#   TRAINER_PYTHON (env, default python3) is the base's primary Python, for
#   bases where that is not `python3` on PATH.
#   EXTRA_TRAINER_PYTHONS (env, optional, space-separated) lists additional
#   Python executables inside multi-venv bases (e.g. a separate rollout venv)
#   that also receive Harbor, agent-sandbox, harnesses and WHEEL.
#
# --kaniko: builds with kaniko and one snapshot per stage instead of
#   `docker build`, for bases with so many layers (about 120) that `docker
#   build` fails with "max depth exceeded". The trainer layer then works on
#   any base that has Tunix in that Python.
#
# PROJECT is the Cloud Build project; REPO is an Artifact Registry path prefix
# that project can push to, e.g. REGION-docker.pkg.dev/PROJECT/REPO. The image
# is REPO/harbor-env-KIND:TAG, where TAG hashes the build inputs, BASE_IMAGE
# and the agent-sandbox commit, so an unchanged image is not rebuilt. Prints
# the image as REPO/harbor-env-KIND@sha256:...
#
# Needs `gcloud` logged in with Cloud Build and Artifact Registry access.

set -euo pipefail

usage() {
  sed -n '2,/^$/{s/^# \{0,1\}//;p}' "$0" >&2
  exit 2
}

dry_run=false
builder=docker
args=()
for arg in "$@"; do
  case "${arg}" in
    --dry-run) dry_run=true ;;
    --kaniko) builder=kaniko ;;
    -*) echo "unknown option: ${arg}" >&2; usage ;;
    *) args+=("${arg}") ;;
  esac
done
set -- "${args[@]}"
[[ $# -ge 3 && $# -le 5 ]] || usage
kind="$1"
project="$2"
repo="${3%/}"
base_image="${4:-}"
wheel="${5:-}"
[[ $# -le 4 || "${kind}" == trainer ]] || usage

root="$(cd "$(dirname "$0")/.." && pwd)"
case "${kind}" in
  driver)
    context="${root}/docker/driver"
    dockerfile="Dockerfile"
    inputs=("${context}/Dockerfile" "${context}/requirements.lock")
    base_image="${base_image:-python:3.12-slim}"
    ;;
  trainer)
    [[ -n "${base_image}" ]] || usage
    [[ "${base_image}" == *@sha256:* ]] || {
      echo "trainer BASE_IMAGE must be pinned by digest (IMAGE@sha256:...)" >&2
      exit 2
    }
    context="${root}/docker"
    dockerfile="trainer/Dockerfile"
    inputs=("${context}/trainer/Dockerfile" "${context}/trainer/packages.py"
            "${context}/driver/requirements.lock")
    if [[ $# -eq 5 ]]; then
      if [[ -z "${wheel}" ]]; then
        echo "WHEEL is empty; pass a harbor_env-*.whl file (or omit the 5th argument to build without a wheel)" >&2
        exit 2
      fi
      [[ -f "${wheel}" && "$(basename "${wheel}")" == harbor_env-*.whl ]] || {
        echo "WHEEL must be a harbor_env-*.whl file: ${wheel}" >&2
        exit 2
      }
      inputs+=("${wheel}")
    fi
    ;;
  *) usage ;;
esac
commit="$(sed -n 's/^AGENT_SANDBOX_COMMIT = "\([0-9a-f]\{40\}\)"$/\1/p' \
  "${root}/harbor_env/harbor/fleet.py")"
[[ -n "${commit}" ]] || {
  echo "AGENT_SANDBOX_COMMIT not found in harbor_env/harbor/fleet.py" >&2
  exit 1
}
upgrades="${UPGRADE_PACKAGES:-}"
python="${TRAINER_PYTHON:-python3}"
extra_pythons=""
set -f
for _py in ${EXTRA_TRAINER_PYTHONS:-}; do
  [[ "${_py}" =~ ^[A-Za-z0-9._/+:-]+$ && "${_py}" != -* ]] || {
    set +f
    echo "invalid EXTRA_TRAINER_PYTHONS entry: ${_py}" >&2
    exit 2
  }
  extra_pythons+="${extra_pythons:+ }${_py}"
done
set +f
# The defaults (docker, python3, empty extra_pythons) add nothing, so existing
# tags stay valid.
variant=""
[[ "${builder}" == docker ]] || variant+=" ${builder}"
[[ "${python}" == python3 ]] || variant+=" ${python}"
[[ -z "${extra_pythons}" ]] || variant+=" extra-pythons=${extra_pythons}"
tag="$( { cat "${inputs[@]}"; echo "${base_image}" "${commit}" "${upgrades}${variant}"; } \
  | sha256sum | cut -c1-16)"
image="${repo}/harbor-env-${kind}:${tag}"

digest() {
  gcloud artifacts docker images describe "${image}" --project "${project}" \
    --format='value(image_summary.digest)' 2>/dev/null
}

if [[ "${dry_run}" == true ]]; then
  echo "would build ${image} (base ${base_image}, agent-sandbox ${commit}${wheel:+, $(basename "${wheel}") $(sha256sum "${wheel}" | cut -c1-12)}${upgrades:+, upgrades ${upgrades}}${variant:+,${variant}})"
  exit 0
fi
if ! sha="$(digest)" || [[ -z "${sha}" ]]; then
  config="$(mktemp)"
  build_context="$(mktemp -d)"
  trap 'chmod -R u+w "${build_context}" 2>/dev/null || true; rm -rf "${config}" "${build_context}"' EXIT
  # The trainer Dockerfile installs the wheels in trainer/harbor_env_wheel/
  # (none without WHEEL).
  cp -r "${context}/." "${build_context}/"
  chmod -R u+w "${build_context}"
  if [[ "${kind}" == trainer ]]; then
    rm -rf "${build_context}/trainer/harbor_env_wheel"
    mkdir -p "${build_context}/trainer/harbor_env_wheel"
    if [[ -n "${wheel}" ]]; then
      cp "${wheel}" "${build_context}/trainer/harbor_env_wheel/"
    fi
  fi
  if [[ "${builder}" == kaniko ]]; then
    # kaniko pushes the image itself; pinned so builds are reproducible.
    cat >"${config}" <<EOF
steps:
- name: gcr.io/kaniko-project/executor@sha256:4e7a52dd1f14872430652bb3b027405b8dfd17c4538751c620ac005741ef9698
  args: [--dockerfile=${dockerfile}, --context=dir:///workspace,
         --build-arg=BASE_IMAGE=${base_image},
         --build-arg=AGENT_SANDBOX_COMMIT=${commit},
         "--build-arg=UPGRADE_PACKAGES=${upgrades}",
         --build-arg=PYTHON=${python},
         "--build-arg=EXTRA_PYTHONS=${extra_pythons}",
         --destination=${image},
         --single-snapshot, --snapshot-mode=redo, --compressed-caching=false]
timeout: 3600s
options: {machineType: E2_HIGHCPU_32, diskSizeGb: 300}
EOF
  else
    cat >"${config}" <<EOF
steps:
- name: gcr.io/cloud-builders/docker
  args: [build, -f, ${dockerfile}, --build-arg, BASE_IMAGE=${base_image},
         --build-arg, AGENT_SANDBOX_COMMIT=${commit},
         --build-arg, "UPGRADE_PACKAGES=${upgrades}",
         --build-arg, PYTHON=${python},
         --build-arg, "EXTRA_PYTHONS=${extra_pythons}", -t, ${image}, .]
images: [${image}]
timeout: 3600s
options: {machineType: E2_HIGHCPU_8, diskSizeGb: 200}
EOF
  fi
  gcloud builds submit --project "${project}" --config "${config}" \
    "${build_context}" >&2
  sha="$(digest)"
fi
echo "${repo}/harbor-env-${kind}@${sha}"
