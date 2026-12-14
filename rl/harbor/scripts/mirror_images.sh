#!/bin/bash
# Copies container images into an Artifact Registry repository, unchanged.
#
# Usage:
#   scripts/mirror_images.sh [--dry-run] DEST IMAGES_FILE
#
# DEST is a registry path prefix, e.g. REGION-docker.pkg.dev/PROJECT/REPO/mirror.
# IMAGES_FILE lists source images, one per line ("-" reads stdin; blank lines
# and "#" comments are skipped). Each source, e.g. docker.io/org/name:tag, is
# copied to DEST/org/name:tag with `crane copy`, which copies the manifest and
# layers byte for byte: same digest, no rebuild. Images already at DEST are
# skipped. For each image, stdout gets "SOURCE<TAB>DEST_REPO@sha256:...", to pin
# a task's `docker_image` (or Dockerfile FROM line) to the copy.
#
# Needs `crane` and push access to DEST, for example:
#   go install github.com/google/go-containerregistry/cmd/crane@v0.20.6
#   gcloud auth configure-docker REGION-docker.pkg.dev
# Anonymous Docker Hub pulls are rate-limited per IP; copy large lists in
# batches.

set -euo pipefail

usage() {
  sed -n '2,/^$/{s/^# \{0,1\}//;p}' "$0" >&2
  exit 2
}

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
  dry_run=true
  shift
fi
[[ $# -eq 2 ]] || usage
dest_prefix="${1%/}"
images_file="$2"
command -v crane >/dev/null || {
  echo "crane not found on PATH (see the header of $0)" >&2
  exit 2
}

# Prints DEST/<repository path>[:tag|@digest] for a source image reference.
dest_ref() {
  local src="$1" path="$1" first="${1%%/*}"
  # Drop the registry host (the first component, if it has a dot or a port, or
  # is localhost); Docker Hub official images live under library/.
  if [[ "$src" == */* && ("$first" == *.* || "$first" == *:* ||
        "$first" == localhost) ]]; then
    path="${src#*/}"
  fi
  [[ "${path%%[:@]*}" == */* ]] || path="library/${path}"
  echo "${dest_prefix}/${path}"
}

failed=0
while IFS= read -r line || [[ -n "$line" ]]; do
  src="${line%%#*}"
  src="${src//[[:space:]]/}"
  [[ -n "$src" ]] || continue
  dst="$(dest_ref "$src")"
  if [[ "${src##*/}" != *[:@]* || "$src" == *:latest ]]; then
    echo "warning: $src is not pinned to a version tag or digest" >&2
  fi
  if digest="$(crane digest "$dst" 2>/dev/null)"; then
    echo "exists: $dst" >&2
  elif $dry_run; then
    echo "would copy: $src -> $dst" >&2
    printf '%s\t%s\n' "$src" "$dst"
    continue
  elif crane copy "$src" "$dst" >&2 && digest="$(crane digest "$dst")"; then
    echo "copied: $src -> $dst" >&2
  else
    echo "FAILED: $src" >&2
    failed=$((failed + 1))
    continue
  fi
  # Pin by digest alone: `gcloud artifacts docker images describe` (used by
  # harbor_env's prewarm) rejects references with both a tag and a digest.
  repo="${dst%%@*}"
  [[ "${repo##*/}" != *:* ]] || repo="${repo%:*}"
  printf '%s\t%s@%s\n' "$src" "$repo" "$digest"
done < <(if [[ "$images_file" == "-" ]]; then cat; else cat "$images_file"; fi)

if ((failed)); then
  echo "$failed image(s) failed" >&2
  exit 1
fi
