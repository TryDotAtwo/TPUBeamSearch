#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash beam_source_bundle_preflight.sh RUN_DIR [MANIFEST]" >&2
  exit 2
fi

run_dir=$1
manifest=${2:-source_bundle.sha256}
cd "$run_dir"

# Windows may translate the checksum manifest to CRLF. Strip CR bytes before
# sha256sum parses the filename; the archive digest is still checked normally.
tr -d '\r' < "$manifest" | sha256sum -c -
