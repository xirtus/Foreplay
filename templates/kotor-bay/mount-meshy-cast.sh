#!/bin/bash
# Mount the original local SupraSurfer Meshy roster without copying the GLBs.
set -euo pipefail

repository="$(cd "$(dirname "$0")/../.." && pwd)"
donor_root="${SUPRASURFER_DIR:-$HOME/Projects/suprasurfer}/meshy"
parent="${FP_KOTOR_ASSETS:-$repository/assets-local/kotor}/characters"
mount="$parent/meshy"

if [[ ! -d "$donor_root" ]]; then
    printf 'SupraSurfer Meshy donor folder is missing: %s\n' "$donor_root" >&2
    exit 1
fi
donor_root="$(cd "$donor_root" && pwd -P)"
mkdir -p "$parent"
if [[ -e "$mount" || -L "$mount" ]]; then
    if [[ ! -d "$mount" || "$(cd "$mount" && pwd -P)" != "$donor_root" ]]; then
        printf 'Existing cast mount points elsewhere: %s\n' "$mount" >&2
        exit 1
    fi
else
    ln -s "$donor_root" "$mount"
fi

printf 'Kotor Meshy cast: %s -> %s\n' "$mount" "$donor_root"
