#!/bin/bash
# Link local project originals without importing their bytes into this repo.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
root="${FP_KOTOR_ASSETS:-$repo/assets-local/kotor}"
supra="${SUPRASURFER_DIR:-$HOME/Projects/suprasurfer}"
range="${FP_KOTOR_RANGE_ASSETS:-$HOME/Projects/deluxeSoftware/fp-engine/port_mounts/fernbank/props}"

link_asset() {
    local source="$1" destination="$2"
    [[ -f "$source" ]] || { printf 'Missing original asset %s\n' "$source" >&2; return 1; }
    source="$(cd "$(dirname "$source")" && pwd -P)/$(basename "$source")"
    mkdir -p "$(dirname "$destination")"
    if [[ -L "$destination" && "$(readlink "$destination")" == "$source" ]]; then
        return
    fi
    if [[ -e "$destination" || -L "$destination" ]]; then
        printf 'Keeping existing asset mount at %s\n' "$destination" >&2
        return 1
    fi
    ln -s "$source" "$destination"
}

link_asset "$supra/assets/fleet/yacht.glb" "$root/boats/yacht.glb"
link_asset "$supra/assets/simple_surf_board.glb" "${FP_SUPRASURFER_ASSETS:-$repo/assets-local/suprasurfer}/props/simple_surf_board.glb"

for file in voyager_urgi_carbine.fpa voyager_urgi_carbine_albedo.png voyager_benelli_shotgun.fpa \
    voyager_sniper_rifle.fpa voyager_sniper_rifle_albedo.png voyager_sniper_rifle_mat3_albedo.png; do
    link_asset "$range/$file" "$root/range/$file"
done
