#!/usr/bin/env bash
# Copy the SupraSurfer models the island play mode uses into
# assets-local/suprasurfer/ (not in git; never commit them).
# See crates/foreplay-showcase/assets-manifest.md for the list and licences.
#
#   scripts/fetch_suprasurfer_assets.sh            # from ~/Projects/suprasurfer
#   SUPRASURFER_DIR=/path/to/suprasurfer scripts/fetch_suprasurfer_assets.sh
set -euo pipefail

SRC="${SUPRASURFER_DIR:-$HOME/Projects/suprasurfer}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DST="${FP_SUPRASURFER_ASSETS:-$REPO/assets-local/suprasurfer}"

[ -d "$SRC" ] || { echo "SupraSurfer checkout not found: $SRC (set SUPRASURFER_DIR)" >&2; exit 1; }

VEHICLES=(bronco.glb land-cruiser.glb tacoma.glb cherokee.glb jeep-wrangler.glb
  toyota-4runner.glb vw-beetle.glb porsche-930.glb crownvic.glb vw-bus.glb
  custom-van.glb 4x4ROCKCRAWLER_VEHICLE.glb CREDITS.md LICENSE.txt manifest.json)
WEAPONS=(m4_fp.glb sniper_fp_v2.glb sniper_tp_v2.glb coil_fp_v2.glb coil_tp_v2.glb katana_rig.glb)
# Whole folders owned by the character worker (copied as-is when present).
FOLDERS=(characters npcs anims props)

missing=0
find_src() { # dir file -> path or empty
  local d="$1" f="$2" c
  for c in "$SRC/game/public/assets/$d/$f" "$SRC/public/assets/$d/$f" "$SRC/assets/$d/$f" \
           "$SRC/game/public/$d/$f" "$SRC/$d/$f"; do
    [ -f "$c" ] && { echo "$c"; return; }
  done
  find "$SRC" -type f -name "$f" -not -path '*/node_modules/*' -print -quit 2>/dev/null || true
}
copy_set() { # dir files...
  local d="$1"; shift
  mkdir -p "$DST/$d"
  for f in "$@"; do
    local p; p="$(find_src "$d" "$f")"
    if [ -n "$p" ]; then cp -p "$p" "$DST/$d/$f"; echo "  $d/$f  <-  ${p#$SRC/}"
    else echo "  MISSING $d/$f" >&2; missing=$((missing + 1)); fi
  done
}

echo "from $SRC"
echo "to   $DST"
copy_set vehicles "${VEHICLES[@]}"
copy_set weapons "${WEAPONS[@]}"
for d in "${FOLDERS[@]}"; do
  for c in "$SRC/game/public/assets/$d" "$SRC/public/assets/$d" "$SRC/assets/$d" "$SRC/$d"; do
    if [ -d "$c" ]; then mkdir -p "$DST/$d"; cp -Rp "$c/." "$DST/$d/"; echo "  $d/  <-  ${c#$SRC/}"; break; fi
  done
done
# xtricky reference material (driving notes), if present.
for c in "$SRC/xtricky" "$SRC/game/xtricky"; do
  [ -d "$c" ] && { mkdir -p "$DST/xtricky"; cp -Rp "$c/." "$DST/xtricky/"; echo "  xtricky/"; break; }
done

if [ "$missing" -gt 0 ]; then echo "$missing file(s) missing; the game falls back to procedural stand-ins for those." >&2; exit 2; fi
echo "done. Make sure assets-local/ stays out of git."
