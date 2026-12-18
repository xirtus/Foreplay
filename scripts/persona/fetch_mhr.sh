#!/bin/sh
# SPDX-License-Identifier: MPL-2.0
# Fetch Meta's MHR lod1 assets (Apache-2.0), check the pinned sha256, and build
# Persona's shape-space file. Output: assets/persona/mhr_lod1_body20.pssp and
# mhr_lod1.psrig (skeleton + skin weights, for the anatomy layer).
# With "lod0": the finest mesh (73,639 vertices) plus head identity and facial
# expression blocks for faces. Output: assets/persona/mhr_lod0_face.pssp, and
# for close-ups of feet and hands mhr_lod0_body20.pssp + mhr_lod0.psrig
# (lod0 is a 2.7 GB download, unpacked in a temp folder and deleted after).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
fetch() { # name sha256
  curl -fL --retry 3 -o "$WORK/$1" "https://github.com/facebookresearch/MHR/releases/latest/download/$1"
  echo "$2  $WORK/$1" | (sha256sum -c - 2>/dev/null || shasum -a 256 -c -)
  python3 -I -c "import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); [z.extract(n, sys.argv[2]) for n in z.namelist() if n.endswith('.npz') and '..' not in n and not n.startswith('/')]" "$WORK/$1" "$WORK/x"
}
fetch mhr-assets-v1-common.zip e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724
RIG=$(find "$WORK/x" -name 'rig.npz' | head -1)
mkdir -p "$ROOT/assets/persona"
if [ "${1:-}" = "lod0" ]; then
  fetch mhr-assets-v1-lod0.zip 9fb40c41bb2a629c670c2133bde36341546ee37a08ed0128ea2cbe3eb8fb9183
  rm -f "$WORK/mhr-assets-v1-lod0.zip"
  LOD=$(find "$WORK/x" -name 'lod0.npz' | head -1)
  python3 -I "$ROOT/scripts/persona/mhr_to_pssp.py" "$LOD" "$RIG" "$ROOT/assets/persona/mhr_lod0_face.pssp" 20 --face
  python3 -I "$ROOT/scripts/persona/mhr_to_pssp.py" "$LOD" "$RIG" "$ROOT/assets/persona/mhr_lod0_body20.pssp" 20
  python3 -I "$ROOT/scripts/persona/mhr_to_psrig.py" "$LOD" "$RIG" "$ROOT/assets/persona/mhr_lod0.psrig"
else
  fetch mhr-assets-v1-lod1.zip 2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e
  LOD=$(find "$WORK/x" -name 'lod1.npz' | head -1)
  python3 -I "$ROOT/scripts/persona/mhr_to_pssp.py" "$LOD" "$RIG" "$ROOT/assets/persona/mhr_lod1_body20.pssp" 20
  python3 -I "$ROOT/scripts/persona/mhr_to_psrig.py" "$LOD" "$RIG" "$ROOT/assets/persona/mhr_lod1.psrig"
  # Detail mesh: MakeHuman's CC0 base mesh (real toes and fingers) wrapped onto
  # the mean body. Needs numpy + scipy.
  curl -fL --retry 3 -o "$WORK/base.obj" "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj"
  python3 -I "$ROOT/scripts/persona/makehuman_detail.py" "$WORK/base.obj" "$LOD" "$RIG" "$ROOT/assets/persona/makehuman_detail.psdm"
fi
