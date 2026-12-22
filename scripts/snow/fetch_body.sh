#!/bin/sh
# SPDX-License-Identifier: MPL-2.0
# The snow walker's human body: Meta's MHR mean body (Apache-2.0), fetched with pinned sha256 and
# written to assets/snow/body.grig, which is never committed. Without it the walker keeps its drawn
# figure. Needs python3 with numpy.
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
fetch mhr-assets-v1-lod1.zip 2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e
mkdir -p "$ROOT/assets/snow"
python3 -I "$ROOT/scripts/snow/mhr_to_grig.py" "$(find "$WORK/x" -name rig.npz | head -1)" \
  "$(find "$WORK/x" -name lod1.npz | head -1)" "$ROOT/assets/snow/body.grig"
