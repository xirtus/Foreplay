#!/usr/bin/env bash
# Rebuild the generated Genny body-view gallery:
#   1. headless CPU render of the six numeric presets (PPM + manifest)
#   2. PPM -> PNG with sips (macOS)
#   3. docs/people/reference-body-views.html from the manifest
#   4. 1600x1600 Quick Look snapshot of that page
#
# Run from anywhere: bash scripts/people/render_body_views.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

OUT=docs/people/figures/body-views
SEED=7

cargo run --release -p foreplay-persona --example persona_body_benchmark -- \
  --out "$OUT" --seed "$SEED" \
  vicky=docs/people/presets/vicky.fpbody \
  mandy=docs/people/presets/mandy.fpbody \
  nicole=docs/people/presets/nicole.fpbody \
  jason=docs/people/presets/jason.fpbody \
  james=docs/people/presets/james.fpbody \
  halloween=docs/people/presets/halloween.fpbody

if ! command -v sips >/dev/null 2>&1; then
  echo "sips not found: PPMs are in $OUT; convert them to PNG with any image tool and rerun the report step." >&2
  exit 1
fi

shopt -s nullglob
for ppm in "$OUT"/*.ppm; do
  png="${ppm%.ppm}.png"
  sips -s format png "$ppm" --out "$png" >/dev/null
  rm "$ppm"
done
shopt -u nullglob

python3 scripts/people/make_body_views_report.py

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
qlmanage -t -s 1600 -o "$TMP" docs/people/reference-body-views.html >/dev/null
cp "$TMP/reference-body-views.html.png" docs/people/snapshots/reference-body-views.png
echo "wrote docs/people/snapshots/reference-body-views.png"
