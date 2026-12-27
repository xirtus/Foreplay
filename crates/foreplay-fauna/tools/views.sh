#!/bin/sh
# Builds the portraits, draws these views three at a time (more do not fit in
# 15 GB) and lays them on one sheet:
#   crates/foreplay-fauna/tools/views.sh OUT_FOLDER koi-side koi-head crane-fly
# WIDTH (900) and RAYS (6) can be set.
set -e
cd "$(dirname "$0")/../../.."
out=$1
shift
mkdir -p "$out"
cargo build --release -q -p foreplay-fauna --example portrait
draw="${CARGO_TARGET_DIR:-target}/release/examples/portrait"
printf '%s\n' "$@" | xargs -P3 -I{} "$draw" "$out/{}.png" {} "${WIDTH:-900}" "${RAYS:-6}"
python3 - "$out" "$@" <<'P'
import sys
from PIL import Image
all = [Image.open(f"{sys.argv[1]}/{v}.png").convert("RGB") for v in sys.argv[2:]]
w, h = max(p.width for p in all), max(p.height for p in all)
sheet = Image.new("RGB", (w * min(len(all), 2), h * ((len(all) + 1) // 2)))
for i, p in enumerate(all):
    sheet.paste(p, (i % 2 * w, i // 2 * h))
sheet.save(f"{sys.argv[1]}/sheet.png")
P
echo "$out/sheet.png"
