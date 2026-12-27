#!/usr/bin/env bash
# Pictures of the living town in the running game, without a graphics card.
#
#   scripts/town_pictures.sh OUT_DIR [WATCH] [SPAWN] [TIME] [FROM TO STEP]
#
#   scripts/town_pictures.sh /tmp/fight "fight,2.8,0" bar 11:00 14 28 0.5     (FP_FIGHT=0.1,6,5)
#   scripts/town_pictures.sh /tmp/cafe "cafe table,3.2,30" bar 06:40 5 10 1
#
# WATCH is who or what, how many metres away and from which side in degrees: the number of one
# of the people (0 Selene, 1 Thalia, 2 Imani, 3 Leander, 4 Vesna, 5 Kenji, 6 Tunde, 7 Signe, and
# with FP_CROWD=16 also 8 Marisol, 9 Nikolai, 10 Hyejin, 11 Kwaku, 12 Colette, 13 Farhad, 14 Malia,
# 15 Anton), "cafe table", "bench", "chat", "fight", "bed", "sling" (whoever wears one) or
# "anybody". Several, with ";" between, are tried in that order.
# In script.json {"t": 20, "hour": 18.5, "watch": "bench,3,20"} lets the clock jump ahead and
# looks at somebody else from there on.
# FP_FIGHT=seconds,who,who starts a fight, FP_HURT=n puts n people in hospital beds
# (spawn "218,110,0", watch "bed"). FP_HURT=5=BrokenArm/3+BlackEye/2,6=SprainedAnkle gives people
# injuries that were seen to, by their number and how many days ago.
#
# Needs 9 to 12 GB of memory and nothing else running beside it. On 4 cores without a graphics
# card the first picture takes about 15 minutes, each one after that 3 to 5 seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?where to}; watch=${2:-fight,2.8,0}; spawn=${3:-bar}; time=${4:-11:00}
from=${5:-14}; to=${6:-28}; step=${7:-0.5}
mkdir -p "$out"
python3 - "$out/script.json" "$from" "$to" "$step" <<'P'
import json, sys
name, a, b, step = sys.argv[1], *map(float, sys.argv[2:])
shots, t = [{"t": 0, "live": True, "hud": True}], a
while t <= b:
    shots.append({"t": round(t, 2), "shot": f"f{round(t * 100):05d}"})
    t += step
json.dump(shots, open(name, "w"))
P
# Software Vulkan, where it is installed and nothing else was asked for.
lvp=/opt/lavapipe/lvp_icd.json
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -e "$lvp" ]; then export VK_ICD_FILENAMES=$lvp; fi
export FP_NEAR=${FP_NEAR:-45} FP_RT=${FP_RT:-0} FP_WAIT_MODELS=1 FP_SIDE_BY_SIDE=0
export FP_WATCH_LIFE="$watch" MALLOC_ARENA_MAX=2
export MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072
[[ "$watch" == fight* ]] && export FP_FIGHT=${FP_FIGHT:-0.1,6,5}
cargo build --release -p foreplay-showcase --bin suprasurfer_island
exec target/release/suprasurfer_island --play-script "$out/script.json" --capture "$out" \
    --spawn "$spawn" --time "$time" --weather clear --width "${W:-1280}" --height "${H:-720}"
