#!/usr/bin/env bash
# Open wounds on real people, close up: a bite fresh and after a day and a half, the bandage, a cut hand.
#
#   scripts/wound_pictures.sh OUT_DIR      about 4 minutes on 4 cores without a graphics card
#
# hurt=Wound/days[/treated] with the names of foreplay-eris/src/living/wounds.rs; at= is a bone,
# as "ulna.L" or "carpal_proximal.L"; tall= is how many metres the picture shows.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?where to}; mkdir -p "$out"
lvp=/opt/lavapipe/lvp_icd.json
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -e "$lvp" ]; then export VK_ICD_FILENAMES=$lvp; fi
export FP_NEAR=45 FP_RT=0 FP_VISBUF=0
cargo build --release -p foreplay-showcase --example skin_stills
arm="at=ulna.L,yaw=90,sun=60"
exec target/release/examples/skin_stills "$out" \
    "arm:who=Kenji,$arm,up=-0.13,tall=0.3,pitch=10,hurt=TornArm/0.02" \
    "close:who=Kenji,$arm,up=-0.13,side=-0.03,tall=0.12,pitch=15,hurt=TornArm/0.02" \
    "later:who=Selene,$arm,up=-0.12,side=-0.01,tall=0.13,pitch=10,hurt=TornArm/1.5" \
    "bandage:who=Kenji,$arm,up=-0.13,tall=0.35,pitch=10,hurt=TornArm/2/treated" \
    "hand:who=Kenji,at=carpal_proximal.L,yaw=90,sun=60,up=-0.04,tall=0.13,pitch=10,hurt=DeepCut/0.02"
