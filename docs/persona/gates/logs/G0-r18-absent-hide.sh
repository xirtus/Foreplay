#!/bin/bash
set -u
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
PATHS=(
 "port_mounts/persona-mc-tina-look.json"
 "/Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg"
 "port_mounts/persona-mc-tina-inspection.json"
 "port_mounts/persona-halloween-look.json"
 "port_mounts/persona-mhc-nr-look.json"
 "port_mounts/persona-skotukeda-look.json"
 "port_mounts/persona-mc-tina-dna"
 "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb"
 "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb"
)
restore() {
  for p in "${PATHS[@]}"; do
    if [ -e "$p.g0-absent" ]; then mv "$p.g0-absent" "$p"; echo "restored: $p"; fi
  done
}
trap restore EXIT
for p in "${PATHS[@]}"; do
  if [ -e "$p.g0-absent" ]; then echo "ERROR pre-existing sentinel $p.g0-absent"; exit 3; fi
  mv "$p" "$p.g0-absent" || { echo "ERROR mv failed: $p"; exit 4; }
done
RUN=G0-r18-absent-full-20261221T0834Z
{
 echo "RUN $RUN"
 echo "START $(date -u +%FT%TZ)"
 echo "HIDDEN_PATHS ${PATHS[*]}"
 echo "CMD cargo test --locked -q -p foreplay-persona --all-targets -- --nocapture"
 /usr/bin/time -p cargo test --locked -q -p foreplay-persona --all-targets -- --nocapture
 echo "EXIT $?"
 echo "END $(date -u +%FT%TZ)"
} > docs/persona/gates/logs/$RUN.log 2>&1
