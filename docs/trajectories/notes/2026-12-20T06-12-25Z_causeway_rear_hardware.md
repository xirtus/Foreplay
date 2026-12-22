# 2026-12-20T06-12-25Z_causeway_rear_hardware

- **Timestamp:** `2026-12-20T06-12-25Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-foreplay-vehicle`
- **Verifier:** `PASS` via `CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --offline --locked -j 3 --config 'profile.dev.package.causeway.opt-level=2' --config 'profile.dev.package.foreplay-flora.opt-level=2' --config 'profile.dev.package.foreplay-terrain.opt-level=2' -p foreplay-player --bin fernbank_island and CAUSEWAY_K10_GLB="$PWD/assets/causeway-coast/K10.glb" CAUSEWAY_MARK_III_GLB="$PWD/assets/causeway-coast/MarkIII.glb" CAUSEWAY_PAVING_MAPS="$PWD/assets/causeway-coast/paving" target/debug/fernbank_island --dent-review /tmp/causeway-trunk-final.U4hegc --720p` (repaired=True)

## Task
Verify dangling rear taillights and trunks that cannot close after a crash. Make these states operable and visible in Causeway.

## Context
Foreplay native K10 road gameplay and Lincoln Mark III collision arena, using the same crush, attachment and closure models.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Existing lamp states distinguish a damaged lens, hanging housing and torn-off housing. A rear closure needs a manual close command to show persistent binding.
**Action:**
```
Inspect lamp_damage.rs, vehicle_condition.rs, assets/trail_vehicle.rs, crash.rs, fernbank_island.rs and the prior collision captures.
```
**Observation:**
```
The lamp housing already hung from a wire. The existing trunk proof measured vertex displacement without trying to close the lid.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Apply inertial pull in both axes to dangling housings. Use the authored hinge and dome latch metadata with the deformed left and right jambs to test fit.
**Action:**
```
Edit lamp_damage.rs, vehicle_condition.rs, assets/trail_vehicle.rs, crash.rs and fernbank_island.rs.
```
**Observation:**
```
The parked U control operates the K10 tailgate in live drives and the Lincoln trunk in the arena. Damaged closure states remain visible in the HUD.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** A central latch and striker can move together while the outer lid corners catch on the opening.
**Action:**
```
CAUSEWAY_K10_GLB="$PWD/assets/causeway-coast/K10.glb" CAUSEWAY_MARK_III_GLB="$PWD/assets/causeway-coast/MarkIII.glb" CAUSEWAY_PAVING_MAPS="$PWD/assets/causeway-coast/paving" target/debug/fernbank_island --dent-review /tmp/causeway-trunk-run.UpXusD --720p
```
**Observation:**
```
The verified dent run initially exited one. Center-anchor mismatch was only 3 mm and the trunk could close. Included the jamb fit and measured 25 mm misalignment and a 13 mm closure gap on the next run.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** A persistent 13 mm gap is sufficient to prove that the catch cannot engage. Use a matching lens at the rear edge to show it.
**Action:**
```
CAUSEWAY_K10_GLB="$PWD/assets/causeway-coast/K10.glb" CAUSEWAY_MARK_III_GLB="$PWD/assets/causeway-coast/MarkIII.glb" CAUSEWAY_PAVING_MAPS="$PWD/assets/causeway-coast/paving" target/debug/fernbank_island --dent-review /tmp/causeway-trunk-final.U4hegc --720p
```
**Observation:**
```
Native dent review exited zero. The healthy trunk relatched. The same trunk opened after a rear strike and stayed attached while a close command stopped 13.4 mm shy of seated.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Check the distinct lamp outcomes and verify the shared implementation does not disturb the live divider and boulder replays.
**Action:**
```
CAUSEWAY_K10_GLB="$PWD/assets/causeway-coast/K10.glb" CAUSEWAY_MARK_III_GLB="$PWD/assets/causeway-coast/MarkIII.glb" CAUSEWAY_PAVING_MAPS="$PWD/assets/causeway-coast/paving" target/debug/fernbank_island --crash-review /tmp/causeway-lamp-run.OBg7x7 --720p and CAUSEWAY_K10_GLB="$PWD/assets/causeway-coast/K10.glb" CAUSEWAY_MARK_III_GLB="$PWD/assets/causeway-coast/MarkIII.glb" CAUSEWAY_PAVING_MAPS="$PWD/assets/causeway-coast/paving" CAUSEWAY_DRIVE_AWAY_TRACE=1 target/debug/fernbank_island --drive-away-review /tmp/causeway-rear-live-trace.2tsWlD --720p
```
**Observation:**
```
Both exited zero. Lincoln right taillight was Hanging and left was Released. Live divider and boulder drive-away criteria still passed and the unrelated K10 tailgate remained latched.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Verify state transitions after the final edit and deploy matching binaries to the active launchers.
**Action:**
```
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --offline --locked -j 3 --config 'profile.dev.package.causeway.opt-level=2' --config 'profile.dev.package.foreplay-flora.opt-level=2' --config 'profile.dev.package.foreplay-terrain.opt-level=2' -p foreplay-player --bin fernbank_island; cmp target/debug/fernbank_island each of bin/causeway_k10, bin/causeway_trail and bin/causeway_collision.
```
**Observation:**
```
69 passed; zero failed; one existing headless GPU test ignored. Each launcher script passed zsh -n and its native binary matched the final executable.
```

## Verifier Notes
The native lamp and latch evidence is in captures/rear-hardware.
