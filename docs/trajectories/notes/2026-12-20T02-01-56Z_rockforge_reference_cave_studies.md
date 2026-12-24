# 2026-12-20T02-01-56Z_rockforge_reference_cave_studies

- **Timestamp:** `2026-12-20T02:01:56Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-game-engine`
- **Verifier:** `PASS` via `/tmp/rockforge-studies-target/debug/examples/rockforge_cave_walk /tmp/rockforge-studies-final --studies --capture` (repaired=True)

## Task
Preserve the current Natural Caves build and create three more distinct procedural reference studies that can be compared in the live player after regeneration.

## Context
Foreplay draft PR #20. RockForge cave fixture, MatSynth, Causeway, shared terrain collider mesh and native Foreplay player.

## Trajectory
### Turn 1
**Action:**
```
CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=/tmp/rockforge-studies-target cargo build --locked -j 7 -p foreplay-player --bin foreplay-player --example rockforge_cave_walk
```
**Observation:**
```
Built the existing native player and the cave example in a dedicated target directory.
```

### Turn 2
**Action:**
```
Add a separate --studies edition and pass each study's route to both the generator and player-controller verifier.
```
**Observation:**
```
Dark basalt uses a low dogleg and gravel. Ochre limestone uses a broad side chamber and warm oxide. Ribbed sandstone uses a high narrow vault and steep bedding.
```

### Turn 3
**Action:**
```
/tmp/rockforge-studies-target/debug/examples/rockforge_cave_walk /tmp/rockforge-studies-initial --studies --capture
```
**Observation:**
```
First run rejected odd gravel subdivisions. Changed the study grit mesh subdivisions from 5 to 4. Retest passed all initial and regenerated walks.
```

### Turn 4
**Action:**
```
Inspect the native rasters and add anchored procedural fracture plates to the basalt tunnel.
```
**Observation:**
```
Final basalt shows the angular breakdown at the margins as well as dense loose tread gravel. Preserved the two other studies' visual recipes.
```

### Turn 5
**Action:**
```
/tmp/rockforge-studies-target/debug/examples/rockforge_cave_walk /tmp/rockforge-preserved-replay
```
**Observation:**
```
Default Natural Caves passed the traversal again and all six FSCN outputs were identical byte-for-byte to the previous package. Gallery and original app archive checksums matched.
```

### Turn 6
**Action:**
```
/tmp/rockforge-studies-target/debug/examples/rockforge_cave_walk /tmp/rockforge-studies-final --studies --capture
```
**Observation:**
```
Dark Fractured Gravel Tunnel · 1404 initial and 1420 regenerated controller ticks · branch floor 0.116 → 0.249 m · terrace rise 0.50 m · up to 285707 submitted triangles
Ochre Limestone Chamber · 1379 initial and 1391 regenerated controller ticks · branch floor 0.111 → 0.233 m · terrace rise 0.50 m · up to 255318 submitted triangles
Ribbed Sandstone Slot · 1367 initial and 1382 regenerated controller ticks · branch floor 0.099 → 0.240 m · terrace rise 0.50 m · up to 218544 submitted triangles
```

### Turn 7
**Action:**
```
Open the separate signed RockForge Cave Studies app and use the 2, 3, and R keys.
```
**Observation:**
```
Native window showed Dark Fractured Gravel Tunnel, switched to Ochre Limestone Chamber, then to Ribbed Sandstone Slot. The slot window remained active after R recook.
```

### Turn 8
**Action:**
```
git diff --cached --check; git push origin codex/rockforge-geology; gh pr view 20
```
**Observation:**
```
Pushed c0c75b5 and confirmed the change is in open draft PR #20.
```

## Verifier Notes
Exit 0. Six native-controller walks passed across the underground seam, branch, exit and Causeway terrace. Captured 15 hardware-rendered views. Verified live keyboard scene switching in the separate app.
