# 2026-12-20T07-56-58Z_persona_petite_gpu_followers_and_turn

- **Timestamp:** `2026-12-20T07:56:58Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-persona-rendering`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-editor --lib persona_studio::source_intake; cargo test --offline --locked -p foreplay-render --lib gpu_groom_followers_preserve_the_root_and_clear_the_collider` (repaired=True)

## Task
Improve Petite 01 scalp coverage, fill the bangs and match the source hair color. Generate thicker followers on the GPU and demonstrate guide response to head turns and shoulder contact.

## Context
Foreplay Persona Studio and native Metal renderer. User’s local Petite 01 Humanoit GLB. Preserve source material and skinning for the comparison control.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Pin groom roots to the animated scalp and run the expensive detail expansion after solving guides. Preserve authored masks in the areas that need more optical coverage.
**Action:**
```
Read SideFX Guide Deform and Vellum Hair documentation, AMD TressFX 5 guide, and Real-Time Hair Rendering with Hair Meshes. Inspect the local Petite GLB material, COLOR_0, TEXCOORD_0, Head, neck and upper-arm bones.
```
**Observation:**
```
The source groom carries very dark root tint in vertex color and pale tips. The origin of the static coverage problem was the strand-only representation removing the authored crown and fringe backing.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Upload posed guide rows and seeded follower recipes, then compute ribbon segments into the existing GPU render storage.
**Action:**
```
Add persona_groom_followers.wgsl and extend persona_hair_gpu.rs and persona_gpu.rs. Add source_intake/groom/motion.rs. Bind the head joint and shoulder capsules and expose matched cards:FRAME and groom:FRAME preview modes.
```
**Observation:**
```
The capture reports 887 guides, 26 fringe guides, 8614 GPU followers, 177843 GPU segments and 1340784 bytes of compact groom input. The motion clip uses the same skeletal head driver for both sides.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Keep the source backing confined to the scalp and fringe, and recover the source color without applying high-contrast row tint throughout the side locks.
**Action:**
```
Edit source_intake.rs and source_intake/groom.rs to taper the source backing, thicken fringe fibers, shorten the bangs near the eyebrows and carry source dye through the GPU guide data.
```
**Observation:**
```
Early Metal renders added volume but the crown was too white. Adding the source pigment darkened the roots. Limiting the influence of dark rows below the crown reduced the streaks in profile.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Report all guide nodes that contacted the proxy during the solve. Solved nodes can move clear before the last substep.
**Action:**
```
Run cargo test --offline --locked -p foreplay-editor --lib persona_studio::source_intake. Correct contact accounting in source_intake/groom/motion.rs and rerun.
```
**Observation:**
```
The original shoulder fixture failed because projection was counted only in the final substep. After accumulating the unique contacted nodes across substeps, the fixture passed and checked the solved nodes were outside the padded capsule.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Verify that the GPU expands the correct contiguous segments and pushes the follower endpoint out of the collision primitive.
**Action:**
```
cargo test --offline --locked -p foreplay-render --lib gpu_groom_followers_preserve_the_root_and_clear_the_collider
```
**Observation:**
```
Metal buffer readback confirmed pinned follower root, shared segment endpoint, and capsule clearance.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Compare identical cameras and head-turn phase, and separate absolute GPU storage from staged input traffic.
**Action:**
```
cargo build --offline --locked -p foreplay-editor --bin foreplay-editor. Capture front and profile, and run native --persona-source ANGLE head cards:FRAME or groom:FRAME for 18 studio-angle poses. Assemble the comparison through /tmp/petite_followers_capture.py and /tmp/petite_followers_artifacts.py.
```
**Observation:**
```
Final artifacts are Petite-01-GPU-Groom-Comparison.png and Petite-01-Head-Turn-Comparison.mp4. The fuller fringe, dark-to-silver gradient and shoulder motion are visible. Equivalent pre-expanded segments would require 14227440 bytes of input; the compact guides and follower recipes use 1340784 bytes, with separate collision parameters.
```

## Verifier Notes
8 intake and guide tests and 1 Metal GPU compute readback test passed. Both native camera views and 18 matching poses per comparison mode were captured. Shoulder and upper-body contacts use capsules. Game frame time was outside the preview measurement.
