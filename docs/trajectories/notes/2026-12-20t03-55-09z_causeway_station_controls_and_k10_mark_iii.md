# 2026-12-20t03-55-09z_causeway_station_controls_and_k10_mark_iii

- **Timestamp:** `2026-12-20T03:55:09Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `causeway-road-authoring-and-foreplay-vehicle-simulation`
- **Verifier:** `PASS` via `cargo test --offline --locked --all-targets (standalone Causeway) and python3 k10/verify.py (native showcase)` (repaired=True)

## Task
Fan out agents to refine the 1985 K10 and 1969 Mark III bodies and interiors, add grade/width/crossfall controls to Causeway with Kotor as the test, and have Astra ship a native lifted K10 game suspension rig with matched wet and dry runs.

## Context
Foreplay fp-engine holds the asset studies. Standalone Causeway holds the profile-aware CPU baker and Markov Rt test. The sibling Causeway Fernbank showcase holds the opt-in native K10 and replay. The user authorized the earlier blockouts to advance.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Separate art asset fitting and native vehicle simulation, and keep legacy terrain-fit roads available for comparison.
**Action:**
```
Assign the K10 visual, Mark III visual, and native K10 work to separate agents including Astra 6.3. Read existing profiles, telemetry interfaces and Kotor study. Implement RoadStationControl, monotone grade fitting, signed section interpolation and a shared baked support path in the standalone Causeway repository.
```
**Observation:**
```
New explicit elevations, asymmetric widths, crown and crossfall bake into contact and render triangles. Local widths also inform the attributable roadside ecology and fixtures. Kotor fixture uses seven projected OpenStreetMap alignment points and eleven game-authored sub-sections.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Store the controls with authored cook products to preserve the public centerline construction pattern used by Foreplay.
**Action:**
```
Run cargo test --offline --locked --all-targets. Repair a section variable shadowing E0599 and a test call missing the new optional profile argument E0061. Move the optional RoadStationProfile off GradedRoadPolyline after the delegated source compatibility audit. Rerun all-targets, cargo run --release --offline --locked --example kotor_station_profile, cmp the CSV receipt and python3 fixtures/fernbank-paved/verify.py. Have the road verification agent generate and review section-review.png.
```
**Observation:**
```
36 baseline and 3 Kotor tests passed. The 149.50 m fixture reproduced its 11-row CSV, with 0.100 mm maximum center support residual, 0.001 percentage-point maximum crossfall residual and 1,854 L of fixture rainfall accounted for. Fernbank retained 3,273 dry support samples, 4,353 wet, 340 separate ford-bed samples and the closing 180.0001 L Neptune outfall receipt. The GPU path was not changed.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Review surface changes with consistent cameras. Keep exact motion and origin conventions for the K10 staging mesh.
**Action:**
```
Inspect the studio fixtures and ask for glass glare, hood gap, black rubber and Lincoln roof/hood glare fixes. Rebuild the Lincoln in a temporary folder with /Applications/Blender.app/Contents/MacOS/Blender --factory-startup -b -t 3 --python-exit-code 1 -P docs/design/mark-iii-polish/build.py -- --output temp_dir --views. Run python3 docs/design/k10-polish/verify.py and cmp the review K10.glb with its copy in the native bundle.
```
**Observation:**
```
Lincoln rebuilt with 206 meshes, four wheel pivots, five moving groups and four matched cameras. The final fitted coachwork is roughly 6 mm shorter and 11 mm wider than the Ford brochure envelope. K10 export verified 1,591 identities, 490,004 triangles, 43 materials, original wheel positions, four closure roots and transparent GLB material. The deployed GLB exactly matches the checked studio asset.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Compare the same native input clock and initial support and attach the tire, axle and geometry telemetry.
**Action:**
```
Astra installed the opt-in Launch Causeway K10.command. Run the scripted --causeway-driving-review captures/k10 --720p with the polished GLB and recorded 12 Hz paired imagery. Astra ran CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin fernbank_island k10_ and CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-physics --lib combined_grip_shares. Independently run python3 k10/verify.py, ffprobe and ffmpeg -v error -i captures/k10/matched.mp4 -f null - in the showcase bundle.
```
**Observation:**
```
Both targeted tests passed. Independent replay check reported 1,200 loaded samples each, 14.64 m dry and 13.86 m wet, peak 2.183 mm Neptune water at a loaded wet contact, and maximum hub residual of 2.425 mm dry and 1.466 mm wet. The paired input SHA is e6f438130b383d3a9e8985133e180b56f993be6b31c7a562047856dd40198876. The full video decoded, 1920x800, 60 frames at 12 Hz, five seconds. The native rig uses a tuned leaf and shock approximation, approximate steering linkage, and only verified 2H. Wet testing combines a precomputed Neptune pulse and storm grip tuning. The previous Habana launcher and executable retained their checksums.
```

## Verifier Notes
Both observed exit 0 after final component changes. Asset validation, CSV reproduction and media decode also passed.
