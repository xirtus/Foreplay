# 2026-12-20T03-34-32Z_causeway_map2lap_kotor_k10

- **Timestamp:** `2026-12-20T03:34:32Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `causeway-geospatial-research-and-vehicle-blockout`
- **Verifier:** `PASS` via `/Applications/Blender.app/Contents/MacOS/Blender -b -t 6 --python-exit-code 1 -P /tmp/causeway-k10-final.N4ixOs/build.py` (repaired=True)

## Task
Fan out agents to study Map2Lap for Causeway, extract lessons from the Kotor drive based on real footage, and build a lifted Chevy with custom shocks and suspension plates.

## Context
Foreplay and the standalone Causeway working copies. A verified Kotor worktree is at commit 9486f9c. Vehicle work was isolated from the live Habana tour and stopped at the existing blockout review gate.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Map-derived plan geometry and rendered wheel-height evidence cover different aspects of corridor fidelity.
**Action:**
```
Delegate tagged Map2Lap source audit, local Kotor evidence and an Astra 6.3 K10 blockout; inspect OverTake, the author repository, tagged geodesy, roads, heights and grading sources.
```
**Observation:**
```
OverTake lists 0.7.0. The latest author release inspected is v0.8.1.1 at 2b08115881c875c8255b6cf9d235699dbdbf422e. It supplies an OSM/Overture and DEM baseline, local metric projection, tag-driven crossing structure and approximate grades. AC/CSP and game delivery are separate from the portable workflow. No third-party packages executed. Findings saved in docs/design/causeway-map2lap-study.md.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** A verified native replay provides a spacing and clearance benchmark while keeping surveyed coordinates and authored road shape distinct.
**Action:**
```
Review native Kotor stills, source and metadata. The delegated audit ran target/debug/kotor --verify-kotor, python3 templates/kotor-bay/geo/verify.py, target/debug/kotor_bay --verify-kotor-bay and ffprobe for the native Markov Rt film.
```
**Observation:**
```
Pilot retained 18 horizontal OSM controls and authored width, grade and crossfall. Primary 43.708 s with 0.611 m fitted gap, occupied refuge 89.642 s with an 8 mm gap, zero impacts above 1 kN·s in either. Region verifier and film metadata passed. The wheel-height reference and proposed station profile handoff are in docs/design/causeway-kotor-road-reference.md.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Regression-test the existing cook and independently confirm the grade-anchor behavior before proposing an importer.
**Action:**
```
Run cargo test --locked --all-targets and python3 fixtures/fernbank-paved/verify.py in the standalone Causeway repo. Compile a temporary survey_probe.rs with rustc --edition=2024 -L dependency=target/debug/deps --extern causeway=target/debug/deps/libcauseway-ab7643d49871f724.rlib /tmp/causeway-survey-probe.ovHMsO/survey_probe.rs -o /tmp/causeway-survey-probe.ovHMsO/survey_probe and run the executable.
```
**Observation:**
```
36 tests passed. Dry 3273 and wet 4353 contacts matched the support mesh. The ford recorded 340 separate bed contacts and Neptune accounted for 180.0001 L. Changing the middle RoadSpec waypoint Y from 0 to +1 m produced identical 29 stations and 352007 vertices on the same XZ and terrain.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Use GM measurements for the 1985 short-bed donor envelope and clearly identify the game suspension and tire design as provisional.
**Action:**
```
Audit GM 1985 truck kit K10703 rows and the Chevrolet/GMC K-series service manual. Inspect Astra's stock-height comparison, exploded frame, hardware close-up and travel board for the six-inch lift and 35-inch tires.
```
**Observation:**
```
The K10 blockout includes separately modeled frame, two driven axles, leaf packs, shackles, reservoir dampers, tower and axle plates, steering, brakes, driveline and closures. The initial right rear shock extension was 714.55 mm against a 710 mm limit. Moving both provisional rear upper mounts down 22 mm reduced the worst sampled extension to 693.65 mm. Steering closure, shaft travel and loaded behavior remain open.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Review rendered deliverables and independently reproduce the sampled kinematic evidence before returning the blockout to the user.
**Action:**
```
Copy build.py and sheets.py into /tmp/causeway-k10-final.N4ixOs. Run /Applications/Blender.app/Contents/MacOS/Blender -b -t 6 --python-exit-code 1 -P /tmp/causeway-k10-final.N4ixOs/build.py and /tmp/astraref/v/bin/python sheets.py from that directory. Run cmp on hardpoints.csv and sweep.csv against docs/design/k10-review and check the four JPGs. Run Python local-link checks and shasum -a 256 for the live showcase launcher, binary and Habana source GLB.
```
**Observation:**
```
PASS envelope / bed / wheelbase / 28 corner positions. Both CSVs matched exactly and all four boards rebuilt. All 31 local links in the two road notes and truck README resolved. Live launcher, executable and sedan GLB match their prior digests. The truck remains an editable blockout. Neither road study modified runtime cook behavior.
```

## Verifier Notes
The independent final rebuild reproduced the CSVs after the rear shock placement repair. Also directly observed cargo test --locked --all-targets and python3 fixtures/fernbank-paved/verify.py passing, as well as the grade anchor probe.
