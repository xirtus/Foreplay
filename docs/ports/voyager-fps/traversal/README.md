# Voyager character movement

This study follows the movement components identified in [the source audit](../01_feature_audit.md), §3.4. The scope is 18 named roles selected from the [original catalog](../deep_uasset_scrape.json). It includes ledge calculations, traversal input and result schemas, pose selection, ladders, constrained passages and movement beside a wall. Models, textures, animation clips and vendor code stay outside the repository.

## Port design

Voyager separates the attempt controller (`AC_TraceTraversal`) from geometry evaluation (`AC_TraceTraversal_Calculations`, including `ComputeLedgeData` and `TraceWidth`). The [original Rust planner](../../../../crates/foreplay-physics/src/traversal.rs) takes the character’s foot centre in metres, a facing vector and the current Rapier world. It can operate without animation data.

1. `TraversalAgent::plan` filters the character’s own body and sensors **before** asking for the nearest capsule hit. It projects onto the contact plane so an oblique approach does not skew the inferred depth. Three downward traces require a usable top surface on the same collider. A reverse ray measures thickness along the face normal up to the planner’s search limit.
2. A low, shallow obstruction can be hurdled. Wider or waist-high barriers permit a vault. A deep or high platform requires a landing on top. The thresholds are game tuning for a human-sized character in this engine. They are independent of any proprietary animation or data table.
3. Five support checks at the destination and swept capsules along the lift, transfer and settlement reject missing floors, cramped overhead space and narrow perches. `TraversalPlan::advance` revalidates crossed phases, even for an entire move in a single frame. An obstacle removed or moved between queries invalidates the anchor. `sample` alone is for preview.
4. `TraversalAgent::sidestep` projects a lateral stride onto the wall tangent, checks clearance continuously with the capsule and checks support and wall identity at regular intervals. It intentionally stops at a gap or a corner. The caller can then choose a different movement mode.

The existing [locomotion state machine](../../../../crates/foreplay-fps/src/locomotion.rs) accepts supplied geometry and interpolates its own arc. A caller using the new planner should use the validated positions for movement and the crossing kind for animation selection. Feeding only the endpoint to a different animation curve would discard the clearance guarantee. The planner is opt-in and does not modify existing controller defaults. It assumes an upright capsule, a synchronized snapshot and one solid collider per climbable obstacle. Tests cover raised and narrow platforms, oblique approaches, missing floors, invalidated anchors, off-axis overhangs, wall ends, masks and time partitioning. They do not establish animation parity or multiplayer synchronization.

## Reproduction

The movement checker requires an assembled local project, the private metadata index and its associated digest receipt. It never runs the project. `--write` creates an evidence file exclusively on first use. A later execution with `--root` compares a fresh extraction. Without `--root` it checks the saved aggregate against the archive receipt.

```sh
PYTHONPATH=scripts python3 -B docs/ports/voyager-fps/traversal/test_traversal.py
python3 -B scripts/ue_voyager_traversal.py --root "$VOYAGER_ROOT"
python3 -B scripts/ue_voyager_traversal.py
cargo test --release --locked --offline -j2 -p foreplay-physics --lib traversal::tests
```

## Verified coverage and design evidence

The [full archive receipt](../port-archive.json) covers 8,020 files and 6,659,064,852 bytes, including 7,941 package table sets. The [movement receipt](evidence.json) checks the selected files against their individual SHA-256 values in that database. This later assembly supersedes Voyager’s availability status in the [initial recovery snapshot](../../rewrite-source-audit/inventory.md). The original Fab copy is two bytes smaller in total than the historical project placement. Its path and size checks use the corresponding cache manifest.

| Movement evidence | Attempt controller | Geometry component |
|---|---:|---:|
| Tagged exports | 328 | 200 |
| K2 nodes with pin tables / total | 298 / 298 | 166 / 166 |
| Reciprocal links | 370 | 260 |
| Of which execution links | 92 | 50 |
| Function call nodes with member names | 51 | 55 |

Direct package imports connect the controller to the geometry component, input and result schemas, action type, chooser and chooser input and output types. The geometry component directly imports the result schema. The input and result editor data contain six and 16 field declarations respectively. Four capsule-query calls and one motion-match call appear in the controller. The geometry component has three component ray calls, eight references to ledge, width, corner or plane calculations and 15 references to decomposing a hit. Together these support separating world measurements, destination checks and animation selection.

The ladder actor and ladder action each contain two ray markers. The constrained passage and its action have nine and eleven spline markers. Those modules motivate a path-driven motion layer, separate from the collision planner. Marker counts reflect function references observed in the editor graph. They are not runtime invocation counts.

Across all 18 roles the checker read 5,694 tagged exports and 1,775 function-call nodes with named members. It found 5,499 reciprocal links, including 1,485 with execution output pins. All 4,807 K2 nodes yielded pin tables after the decoder gained named text and map terminal support. The selected roles now have zero pin errors. No animation poses, vendor function bodies or graph-local identifiers are in the aggregate evidence.

[Saltworks Crossing](../../../../templates/saltworks-crossing/) exercises the planner on independent Foreplay geometry without mounting Voyager.
