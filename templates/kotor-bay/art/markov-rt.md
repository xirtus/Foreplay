# Markov Rt waterfront

The close exterior pass covers the mapped Markov Rt bend and extends to the road-facing groups in Prčanj, Dobrota and Perast. The September 11 windshield clip at 1:15 and 4:35 establishes the eye-height reference. Recessed pale and dark shutters, cut limestone corners, stepped plinths, projecting iron balconies and narrow grade changes are the cues that distinguish adjacent façades on the drive.

Building IDs seed five finish and roof families. Each building shell uses the original mapped perimeter. The roof builder clips planar gable and hip surfaces to that perimeter, including concave corners. Visible bays have physically recessed window openings, bevelled sills, timber frames and hinged louvred leaves. Frontages vary the lintel, wrought iron, gutter and downpipe assembly, chimney flues, surviving stone courses, planter dressing and plinth finish. Building heights and façade compositions without survey data are authored interpretations. [Mapped footprint and height sources](../geo/README.md)

At the bend, the shoreline ground, road banking, surface roughness and walls are sampled by the same regional coordinates. The verge has a shallow stone gutter, broken outer shoulder, iron drains, stepped retaining courses, moss and roadside litter. Retaining strips sit beyond the drive surface. Placement checks nearby shoulders and paths to leave crossing spaces open. The walls and local shoreline use the Kotor limestone material with ground-relative damp and moss. Their natural rock underneath uses the fitted Matsynth bake. [Material fit and source packs](../../kotor-vrmac/MATERIALS.md)

Focus the close camera on wall reveals, whitewash boundaries, eave shadows and wheel clearance. Compare a seated driver's view and the water-side survey view as separate scales of review. Use the native architecture tests for opening coverage and concave roof fill before recording.

```sh
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --locked -p foreplay-showcase --lib kotor_waterfront
target/debug/kotor_bay --spawn markov-rt --play-script templates/kotor-vrmac/play-scripts/cameras.json \
  --capture assets-local/kotor/region-review/waterfront --width 1280 --height 720
```
