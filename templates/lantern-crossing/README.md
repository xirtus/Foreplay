# Lantern Crossing

Run this synthetic 55-second traffic simulation from the repository root.

```sh
cargo run --offline --locked -p foreplay-player -- --run-fscn-headless templates/lantern-crossing/lantern_crossing.fscn 6600
cargo test --offline --locked -p foreplay-player --lib lantern_crossing -- --nocapture
```

The first command prints a deterministic session hash. The second checks two pedestrian scrambles and compares a replay. It reports vehicles cleared, pedestrian crossings and packed instance bytes.

The first node in the `traffic_crossing` group places four straight 80 m lanes at its `position`. Each lane recirculates one vehicle. Edit `approach_speed_mps` (6–12) and `pedestrians_per_crosswalk` (1–4) to change the workload. The signal holds all-red until the last vehicle exits. During the seven-second walk phase pedestrians cross 8 m, reversing on the next walk phase.

This headless fixture computes vehicle positions and packs 64-byte pedestrian instances. It uses procedural coordinates and requires no downloaded content or GPU. It does not draw a windowed city or measure rendering performance.

## Harbor Corridor

This second, independent 55-second scene connects two junctions through one finite queue. It uses original IR lane polylines, five vehicle IDs and one pedestrian. The route planner chooses an open connector at load time. Swap the two `closed` flags to use the canal detour.

```sh
cargo run --release --offline --locked -p foreplay-player -- --run-fscn-headless templates/lantern-crossing/harbor_corridor.fscn 6600
cargo test --release --offline --locked -p foreplay-player --lib harbor_corridor -- --nocapture
cargo test --release --offline --locked -p foreplay-player --test harbor_corridor -- --nocapture
```

The far signal stays red for 3,000 ticks. When both connector slots are taken, upstream traffic must stop even on green. A slot is reserved as the front bumper enters the first junction and stays committed until the rear leaves the connector. A pedestrian arriving at tick 2,060 has only 40 ticks of walk signal left and needs 600 ticks to cross. The near junction extends all-red until the crossing is clear.

The default replay recorded 815 ticks of stopped traffic on green with a full connector, 559 ticks of extended pedestrian clearance and five departures. The unit tests restore a corridor-only, in-memory checkpoint with a live reservation at tick 3,600 and compare each subsequent tick. They also exercise the detour, reversed node order, invalid lane geometry and mismatched reservation ownership. The integration tests compare direct text loading with `HydratedGameSession::try_from_ir_scene` and reject a network with both links closed. This headless model covers one through route with a shared queue. It does not simulate opposing traffic or a rendered city.
