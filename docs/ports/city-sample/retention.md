# City procedural measurements and source-free verification

Keep the entire local `port_mounts/port-archives/city-sample-5.9/` including its reference index, code and property vaults and the new `measurements/` (68 files, 313,481,109 bytes). Keep this directory of public receipts alongside the scripts. The mounted files contain private project-specific layouts and technical associations. Do not redistribute them. Only aggregate evidence is published here.

The original install is unnecessary for the checks below. Preserve the original or plan a fresh install for Unreal authoring, rendering original art, Houdini regeneration, inspecting unmeasured payloads or re-extracting with a new reader. These measurements cannot reconstruct the project.

## Evidence

| Receipt | What was measured | Boundary |
|---|---|---|
| [Clouds](retention-clouds.json) | 32 embedded PointCloudImpl databases, 2,068,745 points with transforms, 16,693,001 vertex-to-attribute associations, 19,996 mirrored placements | Categorical values retain equality through 128-bit tokens. 1,289,809 building-row occurrences include alternative layouts. |
| [Ogawa](retention-ogawa.json) | All 29 Houdini ZIP point caches, 1,192,802 points and 203 attribute columns. Every one of 1,076,649 positions in 18 matched primary tables agrees with its UE counterpart after exchanging Y and Z. | Keep the 1,721 additional effect points and 114,432 sample points separate. Matched positions duplicate the Unreal data. |
| [Rules](retention-rules.json) | 28 building definitions, 216 levels and 84 paths with 404 resolved level references, 540 tokenized face patterns, 2,243 modules, 1,923 anchors and 927 prop groups. Traffic and crowd policies plus four partition flags. | The pattern grammar is descriptive. No claim that every facade symbol resolves or that the original rule VM runs. |
| [Probe](retention-probe.json) | Native `city_point_probe` validates the 7,196-row building footprint with 12 suppressions and 100-row subset against prior evidence. The full 7681 and 21380 probes exercise 411,053 and 9,804 placements respectively. | Convert the source one-based level to a zero-based floor. The single-batch edit test checks invalidation and reuse. |
| [Placements](retention-placements.json) | 94,893 external actor package digests. 1,213,798 eligible ISM/HISM components, 942,772 native arrays, 19,881,566 affine local transforms and 23,321,555 custom scalars keyed by owner and component export. | 271,017 have no overrides, nine have cluster-only tails and 431 components were filtered out. No unresolved eligible tails. Excludes HLOD. Scalar channel semantics are renderer-specific. These totals do not describe simultaneous visibility. |
| [Lanes](retention-lanes.json) | Two ZoneGraphData stores, 20,560 zones, 103,567 lanes, 677,728 links. Incoming and outgoing match in 149,977 pairs. 377,774 adjacent links. | Adjacency does not grant permission to change lanes. |
| [Joins](retention-joins.json) | Adding intersection user type resolves 5,630 ambiguous ID and sequence keys. All 33,063 street traffic rows link to distinct-from-self targets. 25,842 links are reciprocal. | Crosswalk and traffic-light point flags are separate populations from tagged lanes. |
| [Motion](retention-motion.json) | The FPRTD001 fixture contains 26,931 vehicle and 76,619 pedestrian lanes, with 149,947 same-role directed links. | Policy tags leave 17 lanes unclassified. Nine outgoing links from typed lanes fail the role match. Walking speed defaults to an original 1.42 m/s. |

The point reader checks package hashes, compression framing and zlib lengths before inspecting SQLite base tables in memory with trusted schema disabled, query-only access and a quick consistency check. See `UPointCloudImpl::Serialize` and `CalculateWholeDbHash` in PointCloudImpl.cpp. The trailing cached fingerprint differs from the raw SQLite SHA-1 in all 32 cases. Its cause is unverified. Verification uses the independent recorded SHA-256 digests.

## Run without an install

Run sequentially from repository root. The placement check expands large arrays in RAM. The example is this repository’s Rust consumer. No Unreal executable, commandlet or original database file is required.

```sh
cargo build --offline --locked --release -j2 -p foreplay-core --example city_point_probe
probe="${CARGO_TARGET_DIR:-target}/release/examples/city_point_probe"
python3 -B scripts/ue_city_retention_tests.py
for part in rules clouds lanes instances ogawa join motion; do
    python3 -B "scripts/ue_city_retention_$part.py" || exit 1
done
python3 -B scripts/ue_city_retention_probe.py --probe "$probe"
cargo test --offline --locked --release -j2 -p foreplay-core --lib city_lanes -- --include-ignored
```

For a deliberate rebuild only, supply the same verified City 5.9 project root via `CITY` and keep the matching upstream archive receipts. Rebuilding writes measurements and receipts.

```sh
for part in rules clouds lanes instances ogawa; do
    python3 -B "scripts/ue_city_retention_$part.py" --root "$CITY" || exit 1
done
python3 -B scripts/ue_city_retention_probe.py --root "$CITY" --probe "$probe"
python3 -B scripts/ue_city_retention_join.py --write
python3 -B scripts/ue_city_retention_motion.py --write
```

## Foreplay use

`foreplay_core::city_lanes::Network::from_bytes` reads the motion fixture. `Network::new` also accepts original directed `Lane::new(id, role, points, speed, next)` definitions. Positions use metres with Y up, converted from UE centimetres as (Y, Z, −X) × 0.01. Each mover has a stable ID. `step` considers downstream leader gaps, entry permissions and weighted lane load in a deterministic order. Use `set_open` for signals driven by the existing Mass City intersection controller. The module does not infer safe crossings at geometric intersections or implement lateral manoeuvres.

The mounted test samples the start, middle and end of every typed lane. All 128 walkers and 128 vehicles changed lanes during a six-second run with identical results after reversing input order. Smaller tests cover loop wrap clearance, merging, blocked entries and short connectors.

### Windward Circuit

[Harbor traffic](../../../crates/foreplay-player/src/showcase/harbor.rs) exercises the lane solver on an original causeway defined in Foreplay IR. The game needs no mounted City data. Seven couriers approach a timed signal, queue behind the leader and reenter at the far depot when the entry pocket clears. Twenty-four walkers share a continuous promenade with two directions and rounded ends. Their strides and the cars’ wheel angles follow distance traveled. The road divider shares dimensions with the swept chassis collision test. These agents stay outside the playable lane and never require dynamic impacts with the player.

The simulation checks separation for 7,200 fixed steps including red, green and reentry. The renderer checks pedestrian limbs, car bounds and moving frames in both styles. The following commands exercise the live path and save six supplementary fixed-camera views at ticks 420, 510 and 780. The GPU test needs working native graphics. The regular gallery uses the chase camera.

```sh
cargo test --release --locked --offline -j2 -p foreplay-player --lib showcase::
FOREPLAY_HARBOR_PROOF=/tmp/foreplay-harbor cargo test --release --locked --offline -j2 -p foreplay-player --bin foreplay-player -- --include-ignored --test-threads=1 showcase_draw::harbor
cargo run --release --locked --offline -j2 -p foreplay-player --bin foreplay-player -- --verify-gameplay --gallery /tmp/foreplay-trials
```

The macOS arm64 release captures retained all five pre-change replay traces. Windward parked after three gates at tick 1,065 with trace `367b54360d49145e`. Traffic derives from the elapsed simulation clock, freezes on completion and reconstructs on input replay. The trial trace covers the player and course. Separate motion and image tests check the street.

### Optional Golden vehicle mount

The [local checker](../../../scripts/check_coastal_traffic.py) validates sizes and SHA-256 of the two user-authored RainGame exports. It prints the containing directory and leaves the originals untouched. For another install pass the directory containing both GLBs as its argument. The normal renderer keeps procedural couriers unless a traffic folder is configured. Moan retains the procedural vehicles in either case.

```sh
FOREPLAY_TRAFFIC_MODELS="$(python3 -B scripts/check_coastal_traffic.py)" || exit 1
export FOREPLAY_TRAFFIC_MODELS
cargo run --release --locked --offline -j2 -p foreplay-player --bin foreplay-player -- --verify-gameplay --gallery /tmp/foreplay-mounted-trials
FOREPLAY_HARBOR_PROOF=/tmp/foreplay-mounted-harbor cargo test --release --locked --offline -j2 -p foreplay-player --bin foreplay-player -- --include-ignored --test-threads=1 showcase_draw::harbor showcase_models::gpu::fleet
```

The [fleet adapter](../../../crates/foreplay-player/src/showcase_models/fleet.rs) uses the wheel, seat, glass, lamp and steering transforms of `build_caiman_4x4` and `build_condor_sedan` in RainGame's `lluvia-negra/tools/blender/build_vehicles.py`. It loads `caiman_4x4.glb` and `condor_sedan.glb` directly. The Caimán is drivable, the Condor appears in traffic. Seven moving vehicles plus the player share two geometry uploads. Each has a separate palette, tire spin, terrain contacts and lamp state. In the Condor's runtime mesh the parked wheels face straight ahead and the raised hood and roof sign are reseated. The Caimán driver follows steering, the brake lights follow both brake controls and the turn lamps follow steering angle. Horizon and skyline highlights approximate reflections. They do not render a rear-view camera.

The optional mount contains no bundled vehicle files. Keep both exports locally. A configured but missing or incompatible rig reports an error when Golden loads the course. Re-run the checker after changing the directory or either file. The runtime checks rig structure and triangle counts, while the helper verifies exact known bytes.
