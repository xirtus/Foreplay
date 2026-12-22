# Lantern Relay and measured gameplay checks

[Lantern Relay](../../../crates/foreplay-player/examples/lantern_relay.rs) is an original, keyboard-playable coastal race. It uses Foreplay's ability routing, ladder controller, spellbook and control-point scoring together. The three numeric profiles are optional. All scenery is original vector geometry. The example is separate from the main player, Beacon and other showcases.

## Play

```sh
cargo run --offline --locked --release -j2 -p foreplay-player --example lantern_relay
```

1. Hold **D** until the first red flag. Keep moving and tap **Left Shift** to dash through the gust. If pushed back, wait for the dash meter to refill.
2. At the right end of the jetty press **E** to attach and hold **W** through the top landing. Tap **S** to descend a stride or hold it to slide. **E** also attaches from the top.
3. Walk into the turquoise band under the roof. Hold **Space** until the charge ring fills and release. An early release cancels the cast.
4. Remain in the circle for five seconds with the ward active. The claimed beacon awards a pulse each second. Reach three before the rival beacon at dusk.

**A / D** move, **P** pauses or resumes, **R** retries and **Escape** exits. Losing focus pauses and interrupts casting. Retry preserves held movement while clearing action taps. The rival occupies a separate objective on a fixed schedule, reaching three pulses at 32 seconds. Simultaneous finishes favor the player. This short race uses a three-pulse victory rule. The underlying full-length control-point test separately exercises a 125-point win.

## Optional private profiles

Append `-- --mounted` to the play command to require all three private profiles. There is no automatic fallback when data is absent. Keep each original private property vault and its `gameplay/` sibling alongside the public receipts. Recreate missing derived files from those vaults using the corresponding scripts with `--write`. No Unreal launch or source installation is needed for these three conversions.

| Guide | Independent check | Measured evidence |
|---|---|---|
| [Moore magic](../moores-rpg/magic.md) | 5 Rust tests, 4 Python controls | All 14 releases, 3,120 hold ticks, seven skill groups, 35 regeneration conditions |
| [Lyra control points](../lyra-starter-game/objectives.md) | 4 Rust tests, 3 Python controls | Experience activation, 4.625 m of requested dash motion, seven camera probes, five-second capture, two population goals |
| [Voyager ladders](../voyager-fps/ladder.md) | 4 Rust tests, 3 Python controls | Six verified packages, three timing links, four-metre ascent and reverse slide, failed sweeps and support rollback |
| [City population](../city-sample/retention.md) | 6 Rust tests and separate archive checks | 103,550 typed lanes, 149,947 links, 128 walkers and 128 vehicles changing lanes in a six-second replay |

The City network is a separate benchmark. Other retention guides cover [Electric Dreams terrain and biome data](../electric-dreams-env/biome.md) and [Hyper mounted surfaces and presentation](../hyper-gamedev-suite/surface-runtime.md). Numeric profiles and technical checks alone cannot reproduce those original games or replace the source projects for content authoring.

## Verify offline

From the project root with local mounts available, run the commands below. The three property scripts rederive and compare the fixtures. The Rust tests marked ignored exercise private data and fail if it is missing. All 19 selected core tests passed in the shared release build. The three Rust snippets in the linked game guides were also compiled and executed against mounted data.

```sh
set -e
for suite in ue_moore_magic ue_lyra_objectives ue_voyager_ladder; do
    python3 -B "scripts/$suite.py"
    python3 -B "scripts/${suite}_tests.py"
done
cargo test --offline --locked --release -j2 -p foreplay-core --lib -- --include-ignored city_lanes:: moore_magic:: control_points:: ladder::
cargo test --offline --locked --release -j2 -p foreplay-player --example lantern_relay -- --include-ignored
cargo build --offline --locked --release -j2 -p foreplay-player --example lantern_relay
relay="${CARGO_TARGET_DIR:-target}/release/examples/lantern_relay"
"$relay" --verify
"$relay" --mounted --verify
"$relay" --mounted --capture /tmp/lantern-relay-frames
```

The feedback controller drives the same physical key edges as the window. The original profile reaches three pulses after 960 fixed ticks and the mounted profiles after 1,200. The negative runs withhold dash, ladder interaction or ward charging independently. Each must lose 0–3. No-GPU verification uses `--verify`. The optional capture path uses a real offscreen wgpu target, checks opacity and rejects uniform frames before writing six PNGs named start, wind, climb, ward, pulse and lit. Headless replay and offscreen checks do not establish OS keyboard focus or swapchain presentation on every backend.

## Local coverage review

The FabLibrary installations below were checked against the current private reference indices. Every indexed file was present at its expected size and each SQLite index matched its receipt SHA-256. This check did not rehash every original package. Counts refer to the indexed installation, independent of any older project copies.

| Project | Paths present | Installed bytes | UE packages | Measured animation models |
| --- | ---: | ---: | ---: | ---: |
| [Moore](../moores-rpg/port-archive.json) | 7,581 / 7,581 | 19,637,372,297 | 7,574 | 1,149 |
| [Lyra](../lyra-starter-game/port-archive.json) | 9,831 / 9,831 | 4,037,701,906 | 8,690 | 35 |
| [Voyager](../voyager-fps/port-archive.json) | 8,020 / 8,020 | 6,659,064,852 | 7,941 | 1,453 |

The animation column measures the extracted profiles. It cannot establish clip coverage or retargeting fidelity. The property archives support rebuilding numeric gameplay profiles offline. Keep the original project for future mesh, audio, motion and world decoding. No new download is needed for the measured paths.

* **Moore** has [spell scheduling and skill growth](../moores-rpg/magic.md) for 14 spells, seven schools and 35 regeneration conditions. The [orchard and escort controller](../moores-rpg/story.md) also executes seven objectives across two quests in each map variant. The host supplies spatial events. The other quests and full character presentation remain outside this controller.
* **Lyra** has [experience loading](../lyra-starter-game/framework.md) and [team objectives](../lyra-starter-game/objectives.md). Twelve selected packages support two teams, seven inputs, two grants and seven camera probes. The Rust mode captures in 300 ticks with 60-tick scoring pulses. The host supplies collision and camera traces. Plugin execution and full replicated gameplay remain separate.
* **Voyager** has [movement probes](../voyager-fps/traversal/README.md), [ladder controls](../voyager-fps/ladder.md) and a [physical traversal test](../../../crates/foreplay-player/tests/voyager_traversal.rs). Eighteen movement roles were verified. The ladder profile checks six packages, sixteen links, three clips, five bindings, 21 parameters and eight durations. Saltworks is an original course. Moving-platform and full-body IK fidelity remain unverified.

This review reran 13 release core tests across the three gameplay modules, 54 RPG library tests including mounted variants, and the mounted 1,200-tick Lantern Relay verification. The three profile readers passed ten Python tests combined. The traversal checks passed three more and the story reader passed five. The linked guides give the per-profile commands.

## Native 3D games

All three binaries share the native fixed-step window, bounded presentation retries and wgpu stage. Each reads its own course, steers from keyboard events and accepts `--style moan` or `--style golden`. They use original environments and characters. The numbers below describe deterministic local routes with `--mounted --verify`. Window presentation is a separate check.

| Game | Mounted play | End-to-end verification |
| --- | --- | --- |
| [Tide Mill](../../../templates/tide-mill/README.md) | Orchard, quest rewards and bridge escort | 2,282 ticks with local progression, both map variants tested |
| [Harbor Relay](../../../templates/harbor-relay/README.md) | Team control points, AI and camera clearance | 125–66 after 8,040 ticks, or 150–70 after 10,260 ticks with `--crowded` |
| [Cliff Courier](../../../templates/cliff-courier/README.md) | Hurdle, vault, mantle, crouch, climb and slide | Eight stamps in 1,333 ticks, 5.98 m highest landing |

Keep the [Courier gait profile](../voyager-fps/courier.md) beside its ladder data. This profile adds a source dependency beyond Lantern Relay. Rebuilding the six gait keys from scratch requires the original float curve package. A retained private profile suffices for playing and checking the archived data.
