# Harbor Relay

Lead the blue Tide runners in a race to control three stations. The [Foreplay scene](harbor-relay.fscn) supplies the start, station positions and barriers. The [controller](../../crates/foreplay-player/src/bin/harbor_relay/game.rs) runs the experience loader, team assignment, movement abilities, camera probes and scoring. Traffic and walkers follow separate City lane loops beyond the railings.

```sh
cargo run --locked --offline --release -j2 -p foreplay-player --bin harbor_relay -- --style golden
```

## Win the relay

The station letters on the map are A for Arcade, B for Beacon and C for Canal. Stand inside the circle until the colored arc closes. A point keeps scoring for its owner after the runner leaves. Both teams inside a circle turn it yellow, pausing capture and income. Leaving an unfinished claim unattended resets its progress.

* **WASD** moves relative to the view. **Shift** runs and **C** crouches. Press **Space** to jump the low bench, then **E** while moving to dash. A dash stops at a solid obstacle.
* **Arrow keys** look around. **Home** resets the camera. When a wall or runner approaches the camera, the view can shorten into a close perspective.
* **1**, **2** and **3** send your lead teammate to Arcade, Beacon and Canal. Other runners follow their own routes. Use the minimap to decide when to cover a vacancy.
* **M** switches between Moan and Golden materials. **P** pauses and resumes. **R** restarts. **Esc** closes the window.

Try taking Beacon first while your teammate holds Arcade. Wait for a contest to clear, send your teammate to Beacon with **2**, then cross to Canal. The clock keeps running while you move. A simultaneous finish can draw.

## Modes and profiles

The public rules use a three-second capture and goals of 45 in 2v2 and 60 in 4v4. Add `--crowded` for four runners per side. Add `--mounted` for the [measured Lyra profile](../../docs/ports/lyra-starter-game/objectives.md). Both mounted modes require five seconds of capture. The target is 125 in 2v2 or 150 in 4v4. All modes settle scores once a second. Multiple owned stations can push the score above the target on the final tick.

The mounted mode reads `objectives.bin` from `FOREPLAY_LYRA_GAMEPLAY`, a configured app bundle or the development workspace's `port_mounts/port-archives/lyra-starter-game/gameplay` folder. Use `--profile FILE` for an explicit file, or `--original` for the built-in rules. The macOS bundle reads an optional regular `Contents/Resources/Foreplay.json` with an absolute directory.

```json
{"gameplay":"/absolute/path/to/lyra-starter-game/gameplay","style":"golden","crowded":false}
```

The local numeric profile provides two teams, movement and ability bindings, dash windows and distance, camera feelers and scoring parameters. The native template supplies level design, visual art, gravity, walking rates, shoulder camera preset, arrow controls and bot decisions. Runners can pass each other in this non-contact sport. The solid obstacles use axis-separated swept bounds and the camera uses radius-expanded wall and runner tests. Background traffic follows original lane layouts. This is a single-player game with local bots. No Unreal level, plugin execution or network session is required.

## Verify

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --bin harbor_relay -- --include-ignored
cargo build --release --offline --locked -j2 -p foreplay-player --bin harbor_relay
game="${CARGO_TARGET_DIR:-target}/release/harbor_relay"
"$game" --verify
"$game" --mounted --verify --trace
"$game" --mounted --crowded --verify
"$game" --mounted --style golden --capture /tmp/harbor-golden
"$game" --smoke
```

The ignored tests require the local profile. `--trace` prints score changes, owner IDs, contested time, camera arm fraction, probe count and ally assignment. `--verify` feeds keyboard edges through the same fixed 60 Hz controller as play. It jumps, dashes, surveys the plaza, calls a teammate and rotates through the stations. Tests compare the two styles at every replay checkpoint, require both idle teams to lose when the human runner stays at spawn and check a failed attempt to dash through the bench. The camera test checks the center and secondary sampling cadence, shoulder clearance and runner obstruction.

`--capture DIR` checks ten offscreen frames and writes PNGs. `--smoke` requires five real presented frames. A consistently occluded display fails this separate check. The replay tests do not inject events into the OS.
