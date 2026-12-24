# Cliff Courier

Carry a parcel from the island beacon back to a postbox on the jetty. The course, courier, materials, endurance and eight-stamp delivery are original. A local profile adds [Voyager-derived movement and climbing data](../../docs/ports/voyager-fps/courier.md). Neither mode needs an Unreal editor.

From the repository root, build and launch the independent game with

```sh
cargo run --release --locked --offline -j2 -p foreplay-player --bin cliff_courier -- --original --style golden
```

Replace `--original` with `--mounted` for the local numeric profiles, or `--profile /absolute/path/to/ladder.bin` to select them directly. Keep `courier.json` beside the binary profile. The executable can run from another working directory. For a relocated build, set `FOREPLAY_VOYAGER_GAMEPLAY` to the directory containing both files and pass `--mounted`. An app bundle can select the directory through `Contents/Resources/Foreplay.json` with absolute `gameplay` and optional `style`. Missing or incompatible mounted data stops startup.

## Run the route

1. Hold **W**. When the gold marker says **Space**, tap it once per obstacle. Clear the mooring, vault the sorting table and climb the terrace. **E** also works on a ledge. Away from a ledge Space jumps.
2. Hold **C** or **left Ctrl** under the striped gate. Release after clearing it. Center yourself with **A/D** and stand for the ascent.
3. Press **E** at the ladder. Hold **W** to climb and pull onto the landing. Move to the parcel and press **E**.
4. Walk back with **S**, press **E** at the top marker and hold **S** to slide down. Approach the postbox with **S+D** and press **E**. The clock stops on delivery.

Movement follows the course axes even when looking around. **Shift** sprints inside the forward cone. **X** walks. Sprint, jumps and traversal spend endurance. Rest to restore sprint. **Arrows** orbit, **Home** resets the view, **Backspace** returns to the last stamped landing, **R** retries, **M** toggles Golden/Moan, **P** pauses and **Esc** exits.

## Check a build

Add `--trace --verify` for a keyboard-driven route without a window, or `--capture DIR` for ten rendered PNGs. The controller must classify all three crossings, ascend, collect, slide and deliver. `--smoke` separately requests five presented frames on a live desktop. These modes are mutually exclusive. Full Cargo verification including the private data uses

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --bin cliff_courier -- --include-ignored
```
