# Tide Mill

Bring in the cider harvest and walk a miller home, then light the river lanterns. The village, characters and dialogue are original. The [scene](tide-mill.fscn) anchors the people, fruit trees, pickup baskets, mill, bridge and waypoints. The same Foreplay controller can use either the bundled [story](../../crates/foreplay-rpg/examples/orchard/profile.json) or [two local Moore profiles](../../docs/ports/moores-rpg/story.md).

## Play

```sh
cargo run --release --locked --offline -j2 -p foreplay-player --bin tide_mill -- --style golden
```

Use **WASD** to move and **Shift** to run. Follow the amber marker. Press **E** to talk or pick. Wait for a line to finish, then use **1** or **2** to choose the visible reply. **E** or **Enter** also chooses the first reply. You can decline and come back. **P** pauses or resumes, **R** restarts, **Esc** quits. Focus loss pauses the trial.

1. Visit Nori in the red coat. After accepting the job, go up the lane to the left of the mill. Pick at marked sites until the prompt points back to Nori. Return for payment. Count pickings, since each tree interaction grants two fruit at the starting perk tier.
2. Visit Bram in green. Cross the bridge to the right and talk to Nell in yellow. Invite her along. Walk back over the bridge and head down and left toward the landing. Nell must enter the ring with you. Return to Bram.

Use **M** to switch styles during play. Moan uses broad faceted shapes. Golden adds animated grass, wind-driven leaf clusters, timber, glazed tile and fieldstone patterns, and rippling water. Both share the same village, collision checks, following behavior and controls.

## Song of the Tide

After returning to Bram, step into each lantern ring. The next note appears in gold. Hold **Space** for the left hand or **Q** for the right. Release when its meter turns gold. The first ring asks for left, right, left. Cross to the east bank and answer right, left. Return to the west end of the bridge and play three pairs. Hold both keys, then let go together within 0.3 seconds. Stand still between casts if you need time to recover. Movement also permits recovery if both hands are idle.

**B** opens the river book outside conversation. **W/S** or **↑/↓** browses. **F** marks a favourite and **Tab** filters. **Space** and **Q** equip either hand. **Enter** equips a paired spell to both. **H** restores Lantern tide for the puzzle. Press **B** again to close. Opening the book or losing focus cancels a pending charge. Release held keys before resuming.

The river song, local spell names, lantern choreography and visual charms are original to Tide Mill. The [spellbook](../../docs/ports/moores-rpg/magic.md) resolves power, charges, duration, pairing, school advancement and magic XP separately from the story wallet. Each successful release trains its school, including a missed note. The mounted timing and training profile advances one level on the eleventh release from a fresh school. All session progress resets on restart.

## Local profiles

Run the [story reader](../../scripts/ue_moore_story.py) and [spell reader](../../scripts/ue_moore_magic.py) with `--write` once if needed. Select `--mounted` for SmallWorld or `--mh` for the alternative. Pass `--profile /path/to/story.json` for an explicit story file with six original spells. Both mounted variants require the adjacent `magic.bin`, with 12 starting entries of 14 decoded. The two unlearned entries have no acquisition route in this game. Missing requested profiles return an error. Use `--original` to force the self-contained profile. The template starts the player with the first eligible harvest perk and presents the two errands in sequence. The host owns this progression, the scenery, the route and the following behavior. No installed UE executable or original visual assets are required.

The default executable uses the bundled story. A macOS app bundle can opt into a local profile by adding a regular `Contents/Resources/Foreplay.json` file with an absolute gameplay directory.

```json
{"gameplay":"/absolute/path/to/moores-rpg/gameplay","mh":false,"style":"golden"}
```

For mounted runs, `FOREPLAY_MOORE_GAMEPLAY` overrides the bundle directory. Otherwise development builds look under the original workspace at `port_mounts/port-archives/moores-rpg/gameplay`. Neither the bundled story nor this default lookup depends on the current directory.

## Verification

```sh
cargo test --release --locked --offline -j2 -p foreplay-player --bin tide_mill --example lantern_relay -- --include-ignored
cargo build --release --locked --offline -j2 -p foreplay-player --bin tide_mill
game="${CARGO_TARGET_DIR:-target}/release/tide_mill"
"$game" --verify
"$game" --mounted --style golden --capture /tmp/tide-mill-golden
"$game" --mh --verify
"$game" --smoke
```

The ignored tests require local profiles. `--verify` feeds movement, sprint, interaction and reply keys through the fixed 60 Hz loop. The original run takes 1,718 ticks and grants 5 fruit, 45 story XP, 80 magic XP and 12 coins. Both local variants take 3,587 ticks and grant 4 fruit, 500 story XP, 100 magic XP and 20 coins. The replay also checks book selection, favouriting, dual charging, exact power debits and progression. `--capture DIR` renders fifteen 1280 × 720 frames from the same replay with wgpu, checking for opaque, nonuniform pixels. `--smoke` needs a visible screen and counts five presented frames. Sustained occlusion fails this check. None of the automated tests inject events into the OS keyboard queue.
