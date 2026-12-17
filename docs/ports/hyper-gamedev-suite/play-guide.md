# Fernbank

Fernbank runs locally in Foreplay using the private project mount. The current build still carries inherited source-era credits and typography; the Fernbank brand pass replaces all player-visible source branding with Foreplay/Fernbank identity (see [brand identity](../fernbank/brand-identity.md)). The app opens at the main menu. Choose **Play** to start, resume or load a game. Choose **Guided walks** or press **F2** at the main menu to find the scenarios. Use movement controls to take over a walk.

> **Two tracks.** This page covers the Hyper port and the current Fernbank player, which still renders the supplied Hyper assets. Fernbank's GPL asset remaster (its own assets replacing source ones, beginning with the NPC mannequin) is tracked separately in the [Fernbank asset plan](../fernbank/README.md). The Hyper port keeps the original source assets.

| Input | Action |
| --- | --- |
| W, A, S, D and mouse | Move and look |
| Space and Shift | Jump and sprint |
| F | Use a focused object under the default keyboard mapping |
| I, K, L, P and M | Inventory, crafting, quests, stats and chart |
| F1, F3, F4 and F6 | HUD, light, weather and visual style |
| F5 and F9 | Quick save and quick load |
| Comma | Follow the tagged guide with the camera in the focus exhibit |
| Shift+I | Save and recall equipment and shortcut presets |
| Shift+P | Choose a local class in the base profile |
| R while the chart is open | Show or hide paths and district information |

The crafting walks cover recipe unlocks, queueing, fuel, production, containers and taking finished items. In the supply yard use **Shift+E** to open station storage when a nearby sign takes focus. Other walks cover equipment, status effects, travel, scene transfers and local two-player sessions. See [local play](local-play.md) for room setup.

Wayfarer adds original activities. It has its own **F2** shelf. Use **Tab** or click the page buttons to see the next set of walks. Use **N** to mount or dismount, **Backslash** for field work, **Comma** to focus, **Period** to sound a chime or paint a board of light, **Shift+Period** to guard during the drill and **Apostrophe** to invite a guide. Use **Shift+F** at the guide's practice stand to open the starwheel. The **F10** spellbook lets you choose a class. Use **F** near a tide gate to raise it.

## Run or verify from the workspace

```sh
cargo run --release --offline --locked -p foreplay-player --bin foreplay-player -- --fernbank
cargo run --release --offline --locked -p foreplay-player --bin foreplay-player -- --fernbank --wayfarer
cargo run --release --offline --locked -p foreplay-player --bin foreplay-player -- --fernbank --pooling --gallery /tmp/fernbank-pooling
python3 -B scripts/verify_hyper_walks.py --player target/release/foreplay-player --verify
```

The [playback receipt](playback.json) records ticks and state hashes for each captured stop. Passing the source-reader check compares Foreplay's original-file and cooked-motion readers. Claims about equivalent behavior in a separate Unreal run require measurements from that run. The [scorecard](parity.json) tracks coverage and the remaining work by source subsystem. The [roles and game mode audit](role-audit.md) documents which defaults, tables and placed Survival spawn points actually ship.


## Original runtime comparison

See the [original project preflight](original-reference.md) for the platform requirements.

* Measure the same input sequences in the supplied Unreal project and compare gameplay transitions, renders, animation, sound and frame cost. The Foreplay galleries provide deterministic checkpoints for those sequences.
* Validate provider-backed online features, including account login, matchmaking, voice and cloud saves. The existing two-process fixtures cover loopback rooms.
* Mount and play the information-board video. Its six-second clip is present in the installed project. Foreplay currently displays the pages and images and does not have a mounted video stream.
* Resolve one world-dialogue pad with no matching dialogue row and the remaining skipped mesh placements. The installed project's source inventory and the mounts record their identities.
