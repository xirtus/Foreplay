# Mounted campaign checkpoints

The player saves a version 3 checkpoint through Foreplay's two-generation `SaveSlot`. Saving and loading no longer require the entire input history. Checkpoints contain mutable game state and are private to the local project. Keep the matching project, scene and gameplay mount available.

## What survives

- Player position, velocity, camera orientation, current arrival, elapsed simulation ticks and the last command. Traversal includes an active vault, landing recovery, swimming, oxygen, stamina, mount and jetpack timers.
- Inventory, equipped items, shortcuts, level and XP tracks, quests, dialogue choices and timers, active crafting, containers, shops, construction, survival meters, consumed world objects, fixture states and menu selection.
- Active mantle and climb share the swept traversal state. Crouch retention uses the effective stance of the most recent command. A cable ride records the boarding point, direction and elapsed ticks. Restore compares sampled position and velocity with the mounted cable. Saves off the cable omit that field.
- The optional social journal stores pad overlap edges, player memory, team flags and an active ragdoll tick (0–360). Its source signature is checked independently of the base game ID. Saves predating this extension retain the same digest until a journal exists. Restore rejects unsupported flags, impossible pad masks and an active fall without the exhibit.
- Shared pickup decisions already applied to this campaign. The second player's save remains separate. Opening a checkpoint does not reconnect a room.

Metadata and source assets are resolved from a fresh project mount. Restoration rebuilds dynamic floor state and building previews. Optional graphics settings, the body preference, live audio, peer credentials, sockets and transient NPC steering are outside the campaign checkpoint.

If a player cycled nearby contacts, the optional focus identifier must match the saved actor index. The next gameplay tick rebuilds the contact list and drops an out-of-range selection. Earlier saves with no focus identifier resume nearest selection. Room messages and drafts remain transient.

## Slot handling

Use `Campaign::latest` for picker metadata. The timestamp is Unix time in seconds, level is the character level, XP is the sum across tracks, and the scene label is the current arrival title. Older v2 entries lack those presentation fields. Compatibility here only checks the source fingerprint, map and supported version. The player fully validates state on load.

For an empty slot use `save_to(slot, None)`. For an existing slot pass the observed head revision as `Some(revision)`. An external update makes this operation fail until the UI refreshes. The platform bounds each generation at 8 MiB and uses CRC and compare-and-publish. Checkpoints also cover mutable data with a deterministic checksum. These detect accidental corruption. They provide no authentication.

Loading checks the newest valid generation first, including the mounted source ID, traversal constraints, references and inventories. It builds a disposable campaign and checks the resulting gameplay digest. If validation fails it tries the prior generation. The returned boolean indicates recovery from an older candidate. Updates after a recovery still compare against the observed head.

## Replay verification

`export_replay()` exports the optional v2 audit stream. `verify_replay(bytes)` reconstructs it independently from the original station and verifies command and network event ordering. Compatible v2 slot generations load by the same path. Saving that campaign publishes v3. The old recorder stops on exceeding 432,000 ticks, 65,536 command runs, or 4,096 remote events. Direct saving and further interactions continue. A newly restored v3 session has no earlier input stream to export. The simulation clock retains its existing u32 tick range.

## Checks

Point `FOREPLAY_HYPER_ARCHIVE` at the private archive. The tests create independent temporary slots.

```sh
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
cargo test --offline --locked --release -p foreplay-physics --lib expedition::
cargo test --offline --locked --release -p foreplay-player --lib hyper::session:: -- --include-ignored --nocapture
```

In the local Hyper test, changing input every simulation tick exhausted the recorder. After 432,120 ticks a further join succeeded and the direct checkpoint occupied about 36 KB. A fresh load matched the digest and continued for 120 ticks with equal player and gameplay state. Other cases check v2 migration, two independent slots, a stale revision, rejected network event reordering and recovery from invalid oxygen despite a recomputed checksum. [Local room tests](local-play.md) separately exercise independent guest and host saves.

## Local save previews

F5 and the three manual Journey slots request a preview after a successful save. The [preview writer](../../../crates/foreplay-player/src/hyper_preview.rs) mirrors the capture contract of `UHyperGlobalSaveSystemFunctionLibrary::RequestSaveScreenshot` in `Plugins/HyperGlobalSaveSystemPlugin/Source/HyperGlobalSaveSystemPlugin/Private/HyperSaveScreenshot.cpp`. It samples the next gameplay frame before the HUD and menu, fits it inside 320 × 320 pixels without enlarging it, makes the pixels opaque and stores a local PNG. This uses an additional lighting pass only on save. It reads back the small image synchronously, so saving may briefly pause on a busy GPU.

Each image has its own two-generation journal. Its revision and 64-bit payload fingerprint must match the selected game generation. The fingerprint detects accidental mismatches and does not authenticate data. When a preview is absent, stale, malformed, too large or unsupported on the current display format, the picker still shows the usual title and progress. No screenshot is required for F9. Restoring also clears transient portal and peer effects. V2 recordings, V3 checkpoints, headless saves and simulations keep their original bytes and compatibility rules.

With a local render device, the mounted test moves through a real level, quick-saves twice at different positions, then checks that F9 restores the second state after damage to both preview generations. The menu gallery checks the manual and quick images after reopening the load picker.

```sh
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- save_preview --include-ignored
```

This is an independent implementation of the preview feature. It does not read Unreal save files or provide the plugin's general object-graph serializer, cloud backend or async completion API.
