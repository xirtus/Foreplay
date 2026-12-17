# Placed roles and open-world respawn

Run `python3 -B scripts/ue_hyper_modes.py` to reproduce the [aggregate receipt](role-audit.json) from the local property archive and mounted scene index. The check covers 71 maps and validates the property and table hashes. It looks for direct Blueprint inheritance, non-default component exports, typed tables and placed actor classes. This is a static audit and cannot exclude dynamically installed plugins.

| Audit | Evidence | Runtime boundary |
| --- | --- | --- |
| 12 ClassSelection | The startup instance has an empty class definition. No class table or named selection actor was found. | Explicit original passive classes via Shift+P. [Wayfarer](wayfarer.md) retains its own class and spell paths. |
| 17 LoadoutManager | Selection starts at −1. The perks table has zero rows. The component's only function call forwards a replication notification. | Four [player-saved presets](items.md#loadouts-and-rarity) for wearables, tools and shortcuts. No authored roster. |
| 21 Rarity | Five display definitions. All 243 item rows have unset rarity. | Preserve the unset value. The [optional author overlay](items.md#loadouts-and-rarity) uses the verified palette. |
| 75 GuildManager | Eight component event declarations, zero function calls, no direct child or placed component. | Native two-person guilds in loopback chat. The [session exercise](session.md) is independent. |
| 79 GameModeSystem | Eleven preset assets hold 112 entries. The abstract mode initializer has no placed instance. Two concrete game modes on four maps select the Survival respawn handler directly. | Only the verified open-world selection path is exposed. Preset defaults are not applied globally. |

The [selector](../../../crates/foreplay-player/src/hyper/session/open_spawn.rs) reads live actor IDs and transforms. Packages 8841 and 9440 route Survival to 8826. In 8843, actors 110–113 form two pairs of zone anchors, while 114 and 115 permit direct public access. Actor 9444/98 also allows public access. The central actor labeled public in 9446 resolves to external package 13429/5, whose component lacks that permission. It is excluded. Hidden, missing, blocked or submerged destinations are skipped.

`Campaign::open_spawns()` lists checked landings. `open_spawn(choice, draw)` rechecks and selects a point using the caller's draw. Neither method moves a player, mutates the checkpoint nor opens a menu. No UI, ownership-based access, timeout or automatic respawn path was added. Run the mounted test with `cargo test --release --offline --locked -p foreplay-player --lib -- --include-ignored open_spawn_selects`.

## Class selection • #12

The GameInstance interface has get/set operations for selection and attributes. Its class definition starts empty. [The native selector](../../../crates/foreplay-player/src/hyper_play/wayfarer/classes.rs) offers three original definitions from [the local template](../../../templates/hyper-wayfarer/rules.json). This is an explicit opt-in to Foreplay gameplay. No supplied classes, automatic grants or default selection are inferred.

In base play, press **Shift+P** to open Local classes, use arrows or **1–3**, press **Enter** to apply, **Shift+E** to clear, and **Esc** to close. Tidekeeper restores 1.5 health once per second. Trail guide restores 6 stamina once per second. Rune weaver reduces negative health pulses by 30%. Recovery requires positive health and respects disabled meters and maxima. Selecting a different class starts a fresh 120-tick interval and gives no immediate reward. Clearing the selection ends its effects. This mode adds no spell slots. Wayfarer keeps its own selector, cooldown gates and state.

The gameplay journal carries a rules fingerprint, selection and subsecond phase through saves and tagged travel. A stale fingerprint, invalid index, pulse outside 0–119 or mixed Wayfarer/base journal fails restore. Without selection the extra record is omitted. PlayState exposes class_selection() in either mode and class_panel() in the base menu.

## Room guilds • #75

Package 535 declares creation, removal, join request, prompt, response, ownership transfer, announcement and rank-up events. No placed implementation or policy was recovered. [Foreplay rules](../../../crates/foreplay-player/src/hyper_play/guild.rs) use the two actual seats of one connected local room. Team pads and campaign saves remain independent. There is no account, backend, offline member, automatic admission, reward or persistent identity.

Use **/guild** in the connected room to see status or **/guild help** for commands. The following commands use the same prefix.

| Command after /guild | Effect |
| --- | --- |
| create Name | Either player may create one room guild. The creator owns it. |
| invite, request | The owner invites the other player, or the other player requests admission. |
| accept, decline, cancel | Only the recipient resolves. Only the sender cancels. |
| rank, transfer | The owner may promote a member to officer or hand ownership to the other member. The previous owner becomes an officer. |
| notice Text | An owner or officer may update a bulletin displayed to members. |
| leave, remove | A non-owner may leave. Only the owner may dissolve the guild. |

The [transport](../../../crates/foreplay-player/src/hyper_link/guild.rs) reuses the capped, acknowledged chat lane. The host serializes accepted operations, deriving the sender from its room peer and rejecting stale revisions. A guest waits for the host commit. Commands never enter campaign input or save state. Names are limited to 30 UTF-8 bytes and notices to 68. Both peers need this build for guild commands. The room's loopback peer IDs distinguish reconnects without authenticating local users. Disconnecting destroys the peer-scoped guild.

For verification, run these with the mounted project available.

```sh
cargo test --release --offline --locked -p foreplay-player --lib -- --include-ignored guild original_class wayfarer
cargo test --release --offline --locked -p foreplay-player --bin foreplay-player -- hyper_link::chat hyper_link::room
```
