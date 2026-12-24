# Oxide (MST survival gameplay)

Oxide is the authoritative survival/inventory/world simulator. A minimal host
uses its fixed tick and keeps the returned player identity:

```rust
use oxide_mst::MstServer;

let mut server = MstServer::host_survival_island(42)?;
let player = server.world.join_player("Ranger")?;
server.tick_fixed();
let delta = server.poll_client_delta(player);
let save_hash = server.world.save_to_slot(0)?;
```

These are the actual `oxide-mst` v0.1.0 APIs used by the workspace. In Foreplay
the adapter imports `oxide_mst` directly from
[foreplay-player](../../crates/foreplay-player/Cargo.toml), not from the
generic `oxide` facade.

## Use this

- **Pin:** `oxide-mst` v0.1.0, commit
  `d2a367d8fb910e78f68eb4c4631d47ad7859f365` (look in `Cargo.lock` before
  changing it).
- **Runtime:** `cargo run --locked -p foreplay-player -- --oxide --island` uses
  the native player adapter. Host/join routes are in
  [the starter guide](../FOREPLAY_GAME_STARTER.md); the authoritative
  coverage is in [the Oxide MST coverage document](../ports/fernbank/oxide-mst-coverage.md).
- **Adapter:** [oxide_mst_view.rs](../../crates/foreplay-player/src/oxide_mst_view.rs)
  and its `oxide_mst/` helper modules. The external crate owns the state; the
  adapter must not invent a second inventory, recipe or save format.
- **Crates to read:** `world`, `inventory`, `building`, `farming`, `fishing`,
  `vitals`, `abilities`, `multiplayer`, `replication`, `persistence`, `weather`.
  They are part of the pinned package at the revision above.

- **Travelers:** Genny people moved by [Instinct](../LEARNED_ANIMATION.md), at this screen and over
  the network: [genny.rs](../../crates/foreplay-player/src/oxide_mst_view/genny.rs). It hands the
  shared avatar's `AnimState` and Oxide's combat timing to the play kit's `Hero`. Settings offer
  Dorian, Alma and Andreas (his own scan on the older rig). To see every action without a graphics
  card: `OXIDE_GENNY_STILLS=DIR cargo test --release -p foreplay-player --bin foreplay-player travelers_do`.

Oxide owns:
inventory/equipment/ammo, crafting, building, farming, fishing, harvesting,
production, progression, survival vitals, owned-world saves and authoritative
multiplayer deltas. Use `MstServer`/`MstClient` or the existing player host
instead of reimplementing any of these.

## Rules

- Oxide's simulation tick is fixed (its `SimTick` / `MstWorld::tick_fixed`) and
  separate from Foreplay's 120 Hz avatar/vehicle step. Do not call it twice or
  advance it from rendering.
- A client sends intent/commands; the host owns the resulting inventory, ammo,
  building and save state. Never let two clients both write the same item
  count.
- `save_to_slot` returns a verified digest; do not replace that path with a
  project-local serialization of the same state. Game-specific extras go in
  game-owned state with the shared save/journal boundary.
- Preserve stable ids in scene adapters (`PersistentActorId` etc.). A save
  must survive a cold reopen and relocation, not merely a same-process reload.
- Oxide does not render, navigate the player or own Foreplay's collision/physics
  world. Keep those at the existing Foreplay seams.

## Verify

```sh
cargo test --locked -p foreplay-player --lib oxide_mst
cargo test --locked -p foreplay-player --bin foreplay-player oxide_mst_waterfall
```

For a gameplay change, also run the specific two-client/reload gate named by
the Oxide coverage doc. A screenshot of a populated HUD is not a save or
multiplayer receipt.
