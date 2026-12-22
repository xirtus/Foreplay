# Foreplay × Oxide MST + Neptune AAA Multiplayer Survival Starter

Plug-and-play AAA multiplayer survival starter combining **[Oxide MST (`v0.1.0`)](https://github.com/xirtus/oxide)** (`foreplay_sim::mst`) and **[Neptune (`v0.2.0`)](https://github.com/xirtus/neptune)** (`foreplay_render::NeptunePlugin`) — `MPL-2.0`, `#![deny(unsafe_code)]`, **`1.9M+ TPS`** headless simulation, and real-time GPU oceans/waterfalls.

## Included AAA Systems Out of the Box

- **Oxide MST (`foreplay_sim::mst` — `331` items, `177` recipes, `135` buildables, `28` crops, `20` fishes, `31` status effects, `32` skills):**
  - Modular & spline building (`17` SCS snap tags, foundation air extensions, `Dummy → Thatch → Wooden → Stone` upgrades, hammer repair, `0.75/1.0` refurbish, `20 m` Tool Cabinets, Keypad PIN locks)
  - Farming (`28` crops, `1/2/4` plots, `3.398 m` sprinklers, sky/UV lamp, `0.75×` fertilizer, sickness/decay, Bronze/Silver/Gold quality)
  - Fishing (`20` fish × `4` waters, tension-bar minigame, `15/20 m` school LOD, spear fishing)
  - `MeshToActorSwapSystem` ISM harvesting (`3` tree modes + `19` species loot maps, `7` staged ores `0.7/0.4/0.1`, berry bushes, `PDA_Respawn`)
  - Fuel combustion crafting (`Coal 60s / Log 60s / Plank 35s / Stick 15s`, `6`-slot queue across `13` stations)
  - `6×6` rotatable 2D jigsaw inventory + perishables (`0.25×` Preserving Bin) + `480 s` chest restock + exact `0.25 s` vitals + multi-bar 4-stage abilities
  - OMF sessions (`E_OMF_Keys`, playlists, Steam/EOS/LAN trait), Player/Team/Score Manager, 5-channel Chat + 7 slash commands, persistent Guilds, `15` Vendors
  - Cosmetic multicast bus (`MaxRPCPerNetUpdate = 10`), `10/15/30/55/70 m` dormancy tiers, `35 m / 5 s` AI hibernation, `3 m` world-dialogue barks, dirty-bit `DeltaSnapshot`
  - `300 s × 5` rotating `GlobalSaveManager` with `SuppressPlacedActorOnLoad` tombstones & SHA-256 tamper verification
- **Neptune (`foreplay_render::NeptunePlugin`):** Infinite `16 m → 50 km` hexagonal CDLOD ocean, live GPU two-way waterfalls, `32³` curl-LUT mist with `42°/52°` rainbows, Morton 3D FLIP + indirect SSFR, and 64-byte spatial audio telemetry.

## Instant 10-Line Integration

```rust
use foreplay_sim::{MstClient, MstServer};
use foreplay_render::{NeptunePlugin, NeptunePresetKind};

// 1. Host an authoritative 1.9M+ TPS survival server with all 9 REA catalogs loaded:
let mut server = MstServer::host_survival_island(42)?;
let p1 = server.world_mut().join_player("Ranger")?;
let mut client = MstClient::new(p1);

// 2. Attach Neptune AAA water/ocean/waterfalls on the renderer:
let mut neptune = NeptunePlugin::attach_to_render_device(
    &render_device,
    NeptunePresetKind::FullConvergence,
    1280,
    720,
)?;

// 3. Per-tick simulation + dirty-bit delta sync + rotating SHA-256 save:
server.world_mut().tick_fixed();
client.apply_server_delta(&server.poll_client_delta(p1));
let save_digest = server.world_mut().save_to_slot(0)?;
```
