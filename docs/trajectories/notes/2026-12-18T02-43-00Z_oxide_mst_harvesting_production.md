# 2026-12-18T02-43-00Z_oxide_mst_harvesting_production

- **Timestamp:** `2026-12-18T02:43:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-oxide-mst`
- **Verifier:** `PASS` via `cargo test --manifest-path /Users/xmacbookm5/Projects/deluxeSoftware/oxide/Cargo.toml -p oxide-mst harvesting && cargo test --manifest-path /Users/xmacbookm5/Projects/deluxeSoftware/oxide/Cargo.toml -p oxide-mst production` (repaired=True)

## Task
Implement harvesting.rs (MeshToActorSwapSystem, TreeCutting 3 modes + 19 loot maps, MineableRocks 2 modes x 7 ores, BerryBush 4/8 sockets + 8 foliage pickups, RespawnActorManager PDA_Respawn) and production.rs (E_Production_State fuel combustion + AC_Crafting 6-slot queue across 177 recipes) inside oxide-mst with zero warnings and 100% passing tests.

## Context
Repo: xirtus/oxide, crate: oxide-mst (bevy_ecs 0.20.1, edition 2024, unsafe_code=deny, missing_debug_implementations=warn)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read HYPER_MST_SPEC.md, ids.rs, data.rs, harvesting.json, items.json, recipes.json, and buildables.json to verify exact schema keys, 19 decoded tree loot maps, 7 ores, 8 foliage pickups (noting Feather/Leaves absent in DT_Items), 4 combustible fuels, and 13 recipe station tags.
**Action:**
```
read_file & python inspection of JSON catalogs
```
**Observation:**
```
Verified 19 decoded_container_removals_loot_maps, 6 chaos + 13 material + 3 instant tree configs, 7 chaos + 7 staged ore configs, 4 fuels (Coal_Ore 60s, Wooden_Log 60s, Wooden_Plank 35s, Stick 15s), and station tags (CraftingStations.Primitive.* / InventoryTypes.Player).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement harvesting.rs and production.rs, then run cargo test on both modules.
**Action:**
```
write_file(harvesting.rs, production.rs) && cargo test -p oxide-mst harvesting && cargo test -p oxide-mst production
```
**Observation:**
```
1) unused assignment warning in production.rs:414; 2) serde_json::to_string(&HarvestingWorld) failed on struct map key IsmInstanceKey with Error("key must be a string"); 3) 5990 repeated f32 subtractions of 0.01_f32 from 60.0_f32 drifted above 1e-4 leaving Campfire TurnedOn after 60.0s.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Remove unused assignment, serialize BTreeMap<IsmInstanceKey, V> via serde helper vec pairs for GlobalSave JSON compatibility, and track fuel burnout in f64 (exact_fuel_s) synced to active_fuel_remaining_s to eliminate 6000-step f32 ULP drift; add expanded tests and re-verify.
**Action:**
```
edit_file(harvesting.rs, production.rs) && cargo test --manifest-path /Users/xmacbookm5/Projects/deluxeSoftware/oxide/Cargo.toml -p oxide-mst harvesting && cargo test --manifest-path /Users/xmacbookm5/Projects/deluxeSoftware/oxide/Cargo.toml -p oxide-mst production
```
**Observation:**
```
Zero warnings on harvesting.rs and production.rs; harvesting: 8 passed, 0 failed; production: 5 passed, 0 failed.
```

## Verifier Notes
All 13 unit tests across harvesting (8) and production (5) pass with zero warnings in both files.
