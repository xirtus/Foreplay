# PARKING_LOT — Residual & Deferred Polish

All **5/5** items from `docs/amok/eris-5-moonshots/PARKING_LOT.md` are **CLOSED** in this branch:
1. ~~C-ABI Packaging (`cdylib` / `staticlib` + C header)~~ → Shipped `include/foreplay_eris_society.h` (strict C11 + C++17), `tests/c_abi_header_smoke.rs` (bidirectional 20-symbol check), and `docs/C_ABI.md` opt-in wrapper recipe (workspace `lib` kept clean per `foreplay-colossus` convention).
2. ~~Cartridge Error Codes & Readbacks~~ → Shipped all 14 v2 exports + 9 `ERIS_*` status codes + `tests/cartridge_v2_abi.rs` (8/8 PASS).
3. ~~Full `TownMedia::react` Parity Check for M3~~ → Shipped `tests/culture_media_parity.rs` (3/3 PASS) with honest measured `pearson_r`, `spearman_rho`, sign agreement, and speedup.
4. ~~Unified Living Society Adapter~~ → Shipped zero-edit, zero-`unsafe` `living_adapter.rs` (`O(R + E)` BFS + exact `RoadSpatialGrid` + full `town_cash`/`firms.cash`/`folk.money` ledger seed) + `tests/living_society_adapter.rs` (4/4 PASS).
5. ~~`TimeCrystal` Event Batching~~ → Shipped zero-alloc `EventSchedule` (`O(log N)` binary-search cursor, `TimeCrystalQuarter` still `80 B`, up to **`28.99×`** faster) + `tests/time_crystal_event_batch.rs` (4/4 PASS).

## Remaining Optional Low-Priority Items
- **No `cdylib`/`staticlib` on root `foreplay-eris`:** Kept `lib` only to avoid slowing every downstream Rust build (`foreplay-player`, etc.); opt-in wrapper crate recipe is ready in `docs/C_ABI.md`.
- **Inherited `Street::place_of` `O(C)` scan:** Cannot be eliminated without touching `src/living/street.rs` (forbidden under zero-edit rule); tracked in `NEXT_150_IDEAS.md`.
- **Base `#1147` `step_edges` `72.5 ms` hot loop (`ec94e8b28`):** Out of scope for this branch (`traffic.rs` untouched); tracked in `NEXT_150_IDEAS.md`.
- **Minor non-blocking P2s:** `RoadSpatialGrid` diagonal cell cap, 3 `.unwrap()` calls in `culture_media_parity.rs`, extra `eris_culture_eval_8` unaligned/overlap test in `cartridge_v2_abi.rs`.
- **Wait for Dec 31 model rule / Soma exclusion:** No 3D sculpting, no Soma NPC learning, no GPL dependencies.
