# PARKING_LOT — `foreplay-eris::society` 5-Moonshot Follow-Ups

Intentionally deferred items kept out of this disjoint `MPL-2.0` branch so zero edits touch `living/*`, `Cargo.toml`, or sibling active branches:

1. **C-ABI Packaging (`cdylib` / `staticlib`):** Enable optional crate-type + versioned C header generation (`cbindgen` or hand-checked `.h`) in a dedicated PR once a non-Rust host engine consumes `ErisCityCartridge`.
2. **Cartridge Error Codes & Readbacks:** Replace sentinel `0` return values in `cartridge.rs` with explicit `i32` status codes + out-pointers, add readback getters for congestion/meme snapshots, and export `RoadBlock` / `SupplyShortage` entry points.
3. **Full `TownMedia::react` Parity Check for M3:** Compare `CultureField::eval` directly against `TownMedia::react` (including outlet reach & decay curves) alongside the current unfactored 32-meme `basis_for_kind` baseline.
4. **Unified Living Society Adapter:** After `#1057` Day-6 merges, implement `RoadGraph` and `BodyBridge` as thin zero-copy adapters over `living::World` and `play/traffic.rs` so only one society simulation owns truth.
5. **TimeCrystal Event Batching:** If a future world emits >10k rare events per day, switch `fast_forward` from slice-sort to a pre-indexed per-day cursor.
