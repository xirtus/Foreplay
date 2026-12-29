# AMOK State: `eris-parking-lot-amok`

- **Plan Source:** All 5 deferred items from `docs/amok/eris-5-moonshots/PARKING_LOT.md` ("all of them /amok").
- **Status:** `WAVE-1`
- **Base:** `origin/gemini/eris-living-society` (`ec94e8b28`, on `master` `ce8618ba2` w/ 20 LPT CI shards) + cherry-picked `#1154` commits (`e401ef64b`, `de365bba7`, `abf7eec17`).
- **Worktree:** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay-work/wt-society-amok-all` (branch `gemini/eris-society-parking-lot-amok`).
- **Critical Path:** `S0 -> {S1 || S2 || S3 || S4 || S5} -> Single Locked Build/Test -> GAP_AUDITOR -> 150% Sweep -> review.html -> PR`
- **Serial Spine ($S$):** Rebased `#1154` onto `#1147` (`ec94e8b28`), registered `living_adapter` + `EventSchedule` in `society/mod.rs`, froze C-ABI v2 contract below.
- **Amdahl Target:** parallel width = 5, 1 disjoint implementation wave + 1 single locked `--release` build.

## Frozen C-ABI v2 Contract (Shared by S1 & S2)

Status codes (`int32_t` / `i32`):
- `ERIS_OK = 0`
- `ERIS_ERR_NULL = -1`
- `ERIS_ERR_INVALID_EDGES = -2`
- `ERIS_ERR_OOB_EDGE = -3`
- `ERIS_ERR_INVALID_TOWN = -4`
- `ERIS_ERR_BUFFER_TOO_SMALL = -5`
- `ERIS_ERR_NOT_FOUND = -6`
- `ERIS_ERR_INVALID_VALUE = -7`
- `ERIS_ERR_PANIC = -8`

Existing v1 symbols preserved unchanged:
- `eris_cartridge_new(u32, u16, i64, i64, i64, u32) -> *mut ErisCityCartridge`
- `eris_cartridge_free(*mut ErisCityCartridge)`
- `eris_cartridge_step_hour(*mut ErisCityCartridge) -> u32`
- `eris_cartridge_report_crash(*mut ErisCityCartridge, u32, u32, u8) -> u32`
- `eris_cartridge_checksum(*const ErisCityCartridge) -> u64`
- `eris_culture_eval_8(*const f32, *const f32) -> f32`

New v2 symbols (`#[unsafe(no_mangle)] pub unsafe extern "C"` — all wrapped in `catch_unwind(AssertUnwindSafe(...))`):
- `eris_cartridge_create_v2(edges: u32, towns: u16, treasury_cents: i64, merchants_cents: i64, households_cents: i64, depot_stock: u32, out_ptr: *mut *mut ErisCityCartridge) -> i32`
- `eris_cartridge_step_hour_v2(ptr: *mut ErisCityCartridge) -> i32`
- `eris_cartridge_report_crash_v2(ptr: *mut ErisCityCartridge, edge: u32, driver: u32, severity: u8, out_incident_id: *mut u32) -> i32`
- `eris_cartridge_report_road_block(ptr: *mut ErisCityCartridge, edge: u32, severity: u8, out_incident_id: *mut u32) -> i32`
- `eris_cartridge_report_supply_shortage(ptr: *mut ErisCityCartridge, town: u16, depot_edge: u32, deficit_units: u32, out_incident_id: *mut u32) -> i32`
- `eris_cartridge_apply_reality_check(ptr: *mut ErisCityCartridge, meme_id: u32, contradiction: f32) -> i32`
- `eris_cartridge_checksum_v2(ptr: *const ErisCityCartridge, out_checksum: *mut u64) -> i32`
- `eris_cartridge_edge_count(ptr: *const ErisCityCartridge, out_edges: *mut u32) -> i32`
- `eris_cartridge_edge_congestion(ptr: *const ErisCityCartridge, edge: u32, out_congestion: *mut f32) -> i32`
- `eris_cartridge_delayed_units(ptr: *const ErisCityCartridge, out_units: *mut u32) -> i32`
- `eris_cartridge_ledger_delta_cents(ptr: *const ErisCityCartridge, out_delta: *mut i64) -> i32` (saturates to `i64::MIN..=i64::MAX`, exact for all realistic ledgers; note `i128` internal sum)
- `eris_cartridge_active_meme_count(ptr: *const ErisCityCartridge, town: u16, out_count: *mut u32) -> i32`
- `eris_cartridge_active_meme_headline(ptr: *const ErisCityCartridge, town: u16, index: u32, out_buf: *mut u8, buf_cap: usize, out_len: *mut usize) -> i32`
- `eris_cartridge_culture_field_for_town(ptr: *const ErisCityCartridge, town: u16, out_axes: *mut f32) -> i32` (writes 8 `f32` lanes)

## Slices
| ID | Title | Wave | Depends On | Owned Paths | Status |
|---|---|---|---|---|---|
| S0 | Spine rebase & contracts | 0 | - | `society/mod.rs`, `docs/amok/eris-parking-lot-amok/{AMOK_STATE,ECOSYSTEM_MAP}.md` | done |
| S1 | C-ABI header + real `cc -std=c11` smoke + packaging guide | 1 | S0 | `crates/foreplay-eris/include/foreplay_eris_society.h`, `crates/foreplay-eris/tests/c_abi_header_smoke.rs`, `crates/foreplay-eris/docs/C_ABI.md` | in_progress |
| S2 | Cartridge v2 status codes, readbacks & full incident exports | 1 | S0 | `crates/foreplay-eris/src/society/cartridge.rs`, `crates/foreplay-eris/tests/cartridge_v2_abi.rs` | in_progress |
| S3 | Full `TownMedia::react` parity & ranking suite for M3 | 1 | S0 | `crates/foreplay-eris/tests/culture_media_parity.rs` | in_progress |
| S4 | Unified `living::World` zero-edit `RoadGraph` + `BodyBridge` adapter | 1 | S0 | `crates/foreplay-eris/src/society/living_adapter.rs`, `crates/foreplay-eris/tests/living_society_adapter.rs` | in_progress |
| S5 | `TimeCrystal` pre-indexed `EventSchedule` cursor + scale bench | 1 | S0 | `crates/foreplay-eris/src/society/time_crystal.rs`, `crates/foreplay-eris/tests/time_crystal_event_batch.rs` | in_progress |

## Gate Ledger
| Gate | Status | P0 / P1 / P2 | Auditor | Notes |
|---|---|---|---|---|
| Full Zero-Gap Audit | pending | - | - | Fresh zero-history `GAP_AUDITOR` |
| Final 150% Audit | pending | - | - | After single sweep if needed |

## Premortem (Top 3 Risks)
1. **Editing `Cargo.toml` for `cdylib`/`staticlib`:** Adding crate-types directly on `foreplay-eris` breaks/slows every downstream Rust build (`foreplay-player`, etc.) and collides with sibling PRs. **Guard:** Keep `foreplay-eris` as `lib`, ship the versioned C11 header + `cc -std=c11` check + explicit opt-in `cdylib`/`staticlib` packaging recipe in `docs/C_ABI.md` (matches repo convention — only `foreplay-colossus` example sets `cdylib`).
2. **Parallel Cargo builds thrashing 16 GiB RAM:** Five workers running `cargo` concurrently would deadlock behind `/tmp/foreplay_cargo.lock`. **Guard:** Workers write code/tests only (`0` Cargo invocations); Orchestrator runs **one** locked `--release` build+test pass after Wave 1 finishes.
3. **Divergent v2 C-ABI header vs Rust symbols:** If S1 and S2 drift on symbol names or arg types, C callers hit UB. **Guard:** Exact ABI v2 signatures frozen above + S1's `cc` smoke test verifies symbol names & layout against `cartridge.rs` text + compiled C11 object!
