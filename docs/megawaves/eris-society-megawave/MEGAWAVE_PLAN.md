# Eris Society Megawave — Wave 3 (`eris-society-megawave`)

> **Date:** 2026-12-29  
> **Base:** `origin/master` (`b52ec6ec5`)  
> **Scope:** Close the #1 Cynic Silo Indictment — wire `foreplay-eris::society` directly into playable Fernbank (`foreplay-showcase`), ship the headless `eris` factory CLI, add zero-alloc traffic speed/crash hooks, close the remaining P2 invariants, and advance the C-ABI to v3.1 (28 symbols) — while routing 100% around open PRs (`#1232`, `#1235`, `#1184`).

## 1. Horizon Compression (12-Month Projection -> Today)

| Horizon | Target | Status |
|---|---|---|
| **NOW (Wave 3)** | Live playable Fernbank `IslandSocietyBridge` (`play/society_live.rs` + `play/audio.rs` acoustic bridge), zero-alloc `traffic.rs` lane-speed/crash hooks, `eris --society` factory CLI, Kintsugi P2 sign/count closure, C-ABI v3.1 (28 symbols: `eris_cartridge_step_seconds`, `eris_time_crystal_forecast`). | **Shipping in this wave** |
| **NEXT_WAVE** | Full `game.rs` tick integration once `#1184` & `#1235` land; unified `TownMedia::react` / `culture_media_parity` once `#1232` lands; WebGPU/WASM `CitySocietyBridge` viewer backed by C-ABI v3.1 forecast ring. | Queued behind `#1232` / `#1235` / `#1184` |
| **TRUE_LONG_POLE** | Live Ursula real-time voice synthesis coupled to `AcousticRing` mood histograms; 10M-resident persistent multiplayer shard persistence. | Out of scope for Wave 3 |

## 2. Disjoint Parallel Slices (Amdahl Critical Path)

All 5 slices touch strictly disjoint file sets and share zero `Cargo.toml` edits:

1. **M1 (`EV 125`) — Live Playable Fernbank `IslandSocietyBridge`**
   - `crates/foreplay-showcase/src/play/audio.rs` (`apply_society_acoustics`)
   - `crates/foreplay-showcase/src/play/society_live.rs` (`NetworkRoadGraph`, `IslandSocietyBridge`)
   - `crates/foreplay-showcase/tests/island_society_live.rs` (synthetic minimal `Layout`, no `Scene::build_level`)
2. **M2 (`EV 125`) — `eris` Factory CLI**
   - `crates/foreplay-eris/src/bin/eris.rs` (`--society`, `--seed`, `--city-quarters`, `--homes`, `--forecast`, `--wage-delta`, `--rent-delta`, `--food-delta`, `--stimulus`, `--events`, `--json`, `--help`)
   - `crates/foreplay-eris/tests/eris_cli_society.rs`
3. **M3 (`EV 100`) — Zero-Alloc Traffic Society Hooks**
   - `crates/foreplay-showcase/src/play/traffic.rs` (`Lane::length_m`, `lane_speed_scales` defaulting to `1.0`, `set_lane_speed_scale`, `lane_speed_scale`, `active_driver_lanes`, `crashing_drivers`, 2 unit tests)
4. **M4 (`EV 80`) — Kintsugi P2 Closure**
   - `crates/foreplay-eris/src/society/scorecard.rs` (`-0.00 -> 0.00` normalization)
   - `crates/foreplay-eris/src/society/city_bridge.rs` (`-0.0 -> +0.0` normalization)
   - `crates/foreplay-eris/src/society/media.rs` (`TownMedia::barge_in_count`)
   - `crates/foreplay-eris/tests/society_kintsugi_invariants.rs`
5. **M5 (`EV 91`) — C-ABI v3.1 (28 Symbols)**
   - `crates/foreplay-eris/src/society/cartridge.rs` (`MAX_FORECAST_QUARTERS = 100_000`, `eris_cartridge_step_seconds`, `eris_time_crystal_forecast`)
   - `crates/foreplay-eris/include/foreplay_eris_society.h`
   - `crates/foreplay-eris/docs/C_ABI.md`
   - `crates/foreplay-eris/tests/c_abi_header_smoke.rs`
   - `crates/foreplay-eris/tests/cartridge_v3_abi.rs`

## 3. Exclusion Boundaries (Zero Merge Conflicts)

- **PR `#1232`:** `crates/foreplay-eris/src/society/{mod,culture_field}.rs`, `crates/foreplay-eris/tests/culture_media_parity.rs`, `crates/foreplay-audio/src/{effects,island_soundscape}.rs`
- **PR `#1235`:** `crates/foreplay-showcase/src/play/{crowd,crowd/street,voices}.rs`, `crates/foreplay-eris/src/living/lines.rs`
- **PR `#1184`:** `crates/foreplay-showcase/src/play/{combat,crowd,game,lives}.rs`, `crates/foreplay-eris/src/living/{danger,encounter,fold,law,lines,mind,mod,player,story,tell,world}.rs`, `plugins/catalog.json`, `plugins/town-lives.fplugin`
- **All `Cargo.toml` files:** zero modifications.

## 4. Premortem & Mitigations

- **Build-memory/RAM contention (16 GiB Mac):** Every local `cargo` command runs under `/usr/bin/lockf -k /tmp/foreplay_cargo.lock env CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=/tmp/target-society-megawave`. Parallel subagents perform zero Cargo invocations.
- **Hidden coupling between M4 and M5:** `eris_cartridge_barge_in_count` keeps its inline predicate in `M5` so `M4` and `M5` compile and pass independently.
- **Heavy showcase test fixtures:** `tests/island_society_live.rs` builds a synthetic minimal `Layout` instead of `Scene::build_level` so it finishes in `< 1 s`.
- **Negative-zero formatting drift:** Normalized at the root (`scorecard.rs` and `city_bridge.rs`) with dedicated invariant tests instead of caller patches.

## 5. Flywheel Mandate

Every surface shipped in Wave 3 unlocks downstream consumers immediately: `IslandSocietyBridge` plugs into `game.rs` in a 3-line diff once `#1184` merges, `eris --society --json` gives CI/designers/agents a zero-build-cost factory oracle for macro-economic tuning, and C-ABI v3.1 exposes deterministic quarter forecasting to C/C++/foreign hosts.
