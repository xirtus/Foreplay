# AMOK State — Hyper 93-Part Machine-Proved Port (`#1059`, Wave 4)

- **PR:** https://github.com/xirtus/Foreplay/pull/1221
- **Base Commit:** `45690060d` (`origin/master`)
- **License Fence:** `foreplay-core`, `foreplay-sim`, `foreplay-ai`, `foreplay-fps` strictly `MPL-2.0`; `foreplay-porthost` strictly `GPL-3.0-only`. Zero `Cargo.toml` edits, zero `unsafe`, zero `HashMap`/`HashSet`, zero edits to `docs/ports/hyper-gamedev-suite/parity.json`.

## Amdahl Wave Schedule

| Wave | Mode | Slices / Workers | Owned Scope (Strictly Disjoint) | Status |
|---|---|---|---|---|
| **Phase 0** | Parallel (3×) | Sim Auditor, AI/FPS Auditor, 93-Row Ecosystem & Repair Architect | Read-only scan across 4 crates + 93 `parity.json` rows | **DONE** (`34` gaps + `5` porthost moonshot specs) |
| **Wave 1** | Parallel (4×) | `S1` (`foreplay-sim` + `core/minigames.rs`), `S2` (`foreplay-ai`), `S3` (`foreplay-fps`), `S4` (`foreplay-porthost`) | 41 disjoint files across 5 crates, 0 merge conflicts | **DONE** (`c531d5253`, `beb9200c1`, `29728fbbc`, `ec6773ab7`) |
| **Phase 2** | Fresh Zero-Trust Audit | Independent `GAP_AUDITOR` over integrated diff (`origin/master..HEAD`) | 41 files cross-examined for P0/P1 cracks & cross-slice alignment | **DONE** (`6` findings `AUD-1..AUD-6` caught & closed in `23880fcf`) |
| **Phase 3** | Unified Verification + 150% Sweep | 20-shard GitHub Actions CI (`PR #1221`) + Apple M5 `--release --locked` + permanent `--lib` CI gates | **DONE** (`27/27` CI checks green; `474/474` Apple M5 `--release` tests PASS, `0` warnings across all 5 crates; `985` w/ full `foreplay-core`) |
| **Phase 4** | Standalone HTML Review & Delivery | `docs/amok/hyper-93-parts/review.html` + live 93-row parity matrix (`matrix_digest=7428177474623943149`) | **DONE** (100% offline, zero external CDNs, verified Apple M5 `--release` + CI metrics) |

## Verified Apple M5 `--release --locked` Benchmarks (`black_box`)
- **`foreplay-sim` Wave 2 Combined (Sheets 7–10, 10,000 ticks):** `48,445,857 ticks/s` (`20.6 ns/tick`, `digest=0x28284f5c960cac52`)
- **`foreplay-sim` Wave 3/4 Combined (Sheets 13–19, 10,000 ticks):** `5,241,090 ticks/s` (`190.8 ns/tick`, `digest=0xca446e5801b36b87`)
- **`foreplay-fps` Sheet 6 (`HyperFPS`, 10,000 ticks):** `3,643,429 ticks/s` (`274.5 ns/tick`)
- **`foreplay-fps` Wave 4 Combined (7 FPS systems, 5,000 ticks):** `2,008,066 ticks/s` (`498.0 ns/tick`)
- **`foreplay-ai` Wave 4 Combined (7 AI systems, 10,000 ticks):** `1,772,932 ticks/s` (`564.0 ns/tick`)
- **`foreplay-porthost` Closed-Loop Diagnose + Repair (32-frame 4-fault, 200 iters):** `3,444 repairs/s` (`290.3 us/repair`)
- **`hyper_oracle_diff --parity-matrix`:** `93` rows (`13` schema-only, `80` pending UE 5.8 packs), `matrix_digest=7428177474623943149`, `parity.json` byte-identical.

## Critical Path Summary
- **Serial Spine ($S$):** Zero new spine needed — reused existing `MPL-2.0` `foreplay-ir::oracle_trace` (`OracleTrace`, `OracleFrame`, `diff_traces`, `SpecSheetHarness`) already landed on `master`.
- **Parallel Width ($P$):** 4 simultaneous crate slices integrated cleanly in one cherry-pick pass (`0` conflicts, `+16,445 / -1,682` lines).
