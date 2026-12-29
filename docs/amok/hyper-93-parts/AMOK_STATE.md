# AMOK State — Hyper 93-Part Machine-Proved Port (`#1059`, Wave 4)

- **Branch:** `gemini/hyper-93-amok-w4`
- **PR:** https://github.com/xirtus/Foreplay/pull/1221
- **Base Commit:** `45690060d` (`origin/master`)
- **License Fence:** `foreplay-core`, `foreplay-sim`, `foreplay-ai`, `foreplay-fps` strictly `MPL-2.0`; `foreplay-porthost` strictly `GPL-3.0-only`. Zero `Cargo.toml` edits, zero `unsafe`, zero `HashMap`/`HashSet`, zero edits to `docs/ports/hyper-gamedev-suite/parity.json`.

## Amdahl Wave Schedule

| Wave | Mode | Slices / Workers | Owned Scope (Strictly Disjoint) | Status |
|---|---|---|---|---|
| **Phase 0** | Parallel (3×) | Sim Auditor, AI/FPS Auditor, 93-Row Ecosystem & Repair Architect | Read-only scan across 4 crates + 93 `parity.json` rows | **DONE** (`34` gaps + `5` porthost moonshot specs) |
| **Wave 1** | Parallel (4×) | `S1` (`foreplay-sim` + `core/minigames.rs`), `S2` (`foreplay-ai`), `S3` (`foreplay-fps`), `S4` (`foreplay-porthost`) | 41 disjoint files across 5 crates, 0 merge conflicts | **DONE** (`c531d5253`, `beb9200c1`, `29728fbbc`, `ec6773ab7`) |
| **Phase 2** | Fresh Zero-Trust Audit | Independent `GAP_AUDITOR` over integrated diff (`origin/master..HEAD`) | 41 files cross-examined for P0/P1 cracks & cross-slice alignment | **DONE** (`6` findings `AUD-1..AUD-6` caught & closed in `23880fcf`) |
| **Phase 3** | Unified Verification + 150% Sweep | 20-shard GitHub Actions CI (`PR #1221`) + local Apple M5 `--release --locked` run | Full unit, integration, adversarial P0/P1, CLI e2e & `black_box` benches | **IN PROGRESS** |
| **Phase 4** | Standalone HTML Review & Delivery | `docs/amok/hyper-93-parts/review.html` + live 93-row parity matrix SVG/table | Populated strictly with verified post-run numbers | **PENDING VERIFICATION** |

## Critical Path Summary
- **Serial Spine ($S$):** Zero new spine needed — reused existing `MPL-2.0` `foreplay-ir::oracle_trace` (`OracleTrace`, `OracleFrame`, `diff_traces`, `SpecSheetHarness`) already landed on `master`.
- **Parallel Width ($P$):** 4 simultaneous crate slices integrated cleanly in one cherry-pick pass (`0` conflicts, `+16,445 / -1,682` lines).
