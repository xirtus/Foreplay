# Five-Repo Megawave Plan (`NOW` / `NEXT_WAVE` / `TRUE_LONG_POLE`)

## 1. Reality Anchor & Repetition Radar
- Base: `origin/master` (`f7e715e25`). Zero collision with open PRs `#1191` (`jiggle.rs`), `#1190`/`#1186` (`genny_squat`), `#1241` (`foreplay-flora`), `#1409` (`pixsoma`), `#1001`/`#1079` (`real-nature`), `#724` (`dogs`), `#16/#18/#19/#20`.
- Repeated toil eliminated:
  1. Manual visual hunting for foot skate / floor clip / bad gravity in imported motion clips -> `clip_audit.rs`.
  2. Alpha-tested foliage & hair cards darkening or vanishing at distance -> `coverage_mips.rs`.
  3. Shaders hiding bad geometry on headless CI -> `beauty_clay.rs` Beauty|Clay IoU gate.
  4. Hand-tuned spring stiffness instead of physical thorax-driven support regimes -> `strap_tissue.rs`.
  5. Manually auditing external motion catalogs for non-commercial assets -> `fetch_ajian_motions.py` (`AC02` blocklist + SHA-256 check).

## 2. 12-Month Peak (24/7 Fleet Horizon)
- **Instinct + Ajian**: 200+ MIT motion clips verified automatically by `clip_audit`, retargeted to Genny's 51-joint rig, feeding `FPACK02` distillation with timed conversational gestures.
- **Genny + NatuPy**: Regional unilateral strap dynamics wired directly onto `SoftTissueProfile` and GPU `ModeStatic`/`HangStatic` (0 VRAM growth) across Bare/Bra/Sports/Bikini regimes in `< 5 µs/step`.
- **Render + SeedThree**: Automatic coverage-preserving mips across every alpha-tested foliage, needle, lash, hair card, and 144-view impostor atlas.
- **Render + symplect3d**: Every CI visual proof renders paired `Beauty | Clay` sheets with automated silhouette IoU + symplectic `Yoshida4` long-horizon integrators.
- **Moan / Audio (Clean-Room AGPL Firewall)**: Agent-drivable CLI/MCP music studio with single-step undo, live plugin gain-reduction scopes, offline tempo/key/chord detection, and SHA-256 verified open plugin catalog.

## 3. Time Compression
| Tier | Item | Leverage Rationale |
| --- | --- | --- |
| **`NOW`** | S1 `clip_audit.rs` + `fetch_ajian_motions.py` | Unlocks objective motion QA + 200 MIT clips immediately |
| **`NOW`** | S2 `strap_tissue.rs` | Pure-Rust 200×+ faster unilateral strap tissue solver |
| **`NOW`** | S3 `coverage_mips.rs` | Fixes alpha-cut mip collapse for foliage, hair & impostors |
| **`NOW`** | S4 `beauty_clay.rs` | Symplectic `Yoshida4` + headless Beauty/Clay IoU verifier |
| **`NEXT_WAVE`** | Wire `coverage_mips` into `foreplay-flora` impostor baker & hair card cooker | After PR `#1241` merges |
| **`NEXT_WAVE`** | Feed `strap_tissue` garment regimes into `wardrobe`/Drape 2 & `flesh_gpu` | After PR `#1191` merges |
| **`NEXT_WAVE`** | Clean-room `Moan` atomic-undo MCP action bus + offline chord/tempo analyzer | Zero AGPL code from `synkopa` |
| **`TRUE_LONG_POLE`** | Real-human photogrammetry validation of soft-tissue strap parameters | Requires physical capture; today probe = `strap_tissue` vs analytic/FEM envelope |

## 4. Ashizukai Premortem & Mitigations
1. **AGPL contamination from `miskibin/synkopa`** -> Zero code copied; `HARVEST_LEDGER.json` locks `STUDY_ONLY_AGPL`.
2. **Non-commercial `AC02` asset leak from `Ajian-Motion`** -> `fetch_ajian_motions.py` hard-blocks `AC02`/character paths and unit tests verify rejection.
3. **Mac 16 GiB RAM / 38 GiB disk thrash** -> Single worktree `wt-five-repo-amok`; subagents write code only (no cargo); ONE locked targeted test sweep deleted immediately afterward; full 20-shard CI runs on GitHub Actions.
4. **PR merge collisions** -> All 4 modules are brand-new files (`clip_audit.rs`, `strap_tissue.rs`, `coverage_mips.rs`, `beauty_clay.rs`) plus minimal 1-line `pub mod` registrations in `lib.rs`.
5. **NaN / non-finite explosions in physics or barycentrics** -> Explicit finite guards, clamping, and adversarial unit tests in every slice.

## 5. Slice DAG (AMOK Parallel Blitz)
- **`S0` (Serial Spine):** Worktree, blueprint docs, `pub mod` registrations in `lib.rs`.
- **`S1` (Parallel):** `crates/foreplay-motion/src/clip_audit.rs`, `scripts/instinct/fetch_ajian_motions.py`, `scripts/instinct/test_ajian_motions.py`.
- **`S2` (Parallel):** `crates/foreplay-people/src/strap_tissue.rs`.
- **`S3` (Parallel):** `crates/foreplay-render/src/coverage_mips.rs`.
- **`S4` (Parallel):** `crates/foreplay-render/src/beauty_clay.rs`.
- **Gate:** Fresh zero-trust `GAP_AUDITOR` + Python `unittest` + single locked targeted `cargo test` + GitHub Actions PR CI + standalone HTML review.
