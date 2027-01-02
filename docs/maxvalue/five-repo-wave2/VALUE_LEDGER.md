# MaxValue Wave 2 Value Ledger — Five-Repo Live Wiring & Audio Leap

**Base:** `feat/five-repo-moonshot-amok` (`652cf3139`, PR `#1478`, **28 / 28** GitHub Actions CI green).
**Branch:** `feat/five-repo-wave2-live-wiring` (reusing single persistent worktree `foreplay-work/wt-five-repo-amok`).
**Threshold:** `EV >= 10` | **License:** `MPL-2.0`, zero `unsafe`, zero AGPL code copied, zero `AC02` assets.

| Rank | Gap | Route | Candidate | Impact | Unlock | Prob | Cost | EV | Owned Paths |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | G1 | `kintsugi+amok` | Wire `clip_audit` into live `bvh::parse` FK evaluator + Ajian `--download-bvh` & `--emit-audit-manifest` | 5 | 5 | 5 | 1 | **125** | `crates/foreplay-motion/src/clip_audit.rs`, `scripts/instinct/{fetch_ajian_motions,test_ajian_motions}.py` |
| 2 | G2 | `kintsugi+moonshot` | Wire `strap_tissue` into `PersonRecipe` / `SoftTissueProfile` / `ModalJiggle` / `soft_tissue_gpu` + `--release` `µs/step` bench | 5 | 4 | 5 | 1 | **100** | `crates/foreplay-people/src/{strap_tissue,soft_tissue_gpu}.rs` |
| 3 | G3 | `kintsugi+amok` | Wire `beauty_clay` into `persona_person_gpu`/`persona_lookdev_lab`, wire `coverage_mips` into `CrowdImpostorAtlas`, fix 4 deprecation warnings | 5 | 4 | 4 | 1 | **80** | `crates/foreplay-render/src/{beauty_clay,persona_person_gpu,crowd_impostor}.rs`, `examples/persona_lookdev_lab.rs` |
| 4 | G4 | `moonshot+amok` | Clean-room `foreplay_audio::modal_studio` (16-mode resonator, BPM/key/chord analyzer, ITU-R BS.1770-4 LUFS auto-master, atomic undo stack) | 5 | 4 | 4 | 1 | **80** | `crates/foreplay-audio/src/modal_studio.rs` |

## Zero-Touch Fleet Collision Radar
- `Moan` (dirty local tree with `symp-h3000`): untouched.
- PR `#1191` (`jiggle.rs`/`jiggle_gpu.rs`), `#1190`/`#1186` (`genny_squat`), `#1241` (`foreplay-flora`), `#1409` (`pixsoma`), `#1001`/`#1079` (`real-nature`), `#724` (`dogs`), `#16–#20`: untouched.
