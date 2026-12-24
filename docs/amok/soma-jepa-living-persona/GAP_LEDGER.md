# Wave 3 (`soma-jepa-living-persona-2036`) — Adversarial GAP_LEDGER

**Auditor:** Fresh zero-shared-history `GAP_AUDITOR` subagent on `origin/master..31fba5c1`
**Initial Verdict:** `5 P0 | 4 P1 | 4 P2`
**Final Post-Remediation Verdict:** **`0 P0 | 0 P1 | 0 P2`** (100% closed & re-verified `--release`)

| ID | Severity | Finding | Resolution | Status |
|---|---|---|---|---|
| **P0-1** | P0 | `benchmark_held_out_identities()` teacher-forced `&targets[i - 1]` + future `ctxs[i + 1]` into `FaceJepa` and used `\|\|` on `beats_linear_blend`. | Converted `FaceJepa` evaluation to strictly closed-loop `(jepa_cur, jepa_prev)` with zero ground-truth or future leakage; required `instinct_rms < linear_blend_rms` independently (`0.0702 < 0.0733`) and reported unlabeled closed-loop `jepa_rms` (`0.0760`) honestly. | **CLOSED** |
| **P0-2** | P0 | `face_instinct_bridge.rs` passed `0.015` (LR) into `FaceJepa::train_unlabeled_sequences(..., fps, ...)`, clamping to `1.0` FPS. | Passed real `fps` (`30.0`) into `train_unlabeled_sequences`. | **CLOSED** |
| **P0-3** | P0 | `foreplay-motion/src/lib.rs` and `foreplay-persona/src/lib.rs` lacked crate-root `#![forbid(unsafe_code)]`. | Verified zero `unsafe` across both crates and added `#![forbid(unsafe_code)]` to both crate roots. | **CLOSED** |
| **P0-4** | P0 | Staged `Cargo.lock` diff desynced `"foreplay-motion"` out of `foreplay-face-studio`. | Restored clean `Cargo.lock` matching `HEAD` (`+1` internal workspace dep only). | **CLOSED** |
| **P0-5** | P0 | Large finite `fps` / `t` could overflow debug integer arithmetic in `face_dynamics.rs` and `resting.rs`. | Clamped `fps` (`1.0..=1000.0`) and `t` (`0.0..=1.0e7`) and switched index bounds to `saturating_add`/`saturating_sub`. | **CLOSED** |
| **P1-1** | P1 | `scripts/persona/harvest_face_mocap.py` carried `GPL-3.0-only` header inside `MPL-2.0` `scripts/persona/`. | Relicensed clean-room pure-stdlib script header to `SPDX-License-Identifier: MPL-2.0`. | **CLOSED** |
| **P1-2** | P1 | `FaceStudioPanel` dropped `self.craft` when `use_instinct && !use_jepa` and left Soma `.craft` ComboBox enabled when `!use_instinct`. | Shared `apply_craft_fallback()` applied in non-JEPA branch; wrapped Soma `.craft` ComboBox in `ui.add_enabled_ui(self.use_instinct, ...)`. | **CLOSED** |
| **P1-3** | P1 | `NaN` in `mean_cm`/`positions`/`meant` could propagate in `face_anthropometry.rs` and `resting.rs`. | Added finite guards in `LandmarkRig::sample_positions`, `FluctuatingAsymmetry::apply_in_place`, and `sanitize_muscles` in `RestingFace::under`. | **CLOSED** |
| **P1-4** | P1 | Unbounded `--fps` / non-finite `duration_s` risk in `harvest_face_mocap.py`. | Added `_validate_fps()` (`0 < fps <= 1000`), `3.6M` WAV frame cap, and `math.isfinite(duration_s)` check in `convert_casme`. | **CLOSED** |
| **P2-1..4** | P2 | Stale `FaceMicroLife` doc in `persona_living_instinct.rs`; hardcoded `1.72` + `alive: Some(0.0)` double-tone in `persona_moonshot_proof.rs`; Flash Smile leaving `self.living` toggled on; non-JEPA craft missing `expressiveness`/`asymmetry_bias`. | Updated doc comment, switched to `MEAN_HEIGHT_CM * 0.01` & `alive: None` for pre-composited frames, added `flash_started_living` restore, and wired full `apply_craft_fallback`. | **CLOSED** |

### Visual-Inspection Fix Closed During Proof Review
- **Bilabial `m` over-compression (`face_dynamics.rs`):** Initial visual inspection of `moonshot_living_expressions.png` caught `lips_together = 0.96` (`mouthClose`) firing on top of `jaw_open = 0.0` (where `LipSeal` already seals at `0.00 mm`), sucking the lips inward. Re-balanced `viseme_bilabial()` (`jaw_open = 0.0`, `lip_press = 0.45`, `lips_together = 0.24`) and tightened `viseme_rounded_oo()` (`jaw_open = 0.16`, `funnel = 0.72`). Re-rendered and visually confirmed natural, full-vermilion closed `m` lips at `0.00 mm` gap across all 4 people.
