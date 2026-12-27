# MEGAWAVE_PLAN — Instinct `flow_engine` v2 (1-Year Horizon Compressed)

## 1. `REALITY_ANCHOR`
- `origin/master` (`a6ccb5423`) already landed `#1100` (ice blade + fail-closed `rights.rs`), `#1102` (BVH auto-scale + flat `Ours::poses`), `#1105` (swim/marine/fins/bird/batray/face dynamics), `#1111` (wing flare/banking, asymmetric face tau, affect-preserving speech), `#1112` (`gait.rs` direct-register/spine wave/tail whip/double-eased `push`), and `#1115` (`export_species_flywheel.rs`).
- Missing on `master`: zero-alloc `Matcher::advance`, L2-resident `QuantizedSoaIndex`, `FPINST03` + FiLM `FlatMlp`, `FPPAE001` `DeepPhasePae`, and open-weight verification examples.
- Repetition radar: (1) manual `verify_*` runs outside `master`, (2) duplicated MLP stacks (`Instinct` vs `FlatMlp` vs `CrowdInstinctBank`), (3) per-frame `PoseVel` heap churn.

## 2. `HORIZON_24x7` (12-Month Peak)
1. **Single Weight Artery:** One `FPINST03` checkpoint distills directly to `CrowdInstinctBank` (`int8`) for 10,000-agent crowds, `FlatMlp` (`f32` `LANE=8`) for hero NPCs, and GPU `var<workgroup>` WGSL shaders.
2. **Sub-2 µs L2-Resident Motion Index:** Every `Database` builds a `Q16Block` SoA tree with exact pruning and zero string scans (`p99 < 6 µs` on Apple M5).
3. **Self-Verifying Factory:** One `verify_open_suite` command gates every Colab run (`FPINST03`, `FPFACE01`, `FPPAE001`, `FPINST02` isolation).
4. **Universal Rig Compilation:** Any skeleton (`human`, `quadruped`, `avian`, `marine`, custom) compiles its joint maps once at load — zero hardcoded 28-joint indices.

## 3. `TIME_COMPRESSION`
| Bucket | Slice | EV | Owner Files |
| --- | --- | --- | --- |
| **`NOW` (W12)** | `S1`: `flow_engine/` (10 net-new modules, zero `flow.rs` collision) + Kintsugi `G2`/`G8`/`G9` | `80.0` | `src/flow_engine/*`, `lib.rs` |
| **`NOW` (W12)** | `S2`: `database.rs` + `runtime.rs` Kintsugi `G3`/`G4`/`G5` (fallible `try_build`, zero-alloc `Matcher`, `sideways` flags, overflow-safe `build_index`) | `60.0` | `src/{database,runtime}.rs` |
| **`NOW` (W12)** | `S3`: Verification factory (`verify_open_weights`, `verify_deepphase_weights`, `verify_open_suite`) run live vs `/tmp/instinct-open-weights/` + `Q16` vs brute-force bench | `50.0` | `examples/verify_*.rs` |
| **`NEXT_WAVE`** | `M1`: `FPINST03 -> QuantizedMlp8` lossless-calibrated distillation into `CrowdInstinctBank` | `40.0` | `crowd_instinct.rs`, `flow_engine/flat_mlp.rs` |
| **`NEXT_WAVE`** | `G7`: Wire `CrowdInstinctBank::agent_body_output` + `step_vital_lane` return in living runtime (coordinate owner) | `32.0` | `living_runtime.rs` |
| **`TRUE_LONG_POLE`** | Whole-subject + whole-take Suite 5 Colab run + `tools/recordings/shake.py` (`#1050`) + `AIST++` SMPL→BVH + `ACCAD Male1` `+X` spine solver | `25.0` | Colab + `foreplay-rehearsal` |

## 4. `PREMORTEM` & `FLYWHEEL_MANDATE`
- **PM1 (Hard `E0761` collision with `#969` `src/flow.rs`):** Prevented by naming new module `src/flow_engine/` with zero edits to `src/flow.rs`.
- **PM2 (Silent stale FiLM `StyleCache`):** Prevented by making `FlatMlp::adapters` private with signature-bumping mutators + fail-before/pass-after test (`G2`).
- **PM3 (`clip >= 64` bitmask aliasing in `Database::build_index`):** Prevented by returning `Result`/explicit `build_index_checked` + fallback exactness note when `names.len() > 64` (never silently alias `clip % 64`!).
- **PM4 (Duplicate physics bloat):** Prevented by excluding `carve.rs`/`impulse.rs`/`social_terrain.rs`/`prosody.rs` from W12 until reconciled with `ski.rs`/`combat.rs`/`duo.rs`.
- **Flywheel Asset:** `verify_open_suite.rs` + `verify_open_weights.rs` + `verify_deepphase_weights.rs` live on `master`.
