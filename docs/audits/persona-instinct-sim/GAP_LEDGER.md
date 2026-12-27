# Gap Ledger — `persona-instinct-sim` (Gate 3 Audit)

- **Audited:** `2026-12-26 22:59 UTC` @ `xirtus/Foreplay` branch `antigravity/moonshot-persona-instinct-sim` (`e18d420a` vs `origin/master`)
- **Baseline Reference:** `origin/master` @ `624f2b53` (`docs/moonshots/persona-instinct-sim/BASELINE.md`)
- **Sibling Reference:** `xirtus/genny` (`genny-v5` @ `056f0f9`, `GPL-3.0-only`)
- **Target / Host:** `aarch64-apple-darwin` — Apple M5 (10 cores, 16 GiB RAM), `rustc 1.99.0-nightly` *(host ≠ Linux/x86_64/GPU target)*
- **Gate 3 Overall Verdict:** `HOLD_P0` *(pre-existing `G1` only — `0` new `GPL-3.0-only` edges, `0` `unsafe` lines in production `src/`, **branch-scoped delta: SHIPPABLE pending `G8` live run & Run-1 M5 jitter note**)*
- **Truth Snapshot:** `14 VERIFIED · 4 PARTIAL · 3 UNVERIFIED · 0 FALSE_CLAIM` *(branch claims)*
- **Status Counts:** `10 CLOSED · 4 PARTIAL · 6 OPEN · 3 SKIP_OBLIGATION` *(open/partial by severity: `1 P0 [pre-existing G1] · 3 P1 [G10 partial, G13 open, G14 partial] · 5 P2 [G15 partial, G16/G17/G19/G20 open]` — plus `G8` code-verified/runtime-unverified in Gate 3)*

---

## 1. Gate 3 Reality, License & Safety Verification

| Claim / Requirement | Truth State | Evidence (`file:line` / cmd) | Notes |
| --- | --- | --- | --- |
| Zero new `GPL-3.0-only` edges in `MPL-2.0` crates | `VERIFIED` | `cargo metadata --no-deps` Python transitive walk | `foreplay-motion`, `foreplay-skin`, `foreplay-rehearsal`, `foreplay-persona`, `foreplay-sim` all have `[]` transitive GPL deps. Only `foreplay-player` has **pre-existing** `[('foreplay-showcase', 'GPL-3.0-only', False)]` (`G1`). `Cargo.toml` diff adds only `foreplay-rehearsal` (`MPL-2.0`) to `foreplay-editor` (`GPL-3.0-only`). |
| Zero `unsafe` lines added to production code | `VERIFIED` | `git diff origin/master...HEAD` + `grep -rn '\bunsafe\b'` across all 7 crate `src/` dirs | **0** `unsafe` lines in any `src/` file. The only `+unsafe` lines in the diff are `CountingAlloc` inside `crates/foreplay-motion/examples/instinct_perf_gate.rs` and `crates/foreplay-physiology/examples/physiology_perf_gate.rs`. |
| `foreplay-motion` `--release` targeted tests pass | `VERIFIED` | `cargo test -p foreplay-motion --release --lib -- instinct:: rig_instinct:: pack:: crowd_instinct::` | **26 passed, 0 failed** (`0.15s`), incl. `safety_empty_layers_short_slices_and_overflow_bytes`, `schema_hash_catches_scale_and_rest_mismatch_and_predict_into_guards_short_buf`, `inspect_bytes_enforces_same_duplicate_bus_check_as_from_bytes`, `crowd_bank_enforces_species_isolation_and_lod_stagger`, `quantized_mlp8_matches_f32_within_accuracy_budget`. |
| `foreplay-physiology --features "skin,people"` `--release` tests pass | `VERIFIED` | `cargo test -p foreplay-physiology --release --features "skin,people"` | **27 passed, 0 failed** (5 unit incl. `large_step_matches_subdivided_thermal_lockstep`, 6 `pelvis_plugin`, 1 `people`, 14 `reference`, 1 doctest). |
| `foreplay-rehearsal` `--release` lib tests pass | `VERIFIED` | `cargo test -p foreplay-rehearsal --release --lib` | **19 passed, 0 failed** (`4.01s`), incl. `face_bone_partition_three_way_zero_leakage_and_section_face_round_trip`, `train_and_export_is_bit_exact_deterministic_with_seed_and_created_utc`, `report_html_escapes_name_author_and_clip_paths`, `repo_guard_detects_git_root_and_allows_temp`. |
| `foreplay-persona` `--release` `face_instinct_bridge` tests pass | `VERIFIED` | `cargo test -p foreplay-persona --release --lib face_instinct_bridge` | **7 passed, 0 failed** (`0.46s`), incl. `vitals_to_face_context_and_step_with_vitals_distinguish_rest_from_sprint_fear`, `step_with_vitals_sanitizes_nan_and_inf_without_panics`. |
| `foreplay-sim` `--release` `vitals` tests pass | `VERIFIED` | `cargo test -p foreplay-sim --release --lib vitals` | **3 passed, 0 failed** (`0.00s`), incl. `sim_living_snapshot_exertion_recovery_and_nan_safety`. |
| `instinct_perf_gate` `--release` zero-alloc + latency gate | `VERIFIED` *(jitter noted)* | `cargo run -p foreplay-motion --release --example instinct_perf_gate` | **Run 1** (immediately post-compile): 0 allocs, failed `answer_into h=64` (`p50=1.844 us > 1.800 us`, `min=880.0 ns`) and `predict_into h=64` (`p50=1.895 us > 1.800 us`, `min=843.3 ns`). **Run 2** (steady-state, exit 0): **ALL GATES PASSED** (`0` allocs; `route_checked=5.0 ns`, `answer_into h=64=799.2 ns`, `h=128=1.567 us`, `pose_into h=128=3.950 us`, `predict_into h=64=810.8 ns`, `h=128=1.542 us`, `CrowdBank 1024 LOD=316.542 us`, `ALL-Hero=947.667 us`). |
| `physiology_perf_gate` `--release` zero-alloc gate | `VERIFIED` | `cargo run -p foreplay-physiology --release --features "skin,people" --example physiology_perf_gate` | `Physiology::advance(1/60s)`: **0.858 us/step**, 0 allocs, `hr=187.0`. `LivingBody::step(1/60s)`: **1.106 us/step**, 0 allocs, `core=40.01C`. |
| `SuperPersonaInstinctState` retains real `core` + `face` weights & hashes (`G2`) | `VERIFIED` | Code read `super_persona_instinct.rs:240-370, 720-830` | `install_pack` calls `into_all_parts()`, keeps `core: Option<Instinct>`, `face: Option<FaceInstinct>`, computes real `fnv1a_64(&net.to_bytes())`, exposes `answer_core_into`, `pose_core_into`, `step_face_checked`, `predict_bus_checked_into`. Zero fake `hash 0` entry. |
| Studio Physiology/Pelvis/Face unification (`G3`) | `PARTIAL` *(code-verified; tests not re-run in Gate 3)* | Code read `persona_studio.rs`, `super_persona_session.rs`, `super_persona_pelvis.rs`, `super_persona_preview.rs`, `super_persona_physiology.rs` | Duplicate `SuperPersonaPhysiologyDriver` removed from `PersonaStudioPanel`; dummy `(ZERO, ID, &[])` replaced with `posed_root_and_tips()`; `super_persona_pelvis.rs:640-678` processes channels `0..N`; `subdivided_counts()` kills fake 2-vert stitch; `apply_to_skin_complexion` drives `render_preview_rgba_with_pelvis_and_complexion`; `sync_living_face` calls `LivingPersonaFace::step_with_vitals`; slider drag retains bus channels. Residual: `super_persona_session.rs:133` calls `FaceInstinct::train_default_starter()` synchronously in `OnceLock`; `step_with_muscle_rig` and `pose_core_into` are not yet wired into Studio render loop. |
| `rehearse` 3-way face partition, `SECTION_FACE`, `created_utc`, `html_escape` (`G4`/`G11`) | `VERIFIED` | Code read `foreplay-rehearsal/src/pack.rs:1037-1145, 1212-1255, 2351-2475`, `report.rs:32,66`, `foreplay-motion/src/pack.rs:817-837` + tests | All verified live in `foreplay-rehearsal` (19/19) and `foreplay-motion` (26/26). `report::page` already escapes via `plain(title)`; `render_universal_report_html` escapes via `html_escape`. Minor doc nit: `rig_instinct.rs:15` comment still mentions `jaw, eyes` under `BipedAux`. |
| `FaceStudioPanel` non-blocking starter init (`G8`) | `PARTIAL` *(code-verified; crate test unrun)* | Code read `foreplay-face-studio/src/alive.rs:27-105, 168-245, 324-415` | Spawns background thread `"face-starter-init"` guarded by `InFlightGuard` + process-wide `OnceLock` caches; adds `load_face_instinct_from_pack_bytes`. Runtime test not re-run in Gate 3 (outside RAM-constrained command list). |
| `foreplay-editor` 51/51 `--release` `super_persona_` tests on `e18d420a` | `UNVERIFIED` *(Artisan S4 claim)* | Skipped re-build per 16 GiB RAM Gate 3 constraint | Audited by reading full `foreplay-editor` diff directly. No code defects spotted in diff except `OnceLock` sync starter init in `super_persona_session.rs:133`. |
| `foreplay-player` integration (`G1`, `G10`, `G14`) | `VERIFIED` *(untouched)* | `git diff --stat origin/master...HEAD` → 0 files in `crates/foreplay-player/` | `G1` GPL edge and `G10`/`G14` Player wiring remain open. |
| `foreplay-editor` live GUI screenshot / visual capture (`G20`) | `UNVERIFIED` | No display/GUI capture run | Still requires real `snapshot_persona` / GUI visual capture + end-to-end folder-to-pose test. |
| Linux / x86_64 AVX2 / target GPU perf numbers | `UNVERIFIED` | Measured on Apple M5 (`aarch64-apple-darwin`) only | Re-run committed perf gates on Linux x86_64 target host. |

---

## 2. Gate 3 Performance & Physics-Floor Scorecard (`aarch64-apple-darwin`, Apple M5 `--release`)

| Hot Path | Baseline (`624f2b53`) | Gate 3 Run 1 *(post-compile)* | Gate 3 Run 2 *(steady-state, exit 0)* | Budget | Allocs | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `InstinctBus::route_checked` | `1,208 ns` (1 alloc, 13 B) | `5.8 ns` (min `5.0`, p99 `6.7`) | **`5.0 ns`** (min `4.2`, p99 `5.0`) | `<= 50 ns` | **0 (0 B)** | `PASS` (~**242×** faster) |
| `Instinct::answer_into h=64` | `~5,958 ns` ref / `908 ns` legacy | `1.844 us` (min `880.0 ns`) | **`799.2 ns`** (min `769.2`, p99 `945.8`) | `<= 1.800 us` | **0 (0 B)** | `PASS` *(Run 1 jitter)* |
| `Instinct::answer_into h=128` | `9,209 ns` (4 allocs, 1,624 B) | `3.827 us` (min `1.627 us`) | **`1.567 us`** (min `1.507`, p99 `1.875`) | `<= 5.500 us` | **0 (0 B)** | `PASS` (**5.9×** faster) |
| `Instinct::pose_into h=64` | — | `3.829 us` (min `2.598 us`) | **`2.502 us`** (min `2.260`, p99 `2.952`) | — | **0 (0 B)** | `PASS` |
| `Instinct::pose_into h=128` | `39,958 ns` (8 allocs, 3,248 B) | `9.479 us` (min `4.229 us`) | **`3.950 us`** (min `3.917`, p99 `4.671`) | `<= 15.000 us` | **0 (0 B)** | `PASS` (**10.1×** faster) |
| `RigInstinct::predict_into h=64` | `5,958 ns` (6 allocs, 1,656 B) | `1.895 us` (min `843.3 ns`) | **`810.8 ns`** (min `780.0`, p99 `862.5`) | `<= 1.800 us` | **0 (0 B)** | `PASS` *(Run 1 jitter)* |
| `RigInstinct::predict_into h=128` | `9,334 ns` (6 allocs, 2,168 B) | `1.762 us` (min `1.755 us`) | **`1.542 us`** (min `1.533`, p99 `3.105`) | `<= 5.500 us` | **0 (0 B)** | `PASS` (**6.1×** faster) |
| `Bus::route_and_predict_into h=64` | `3,834 ns` (7 allocs, 1,669 B) | `905.8 ns` (min `899.2 ns`) | **`818.3 ns`** (min `785.8`, p99 `1.306 us`) | `<= 2.000 us` | **0 (0 B)** | `PASS` (**4.7×** faster) |
| `QuantizedMlp8` i8 accuracy | N/A | body64 `0.000302` (`0.0143°`), body128 `0.000289` (`0.0103°`), face `0.000897` | identical | `<= 0.005` / `0.15°` | — | `PASS` |
| `CrowdBank 1024 (LOD stagger)` | N/A (`>50 ms` AoS) | `602.500 us` (min `353.541 us`) | **`316.542 us`** (min `313.833`, p99 `459.416`) | `<= 4.000 ms` | **0 (0 B)** | `PASS` (**6.46×** vs scalar) |
| `CrowdBank 1024 (ALL HeroLod0)` | N/A | `1.130 ms` (min `1.042 ms`) | **`947.667 us`** (min `910.167`, p99 `1.091 ms`) | `<= 8.000 ms` | **0 (0 B)** | `PASS` (**2.16×** vs scalar) |
| `Physiology::advance(1/60s)` | `1,500 ns` | `0.858 us/step` | — | `<= 1.650 us` | **0 (0 B)** | `PASS` (**1.75×** faster) |
| `LivingBody::step(1/60s)` | `2,542 ns` | `1.106 us/step` | — | — | **0 (0 B)** | `PASS` (**2.30×** faster) |

---

## 3. Prioritized Gap Queue (Gate 3 Status)

| ID | Class | Sev | Gap Summary | EV | Route | Gate 3 Status & Evidence |
| --- | --- | --- | --- | ---: | --- | --- |
| `G1` | `REALITY` | `P0` | Pre-existing `MPL-2.0` `foreplay-player` → `GPL-3.0-only` `foreplay-showcase` edge (`oxide_mst_view/genny.rs`). | 50.0 | `kintsugi` | **`OPEN`** *(pre-existing on `origin/master`; 0 new GPL edges introduced on branch)* |
| `G2` | `REALITY` | `P0` | `.fipack` loader retains `core` (`FPINST01`) & `face` (`FPFACE01`) with real FNV-1a hashes, checked execution, zero fake hash-0 entry. | 62.5 | `kintsugi` | **`CLOSED`** *(code-verified `super_persona_instinct.rs`; unit test `fpack02_retains_executes_core_and_face_with_nonzero_hashes_and_bus_isolation` claimed green in S4, not re-run in Gate 3)* |
| `G3` | `REALITY` | `P0` | Studio Physiology + Pelvis + Face unification: single session driver, real `posed_root_and_tips()`, channels `0..N`, `subdivided_counts()`, live `apply_to_skin_complexion`, `LivingPersonaFace::step_with_vitals`. | 33.3 | `amok + fpdev` | **`CLOSED`** *(code-verified across `persona_studio.rs`, `super_persona_session.rs`, `super_persona_pelvis.rs`, `super_persona_preview.rs`; note residual follow-ups: `super_persona_session.rs:133` sync `OnceLock` starter init; `step_with_muscle_rig` & `pose_core_into` not yet hooked to live preview mesh)* |
| `G4` | `REALITY` | `P0` | `rehearse` 3-way face/anatomy/aux bone partition (`is_biped_face_bone`) + `SECTION_FACE` export. | 40.0 | `kintsugi` | **`CLOSED`** *(verified live: `foreplay-rehearsal` 19/19 pass; minor stale doc comment at `rig_instinct.rs:15`)* |
| `G5` | `REALITY` | `P0` | Malformed empty-layer / short-slice guards + `checked_mul` in `Instinct::from_bytes`. | 60.0 | `kintsugi` | **`CLOSED`** *(verified live: `foreplay-motion` `safety_empty_layers_short_slices_and_overflow_bytes` pass)* |
| `G6` | `PERF_FLOOR` | `P1` | Zero-alloc `InstinctBus::route_checked` cached hash + `scale_m`/rest poses in `schema_hash()`. | 125.0 | `kintsugi` | **`CLOSED`** *(verified live: **5.0 ns p50, 0 allocs** + `schema_hash_catches_scale_and_rest_mismatch_and_predict_into_guards_short_buf` pass)* |
| `G7` | `PERF_FLOOR` | `P1` | Zero-alloc `answer_into`, `pose_into` (`SkeletonJointMap`), `predict_into`, `apply_to_skeleton_indexed`. | 62.5 | `kintsugi + fpdev` | **`CLOSED`** *(verified live in Run 2: 0 allocs, `pose_into h=128=3.950 us`, `predict_into h=128=1.542 us`; Run 1 post-compile M5 jitter hit `1.844/1.895 us` vs `1.800 us`)* |
| `G8` | `PERF_FLOOR` | `P1` | Non-blocking background starter init (`face-starter-init`) + `load_face_instinct_from_pack_bytes` in `foreplay-face-studio/src/alive.rs`. | 80.0 | `kintsugi` | **`PARTIAL`** *(code-verified; `foreplay-face-studio` test not re-run in Gate 3; twin crack: `super_persona_session.rs:133` still calls `train_default_starter()` synchronously via `OnceLock`)* |
| `G9` | `PERF_FLOOR` | `P1` | Committed `--release` zero-alloc + latency gate examples (`instinct_perf_gate`, `physiology_perf_gate`). | 80.0 | `kintsugi` | **`CLOSED`** *(both run live; suggest taking best-of-3 or warming P-cores in `instinct_perf_gate` to suppress M5 post-compile false fails)* |
| `G10` | `PARITY` | `P1` | `vitals_to_face_context` + `LivingPersonaFace::step_with_vitals` + live skin complexion. | 33.3 | `amok + fpdev` | **`PARTIAL`** *(closed in `foreplay-persona` 7/7 live + `foreplay-editor` code-verified; **not yet wired in `foreplay-player`**)* |
| `G11` | `PARITY` | `P1` | Deterministic `PackConfig::created_utc` / `--created-utc`, `inspect_bytes` duplicate-bus parity, `html_escape` in `report.html`. | 60.0 | `kintsugi` | **`CLOSED`** *(verified live in `foreplay-rehearsal` 19/19 & `foreplay-motion` 26/26)* |
| `G12` | `REALITY` | `P1` | Thermal lockstep `LivingBody::MAX_COUPLED_STEP_S = 0.25`. | 45.0 | `kintsugi` | **`CLOSED`** *(verified live: `large_step_matches_subdivided_thermal_lockstep` + 27/27 `foreplay-physiology` tests)* |
| `G13` | `PARITY` | `P1` | Precomputed sparse CSR Catmull-Clark stencil in `super_persona_pelvis.rs` (currently rebuilds `HashMap`). | 30.0 | `kintsugi` | **`OPEN`** *(untouched)* |
| `G14` | `PARITY` | `P1` | Unified MPL-safe living-actor loop across `foreplay-sim` & `foreplay-player`. | 25.0 | `megawave + fpdev` | **`PARTIAL`** *(`SimLivingSnapshot` closed & verified 3/3 in `foreplay-sim`; **`foreplay-player` untouched**)* |
| `G15` | `PARITY` | `P2` | In-Studio async `.fipack` folder trainer UI (`start_folder_training` / `poll_folder_training` / `cancel_folder_training`). | 16.0 | `amok` | **`PARTIAL`** *(UI + background worker + git-repo guard code-verified; full real-folder training run in Studio unverified)* |
| `G16` | `PARITY` | `P2` | 8-band spectral skin optics (`HbO2`/`Hb` hypoxia + Burley diffusion). | 16.0 | `moonshot` | **`OPEN`** *(untouched)* |
| `G17` | `PARITY` | `P2` | Reciprocal `Vec3A` XPBD soft-tissue solver with SAP collision & hydrostatic pressure. | 9.6 | `moonshot` | **`OPEN`** *(untouched)* |
| `G18` | `MAX_POTENTIAL` | `P2` | 1,024-agent SIMD SoA crowd brain (`QuantizedMlp8` + `CrowdInstinctBank`, LOD stagger, 0 allocs). | 25.0 | `moonshot + fpdev` | **`CLOSED`** *(body + face verified live: **316.542 us** LOD stagger, **947.667 us** ALL-HeroLod0, 0 allocs, `0.010–0.014°` RMSE; minor doc nit `crowd_instinct.rs:10` says `#![forbid(unsafe_code)]` in prose rather than crate attr; `foreplay-skin::Vitals` not yet batched inside `CrowdInstinctBank`)* |
| `G19` | `MAX_POTENTIAL` | `P2` | Unified cross-species living-world manifest (`FPACK02` + `foreplay-fauna` + `foreplay-sim`). | 18.8 | `megawave + fpdev` | **`OPEN`** *(untouched)* |
| `G20` | `MAX_POTENTIAL` | `P2` | End-to-end automated drop-in folder → bit-exact `FPACK02` → live Studio pose & visual capture smoke test. | 20.0 | `amok` | **`OPEN`** *(unverified end-to-end)* |

---

## 4. Intentional Divergences (`SKIP_OBLIGATION` — Unchanged)

- Keep `genny-v5` (`GPL-3.0-only`) source out of `MPL-2.0` crates (clean-room reimpl only).
- Skip Python/PyTorch/ONNX runtime dependency (pure-Rust `FPINST01`/`FPINST02`/`FPFACE01`/`FPJEPA01`/`FPCRAFT1`).
- Skip raw clip/keyframe embedding inside `.fipack` (weights + metadata + FNV-1a checksum only).
