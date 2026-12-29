# Hyper Wave 4 AMOK — Zero-Trust GAP Ledger (`#1059`)

- **Base Commit:** `45690060d` (`origin/master`)
- **Total Findings Tracked:** **40** (`34` Phase 0 gaps + `6` Fresh Post-Integration Audit findings) — **40/40 CLOSED in code**, awaiting final CI & release-bench sign-off.
- **License / Safety Invariants:** Zero `Cargo.toml` edits, zero `unsafe`, zero `HashMap`/`HashSet`, zero edits to `docs/ports/hyper-gamedev-suite/parity.json`, strict `MPL-2.0` / `GPL-3.0-only` separation.

## A. `foreplay-sim` + `foreplay-core/src/minigames.rs` (`S1`, `W4-SIM-G1..G12`)

| ID | Sev | Location | Root Cause | Kintsugi Fix | Status |
|---|---|---|---|---|---|
| `W4-SIM-G1` | P0 | `world_env.rs:368,375,447-454,864` | `AdvanceGameSeconds(u64::MAX)` integer overflow, `0..days_crossed` OOM loop, infinite loop on `AlarmSchedule::Recurring` at `u64::MAX`, `min_h + 1` overflow | O(1) `u128` modular calendar rollover + capped events, `saturating_add`, O(1) recurring-alarm jump & terminate at `u64::MAX` | CLOSED |
| `W4-SIM-G2` | P0 | `world_interaction.rs:152-160` | Infinite CPU hang in `while` `wrap_angle_rad` on large finite `f32` (`1.5e8`, ULP > TAU) | O(1) `(angle + PI).rem_euclid(TAU) - PI` in `finite_math::wrap_angle_rad_o1` | CLOSED |
| `W4-SIM-G3` | P0 | `world_interaction.rs:1036,1253,1272-1288,1573-1596` | `NaN`/`+Inf` speed, `dt`, and mount pose poison mover/follower/dismount positions | Strict finite positive `speed`/`dt` guards + sanitized mount transforms | CLOSED |
| `W4-SIM-G4` | P0 | `progression.rs:417-474,841-851,991-1031` | `NaN`/negative cost bypass (free resource grant), duplicate-cost partial-mutation non-atomicity, pre-payload cooldown/cue mutation | Reject non-finite/negative pool & cost amounts, aggregate duplicate costs by ID, pre-validate payloads atomically before committing | CLOSED |
| `W4-SIM-G5` | P0 | `security.rs:509,1102-1189`, `minigames.rs` | `NaN` lockpick params freeze/break tension & durability; `+Inf` alarm radius | Reject/sanitize non-finite `f32` across `LockState`, `SecurityCmd`, and `LockpickMinigame` | CLOSED |
| `W4-SIM-G6` | P0 | `npc_society.rs:517-548,753,838-845,1625-1631,2409,2637` | `NaN` permanent `SuspicionMeter` poison, `normalize3([NaN])`, `+Inf` day jump, `CompanionController::step_tick(+Inf)` `NaN` pos | Finite clamps across `StealthProfile`, `SuspicionMeter`, `normalize3`, `SocietyWorldEnv`, and `dt` gate before `step_kinematic` | CLOSED |
| `W4-SIM-G7` | P1 | `progression.rs:2612-2615` | `CharacterPreviewState::set_zoom` panics on `NaN`/inverted `min_zoom`/`max_zoom` | Validate positive finite zoom bounds before clamping | CLOSED |
| `W4-SIM-G8` | P1 | `exploration_media.rs:1340-1407` | `NaN` `dialogue_duck_scale` poisons intensity; `CodexJournal`/`InspectionSession`/`read_nodes` missing from registration & digest | Finite guard on ducking; register `CodexJournal`; hash `CodexJournal`, `InspectionSession`, and `VnSceneState::read_nodes` | CLOSED |
| `W4-SIM-G9` | P1 | `world_env.rs:587,826,1218-1235` | `WeatherModifiers::lerp(NaN)` & non-finite `base_temp_c` poison `CausalEnvResource` | Finite-guarded `lerp` + sanitized `base_temp_c` and `CausalEnvResource` sync | CLOSED |
| `W4-SIM-G10` | P1 | `progression.rs:1286,1623` | Unsorted Bevy ECS query emits ability/unlock events in archetype order | Deterministic `StableSimId` sorting before pushing outcomes/events | CLOSED |
| `W4-SIM-G11` | P1 | `multiplayer_ops.rs:576,1492-1525,2610-2847` | Negative radius squares positive; unbounded `EmoteEventQueue`; `WaveDirector` exponent wrap & `+ 1` overflow | Non-negative finite radius checks; bounded per-tick `EmoteEventQueue`; safe clamped exponent + `saturating_add(1)` | CLOSED |
| `W4-SIM-G12` | P1 | `lib.rs:384-405`, `tests/` | Incomplete `SimWorld::advanced_digest`; 0 `SpecSheetHarness` coverage for Sheets 13–19 | Complete `advanced_digest` + `tests/hyper_spec_wave3_4_oracle.rs` (7 sheets, P0/P1 regressions, `black_box` bench) | CLOSED |

## B. `foreplay-ai` (`S2`, `W4-AI-G1..G9`)

| ID | Sev | Location | Root Cause | Kintsugi Fix | Status |
|---|---|---|---|---|---|
| `W4-AI-G1` | P0 | `utility.rs:28-188,212-220` | Non-transitive epsilon comparator in `sort_by` panics Rust 1.81+ `driftsort`; `NaN`/`+Inf` curve/weight/hysteresis leaks | Quantized exact total-order `sort_by` + finite sanitization across curves, weights, bonuses, and switch threshold | CLOSED |
| `W4-AI-G2` | P0 | `blackboard.rs:94-100,171` | `define_float_knob` panics on inverted/`NaN` bounds; `set_float`/`set_vec3` accept `NaN`/`±Inf` | Non-panicking safe-clamp bounds + finite-only setters + `Blackboard::state_digest` | CLOSED |
| `W4-AI-G3` | P0 | `perception.rs:195-369` | `NaN` bypasses Sight range/FOV, grants full Hearing, leaks into `MemoryBank` confidence, wipes all memory on `decay_tick` | Finite-guarded Sight/Hearing/Damage/MemoryBank + `state_digest` | CLOSED |
| `W4-AI-G4` | P0 | `companion.rs:170,658-922` | `step_kinematic(+Inf)` computes `Vec3::ZERO * Inf = NaN`; `ProtectiveCircle` `0*Inf`; `NaN` catchup/accel leaks | `safe_dt` + finite sanitization across kinematics, formation, and leader inputs + `state_digest` | CLOSED |
| `W4-AI-G5` | P0 | `statetree_smartobjects.rs:42-2385` | Raw `Quat::normalize()` panics; `NaN` distance bypass; expired leases & disabled obj/slot ignored; `ZoneLane` panics on `NaN` | `sanitize_quat`, finite distance guard, strict lease expiry & `obj.enabled && slot.enabled` enforcement, safe `ZoneLane` sampling + `state_digest` | CLOSED |
| `W4-AI-G6` | P0 | `living_routines.rs:174-1275` | Viral 100% `NaN` meme diffusion (`roll >= NaN` is false) hijacking `dominant_meme()`; `WorldClock::advance(+Inf)` overflow; `NaN` utility selection | Finite clamp on `MemeToken`/`SocialEdge`, finite diffusion gate, bounded `WorldClock`, finite `reserve_best`/`Arbiter` + `state_digest` | CLOSED |
| `W4-AI-G7` | P1 | `encounter_director.rs:306-638` | `request_token` early-returns existing role bypassing `Relax` caps & cooldowns; `elapsed_secs` overflow; `-1e6` sentinel | Enforce `effective_caps()` & cooldown on role refresh, bounded `elapsed_secs`, `Option<f32>` `last_callout_secs` + `state_digest` | CLOSED |
| `W4-AI-G8` | P1 | `lib.rs:210-253`, `goap.rs`, `htn.rs` | `AiAgentComponent` `+Inf` `forward` normalize & stale `primary_threat_pos`; `goap`/`htn` `NaN`/`+Inf` cost leaks | Safe normalize, clear stale `primary_threat_pos`, finite non-negative GOAP/HTN costs | CLOSED |
| `W4-AI-G9` | P1 | `crates/foreplay-ai/tests/` | Missing `state_digest()` methods & zero `SpecSheetHarness` oracle suites | Canonical `state_digest()` on all stateful AI controllers + net-new `tests/wave4_ai_spec_oracle.rs` (7 sheets + regressions + bench) | CLOSED |

## C. `foreplay-fps` (`S3`, `W4-FPS-G1..G8`)

| ID | Sev | Location | Root Cause | Kintsugi Fix | Status |
|---|---|---|---|---|---|
| `W4-FPS-G1` | P0 | `wingsuit_aerial.rs:193-1304` | `while` `wrap_angle_rad` hangs forever on `±Inf`/`>= 1e9`; `.clamp` panics; `/ (max_speed - 8.0)` div0; `f32::MAX` `Inf.sin()=NaN` | O(1) `rem_euclid` angle wrap, `safe_clamp_f32`, safe denominator, sanitized wind/stick/`dt`, canonical `Fnv1a64` | CLOSED |
| `W4-FPS-G2` | P0 | `locomotion.rs:55-558` | `attach_ladder` clamps before `max_height.max(0.5)` panic; `dt=NaN` bypass; `TraversalProbe::classify(NaN) -> Mantle` | Pre-sanitize `max_height`, finite `dt`/probe/normal/climb/knob guards + `state_digest` | CLOSED |
| `W4-FPS-G3` | P0 | `weapon.rs:197-561` | `.clamp` panics on optic/recoil bounds; explicit-Euler sway/recoil springs explode to `±Inf`/`NaN` at `dt=0.1, k=400, c=2` | Safe clamps, bounded `recoil_angles_deg.x`, unconditionally stable implicit-Euler spring integrator + `state_digest` | CLOSED |
| `W4-FPS-G4` | P0 | `fp_parkour.rs:606-1655` | `dt=NaN` leaks through `.clamp`; inverted speed panics; `/ max_flow_speed_mps` div0; landing-bob spring divergence | Finite `dt`/speed/ground/flow guards, implicit-Euler landing-bob spring, canonical `state_digest` | CLOSED |
| `W4-FPS-G5` | P0 | `first_person_scene.rs:167-447` | Raw `Quat::normalize()` panics; `NaN`/`Inf` FOV/aspect/planes/alpha/`fp_depth_range` poison all 8 matrices | `sanitize_quat` + finite camera/depth-range sanitization + `state_digest` | CLOSED |
| `W4-FPS-G6` | P0 | `heroic_combat.rs:317-1560` | `MeteorImpact::evaluate_aoe(NaN)` kills target; `dt=+Inf` beam/meteor poison; `SupersonicScreenFx` `-0.0 * Inf = NaN` | Strict finite distance/`dt`/shockwave guards across beam, meteor, and screen FX + `state_digest` | CLOSED |
| `W4-FPS-G7` | P1 | `attachments.rs:497-857` | `unequip` fails to cascade unmet `required_tags`; `compile_stats` leaks `NaN`/`±Inf`; `total_items()` `u32` overflow; incomplete `state_hash` | Fixed-point `unequip` `required_tags`+slot cascade, sanitized `compile_stats`, `saturating_add`, full-stat canonical `state_digest` | CLOSED |
| `W4-FPS-G8` | P1 | `crates/foreplay-fps/tests/` | Missing `state_digest()` methods & zero Wave 4 `SpecSheetHarness` suites | Canonical `state_digest()` across all 7 controllers + net-new `tests/wave4_fps_spec_oracle.rs` (7 sheets + regressions + bench) | CLOSED |

## D. `foreplay-porthost` Closed-Loop Machine & Registry (`S4`, `W4-PH-G1..G5`)

| ID | Sev | Location | Root Cause | Kintsugi / Moonshot Fix | Status |
|---|---|---|---|---|---|
| `W4-PH-G1` | P1 | `hyper_oracle_repair.rs` | `hyper_batch_oracle` discarded structured per-key time series after first mismatch string | Full `extract_divergence_series` across scalars, counters, tags, events, missing/extra keys, and digests | CLOSED |
| `W4-PH-G2` | P1 | `hyper_oracle_repair.rs` | No root-cause classification of UE 5.8 vs Rust trace drift | Deterministic 12-variant `DivergenceClass` classifier (`ScaleMismatch`, `OffsetBias`, `AffineMismatch`, `ClampSaturation`, `TickShift`, `EventReorder`, `MissingKey`/`ExtraKey`, `CounterDelta`, `TagMismatch`, `DigestOnly`, `Unclassified`) | CLOSED |
| `W4-PH-G3` | P1 | `hyper_oracle_repair.rs` | No closed-loop repair synthesizer or parameter auto-tuner | Synthesized `RepairPatch`, pure `apply_trace_repair`, `diff_traces`-verified `RepairVerificationReceipt`, and central-difference Levenberg-Marquardt `auto_repair_harness_params` | CLOSED |
| `W4-PH-G4` | P1 | `hyper_93_registry.rs`, `hyper_batch_oracle.rs` | Only 5/93 rows matched `normalize_sheet_key`; composite/Wave 3–4 sheets fell into `unmatched_passed_candidates` | Complete static read-only `HYPER_93_PARITY_REGISTRY` covering all 93 `parity.json` rows (incl. `#54 PowerManagment`, 13 Track H schema-only rows) + `build_parity_93_audit_matrix` | CLOSED |
| `W4-PH-G5` | P1 | `bin/hyper_oracle_diff.rs` | CLI lacked diagnosis, repair-verification, and 93-row matrix modes | Added `--diagnose`, `--verify-repair` (keeping exit `1` on raw divergence), and standalone `--parity-matrix` with strict symlink-safe refusal on writing `parity.json` | CLOSED |

## E. Fresh Zero-Trust Post-Integration Audit Findings (`AUD-1..AUD-6`)

| ID | Sev | Location | Trigger Found by Independent Auditor | Exact Fix (`23880fcf`) | Status |
|---|---|---|---|---|---|
| `AUD-1` | P0 | `hyper_93_registry.rs` | 12/21 Wave 4 emitted `sheet_id`s returned `[]` from `resolve_sheet_to_row_ids` + Row 41 missed `sheet_13_lock_system` | Added all 12 Wave 4 aliases + Row 41 mapping + cross-slice test asserting all 21 Wave 4 (28 Wave 1–4) `sheet_id`s resolve non-empty | CLOSED |
| `AUD-2` | P0 | `hyper_oracle_repair.rs:1939-2277` | `extract_residuals` truncated frame counts via `.min()`, causing OOB panic or false `converged=true` on truncated/empty trial traces in LM | Reject `expected.frames.len() != actual.frames.len()` in `extract_residuals` and require `cand_res.len() == m && cand_loss.is_finite()` + regression test | CLOSED |
| `AUD-3` | P1 | `wingsuit_aerial.rs:282-291` | Wrapping `px/py/pz/t` mod `TAU` before non-integer frequency multipliers (`0.7, 0.6, 1.1, 1.3, 0.5, 0.8`) caused `1.618×` gust jump at `±PI` | Multiply frequencies in `f64` first and wrap only final trig arguments modulo `TAU` (C-infinity smooth) | CLOSED |
| `AUD-4` | P1 | `hyper_batch_oracle.rs:1070-1099` | `if !matched` skipped Pass 4 when Pass 3 matched Row 16, falsely marking co-passing `sheet_fps_attachments` unmatched | Consume all matching candidates across all 4 passes + multi-alias regression test | CLOSED |
| `AUD-5` | P1 | `hyper_oracle_repair.rs:707,807,997-1017,1391,1588,1605` | `u64 as i64` wrap to `i64::MIN` panicked `-lag_frames`; extreme `ShiftTraceTicks` overflowed `i64`; `sum_xx=+inf` yielded false `ScaleMismatch(0.0)`; `detect_pure_tick_header_offset` missed `non_finite_fields`/`metadata_mismatches` | `i128` tick-delta & shift math (rejecting `i64::MIN`), `non_finite_fields`/`metadata_mismatches` guards, `sum_xx.is_finite()`/`sxx.is_finite()` + regression tests | CLOSED |
| `AUD-6` | P2 | `hyper_spec_wave3_4_oracle.rs:2549-2552` | Unconditional `ticks_per_sec >= 50_000.0` assertion could flake in unoptimized debug builds | Gated behind `#[cfg(not(debug_assertions))]` matching AI & FPS oracle suites | CLOSED |
