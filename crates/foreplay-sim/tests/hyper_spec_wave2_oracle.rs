// SPDX-License-Identifier: MPL-2.0
//! Headless Wave 2 `HYPER_SPEC.md` Oracle Conformance & `OracleTrace` Suite (Sheets 7–10).
//!
//! Covers:
//! - **Sheet 7 (`CombatSystem`, G7/G8):** attack windows, burst fire consumption, zero-duration
//!   window non-wedging, reload transfer, throwable charge/cancel/release, non-finite safety,
//!   and deterministic `OracleTrace` replay.
//! - **Sheet 8 (`DefenseSystem`, G9/G10):** unblocked/blocked/perfect-parry/guard-break,
//!   anti-parry-refresh, stagger blocks parry/block, 0-stamina parry drops guard, `NaN`/`±INF`
//!   incoming hit safety, and deterministic `OracleTrace` replay.
//! - **Sheet 9 (`AttachmentSystem`, G11/G12):** 7 slots canonical order-independence,
//!   incompatibility & bidirectional conflict rejection, non-finite & negative multiplier
//!   sanitization, `recoil_mul`/`spread_mul` application via `EffectiveWeaponStats`, and
//!   deterministic `OracleTrace` replay.
//! - **Sheet 10 (`NarrativeOrchestrator`, G13/G14):** prerequisite gates, timed choice countdown
//!   & gated timeout fallback, atomic rollback (`state_digest()` & `events()` invariant) on
//!   `UnknownBeat` across `start_episode`/`advance_beat`/`select_choice`, ECS `Resource`
//!   insertion, strict `visit_branches` ordering, and deterministic `OracleTrace` replay.
//! - **Combined Wave 2 Throughput Bench:** 10,000 ticks across all 4 systems with
//!   `std::hint::black_box`, verifying `>= 100_000 ticks/s`.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use bevy_ecs::prelude::{Schedule, World};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTolerance, OracleTrace, SpecSheetHarness, diff_traces,
    verify_sheet_determinism_and_finiteness,
};
use foreplay_sim::{
    AttackPhase, AttackWindow, AttachmentError, AttachmentLoadout, AttachmentSlot,
    AttachmentStatDelta, AttachmentVisualOverride, BeatChoice, BeatDef, BeatId, ChoiceId,
    CombatAttributes, CombatError, DEFAULT_BURST_ROUNDS, DEFAULT_SIM_HZ, DefenseAttributes,
    DefenseOutcome, DefenseState, DialogueId, EffectiveWeaponStats, EpisodeDef, EpisodeId,
    FireMode, FlagId, GestureId, MAX_COMBAT_FINITE, MeleeAttackKind, NarrativeEffect,
    NarrativeError, NarrativeGate, NarrativeOrchestrator, QuestId, SimHasher, SimRng, SpeakerId,
    ThrowableState, TimedChoiceWindow, VisitBranch, WeaponAttachmentSpec, WeaponCombatState,
    WeaponSpec, resolve_attack_hit, resolve_incoming_hit, step_narrative_orchestrators,
};

// ============================================================================
// Sheet 7 — CombatSystem (G7 P0 + G8 P1)
// ============================================================================

struct Sheet7CombatHarness;

impl SpecSheetHarness for Sheet7CombatHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_7_combat_system"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut rng = SimRng::new(seed);

        let rifle = WeaponSpec::ranged(
            700,
            FireMode::Single,
            CombatAttributes {
                base_damage: 32.0,
                armor: 0.0,
                armor_penetration: 15.0,
                crit_chance: 0.25,
                crit_multiplier: 1.75,
                stun_damage: 10.0,
                time_between_attacks_ticks: 6,
                stamina_cost: 4.0,
            },
            7,
            10,
        );
        let mut combat = WeaponCombatState::for_weapon(&rifle, 14);
        let def_attrs = DefenseAttributes::default();
        let mut defender = DefenseState::new(100.0, def_attrs.max_poise);
        let mut stamina = 100.0_f64;

        for tick in 1_u64..=48 {
            let mut events = Vec::new();
            let mut last_final_dmg = 0.0_f64;

            if tick == 1 {
                assert_eq!(combat.toggle_fire_mode(&rifle), Ok(FireMode::Burst));
                events.push("mode:burst".to_string());
            }

            if matches!(tick, 2 | 9 | 16) {
                match combat.try_start_attack(&rifle, &mut stamina) {
                    Ok(_) => {
                        let hit = resolve_attack_hit(
                            &rifle.attributes,
                            55.0,
                            &mut defender,
                            &def_attrs,
                            tick,
                            rng.next_f64(),
                        );
                        last_final_dmg = hit.final_damage;
                        events.push(if hit.is_crit {
                            "shot:crit".to_string()
                        } else {
                            "shot:hit".to_string()
                        });
                    }
                    Err(e) => events.push(format!("shot:err:{e:?}")),
                }
            }

            if tick == 22 {
                assert!(combat.try_reload(&rifle).is_ok());
                events.push("reload:start".to_string());
            }

            if tick == 34 {
                assert!(combat.begin_throw_charge(8).is_ok());
                events.push("throw:charge".to_string());
            } else if tick == 38 {
                let ratio = combat.release_throw().expect("throw release");
                events.push(format!("throw:release:{ratio:.2}"));
            }

            combat.step_tick(&rifle);

            let phase_tag = match combat.current_phase(&rifle) {
                AttackPhase::Idle => "phase:idle",
                AttackPhase::Windup => "phase:windup",
                AttackPhase::Active => "phase:active",
                AttackPhase::Recovery => "phase:recovery",
            };
            let mut frame = OracleFrame::new(tick, combat.state_digest())
                .with_scalar("stamina", stamina)
                .with_scalar("last_final_damage", last_final_dmg)
                .with_counter("ammo_in_mag", i64::from(combat.ammo_in_mag))
                .with_counter("reserve_ammo", i64::from(combat.reserve_ammo))
                .with_counter("combo_index", i64::from(combat.combo_index))
                .with_tag(phase_tag);
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }

        trace
    }
}

#[test]
fn sheet7_combat_g7_non_finite_sanitization_and_stamina_guard() {
    let def_attrs = DefenseAttributes::default();
    let mut defender = DefenseState::new(100.0, def_attrs.max_poise);

    // 1. +INF defender armor must NEVER yield INF/(INF+100) = NaN; yields 100% reduction (0.0 dmg).
    let normal_attacker = CombatAttributes {
        base_damage: 80.0,
        armor_penetration: 20.0,
        crit_chance: 0.5,
        crit_multiplier: 2.0,
        stun_damage: 15.0,
        stamina_cost: 10.0,
        ..CombatAttributes::default()
    };
    let hit_inf_armor = resolve_attack_hit(
        &normal_attacker,
        f64::INFINITY,
        &mut defender,
        &def_attrs,
        10,
        0.1,
    );
    assert!(hit_inf_armor.raw_damage.is_finite() && hit_inf_armor.raw_damage >= 0.0);
    assert!(hit_inf_armor.mitigated_damage.is_finite() && hit_inf_armor.mitigated_damage == 0.0);
    assert!(hit_inf_armor.final_damage.is_finite() && hit_inf_armor.final_damage == 0.0);

    // 2. NaN / -INF armor clamps to 0.0 armor (0% reduction).
    for bad_armor in [f64::NAN, f64::NEG_INFINITY, -50.0] {
        let hit = resolve_attack_hit(
            &normal_attacker,
            bad_armor,
            &mut defender,
            &def_attrs,
            11,
            0.9,
        );
        assert!(hit.mitigated_damage.is_finite());
        assert!((hit.mitigated_damage - 80.0).abs() < 1e-9);
        assert!((hit.final_damage - 80.0).abs() < 1e-9);
    }

    // 3. Poisoned attacker fields (NaN / +INF / -INF) produce strictly finite >= 0.0 outputs.
    for poisoned in [
        CombatAttributes {
            base_damage: f64::NAN,
            armor: f64::NAN,
            armor_penetration: f64::NAN,
            crit_chance: f64::NAN,
            crit_multiplier: f64::NAN,
            stun_damage: f64::NAN,
            time_between_attacks_ticks: 10,
            stamina_cost: f64::NAN,
        },
        CombatAttributes {
            base_damage: f64::INFINITY,
            armor: f64::INFINITY,
            armor_penetration: f64::INFINITY,
            crit_chance: f64::INFINITY,
            crit_multiplier: f64::INFINITY,
            stun_damage: f64::INFINITY,
            time_between_attacks_ticks: 10,
            stamina_cost: f64::INFINITY,
        },
        CombatAttributes {
            base_damage: f64::NEG_INFINITY,
            armor: f64::NEG_INFINITY,
            armor_penetration: f64::NEG_INFINITY,
            crit_chance: f64::NEG_INFINITY,
            crit_multiplier: f64::NEG_INFINITY,
            stun_damage: f64::NEG_INFINITY,
            time_between_attacks_ticks: 10,
            stamina_cost: f64::NEG_INFINITY,
        },
    ] {
        for roll in [0.0, 0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let out = resolve_attack_hit(
                &poisoned,
                f64::INFINITY,
                &mut defender,
                &def_attrs,
                20,
                roll,
            );
            assert!(out.raw_damage.is_finite() && out.raw_damage >= 0.0);
            assert!(out.mitigated_damage.is_finite() && out.mitigated_damage >= 0.0);
            assert!(out.final_damage.is_finite() && out.final_damage >= 0.0);
            assert!(out.stun_damage.is_finite() && out.stun_damage >= 0.0);
            assert!(out.stamina_spent.is_finite() && out.stamina_spent >= 0.0);

            let out_zero_armor =
                resolve_attack_hit(&poisoned, 0.0, &mut defender, &def_attrs, 21, roll);
            assert!(out_zero_armor.raw_damage.is_finite() && out_zero_armor.raw_damage >= 0.0);
            assert!(
                out_zero_armor.mitigated_damage.is_finite()
                    && out_zero_armor.mitigated_damage >= 0.0
            );
            assert!(out_zero_armor.final_damage.is_finite() && out_zero_armor.final_damage >= 0.0);
            assert!(out_zero_armor.final_damage <= MAX_COMBAT_FINITE);
        }
    }

    // 4. try_start_attack rejects non-finite attacker_stamina (NaN, -INF, +INF) without mutating state.
    let sword = WeaponSpec::melee(1, MeleeAttackKind::Light, CombatAttributes::default());
    let mut combat = WeaponCombatState::for_weapon(&sword, 0);
    let digest_before = combat.state_digest();
    for bad_stamina in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        let mut s = bad_stamina;
        let res = combat.try_start_attack(&sword, &mut s);
        assert!(
            matches!(res, Err(CombatError::InsufficientStamina { .. })),
            "expected InsufficientStamina for {bad_stamina}, got {res:?}"
        );
        assert_eq!(combat.state_digest(), digest_before);
    }
}

#[test]
fn sheet7_combat_g8_burst_zero_window_throwable_and_oracle_trace() {
    // 1. Burst mode consumes DEFAULT_BURST_ROUNDS (3), clamped to remaining ammo_in_mag.
    assert_eq!(DEFAULT_BURST_ROUNDS, 3);
    let mut rifle = WeaponSpec::ranged(
        701,
        FireMode::Single,
        CombatAttributes {
            time_between_attacks_ticks: 0,
            stamina_cost: 1.0,
            ..CombatAttributes::default()
        },
        5,
        10,
    );
    rifle.attack_window = AttackWindow {
        windup_ticks: 0,
        active_ticks: 0,
        recovery_ticks: 0,
    };
    let mut state = WeaponCombatState::for_weapon(&rifle, 10);
    assert_eq!(state.toggle_fire_mode(&rifle), Ok(FireMode::Burst));
    let mut stamina = 50.0;

    // Zero-duration AttackWindow MUST NOT wedge AttackInProgress across consecutive attacks!
    state
        .try_start_attack(&rifle, &mut stamina)
        .expect("burst 1 consumes 3");
    assert_eq!(state.ammo_in_mag, 2);
    assert_eq!(state.attack_elapsed_ticks, None);
    assert_eq!(state.current_phase(&rifle), AttackPhase::Idle);

    // Immediate second burst consumes remaining 2 rounds cleanly without AttackInProgress.
    state
        .try_start_attack(&rifle, &mut stamina)
        .expect("burst 2 consumes remaining 2");
    assert_eq!(state.ammo_in_mag, 0);
    assert_eq!(
        state.try_start_attack(&rifle, &mut stamina),
        Err(CombatError::OutOfAmmo)
    );

    // Reload transfers min(5, 10) = 5.
    state.try_reload(&rifle).expect("reload");
    for _ in 0..10 {
        state.step_tick(&rifle);
    }
    assert_eq!(state.ammo_in_mag, 5);
    assert_eq!(state.reserve_ammo, 5);

    // 2. Throwable charge -> blocks attack -> cancel clears charge -> attack works -> charge + release.
    assert_eq!(state.throwable_state, ThrowableState::Idle);
    state.begin_throw_charge(10).expect("begin charge");
    for _ in 0..4 {
        state.step_tick(&rifle);
    }
    assert_eq!(
        state.throwable_state,
        ThrowableState::Charging {
            elapsed_ticks: 4,
            max_charge_ticks: 10,
        }
    );
    assert_eq!(
        state.try_start_attack(&rifle, &mut stamina),
        Err(CombatError::AttackInProgress)
    );
    assert!(state.cancel_throw_charge());
    assert_eq!(state.throwable_state, ThrowableState::Idle);
    state
        .try_start_attack(&rifle, &mut stamina)
        .expect("attack allowed immediately after throw cancel");

    state.begin_throw_charge(10).expect("begin second charge");
    for _ in 0..5 {
        state.step_tick(&rifle);
    }
    let ratio = state.release_throw().expect("release throw");
    assert!((ratio - 0.5).abs() < 1e-9);
    assert_eq!(state.throwable_state, ThrowableState::Released);
    assert_eq!(state.release_throw(), None);

    // 3. Deterministic OracleTrace verification via SpecSheetHarness.
    let trace = verify_sheet_determinism_and_finiteness(&Sheet7CombatHarness, 0x5700_0007)
        .expect("sheet 7 determinism & finiteness");
    assert_eq!(trace.frames.len(), 48);
    let replay = Sheet7CombatHarness.run_trace(0x5700_0007);
    let report = diff_traces(&trace, &replay, OracleTolerance::EXACT);
    assert!(report.passed, "unexpected divergence: {:?}", report.first_divergence);
}

// ============================================================================
// Sheet 8 — DefenseSystem (G9 P0 + G10 P1)
// ============================================================================

struct Sheet8DefenseHarness;

impl SpecSheetHarness for Sheet8DefenseHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_8_defense_system"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let attrs = DefenseAttributes {
            block_mitigation: 0.75,
            guard_stamina_drain_per_damage: 0.5,
            perfect_parry_window_ticks: 12,
            parry_stamina_scale: 0.25,
            parry_reflect_fraction: 0.5,
            parry_stagger_ticks: 30,
            max_poise: 40.0,
            guard_break_recovery_ticks: 20,
            ..DefenseAttributes::default()
        };
        let mut def = DefenseState::new(30.0, attrs.max_poise);

        for tick in 1_u64..=50 {
            let mut events = Vec::new();
            let mut dealt = 0.0_f64;

            match tick {
                2 => {
                    let (d, o) = resolve_incoming_hit(15.0, 5.0, tick, &mut def, &attrs);
                    dealt = d;
                    events.push(format!("{o:?}"));
                }
                5 => {
                    assert!(def.raise_guard(&attrs, tick));
                    events.push("raise_guard".to_string());
                }
                10 => {
                    // Within 12-tick parry window.
                    let (d, o) = resolve_incoming_hit(20.0, 10.0, tick, &mut def, &attrs);
                    dealt = d;
                    events.push(format!("{o:?}"));
                }
                14 => {
                    // Anti-parry-refresh check: calling raise_guard again preserves tick 5.
                    assert!(def.raise_guard(&attrs, tick));
                    events.push("re_raise_guard".to_string());
                }
                20 => {
                    // Tick 20 - 5 = 15 > 12 -> standard Blocked (not PerfectParry).
                    let (d, o) = resolve_incoming_hit(20.0, 10.0, tick, &mut def, &attrs);
                    dealt = d;
                    events.push(format!("{o:?}"));
                }
                25 => {
                    // Guard break via stamina exhaustion.
                    let (d, o) = resolve_incoming_hit(100.0, 10.0, tick, &mut def, &attrs);
                    dealt = d;
                    events.push(format!("{o:?}"));
                }
                48 => {
                    def.stamina = 30.0;
                    assert!(def.raise_guard(&attrs, tick));
                    events.push("re_raise_after_recovery".to_string());
                }
                _ => {}
            }

            def.step_tick(&attrs);

            let mut frame = OracleFrame::new(tick, def.state_digest())
                .with_scalar("stamina", def.stamina)
                .with_scalar("poise", def.poise)
                .with_scalar("damage_taken", dealt)
                .with_counter("guard_broken_ticks", i64::from(def.guard_broken_remaining_ticks))
                .with_counter("stagger_ticks", i64::from(def.stagger_remaining_ticks));
            if def.blocking {
                frame = frame.with_tag("blocking");
            }
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }

        trace
    }
}

#[test]
fn sheet8_defense_g9_non_finite_guard_break_and_parry_safety() {
    let attrs = DefenseAttributes::default();

    // 1. +INF incoming damage outside parry window -> GuardBroken with strictly finite > 0.0 overflow!
    let mut def = DefenseState::new(50.0, attrs.max_poise);
    assert!(def.raise_guard(&attrs, 10));
    let (dmg, outcome) = resolve_incoming_hit(f64::INFINITY, 10.0, 50, &mut def, &attrs);
    assert!(dmg.is_finite() && dmg > 0.0, "INF hit must NOT collapse to 0.0 or NaN: got {dmg}");
    assert!(def.stamina.is_finite() && def.stamina >= 0.0);
    assert!(!def.blocking);
    match outcome {
        DefenseOutcome::GuardBroken {
            stamina_drained,
            overflow_damage,
            ..
        } => {
            assert!(stamina_drained.is_finite() && stamina_drained >= 0.0);
            assert!(overflow_damage.is_finite() && overflow_damage > 0.0);
            assert!((dmg - overflow_damage).abs() < 1e-9);
        }
        other => panic!("expected GuardBroken on +INF hit, got {other:?}"),
    }

    // 2. +INF incoming damage inside parry window -> PerfectParry with strictly FINITE reflected_damage!
    let mut def_parry = DefenseState::new(50.0, attrs.max_poise);
    assert!(def_parry.raise_guard(&attrs, 100));
    let (dmg_p, outcome_p) = resolve_incoming_hit(f64::INFINITY, f64::INFINITY, 105, &mut def_parry, &attrs);
    assert_eq!(dmg_p, 0.0);
    assert!(def_parry.stamina.is_finite() && def_parry.stamina >= 0.0);
    match outcome_p {
        DefenseOutcome::PerfectParry {
            stamina_drained,
            reflected_damage,
            ..
        } => {
            assert!(stamina_drained.is_finite() && stamina_drained >= 0.0);
            assert!(
                reflected_damage.is_finite() && reflected_damage > 0.0 && reflected_damage <= MAX_COMBAT_FINITE,
                "parry reflection must be finite: {reflected_damage}"
            );
        }
        other => panic!("expected PerfectParry on +INF hit in window, got {other:?}"),
    }

    // 3. NaN and -INF clamp cleanly to 0.0 damage with 0.0 stamina drain.
    let mut def_clean = DefenseState::new(50.0, attrs.max_poise);
    assert!(def_clean.raise_guard(&attrs, 200));
    for bad in [f64::NAN, f64::NEG_INFINITY, -25.0] {
        let (d, o) = resolve_incoming_hit(bad, f64::NAN, 205, &mut def_clean, &attrs);
        assert_eq!(d, 0.0);
        assert_eq!(
            o,
            DefenseOutcome::Blocked {
                stamina_drained: 0.0,
                damage_mitigated: 0.0,
            }
        );
        assert_eq!(def_clean.stamina, 50.0);
    }
}

#[test]
fn sheet8_defense_g10_stagger_blocks_parry_and_zero_stamina_parry_drops_guard() {
    let attrs = DefenseAttributes::default();

    // 1. Staggered defender CANNOT block or parry even if blocking was raised beforehand.
    let mut def = DefenseState::new(100.0, attrs.max_poise);
    assert!(def.raise_guard(&attrs, 100));
    def.stagger_remaining_ticks = 15;
    let (dmg, outcome) = resolve_incoming_hit(40.0, 10.0, 102, &mut def, &attrs);
    assert_eq!(outcome, DefenseOutcome::Unblocked);
    assert!((dmg - 40.0).abs() < 1e-9);
    assert_eq!(def.stamina, 100.0);

    // Once stagger finishes, guard works again.
    for _ in 0..15 {
        def.step_tick(&attrs);
    }
    assert_eq!(def.stagger_remaining_ticks, 0);
    let (dmg2, outcome2) = resolve_incoming_hit(40.0, 10.0, 117, &mut def, &attrs);
    assert_eq!(dmg2, 0.0);
    assert!(matches!(outcome2, DefenseOutcome::PerfectParry { .. }));

    // 2. PerfectParry that drains stamina to 0.0 MUST drop blocking = false & guard_raised_tick = None
    //    so defender cannot chain infinite 0-stamina parries!
    let mut low_stam = DefenseState::new(2.0, attrs.max_poise);
    assert!(low_stam.raise_guard(&attrs, 200));
    // base_stamina_cost = 40 * 0.6 = 24; parry cost = 24 * 0.25 = 6 -> drains remaining 2.0 to 0.0.
    let (d1, o1) = resolve_incoming_hit(40.0, 10.0, 202, &mut low_stam, &attrs);
    assert_eq!(d1, 0.0);
    assert!(matches!(o1, DefenseOutcome::PerfectParry { .. }));
    assert_eq!(low_stam.stamina, 0.0);
    assert!(!low_stam.blocking, "0-stamina parry MUST drop blocking");
    assert_eq!(low_stam.guard_raised_tick, None);

    // Next hit 1 tick later (still inside original parry window!) MUST be Unblocked.
    let (d2, o2) = resolve_incoming_hit(40.0, 10.0, 203, &mut low_stam, &attrs);
    assert_eq!(o2, DefenseOutcome::Unblocked);
    assert!((d2 - 40.0).abs() < 1e-9);
    assert!(!low_stam.raise_guard(&attrs, 204));

    // 3. Deterministic OracleTrace replay.
    let trace = verify_sheet_determinism_and_finiteness(&Sheet8DefenseHarness, 0x5800_0008)
        .expect("sheet 8 determinism & finiteness");
    assert_eq!(trace.frames.len(), 50);
    let replay = Sheet8DefenseHarness.run_trace(0x5800_0008);
    assert!(diff_traces(&trace, &replay, OracleTolerance::EXACT).passed);
}

// ============================================================================
// Sheet 9 — AttachmentSystem (G11 P0 + G12 P1)
// ============================================================================

struct Sheet9AttachmentHarness;

impl SpecSheetHarness for Sheet9AttachmentHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_9_attachment_system"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        const RIFLE_MASK: u64 = 0b0011;
        let base = WeaponSpec::ranged(
            900,
            FireMode::Automatic,
            CombatAttributes {
                base_damage: 30.0,
                armor_penetration: 5.0,
                crit_chance: 0.10,
                crit_multiplier: 1.5,
                ..CombatAttributes::default()
            },
            30,
            120,
        );

        let parts = [
            WeaponAttachmentSpec {
                id: 1,
                socket_tag: 10,
                slot: AttachmentSlot::Laser,
                compatibility_mask: RIFLE_MASK,
                conflict_slots_mask: 0,
                stat_delta: AttachmentStatDelta {
                    spread_mul: 0.80,
                    ..AttachmentStatDelta::default()
                },
                visual_overrides: vec![],
            },
            WeaponAttachmentSpec {
                id: 2,
                socket_tag: 20,
                slot: AttachmentSlot::Muzzle,
                compatibility_mask: RIFLE_MASK,
                conflict_slots_mask: 0,
                stat_delta: AttachmentStatDelta {
                    damage_mul: 0.95,
                    recoil_mul: 0.85,
                    ..AttachmentStatDelta::default()
                },
                visual_overrides: vec![AttachmentVisualOverride::SilencerSound(44)],
            },
            WeaponAttachmentSpec {
                id: 3,
                socket_tag: 30,
                slot: AttachmentSlot::Scope,
                compatibility_mask: RIFLE_MASK,
                conflict_slots_mask: 0,
                stat_delta: AttachmentStatDelta {
                    crit_chance_add: 0.15,
                    range_mul: 1.4,
                    ..AttachmentStatDelta::default()
                },
                visual_overrides: vec![],
            },
            WeaponAttachmentSpec {
                id: 4,
                socket_tag: 40,
                slot: AttachmentSlot::Stock,
                compatibility_mask: RIFLE_MASK,
                conflict_slots_mask: 0,
                stat_delta: AttachmentStatDelta {
                    recoil_mul: 0.90,
                    spread_mul: 0.95,
                    ..AttachmentStatDelta::default()
                },
                visual_overrides: vec![],
            },
            WeaponAttachmentSpec {
                id: 5,
                socket_tag: 50,
                slot: AttachmentSlot::Magazine,
                compatibility_mask: RIFLE_MASK,
                conflict_slots_mask: 0,
                stat_delta: AttachmentStatDelta {
                    mag_size_add: 15,
                    reload_ticks_delta: 20,
                    ..AttachmentStatDelta::default()
                },
                visual_overrides: vec![],
            },
        ];

        let mut loadout = AttachmentLoadout::new(RIFLE_MASK);
        for (idx, part) in parts.into_iter().enumerate() {
            let tick = (idx as u64) + 1;
            let _ = loadout.attach(part).expect("attach");
            let eff = loadout.apply_to_weapon_full(&base);
            let frame = OracleFrame::new(tick, loadout.state_digest())
                .with_scalar("base_damage", eff.weapon.attributes.base_damage)
                .with_scalar("crit_chance", eff.weapon.attributes.crit_chance)
                .with_scalar("range_m", eff.weapon.range_m)
                .with_scalar("recoil_scale", eff.recoil_scale)
                .with_scalar("spread_scale", eff.spread_scale)
                .with_counter("equipped_count", loadout.equipped().len() as i64)
                .with_counter("max_mag_rounds", i64::from(eff.weapon.max_mag_rounds));
            trace.push_frame(frame);
        }

        trace
    }
}

#[test]
fn sheet9_attachments_g11_g12_all_7_slots_order_independence_sanitization_and_recoil_spread() {
    const MASK: u64 = 0b01;
    let base = WeaponSpec::ranged(
        901,
        FireMode::Automatic,
        CombatAttributes {
            base_damage: 40.0,
            crit_chance: 0.10,
            crit_multiplier: 1.5,
            armor_penetration: 5.0,
            ..CombatAttributes::default()
        },
        30,
        120,
    );

    // 1. All 7 AttachmentSlots attached forward vs reverse produce identical digest & EffectiveWeaponStats.
    let all_seven = [
        (AttachmentSlot::Scope, 1, AttachmentStatDelta { crit_chance_add: 0.1, range_mul: 1.25, ..AttachmentStatDelta::default() }),
        (AttachmentSlot::Stock, 2, AttachmentStatDelta { recoil_mul: 0.85, ..AttachmentStatDelta::default() }),
        (AttachmentSlot::Underbarrel, 3, AttachmentStatDelta { recoil_mul: 0.90, spread_mul: 0.90, ..AttachmentStatDelta::default() }),
        (AttachmentSlot::Muzzle, 4, AttachmentStatDelta { damage_mul: 1.10, recoil_mul: 0.80, ..AttachmentStatDelta::default() }),
        (AttachmentSlot::Magazine, 5, AttachmentStatDelta { mag_size_add: 10, reload_ticks_delta: 15, ..AttachmentStatDelta::default() }),
        (AttachmentSlot::Flashlight, 6, AttachmentStatDelta { damage_add: 2.0, ..AttachmentStatDelta::default() }),
        (AttachmentSlot::Laser, 7, AttachmentStatDelta { spread_mul: 0.75, ..AttachmentStatDelta::default() }),
    ];

    let mut fwd = AttachmentLoadout::new(MASK);
    for (slot, id, delta) in &all_seven {
        fwd.attach(WeaponAttachmentSpec {
            id: *id,
            socket_tag: *id * 10,
            slot: *slot,
            compatibility_mask: MASK,
            conflict_slots_mask: 0,
            stat_delta: *delta,
            visual_overrides: vec![],
        })
        .unwrap();
    }

    let mut rev = AttachmentLoadout::new(MASK);
    for (slot, id, delta) in all_seven.iter().rev() {
        rev.attach(WeaponAttachmentSpec {
            id: *id,
            socket_tag: *id * 10,
            slot: *slot,
            compatibility_mask: MASK,
            conflict_slots_mask: 0,
            stat_delta: *delta,
            visual_overrides: vec![],
        })
        .unwrap();
    }

    assert_eq!(fwd.equipped().len(), 7);
    assert_eq!(fwd, rev);
    assert_eq!(fwd.state_digest(), rev.state_digest());

    let eff_fwd: EffectiveWeaponStats = fwd.apply_to_weapon_full(&base);
    let eff_rev: EffectiveWeaponStats = rev.apply_to_weapon_full(&base);
    assert_eq!(eff_fwd, eff_rev);
    // G12: recoil_mul = 0.85 * 0.90 * 0.80 = 0.612; spread_mul = 0.90 * 0.75 = 0.675.
    assert!((eff_fwd.recoil_scale - 0.612).abs() < 1e-9);
    assert!((eff_fwd.spread_scale - 0.675).abs() < 1e-9);
    assert_eq!(eff_fwd.weapon, fwd.apply_to_weapon(&base));

    // 2. Bidirectional conflict & incompatible mask rejection leaves digest bit-identical.
    let mut conflict_loadout = AttachmentLoadout::new(MASK);
    conflict_loadout
        .attach(WeaponAttachmentSpec {
            id: 50,
            socket_tag: 500,
            slot: AttachmentSlot::Underbarrel,
            compatibility_mask: MASK,
            conflict_slots_mask: AttachmentSlot::Laser.bit(),
            stat_delta: AttachmentStatDelta::default(),
            visual_overrides: vec![],
        })
        .unwrap();
    let digest_before = conflict_loadout.state_digest();
    assert_eq!(
        conflict_loadout.attach(WeaponAttachmentSpec {
            id: 51,
            socket_tag: 501,
            slot: AttachmentSlot::Laser,
            compatibility_mask: MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta::default(),
            visual_overrides: vec![],
        }),
        Err(AttachmentError::SlotConflict {
            incoming_slot: AttachmentSlot::Laser,
            conflicting_slot: AttachmentSlot::Underbarrel,
        })
    );
    assert_eq!(conflict_loadout.state_digest(), digest_before);
    assert!(matches!(
        conflict_loadout.attach(WeaponAttachmentSpec {
            id: 52,
            socket_tag: 502,
            slot: AttachmentSlot::Scope,
            compatibility_mask: 0b1000,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta::default(),
            visual_overrides: vec![],
        }),
        Err(AttachmentError::IncompatibleWeapon { .. })
    ));
    assert_eq!(conflict_loadout.state_digest(), digest_before);

    // 3. G11: Non-finite (NaN, ±INF) and negative/zero multipliers are strictly sanitized.
    let mut toxic = AttachmentLoadout::new(MASK);
    toxic
        .attach(WeaponAttachmentSpec {
            id: 90,
            socket_tag: 900,
            slot: AttachmentSlot::Muzzle,
            compatibility_mask: MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                damage_add: f64::NAN,
                damage_mul: -3.0,
                crit_chance_add: f64::INFINITY,
                crit_multiplier_add: f64::NEG_INFINITY,
                armor_penetration_add: f64::NAN,
                mag_size_add: 0,
                reload_ticks_delta: 0,
                range_mul: f64::NAN,
                recoil_mul: -0.5,
                spread_mul: 0.0,
            },
            visual_overrides: vec![],
        })
        .unwrap();
    toxic
        .attach(WeaponAttachmentSpec {
            id: 91,
            socket_tag: 901,
            slot: AttachmentSlot::Scope,
            compatibility_mask: MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                damage_mul: f64::INFINITY,
                range_mul: f64::NEG_INFINITY,
                recoil_mul: f64::NAN,
                spread_mul: f64::INFINITY,
                crit_chance_add: f64::NAN,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        })
        .unwrap();

    let agg = toxic.aggregate_delta();
    assert!(agg.damage_add.is_finite());
    assert!(agg.damage_mul.is_finite() && agg.damage_mul > 0.0);
    assert!(agg.crit_chance_add.is_finite());
    assert!(agg.crit_multiplier_add.is_finite());
    assert!(agg.armor_penetration_add.is_finite());
    assert!(agg.range_mul.is_finite() && agg.range_mul > 0.0);
    assert!(agg.recoil_mul.is_finite() && agg.recoil_mul > 0.0);
    assert!(agg.spread_mul.is_finite() && agg.spread_mul > 0.0);

    let compiled = toxic.apply_to_weapon_full(&base);
    assert!(compiled.weapon.attributes.base_damage.is_finite() && compiled.weapon.attributes.base_damage >= 0.0);
    assert!(
        compiled.weapon.attributes.crit_chance.is_finite()
            && (0.0..=1.0).contains(&compiled.weapon.attributes.crit_chance)
    );
    assert!(compiled.weapon.range_m.is_finite() && compiled.weapon.range_m >= 0.1);
    assert!(compiled.recoil_scale.is_finite() && compiled.recoil_scale > 0.0);
    assert!(compiled.spread_scale.is_finite() && compiled.spread_scale > 0.0);

    // 4. Deterministic OracleTrace replay.
    let trace = verify_sheet_determinism_and_finiteness(&Sheet9AttachmentHarness, 0x5900_0009)
        .expect("sheet 9 determinism & finiteness");
    assert_eq!(trace.frames.len(), 5);
    let replay = Sheet9AttachmentHarness.run_trace(0x5900_0009);
    assert!(diff_traces(&trace, &replay, OracleTolerance::EXACT).passed);
}

// ============================================================================
// Sheet 10 — NarrativeOrchestrator (G13 P1 + G14 P1)
// ============================================================================

const EP_MAIN: EpisodeId = EpisodeId(10);
const BEAT_A: BeatId = BeatId(1);
const BEAT_B: BeatId = BeatId(2);
const BEAT_C: BeatId = BeatId(3);
const BEAT_ALT_1: BeatId = BeatId(4);
const BEAT_ALT_2: BeatId = BeatId(5);
const BEAT_MISSING: BeatId = BeatId(999);

const CH_GATED_TIMEOUT: ChoiceId = ChoiceId(1);
const CH_FALLBACK_OK: ChoiceId = ChoiceId(2);
const CH_BROKEN_TARGET: ChoiceId = ChoiceId(3);

const FLAG_GATE: FlagId = FlagId(10);
const FLAG_SIDE_EFFECT: FlagId = FlagId(11);
const QUEST_MAIN: QuestId = QuestId(20);
const DIALOGUE_OUT: DialogueId = DialogueId(30);
const SPK: SpeakerId = SpeakerId(1);
const GEST: GestureId = GestureId(2);

struct Sheet10NarrativeHarness;

impl SpecSheetHarness for Sheet10NarrativeHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_10_narrative_orchestrator"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut orch = NarrativeOrchestrator::new();

        let mut beats = BTreeMap::new();
        beats.insert(
            BEAT_A,
            BeatDef {
                id: BEAT_A,
                speaker: SPK,
                gesture: Some(GEST),
                line_key: 1,
                auto_next: Some(BEAT_B),
                visit_branches: vec![VisitBranch {
                    min_visits: 2,
                    target_beat: BEAT_C,
                }],
                choices: vec![],
                timed_window: None,
                on_enter_effects: vec![],
            },
        );
        beats.insert(
            BEAT_B,
            BeatDef {
                id: BEAT_B,
                speaker: SPK,
                gesture: None,
                line_key: 2,
                auto_next: None,
                visit_branches: vec![],
                choices: vec![
                    // Timed timeout_choice is gated by FLAG_GATE (not set) -> fallback picks CH_FALLBACK_OK!
                    BeatChoice {
                        id: CH_GATED_TIMEOUT,
                        label_key: 10,
                        gate: NarrativeGate {
                            required_flags: vec![FLAG_GATE],
                            ..NarrativeGate::default()
                        },
                        next_beat: Some(BEAT_C),
                        effects: vec![],
                    },
                    BeatChoice {
                        id: CH_FALLBACK_OK,
                        label_key: 11,
                        gate: NarrativeGate::default(),
                        next_beat: Some(BEAT_C),
                        effects: vec![NarrativeEffect::AdvanceQuest {
                            quest: QUEST_MAIN,
                            stage: 1,
                        }],
                    },
                ],
                timed_window: Some(TimedChoiceWindow {
                    duration_ticks: 10,
                    timeout_choice: CH_GATED_TIMEOUT,
                }),
                on_enter_effects: vec![],
            },
        );
        beats.insert(
            BEAT_C,
            BeatDef {
                id: BEAT_C,
                speaker: SPK,
                gesture: Some(GEST),
                line_key: 3,
                auto_next: None,
                visit_branches: vec![],
                choices: vec![],
                timed_window: None,
                on_enter_effects: vec![NarrativeEffect::DialogueHandoff {
                    dialogue: DIALOGUE_OUT,
                    speaker: SPK,
                }],
            },
        );
        orch.register_episode(EpisodeDef {
            id: EP_MAIN,
            entry_beat: BEAT_A,
            gate: NarrativeGate::default(),
            visit_branches: vec![],
            beats,
        });

        assert_eq!(orch.start_episode(EP_MAIN), Ok(BEAT_A));
        assert_eq!(orch.advance_beat(), Ok(Some(BEAT_B)));

        for tick in 1_u64..=16 {
            orch.step_tick();
            if tick == 12 {
                assert_eq!(orch.advance_beat(), Ok(None));
            } else if tick == 14 {
                assert_eq!(orch.start_episode(EP_MAIN), Ok(BEAT_C));
            } else if tick == 16 {
                assert_eq!(orch.advance_beat(), Ok(None));
            }

            let drained = orch.take_events();
            let mut frame = OracleFrame::new(tick, orch.state_digest())
                .with_counter("active_beat", orch.active_beat().map_or(-1, |b| i64::from(b.0)))
                .with_counter(
                    "choice_timer",
                    orch.choice_timer_ticks().map_or(-1, i64::from),
                )
                .with_counter("beat_a_visits", i64::from(orch.beat_visit_count(BEAT_A)))
                .with_counter("beat_c_visits", i64::from(orch.beat_visit_count(BEAT_C)));
            for ev in drained {
                frame = frame.with_event(format!("{ev:?}"));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

#[test]
fn sheet10_narrative_g13_atomic_rollback_on_unknown_beat() {
    let mut orch = NarrativeOrchestrator::new();

    // Case 1: start_episode where entry_beat exists, but its visit_branch redirects to BEAT_MISSING.
    let mut bad_start_beats = BTreeMap::new();
    bad_start_beats.insert(
        BEAT_A,
        BeatDef {
            id: BEAT_A,
            speaker: SPK,
            gesture: None,
            line_key: 1,
            auto_next: None,
            visit_branches: vec![VisitBranch {
                min_visits: 1,
                target_beat: BEAT_MISSING,
            }],
            choices: vec![],
            timed_window: None,
            on_enter_effects: vec![],
        },
    );
    let ep_bad_start = EpisodeId(101);
    orch.register_episode(EpisodeDef {
        id: ep_bad_start,
        entry_beat: BEAT_A,
        gate: NarrativeGate::default(),
        visit_branches: vec![],
        beats: bad_start_beats,
    });

    let digest_before = orch.state_digest();
    let events_before = orch.events().to_vec();
    assert_eq!(
        orch.start_episode(ep_bad_start),
        Err(NarrativeError::UnknownBeat {
            episode: ep_bad_start,
            beat: BEAT_MISSING,
        })
    );
    assert_eq!(orch.state_digest(), digest_before);
    assert_eq!(orch.events(), events_before.as_slice());
    assert_eq!(orch.active_episode(), None);
    assert_eq!(orch.episode_visit_count(ep_bad_start), 0);
    assert_eq!(orch.beat_visit_count(BEAT_A), 0);

    // Case 2: select_choice where choice has effects + timed window, and next_beat is BEAT_MISSING
    // (and another where next_beat exists but its visit_branch redirects to BEAT_MISSING).
    let mut choice_beats = BTreeMap::new();
    choice_beats.insert(
        BEAT_A,
        BeatDef {
            id: BEAT_A,
            speaker: SPK,
            gesture: None,
            line_key: 1,
            auto_next: None,
            visit_branches: vec![],
            choices: vec![
                BeatChoice {
                    id: CH_BROKEN_TARGET,
                    label_key: 99,
                    gate: NarrativeGate::default(),
                    next_beat: Some(BEAT_MISSING),
                    effects: vec![
                        NarrativeEffect::SetFlag {
                            flag: FLAG_SIDE_EFFECT,
                            value: true,
                        },
                        NarrativeEffect::AdvanceQuest {
                            quest: QUEST_MAIN,
                            stage: 9,
                        },
                    ],
                },
                BeatChoice {
                    id: ChoiceId(4),
                    label_key: 100,
                    gate: NarrativeGate::default(),
                    next_beat: Some(BEAT_B),
                    effects: vec![NarrativeEffect::SetFlag {
                        flag: FLAG_SIDE_EFFECT,
                        value: true,
                    }],
                },
            ],
            timed_window: Some(TimedChoiceWindow {
                duration_ticks: 30,
                timeout_choice: CH_BROKEN_TARGET,
            }),
            on_enter_effects: vec![],
        },
    );
    choice_beats.insert(
        BEAT_B,
        BeatDef {
            id: BEAT_B,
            speaker: SPK,
            gesture: None,
            line_key: 2,
            auto_next: Some(BEAT_MISSING),
            visit_branches: vec![VisitBranch {
                min_visits: 1,
                target_beat: BEAT_MISSING,
            }],
            choices: vec![],
            timed_window: None,
            on_enter_effects: vec![],
        },
    );
    let ep_bad_choice = EpisodeId(102);
    orch.register_episode(EpisodeDef {
        id: ep_bad_choice,
        entry_beat: BEAT_A,
        gate: NarrativeGate::default(),
        visit_branches: vec![],
        beats: choice_beats,
    });

    assert_eq!(orch.start_episode(ep_bad_choice), Ok(BEAT_A));
    let _ = orch.take_events();
    let d_pre_choice = orch.state_digest();

    // Direct UnknownBeat on select_choice.
    assert_eq!(
        orch.select_choice(CH_BROKEN_TARGET),
        Err(NarrativeError::UnknownBeat {
            episode: ep_bad_choice,
            beat: BEAT_MISSING,
        })
    );
    assert_eq!(orch.state_digest(), d_pre_choice);
    assert!(orch.events().is_empty());
    assert!(!orch.has_flag(FLAG_SIDE_EFFECT));
    assert_eq!(orch.choice_timer_ticks(), Some(30));

    // Redirected UnknownBeat on select_choice -> BEAT_B (visit_branch -> BEAT_MISSING).
    assert_eq!(
        orch.select_choice(ChoiceId(4)),
        Err(NarrativeError::UnknownBeat {
            episode: ep_bad_choice,
            beat: BEAT_MISSING,
        })
    );
    assert_eq!(orch.state_digest(), d_pre_choice);
    assert!(orch.events().is_empty());
    assert!(!orch.has_flag(FLAG_SIDE_EFFECT));
    assert_eq!(orch.beat_visit_count(BEAT_B), 0);

    // Case 3: advance_beat with missing auto_next leaves state_digest bit-identical.
    let mut linear_beats = BTreeMap::new();
    linear_beats.insert(
        BEAT_A,
        BeatDef {
            id: BEAT_A,
            speaker: SPK,
            gesture: None,
            line_key: 1,
            auto_next: Some(BEAT_MISSING),
            visit_branches: vec![],
            choices: vec![],
            timed_window: None,
            on_enter_effects: vec![],
        },
    );
    let ep_bad_adv = EpisodeId(103);
    let mut orch2 = NarrativeOrchestrator::new();
    orch2.register_episode(EpisodeDef {
        id: ep_bad_adv,
        entry_beat: BEAT_A,
        gate: NarrativeGate::default(),
        visit_branches: vec![],
        beats: linear_beats,
    });
    assert_eq!(orch2.start_episode(ep_bad_adv), Ok(BEAT_A));
    let _ = orch2.take_events();
    let d_pre_adv = orch2.state_digest();
    assert_eq!(
        orch2.advance_beat(),
        Err(NarrativeError::UnknownBeat {
            episode: ep_bad_adv,
            beat: BEAT_MISSING,
        })
    );
    assert_eq!(orch2.state_digest(), d_pre_adv);
    assert!(orch2.events().is_empty());
}

#[test]
fn sheet10_narrative_g14_resource_derive_strict_visit_branches_and_oracle_trace() {
    // 1. NarrativeOrchestrator implements bevy_ecs::Resource (which implies Component in Bevy 0.20)
    //    and advances under step_narrative_orchestrators both as a World resource and as a component.
    let mut world = World::new();
    world.insert_resource(NarrativeOrchestrator::new());
    let mut sched = Schedule::default();
    sched.add_systems(step_narrative_orchestrators);
    sched.run(&mut world);
    assert_eq!(world.resource::<NarrativeOrchestrator>().tick(), 1);

    let mut comp_world = World::new();
    let entity = comp_world.spawn(NarrativeOrchestrator::new()).id();
    assert!(comp_world.get::<NarrativeOrchestrator>(entity).is_some());
    let mut comp_sched = Schedule::default();
    comp_sched.add_systems(step_narrative_orchestrators);
    comp_sched.run(&mut comp_world);
    assert_eq!(
        comp_world.get::<NarrativeOrchestrator>(entity).unwrap().tick(),
        1
    );
    {
        let mut orch = world.resource_mut::<NarrativeOrchestrator>();
        let mut beats = BTreeMap::new();
        for id in [BEAT_A, BEAT_ALT_1, BEAT_ALT_2] {
            beats.insert(
                id,
                BeatDef {
                    id,
                    speaker: SPK,
                    gesture: None,
                    line_key: id.0,
                    auto_next: None,
                    visit_branches: vec![],
                    choices: vec![],
                    timed_window: None,
                    on_enter_effects: vec![],
                },
            );
        }
        // min_visits == 0 MUST be ignored; duplicate min_visits == 2 MUST pick FIRST match (BEAT_ALT_1)!
        orch.register_episode(EpisodeDef {
            id: EP_MAIN,
            entry_beat: BEAT_A,
            gate: NarrativeGate::default(),
            visit_branches: vec![
                VisitBranch {
                    min_visits: 0,
                    target_beat: BEAT_ALT_2,
                },
                VisitBranch {
                    min_visits: 2,
                    target_beat: BEAT_ALT_1,
                },
                VisitBranch {
                    min_visits: 2,
                    target_beat: BEAT_ALT_2,
                },
            ],
            beats,
        });

        // Visit 1: min_visits == 0 is ignored -> enters default BEAT_A.
        assert_eq!(orch.start_episode(EP_MAIN), Ok(BEAT_A));
        assert_eq!(orch.advance_beat(), Ok(None));

        // Visit 2: tie on min_visits == 2 picks FIRST matching branch (BEAT_ALT_1), never last-wins!
        assert_eq!(orch.start_episode(EP_MAIN), Ok(BEAT_ALT_1));
        assert_eq!(orch.advance_beat(), Ok(None));
    }

    // 2. Deterministic OracleTrace replay.
    let trace = verify_sheet_determinism_and_finiteness(&Sheet10NarrativeHarness, 0x5A00_000A)
        .expect("sheet 10 determinism & finiteness");
    assert_eq!(trace.frames.len(), 16);
    // Verify gated timeout_choice fell back deterministically to CH_FALLBACK_OK -> BEAT_C on tick 10.
    assert!(
        trace.frames[9]
            .events
            .iter()
            .any(|e| e.contains("ChoiceResolved") && e.contains("ChoiceId(2)") && e.contains("timed_out: true")),
        "expected gated timeout fallback on tick 10, got {:?}",
        trace.frames[9].events
    );
    let replay = Sheet10NarrativeHarness.run_trace(0x5A00_000A);
    assert!(diff_traces(&trace, &replay, OracleTolerance::EXACT).passed);
}

// ============================================================================
// Combined Wave 2 Throughput Bench (10,000 ticks across Sheets 7–10)
// ============================================================================

fn run_combined_wave2_bench(ticks: u64) -> (f64, u64) {
    const RIFLE_MASK: u64 = 0b0001;
    let base_rifle = WeaponSpec::ranged(
        1,
        FireMode::Burst,
        CombatAttributes {
            base_damage: 28.0,
            armor_penetration: 10.0,
            crit_chance: 0.20,
            crit_multiplier: 1.6,
            stun_damage: 12.0,
            time_between_attacks_ticks: 8,
            stamina_cost: 3.0,
            ..CombatAttributes::default()
        },
        30,
        60,
    );

    let mut loadout = AttachmentLoadout::new(RIFLE_MASK);
    let scope = WeaponAttachmentSpec {
        id: 1,
        socket_tag: 10,
        slot: AttachmentSlot::Scope,
        compatibility_mask: RIFLE_MASK,
        conflict_slots_mask: 0,
        stat_delta: AttachmentStatDelta {
            crit_chance_add: 0.10,
            range_mul: 1.35,
            ..AttachmentStatDelta::default()
        },
        visual_overrides: vec![],
    };
    let muzzle_a = WeaponAttachmentSpec {
        id: 2,
        socket_tag: 20,
        slot: AttachmentSlot::Muzzle,
        compatibility_mask: RIFLE_MASK,
        conflict_slots_mask: 0,
        stat_delta: AttachmentStatDelta {
            damage_mul: 1.05,
            recoil_mul: 0.85,
            spread_mul: 0.90,
            ..AttachmentStatDelta::default()
        },
        visual_overrides: vec![],
    };
    let muzzle_b = WeaponAttachmentSpec {
        id: 3,
        socket_tag: 21,
        slot: AttachmentSlot::Muzzle,
        compatibility_mask: RIFLE_MASK,
        conflict_slots_mask: 0,
        stat_delta: AttachmentStatDelta {
            damage_mul: 0.96,
            recoil_mul: 0.78,
            spread_mul: 0.85,
            ..AttachmentStatDelta::default()
        },
        visual_overrides: vec![AttachmentVisualOverride::SilencerSound(7)],
    };
    loadout.attach(scope).unwrap();
    loadout.attach(muzzle_a.clone()).unwrap();
    let mut compiled = loadout.apply_to_weapon_full(&base_rifle);

    let mut combat = WeaponCombatState::for_weapon(&compiled.weapon, 9_000);
    let def_attrs = DefenseAttributes::default();
    let mut defense = DefenseState::new(100.0, def_attrs.max_poise);
    let mut attacker_stamina = 100.0_f64;
    let mut rng = SimRng::new(0x1059_cafe_0002);

    let mut orch = NarrativeOrchestrator::new();
    let mut beats = BTreeMap::new();
    beats.insert(
        BEAT_A,
        BeatDef {
            id: BEAT_A,
            speaker: SPK,
            gesture: Some(GEST),
            line_key: 1,
            auto_next: Some(BEAT_B),
            visit_branches: vec![],
            choices: vec![],
            timed_window: None,
            on_enter_effects: vec![],
        },
    );
    beats.insert(
        BEAT_B,
        BeatDef {
            id: BEAT_B,
            speaker: SPK,
            gesture: None,
            line_key: 2,
            auto_next: None,
            visit_branches: vec![],
            choices: vec![BeatChoice {
                id: CH_FALLBACK_OK,
                label_key: 2,
                gate: NarrativeGate::default(),
                next_beat: None,
                effects: vec![],
            }],
            timed_window: Some(TimedChoiceWindow {
                duration_ticks: 24,
                timeout_choice: CH_FALLBACK_OK,
            }),
            on_enter_effects: vec![],
        },
    );
    orch.register_episode(EpisodeDef {
        id: EP_MAIN,
        entry_beat: BEAT_A,
        gate: NarrativeGate::default(),
        visit_branches: vec![],
        beats,
    });
    let _ = orch.start_episode(EP_MAIN);
    let _ = orch.advance_beat();

    let mut dmg_acc = 0.0_f64;
    let mut scale_acc = 0.0_f64;

    let start = Instant::now();
    for tick in 1_u64..=ticks {
        attacker_stamina = (attacker_stamina + 0.5).min(100.0);
        defense.stamina = (defense.stamina + 0.4).min(defense.max_stamina);

        if tick % 128 == 0 {
            let next_muzzle = if (tick / 128) % 2 == 0 {
                muzzle_a.clone()
            } else {
                muzzle_b.clone()
            };
            let _ = loadout.swap(next_muzzle);
            compiled = loadout.apply_to_weapon_full(&base_rifle);
            scale_acc += compiled.recoil_scale + compiled.spread_scale;
        }

        if tick % 40 == 1 {
            let _ = defense.raise_guard(&def_attrs, tick);
        } else if tick % 40 == 25 {
            defense.lower_guard();
        }

        if combat.ammo_in_mag == 0 && combat.reload_remaining_ticks == 0 {
            if combat.reserve_ammo < 30 {
                combat.reserve_ammo = 9_000;
            }
            let _ = combat.try_reload(&compiled.weapon);
        } else if combat
            .try_start_attack(&compiled.weapon, &mut attacker_stamina)
            .is_ok()
        {
            let outcome = resolve_attack_hit(
                &compiled.weapon.attributes,
                30.0,
                &mut defense,
                &def_attrs,
                tick,
                rng.next_f64(),
            );
            dmg_acc += outcome.final_damage;
        }

        combat.step_tick(&compiled.weapon);
        defense.step_tick(&def_attrs);
        orch.step_tick();
        if orch.active_episode().is_none() {
            let _ = orch.start_episode(EP_MAIN);
            let _ = orch.advance_beat();
            let _ = orch.take_events();
        }

        black_box((
            combat.ammo_in_mag,
            defense.stamina,
            orch.tick(),
            dmg_acc,
            scale_acc,
        ));
    }
    let elapsed = start.elapsed().as_secs_f64();

    let mut h = SimHasher::new();
    h.write_u64(combat.state_digest());
    h.write_u64(defense.state_digest());
    h.write_u64(loadout.state_digest());
    h.write_u64(orch.state_digest());
    h.write_f64(dmg_acc);
    h.write_f64(scale_acc);
    (elapsed, h.finish())
}

#[test]
fn wave2_combined_throughput_bench_10k_ticks() {
    const TICKS: u64 = 10_000;
    let (elapsed_a, digest_a) = run_combined_wave2_bench(TICKS);
    let (_elapsed_b, digest_b) = run_combined_wave2_bench(TICKS);

    assert_eq!(digest_a, digest_b, "Wave 2 combined bench must be bit-deterministic");
    assert_ne!(digest_a, 0);

    let ticks_per_sec = (TICKS as f64) / elapsed_a.max(1e-9);
    let ns_per_tick = (elapsed_a * 1e9) / (TICKS as f64);
    println!(
        "Wave 2 Combined (Sheets 7-10) | {TICKS} ticks | {ticks_per_sec:.0} ticks/s | {ns_per_tick:.1} ns/tick | digest={digest_a:#018x}"
    );
    assert!(
        ticks_per_sec >= 100_000.0,
        "expected >= 100_000 ticks/s, measured {ticks_per_sec:.0} ticks/s ({ns_per_tick:.1} ns/tick)"
    );
}
