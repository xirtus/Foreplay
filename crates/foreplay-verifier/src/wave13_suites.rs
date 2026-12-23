//! Track E Wave 13: Adversarial Verifier Proptest & Fuzz Suites (`src/wave13_suites.rs`).
//!
//! 6 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 86 -> 92 suites):
//! 1. `prop_noir_detail_culler_hysteresis_and_fog_bounds` (`foreplay-render::noir_atmosphere`)
//! 2. `prop_cyberware_capacity_os_exclusivity_and_sandevistan_dt` (`foreplay-abilities::cyberware`)
//! 3. `prop_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize` (`foreplay-porthost::static_recomp_hal` & `foreplay-audio::imuse`)
//! 4. `prop_sable_kite_tether_recall_and_melee_knockback_monotonic` (`foreplay-physics::spinner_drone_ecb`)
//! 5. `prop_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote` (`foreplay-rpg::{factory_waves, kotor_immersive}`)
//! 6. `prop_fixed_q47_16_deterministic_arithmetic_and_isqrt` (`foreplay-core::sector_loader`)

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_abilities::cyberware::{
    CyberwareError, CyberwareImplant, CyberwareLoadout, CyberwareSlot, OperatingSystemKind,
    SandevistanTimeGraph, TimeScaleCategory, TimedTimeDilation,
};
use foreplay_abilities::{AbilitySystemComponent, AttributeSet, ModifierOp};
use foreplay_audio::imuse::{
    ImuseDirector, ImuseEvent, MusicCue, MusicStem, StemMixRule, StemRole, StingerClip,
    StingerQuantize, TransitionQuantize,
};
use foreplay_core::sector_loader::{FixedQ47_16, FixedVec3, Q47_16_FRAC_BITS};
use foreplay_physics::PhysicsWorldState;
use foreplay_physics::spinner_drone_ecb::{
    KiteDroneController, KiteDroneFeelSpec, KiteDroneInput, KiteDroneState, SableSpinnerFeelSpec,
    SableSpinnerInput, SableSpinnerRig, SmashAttackSpec, SmashDiConfig, SmashDiKnockback,
};
use foreplay_porthost::Endian;
use foreplay_porthost::static_recomp_hal::{
    GuestIsa, GuestPagedMemory, MemoryAccessKind, MemoryFault, MemoryRegionTag, PagePermissions,
    WxPolicy,
};
use foreplay_render::noir_atmosphere::{
    NoirAtmosphereConfig, NoirDetailKind, NoirDetailRangeCuller, NoirQualityTier, NoirSearchlight,
    bayer_dither_threshold, eval_noir_height_fog, eval_searchlight_rain_beam,
    eval_wet_puddle_ripple, fresnel_schlick_noir,
};
use foreplay_rpg::factory_waves::BeltTransportLine;
use foreplay_rpg::kotor_immersive::{
    CameraCutSpec, CinematicDlgSession, CoopDialogueVoteConfig, CoopVoteTieBreak, DlgEntryNode,
    DlgReplyOption, KotorImmersiveError, KotorSkill, SkillCheckGate,
};

use crate::VerificationReceipt;

// ============================================================================
// Suite 87 (Wave 13.1): Noir Detail Culler Hysteresis, Fog & Quality-Tier Budgets
// ============================================================================

/// Validates that [`NoirQualityTier`] budgets scale monotonically across all 5 tiers,
/// [`NoirDetailRangeCuller`] enforces symmetric hysteresis and `[0.0, 1.0]` fade alpha,
/// [`eval_noir_height_fog`] opacity stays in `[0.0, 1.0]`, and [`eval_searchlight_rain_beam`]
/// normalized attenuation stays in `[0.0, 1.0]` and vanishes outside the beam cone/range.
#[allow(clippy::too_many_arguments)]
pub fn check_noir_detail_culler_hysteresis_and_fog_bounds(
    tier_idx: u8,
    detail_scale: f32,
    hysteresis_m: f32,
    fade_band_m: f32,
    cam_pos: [f32; 3],
    world_pos: [f32; 3],
    fog_density: f32,
    fog_falloff: f32,
    fog_max_opacity: f32,
    rain_intensity: f32,
    beam_intensity: f32,
    beam_range_m: f32,
    beam_cone_tan: f32,
    time_s: f32,
) -> Result<(), String> {
    // 1. Quality-tier budgets scale monotonically from BatterySaver -> Ultra.
    let ordered_tiers = [
        NoirQualityTier::BatterySaver,
        NoirQualityTier::Low,
        NoirQualityTier::Medium,
        NoirQualityTier::High,
        NoirQualityTier::Ultra,
    ];
    for pair in ordered_tiers.windows(2) {
        let lo = pair[0].budget();
        let hi = pair[1].budget();
        if hi.building_detail_m <= lo.building_detail_m
            || hi.neon_sign_m <= lo.neon_sign_m
            || hi.rain_particle_count <= lo.rain_particle_count
            || hi.volumetric_beam_samples <= lo.volumetric_beam_samples
            || hi.render_scale <= lo.render_scale
            || hi.shadow_map_size < lo.shadow_map_size
            || hi.haze_max_lights < lo.haze_max_lights
            || hi.ssr_distance_m < lo.ssr_distance_m
            || hi.detail_range_scale < lo.detail_range_scale
        {
            return Err(format!(
                "NoirQualityTier budget failed monotonicity between {:?} and {:?}",
                lo.tier, hi.tier
            ));
        }
    }

    // 2. NoirDetailRangeCuller hysteresis & fade_alpha [0.0, 1.0] bounds.
    let tier = ordered_tiers[tier_idx as usize % ordered_tiers.len()];
    let mut culler = NoirDetailRangeCuller::new(tier);
    culler.detail_range_multiplier = detail_scale.clamp(0.5, 3.0);
    culler.hysteresis_m = hysteresis_m.clamp(2.0, 40.0);
    culler.fade_band_m = fade_band_m.clamp(2.0, 60.0);

    for kind in [NoirDetailKind::BuildingDetail, NoirDetailKind::NeonSign] {
        let (b_cut, n_cut) = culler.effective_cutoffs_m();
        let cutoff = match kind {
            NoirDetailKind::BuildingDetail => b_cut,
            NoirDetailKind::NeonSign => n_cut,
        };
        let half_hyst = culler.hysteresis_m * 0.5;
        let enter_m = (cutoff - half_hyst).max(1.0);
        let exit_m = cutoff + half_hyst;

        let id = match kind {
            NoirDetailKind::BuildingDetail => 101,
            NoirDetailKind::NeonSign => 202,
        };

        // Inside deadband (between enter_m and exit_m) while initially hidden -> stays hidden.
        let mid_band = 0.5 * (enter_m + exit_m);
        let d0 = culler.update_tracked(id, kind, mid_band);
        if d0.visible || d0.fade_alpha != 0.0 {
            return Err(format!(
                "Culler entered prematurely inside deadband: mid={mid_band}, enter={enter_m}"
            ));
        }

        // Cross inside enter_m -> becomes visible.
        let d_in = culler.update_tracked(id, kind, (enter_m - 0.5).max(0.0));
        if !d_in.visible || !d_in.fade_alpha.is_finite() || !(0.0..=1.0).contains(&d_in.fade_alpha)
        {
            return Err(format!(
                "Culler failed enter or fade_alpha bounds: {d_in:?}"
            ));
        }

        // Move back into deadband (above cutoff, below exit_m) -> stays visible (hysteresis).
        let d_hold = culler.update_tracked(id, kind, cutoff + half_hyst * 0.5);
        if !d_hold.visible
            || !d_hold.fade_alpha.is_finite()
            || !(0.0..=1.0).contains(&d_hold.fade_alpha)
        {
            return Err(format!(
                "Culler lost hysteresis inside exit deadband: {d_hold:?}"
            ));
        }

        // Cross outside exit_m -> hides cleanly.
        let d_out = culler.update_tracked(id, kind, exit_m + 0.5);
        if d_out.visible || d_out.fade_alpha != 0.0 {
            return Err(format!("Culler failed to exit past exit_m: {d_out:?}"));
        }

        // Non-finite distances must never appear visible or yield non-finite alpha.
        let d_nan = culler.eval_visibility(kind, f32::NAN, true);
        if d_nan.visible || !d_nan.fade_alpha.is_finite() || d_nan.fade_alpha != 0.0 {
            return Err(format!("Culler accepted NaN distance: {d_nan:?}"));
        }
    }

    for py in 0..4 {
        for px in 0..4 {
            let thr = bayer_dither_threshold(px, py);
            if !thr.is_finite() || thr <= 0.0 || thr >= 1.0 {
                return Err(format!(
                    "bayer_dither_threshold({px},{py}) out of (0,1): {thr}"
                ));
            }
        }
    }

    // 3. Height-fog opacity & color bounds.
    let max_op = fog_max_opacity.clamp(0.0, 1.0);
    let cfg = NoirAtmosphereConfig {
        fog_density: fog_density.clamp(0.0005, 0.015),
        fog_height_falloff: fog_falloff.clamp(0.002, 0.10),
        fog_max_opacity: max_op,
        rain_intensity: rain_intensity.clamp(0.0, 1.5),
        low_mist_density: 0.045,
        ..NoirAtmosphereConfig::default()
    };
    let cam = Vec3::new(cam_pos[0], cam_pos[1].clamp(-20.0, 200.0), cam_pos[2]);
    let wpos = Vec3::new(world_pos[0], world_pos[1].clamp(-20.0, 200.0), world_pos[2]);
    let fog = eval_noir_height_fog(cam, wpos, &cfg);
    if !fog.optical_depth.is_finite()
        || fog.optical_depth < 0.0
        || !fog.opacity.is_finite()
        || fog.opacity < 0.0
        || fog.opacity > 1.0
        || fog.opacity > max_op + 1e-6
    {
        return Err(format!("eval_noir_height_fog out of bounds: {fog:?}"));
    }
    if !fog.fog_color.is_finite()
        || fog.fog_color.x < 0.0
        || fog.fog_color.y < 0.0
        || fog.fog_color.z < 0.0
    {
        return Err(format!(
            "eval_noir_height_fog invalid fog_color: {:?}",
            fog.fog_color
        ));
    }

    // 4. Searchlight RainBeam normalized attenuation in [0.0, 1.0] & wet puddle Fresnel in [0.0, 1.0].
    let light = NoirSearchlight {
        origin: Vec3::new(0.0, 24.0, 0.0),
        direction: Vec3::new(0.1, -0.9, -0.4).normalize(),
        color: Vec3::ONE,
        range_m: beam_range_m.clamp(10.0, 300.0),
        cone_tan: beam_cone_tan.clamp(0.02, 0.6),
        intensity: beam_intensity.clamp(0.0, 5.0),
        streak_speed: 2.6,
    };
    let probe_points = [
        wpos,
        light.origin + light.direction * (light.range_m * 0.4),
        light.origin - light.direction * 10.0,
        light.origin + light.direction * (light.range_m + 5.0),
    ];
    for pt in probe_points {
        let beam = eval_searchlight_rain_beam(pt, cam, &light, &cfg, time_s);
        if !beam.is_finite()
            || beam.x < 0.0
            || beam.y < 0.0
            || beam.z < 0.0
            || (beam.x / 6.0) > 1.0 + 1e-6
            || (beam.y / 6.0) > 1.0 + 1e-6
            || (beam.z / 6.0) > 1.0 + 1e-6
        {
            return Err(format!(
                "Searchlight beam attenuation out of bounds: {beam:?}"
            ));
        }
    }
    let behind_beam = eval_searchlight_rain_beam(
        light.origin - light.direction * 8.0,
        cam,
        &light,
        &cfg,
        time_s,
    );
    let far_beam = eval_searchlight_rain_beam(
        light.origin + light.direction * (light.range_m + 5.0),
        cam,
        &light,
        &cfg,
        time_s,
    );
    if behind_beam != Vec3::ZERO || far_beam != Vec3::ZERO {
        return Err("Searchlight beam leaked behind origin or beyond range_m".into());
    }

    let puddle = eval_wet_puddle_ripple(
        Vec2::new(wpos.x, wpos.z),
        time_s,
        cfg.rain_intensity,
        cfg.wetness,
    );
    let fresnel = fresnel_schlick_noir(puddle.world_normal.y, 0.02);
    if !puddle.fresnel.is_finite()
        || !(0.0..=1.0).contains(&puddle.fresnel)
        || !fresnel.is_finite()
        || !(0.0..=1.0).contains(&fresnel)
    {
        return Err(format!(
            "Wet puddle Fresnel out of [0,1]: {}",
            puddle.fresnel
        ));
    }

    Ok(())
}

pub fn verify_noir_detail_culler_hysteresis_and_fog_bounds_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        if check_noir_detail_culler_hysteresis_and_fog_bounds(
            (i % 5) as u8,
            0.5 + (i % 6) as f32 * 0.45,
            4.0 + (i % 5) as f32 * 4.0,
            8.0 + (i % 4) as f32 * 6.0,
            [i as f32 * 3.0 - 20.0, 5.0 + (i % 7) as f32 * 10.0, 40.0],
            [
                i as f32 * 4.0 - 30.0,
                (i % 5) as f32 * 3.0,
                -50.0 - i as f32 * 8.0,
            ],
            0.001 + (i % 5) as f32 * 0.003,
            0.005 + (i % 4) as f32 * 0.015,
            0.5 + (i % 6) as f32 * 0.1,
            (i % 4) as f32 * 0.4,
            (i % 5) as f32 * 1.1,
            30.0 + (i % 6) as f32 * 35.0,
            0.05 + (i % 4) as f32 * 0.08,
            i as f32 * 0.35,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave13_noir_detail_culler_hysteresis_and_fog_bounds".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 88 (Wave 13.2): Cyberware Capacity, OS Exclusivity & Sandevistan dt
// ============================================================================

fn build_test_asc() -> AbilitySystemComponent {
    let mut attrs = AttributeSet::new();
    attrs.define("Health", 200.0, 0.0, 1000.0);
    attrs.define("Armor", 50.0, 0.0, 2000.0);
    attrs.define("MoveSpeed", 6.0, 0.0, 25.0);
    AbilitySystemComponent::new(attrs)
}

/// Validates that [`CyberwareLoadout`] never exceeds `max_cyberware_capacity`, never allows
/// two `OperatingSystem` implants simultaneously, and [`SandevistanTimeGraph`] yields
/// independent, finite, non-negative `effective_dt` values across entities.
#[allow(clippy::too_many_arguments)]
pub fn check_cyberware_capacity_os_exclusivity_and_sandevistan_dt(
    max_capacity: u32,
    ops: &[(u8, u8, u8, u32)],
    global_dilation: f32,
    player_time_scale: f32,
    enemy_personal_scale: f32,
    duration_s: f32,
    raw_dt: f32,
    step_count: usize,
) -> Result<(), String> {
    let cap = max_capacity.clamp(5, 160);
    let mut loadout = CyberwareLoadout::new(cap);
    let mut asc = build_test_asc();

    let slots = CyberwareSlot::ALL;
    let os_kinds = [
        OperatingSystemKind::Sandevistan,
        OperatingSystemKind::Cyberdeck,
        OperatingSystemKind::Berserk,
    ];

    let check_loadout_invariants = |l: &CyberwareLoadout| -> Result<(), String> {
        if l.allocated_capacity() > l.max_cyberware_capacity {
            return Err(format!(
                "CyberwareLoadout allocated {} > max_cyberware_capacity {}",
                l.allocated_capacity(),
                l.max_cyberware_capacity
            ));
        }
        let os_slot_count = l.installed_in_slot(CyberwareSlot::OperatingSystem).len();
        let total_os_tagged = l
            .installed
            .values()
            .flatten()
            .filter(|cw| cw.slot == CyberwareSlot::OperatingSystem || cw.os_kind.is_some())
            .count();
        if os_slot_count > 1 || total_os_tagged > 1 {
            return Err(format!(
                "OS exclusivity violated: os_slot_count={os_slot_count}, total_os_tagged={total_os_tagged}"
            ));
        }
        Ok(())
    };

    check_loadout_invariants(&loadout)?;

    let mut installed_ids: Vec<String> = Vec::new();
    for (idx, &(op_kind, slot_raw, os_raw, cost_raw)) in ops.iter().enumerate() {
        let slot = slots[slot_raw as usize % slots.len()];
        let os_kind = os_kinds[os_raw as usize % os_kinds.len()];
        let cost = cost_raw.clamp(0, cap.saturating_add(40));
        let id = format!("cw_{idx}_{}", op_kind % 7);

        match op_kind % 4 {
            0 | 1 => {
                let mut implant = CyberwareImplant::new(&id, format!("Implant {idx}"), slot, cost)
                    .with_modifier("Armor", ModifierOp::Add, 10.0);
                if slot == CyberwareSlot::OperatingSystem {
                    implant = implant.with_os_kind(os_kind);
                }

                let prev_alloc = loadout.allocated_capacity();
                let prev_os = loadout.active_os_kind();
                let res = loadout.equip(implant, &mut asc);
                match res {
                    Ok(()) => {
                        installed_ids.push(id);
                    }
                    Err(CyberwareError::CapacityExceeded { .. })
                    | Err(CyberwareError::OperatingSystemConflict { .. })
                    | Err(CyberwareError::SlotFull { .. })
                    | Err(CyberwareError::DuplicateImplant(_)) => {
                        if loadout.allocated_capacity() != prev_alloc
                            || loadout.active_os_kind() != prev_os
                        {
                            return Err("Failed equip mutated loadout state".into());
                        }
                    }
                    Err(other) => {
                        return Err(format!("Unexpected CyberwareError on equip: {other}"));
                    }
                }
            }
            2 => {
                // Attack OperatingSystem mutual exclusivity with replace_slot or conflicting equip.
                let mut second_os = CyberwareImplant::new(
                    format!("os_probe_{idx}"),
                    "OS Probe",
                    CyberwareSlot::OperatingSystem,
                    cost,
                )
                .with_os_kind(os_kind);
                if loadout.active_operating_system().is_some() {
                    let prev_alloc = loadout.allocated_capacity();
                    let conflict_res = loadout.equip(second_os.clone(), &mut asc);
                    if conflict_res.is_ok() {
                        return Err("Equipped two OperatingSystem implants simultaneously!".into());
                    }
                    if loadout.allocated_capacity() != prev_alloc {
                        return Err("Conflicting OS equip mutated capacity".into());
                    }
                    // Also verify atomic replace_slot preserves capacity cap.
                    second_os.id = format!("os_replace_{idx}");
                    let _ = loadout.replace_slot(
                        CyberwareSlot::OperatingSystem,
                        0,
                        second_os,
                        &mut asc,
                    );
                } else {
                    let _ = loadout.equip(second_os, &mut asc);
                }
            }
            _ => {
                if let Some(rem_id) = installed_ids.pop() {
                    let _ = loadout.unequip(&rem_id, &mut asc);
                }
            }
        }

        check_loadout_invariants(&loadout)?;
    }

    // 2. SandevistanTimeGraph independent per-entity non-negative effective_dt.
    let mut graph = SandevistanTimeGraph::new();
    let player_id = 1_u64;
    let enemy_id = 2_u64;
    let proj_id = 3_u64;
    let boss_id = 4_u64;

    graph.register_entity(player_id, TimeScaleCategory::Player);
    graph.register_entity(enemy_id, TimeScaleCategory::Enemy);
    graph.register_entity(proj_id, TimeScaleCategory::Projectile);
    graph.register_entity(boss_id, TimeScaleCategory::BossCounterSandevistan);

    let g_dil = global_dilation.clamp(0.05, 0.90);
    let p_scale = player_time_scale.clamp(0.5, 1.5);
    let e_scale = enemy_personal_scale.clamp(0.25, 2.0);
    let dur = duration_s.clamp(0.1, 10.0);
    let dt = raw_dt.clamp(0.001, 0.1);

    graph.set_personal_time_scale(enemy_id, e_scale, false);
    graph.activate_sandevistan(player_id, g_dil, p_scale, dur);
    graph.apply_timed_override(
        enemy_id,
        TimedTimeDilation {
            reason: "quickhack_cripple".into(),
            scale: 0.6,
            ignore_global: false,
            remaining_s: dur * 0.5,
            use_real_time: false,
        },
    );

    // Non-positive and non-finite raw_dt must yield exact 0.0 without NaN propagation.
    for edge_dt in [0.0_f32, -0.016, f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        for eid in [player_id, enemy_id, proj_id, boss_id, 999] {
            let eff = graph.effective_dt(eid, edge_dt);
            if !eff.is_finite() || eff != 0.0 {
                return Err(format!(
                    "SandevistanTimeGraph::effective_dt({eid}, {edge_dt}) = {eff} != 0.0"
                ));
            }
        }
    }

    // Verify independent dilation rates while Sandevistan is active.
    let p_eff = graph.effective_dt(player_id, dt);
    let e_eff = graph.effective_dt(enemy_id, dt);
    let proj_eff = graph.effective_dt(proj_id, dt);
    let boss_eff = graph.effective_dt(boss_id, dt);

    if (p_eff - dt * p_scale).abs() > 1e-5 {
        return Err(format!(
            "Player effective_dt {p_eff} != expected {}",
            dt * p_scale
        ));
    }
    // Enemy is affected by global dilation * timed override (0.6) while Sandevistan is active.
    if (e_eff - dt * g_dil * 0.6).abs() > 1e-5 {
        return Err(format!(
            "Enemy effective_dt {e_eff} != expected {}",
            dt * g_dil * 0.6
        ));
    }
    if !proj_eff.is_finite() || proj_eff < 0.0 || !boss_eff.is_finite() || boss_eff < 0.0 {
        return Err("Projectile or Boss effective_dt non-finite or negative".into());
    }

    let steps = step_count.clamp(1, 240);
    for _ in 0..steps {
        graph.advance(dt);
        for eid in [player_id, enemy_id, proj_id, boss_id, 999] {
            let eff = graph.effective_dt(eid, dt);
            if !eff.is_finite() || eff < 0.0 {
                return Err(format!(
                    "SandevistanTimeGraph::effective_dt({eid}) became invalid: {eff}"
                ));
            }
        }
    }

    // Advance beyond duration to ensure clean expiration back to global_dilation == 1.0.
    graph.advance(dur + 1.0);
    if graph.is_global_dilated() || (graph.global_dilation - 1.0).abs() > 1e-6 {
        return Err(format!(
            "Sandevistan global_dilation did not reset to 1.0: {}",
            graph.global_dilation
        ));
    }

    Ok(())
}

pub fn verify_cyberware_capacity_os_exclusivity_and_sandevistan_dt_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let ops: Vec<(u8, u8, u8, u32)> = (0..18)
            .map(|k| {
                (
                    ((k + i) % 4) as u8,
                    ((k * 3 + i) % 7) as u8,
                    ((k + i) % 3) as u8,
                    4 + ((k * 7 + i) % 32) as u32,
                )
            })
            .collect();
        if check_cyberware_capacity_os_exclusivity_and_sandevistan_dt(
            30 + (i as u32 % 5) * 15,
            &ops,
            0.15 + (i % 4) as f32 * 0.15,
            0.85 + (i % 3) as f32 * 0.15,
            0.5 + (i % 4) as f32 * 0.25,
            0.5 + (i % 4) as f32 * 0.5,
            1.0 / 60.0,
            40 + i * 2,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave13_cyberware_capacity_os_exclusivity_and_sandevistan_dt".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 89 (Wave 13.3): NXRS Static Recomp W^X Guard & iMUSE Beat Quantization
// ============================================================================

/// Validates that [`GuestPagedMemory`] strictly rejects `W+X` simultaneous mappings/protections
/// and handles arbitrary unmapped or out-of-bounds accesses without panicking, and that
/// [`ImuseDirector`] keeps all vertical stem gains finite in `[0.0, 1.0]` with exact beat/bar
/// quantization.
#[allow(clippy::too_many_arguments)]
pub fn check_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize(
    isa_idx: u8,
    base_page: u64,
    probe_addrs: &[u64],
    payload_word: u32,
    sample_rate: u32,
    bpm: f64,
    beats_per_bar: u32,
    intensities: &[f32],
    slew_ms: f32,
    quantize_mode: u8,
) -> Result<(), String> {
    // 1. GuestPagedMemory W^X & unmapped-access guard.
    let isas = [
        GuestIsa::X86_32,
        GuestIsa::Mips64N64,
        GuestIsa::Ppc64Xenon,
        GuestIsa::Arm64Aarch64,
    ];
    let isa = isas[isa_idx as usize % isas.len()];
    let mut mem = GuestPagedMemory::new(isa);
    if mem.wx_policy() != WxPolicy::Strict {
        return Err("GuestPagedMemory::new must default to WxPolicy::Strict".into());
    }

    let page_size = mem.page_size();
    // Align to page boundary within safe guest virtual space.
    let rw_base = ((base_page % 1024) + 1) * page_size;
    let rx_base = rw_base + page_size * 4;

    // Simultaneous W+X mapping must be strictly rejected!
    for wx_perm in [PagePermissions::WRITE_EXECUTE, PagePermissions::RWX] {
        let wx_res = mem.map_region(rw_base, page_size, wx_perm, MemoryRegionTag::Code);
        if !matches!(wx_res, Err(MemoryFault::WriteExecuteViolation { .. })) {
            return Err(format!(
                "map_region accepted W+X perms {wx_perm:?}: {wx_res:?}"
            ));
        }
        if mem.page_count() != 0 {
            return Err("Failed W+X map_region mutated page_count".into());
        }
    }

    // Valid RW and RX mappings succeed.
    mem.map_region(
        rw_base,
        page_size,
        PagePermissions::READ_WRITE,
        MemoryRegionTag::Data,
    )
    .map_err(|e| format!("RW map_region failed: {e}"))?;
    mem.map_region(
        rx_base,
        page_size,
        PagePermissions::READ_EXECUTE,
        MemoryRegionTag::Code,
    )
    .map_err(|e| format!("RX map_region failed: {e}"))?;

    // Upgrading an existing RW or RX region to W+X must be rejected and preserve permissions.
    for wx_perm in [PagePermissions::WRITE_EXECUTE, PagePermissions::RWX] {
        let p_rw = mem.protect_region(rw_base, page_size, wx_perm);
        let p_rx = mem.protect_region(rx_base, page_size, wx_perm);
        if !matches!(p_rw, Err(MemoryFault::WriteExecuteViolation { .. }))
            || !matches!(p_rx, Err(MemoryFault::WriteExecuteViolation { .. }))
        {
            return Err("protect_region allowed W+X transition!".into());
        }
    }
    if mem.query_page(rw_base).map(|p| p.permissions) != Some(PagePermissions::READ_WRITE)
        || mem.query_page(rx_base).map(|p| p.permissions) != Some(PagePermissions::READ_EXECUTE)
    {
        return Err("Rejected W+X protect_region corrupted page permissions".into());
    }

    // Write on RX page and Execute on RW page must fail with PermissionDenied.
    if !matches!(
        mem.write_u32(rx_base, payload_word),
        Err(MemoryFault::PermissionDenied {
            access: MemoryAccessKind::Write,
            ..
        })
    ) {
        return Err("Writing to READ_EXECUTE page did not return PermissionDenied".into());
    }
    if !matches!(
        mem.fetch_instruction_u32(rw_base),
        Err(MemoryFault::PermissionDenied {
            access: MemoryAccessKind::Execute,
            ..
        })
    ) {
        return Err("Executing READ_WRITE page did not return PermissionDenied".into());
    }

    // Valid RW roundtrip honors ISA endianness.
    mem.write_u32(rw_base + 16, payload_word)
        .map_err(|e| format!("write_u32 on RW failed: {e}"))?;
    let read_back = mem
        .read_u32(rw_base + 16)
        .map_err(|e| format!("read_u32 on RW failed: {e}"))?;
    if read_back != payload_word {
        return Err(format!(
            "RW u32 roundtrip mismatch: {read_back:#x} != {payload_word:#x}"
        ));
    }
    let mut raw_bytes = [0u8; 4];
    mem.read_bytes(rw_base + 16, &mut raw_bytes)
        .map_err(|e| format!("read_bytes failed: {e}"))?;
    let expected_bytes = match isa.endianness() {
        Endian::Little => payload_word.to_le_bytes(),
        Endian::Big => payload_word.to_be_bytes(),
    };
    if raw_bytes != expected_bytes {
        return Err("GuestPagedMemory endianness mismatch".into());
    }

    // Arbitrary unmapped / overflow probes never panic.
    let unmapped_rw_end = rw_base + page_size;
    let unmapped_rx_end = rx_base + page_size;
    for &addr in probe_addrs
        .iter()
        .chain(&[0_u64, u64::MAX, unmapped_rw_end - 2, unmapped_rx_end])
    {
        // Avoid probing inside our two mapped pages for unmapped assertion; test mapped vs unmapped safely.
        let in_rw = addr >= rw_base && addr < unmapped_rw_end;
        let in_rx = addr >= rx_base && addr < unmapped_rx_end;
        let _ = mem.read_u8(addr);
        let _ = mem.write_u8(addr, 0xAA);
        let _ = mem.fetch_instruction_u32(addr);
        if !in_rw && !in_rx {
            let r = mem.read_u32(addr);
            if r.is_ok() {
                return Err(format!(
                    "Unmapped read_u32 unexpectedly succeeded at {addr:#x}"
                ));
            }
        }
    }

    // 2. ImuseDirector beat/bar quantization & stem gains in [0.0, 1.0].
    let sr = sample_rate.clamp(8_000, 96_000);
    let tempo = bpm.clamp(40.0, 240.0);
    let bpb = beats_per_bar.clamp(1, 12);
    let mut director = ImuseDirector::new(sr, tempo, bpb)
        .map_err(|e| format!("ImuseDirector::new failed: {e}"))?;
    director.set_stem_slew_ms(slew_ms.clamp(0.0, 500.0));

    let make_cue = |name: &str, freq_base: f32| {
        let len = (sr as usize / 10).max(256);
        let mk_stem = |role: StemRole, rule: StemMixRule, mult: f32| {
            let pcm: Vec<[f32; 2]> = (0..len)
                .map(|k| {
                    let s = ((k as f32) * freq_base * mult * 0.0005).sin() * 0.25;
                    [s, -s]
                })
                .collect();
            MusicStem::new(role, Arc::new(pcm), rule)
        };
        MusicCue::new(
            name,
            vec![
                mk_stem(StemRole::ExploreStem, StemMixRule::explore(), 1.0),
                mk_stem(
                    StemRole::StealthPulseStem,
                    StemMixRule::stealth_pulse(),
                    1.5,
                ),
                mk_stem(
                    StemRole::CombatPercussionStem,
                    StemMixRule::combat_percussion(),
                    2.0,
                ),
                mk_stem(StemRole::BossChoirStem, StemMixRule::boss_choir(), 3.0),
            ],
        )
    };

    director
        .register_cue(make_cue("explore", 220.0))
        .map_err(|e| format!("register explore failed: {e}"))?;
    director
        .register_cue(make_cue("combat", 330.0))
        .map_err(|e| format!("register combat failed: {e}"))?;
    director
        .start_cue("explore")
        .map_err(|e| format!("start_cue failed: {e}"))?;

    let roles = [
        StemRole::ExploreStem,
        StemRole::StealthPulseStem,
        StemRole::CombatPercussionStem,
        StemRole::BossChoirStem,
    ];

    let mut block = vec![[0.0_f32; 2]; 512];
    for (idx, &inten) in intensities.iter().enumerate() {
        director.set_intensity(inten);
        if idx == 0 {
            let quant = match quantize_mode % 3 {
                0 => TransitionQuantize::NextBeat { crossfade_ms: 25.0 },
                1 => TransitionQuantize::NextBar { crossfade_ms: 25.0 },
                _ => TransitionQuantize::ImmediateCrossfade { crossfade_ms: 25.0 },
            };
            let pos_before = director.current_sample_pos();
            let sched = director
                .request_transition("combat", quant)
                .map_err(|e| format!("request_transition failed: {e}"))?;
            match quant {
                TransitionQuantize::NextBeat { .. } | TransitionQuantize::NextBar { .. } => {
                    if sched <= pos_before {
                        return Err(format!(
                            "Quantized transition trigger {sched} <= current_sample_pos {pos_before}"
                        ));
                    }
                }
                TransitionQuantize::ImmediateCrossfade { .. } => {
                    if sched != pos_before {
                        return Err("ImmediateCrossfade trigger != current_sample_pos".into());
                    }
                }
            }
            let stinger = StingerClip::new("ping", Arc::new(vec![[0.3, 0.3]; 64]));
            let st_q = match quantize_mode % 3 {
                0 => StingerQuantize::NextBeat,
                1 => StingerQuantize::NextBar,
                _ => StingerQuantize::Immediate,
            };
            let st_sched = director
                .trigger_stinger(stinger, st_q)
                .map_err(|e| format!("trigger_stinger failed: {e}"))?;
            if matches!(st_q, StingerQuantize::NextBeat | StingerQuantize::NextBar)
                && st_sched <= pos_before
            {
                return Err("Quantized stinger did not schedule strictly in the future".into());
            }
        }

        director.render_block(&mut block);

        for &sample in &block {
            if !sample[0].is_finite()
                || !sample[1].is_finite()
                || !(-1.0..=1.0).contains(&sample[0])
                || !(-1.0..=1.0).contains(&sample[1])
            {
                return Err(format!("ImuseDirector rendered invalid sample: {sample:?}"));
            }
        }

        for role in roles {
            let gain = director
                .active_stem_gain(role)
                .ok_or_else(|| format!("Missing stem gain for {role:?}"))?;
            if !gain.is_finite() || !(0.0..=1.0).contains(&gain) {
                return Err(format!(
                    "ImuseDirector stem gain for {role:?} out of [0.0, 1.0]: {gain}"
                ));
            }
        }

        let mpos = director.musical_position();
        if mpos.beat >= bpb
            || !mpos.sub_beat_phase.is_finite()
            || mpos.sub_beat_phase < 0.0
            || mpos.sub_beat_phase >= 1.0
        {
            return Err(format!("Invalid MusicalPosition: {mpos:?}"));
        }
    }

    // Verify any remaining quantized transition activates at exact scheduled sample when advanced to it.
    if let Some((_cue_name, trig_sample)) = director.pending_transition() {
        let delta = trig_sample.saturating_sub(director.current_sample_pos()) as usize;
        if delta < 250_000 {
            let mut advance_buf = vec![[0.0_f32; 2]; delta + 1];
            director.render_block(&mut advance_buf);
            let events = director.drain_events();
            if !events.iter().any(|ev| {
                matches!(ev, ImuseEvent::CueTransitionTriggered { sample_pos, .. } if *sample_pos == trig_sample)
            }) {
                return Err(format!(
                    "Quantized transition did not fire at exact trigger_sample={trig_sample}"
                ));
            }
        }
    }

    Ok(())
}

pub fn verify_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let probes = [
            0_u64,
            0x0FFF,
            0xDEAD_BEEF_0000,
            u64::MAX - 2,
            0x1000_0000 + (i as u64) * 17,
        ];
        let intensities = [-0.5, (i % 5) as f32 * 0.25, 0.85, 1.5, f32::NAN, 0.2];
        if check_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize(
            (i % 4) as u8,
            1 + (i as u64) * 3,
            &probes,
            0xA55A_1234 ^ (i as u32),
            if i % 2 == 0 { 48_000 } else { 44_100 },
            90.0 + (i % 6) as f64 * 15.0,
            1 + (i as u32 % 7),
            &intensities,
            10.0 + (i % 5) as f32 * 15.0,
            (i % 3) as u8,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave13_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 90 (Wave 13.4): SABLE/KITE Tether Auto-Recall & Melee Knockback Monotonicity
// ============================================================================

/// Validates that [`KiteDroneController`] auto-recalls to [`KiteDroneState::ReturningToDock`]
/// whenever exceeding `max_tether_range_m` or reaching `0.0` battery, [`SableSpinnerRig`]
/// snapshot/rollback is bit-exact, and [`SmashDiKnockback`] increases monotonically with
/// target `percent`.
#[allow(clippy::too_many_arguments)]
pub fn check_sable_kite_tether_recall_and_melee_knockback_monotonic(
    max_tether_range_m: f32,
    exceed_distance_m: f32,
    dt_s: f32,
    initial_state_idx: u8,
    percent_lo: f32,
    delta_percent: f32,
    damage: f32,
    weight: f32,
    growth: f32,
    base_kb: f32,
    launch_angle_deg: f32,
    di_stick: [f32; 2],
) -> Result<(), String> {
    let dt = dt_s.clamp(0.004, 0.04);
    let spinner_pos = Vec3::new(0.0, 3.0, 0.0);
    let range = max_tether_range_m.clamp(20.0, 250.0);
    let exceed = exceed_distance_m.clamp(5.0, 120.0);

    let make_airborne_state = |idx: u8| match idx % 4 {
        0 => KiteDroneState::Launching,
        1 => KiteDroneState::OrbitingSpinner,
        2 => KiteDroneState::PursuingSuspect(Vec3::new(10.0, 2.0, 0.0)),
        _ => KiteDroneState::TetheredScan,
    };

    // 1a. KITE tether range breach auto-recall.
    let feel = KiteDroneFeelSpec {
        max_tether_range_m: range,
        ..KiteDroneFeelSpec::default()
    };
    let mut drone_range = KiteDroneController::new(spinner_pos, feel);
    drone_range.state = make_airborne_state(initial_state_idx);
    drone_range.battery = 1.0;
    drone_range.position = spinner_pos + Vec3::new(range + exceed, 2.0, 0.0);
    let tel_range = drone_range.step(
        dt,
        KiteDroneInput::default(),
        spinner_pos,
        Quat::IDENTITY,
        Vec3::ZERO,
    );
    if !tel_range.tether_breached
        || !tel_range.auto_recall_triggered
        || tel_range.state != KiteDroneState::ReturningToDock
    {
        return Err(format!(
            "KITE failed tether breach auto-recall (range={range}, exceed={exceed}): {tel_range:?}"
        ));
    }

    // 1b. KITE 0 battery auto-recall.
    let mut drone_bat = KiteDroneController::new(spinner_pos, feel);
    drone_bat.state = make_airborne_state(initial_state_idx);
    drone_bat.battery = 0.0;
    drone_bat.position = spinner_pos + Vec3::new(6.0, 3.0, 0.0);
    let tel_bat = drone_bat.step(
        dt,
        KiteDroneInput::default(),
        spinner_pos,
        Quat::IDENTITY,
        Vec3::ZERO,
    );
    if !tel_bat.low_battery_triggered
        || !tel_bat.auto_recall_triggered
        || tel_bat.state != KiteDroneState::ReturningToDock
    {
        return Err(format!("KITE failed 0-battery auto-recall: {tel_bat:?}"));
    }

    // 1c. SABLE spinner finite kinematics & rollback bit-exactness.
    let world = PhysicsWorldState::new();
    let mut spinner = SableSpinnerRig::new(spinner_pos, SableSpinnerFeelSpec::default());
    let drive = SableSpinnerInput {
        throttle: 0.75,
        strafe: -0.25,
        siren_overdrive: true,
        ..SableSpinnerInput::default()
    };
    for _ in 0..8 {
        let s_tel = spinner.step(dt, drive, &world);
        if !spinner.position.is_finite()
            || !spinner.linear_velocity.is_finite()
            || !s_tel.repulsor_force_n.is_finite()
        {
            return Err("SableSpinnerRig produced non-finite state".into());
        }
    }
    let snap = spinner.capture_snapshot();
    let snap_hash = spinner.state_hash();
    for _ in 0..8 {
        spinner.step(dt, drive, &world);
    }
    let end_hash = spinner.state_hash();
    spinner.restore_snapshot(snap);
    if spinner.state_hash() != snap_hash {
        return Err("SableSpinnerRig restore_snapshot failed hash match".into());
    }
    for _ in 0..8 {
        spinner.step(dt, drive, &world);
    }
    if spinner.state_hash() != end_hash {
        return Err("SableSpinnerRig rollback replay diverged".into());
    }

    // 2. Melee canonical knockback monotonicity wrt target percent & +-18 deg DI bounds.
    let p_lo = percent_lo.clamp(0.0, 999.0);
    let dp = delta_percent.clamp(0.0, 500.0);
    let p_hi = p_lo + dp;
    let dmg = damage.clamp(0.0, 200.0);
    let wt = weight.clamp(40.0, 250.0);
    let kbg = growth.clamp(0.0, 3.0);
    let bkb = base_kb.clamp(0.0, 200.0);

    let kb_lo = SmashDiKnockback::canonical_knockback(p_lo, dmg, wt, kbg, bkb);
    let kb_hi = SmashDiKnockback::canonical_knockback(p_hi, dmg, wt, kbg, bkb);
    if !kb_lo.is_finite() || !kb_hi.is_finite() || kb_lo < 0.0 || kb_hi < kb_lo {
        return Err(format!(
            "Melee knockback not monotonic: p_lo={p_lo}->kb={kb_lo}, p_hi={p_hi}->kb={kb_hi}"
        ));
    }
    if kbg > 1e-4 && dp > 1e-3 && kb_hi <= kb_lo {
        return Err(format!(
            "Melee knockback failed strict increase for growth={kbg}, dp={dp}: {kb_lo} -> {kb_hi}"
        ));
    }

    let solver = SmashDiKnockback::new(SmashDiConfig::default());
    let stick = Vec2::new(di_stick[0].clamp(-1.0, 1.0), di_stick[1].clamp(-1.0, 1.0));
    let atk_lo = SmashAttackSpec {
        percent: p_lo,
        damage: dmg,
        weight: wt,
        growth: kbg,
        base: bkb,
        launch_angle_deg: launch_angle_deg.clamp(0.0, 180.0),
        attacker_facing: 1.0,
        hitlag_ticks: 6,
    };
    let atk_hi = SmashAttackSpec {
        percent: p_hi,
        ..atk_lo
    };
    let sol_lo = solver.solve(atk_lo, &[], stick);
    let sol_hi = solver.solve(atk_hi, &[], stick);
    let max_di_rad = solver.config.max_di_angle_deg.to_radians() + 1e-4;
    if !sol_lo.launch_velocity.is_finite()
        || !sol_hi.launch_velocity.is_finite()
        || sol_lo.di_angle_offset_rad.abs() > max_di_rad
        || sol_hi.di_angle_offset_rad.abs() > max_di_rad
        || sol_hi.launch_velocity.length() + 1e-4 < sol_lo.launch_velocity.length()
    {
        return Err(format!(
            "SmashDiKnockback::solve invalid or non-monotonic: lo={sol_lo:?}, hi={sol_hi:?}"
        ));
    }

    Ok(())
}

pub fn verify_sable_kite_tether_recall_and_melee_knockback_monotonic_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        if check_sable_kite_tether_recall_and_melee_knockback_monotonic(
            30.0 + (i % 6) as f32 * 25.0,
            5.0 + (i % 5) as f32 * 12.0,
            1.0 / 60.0 + (i % 3) as f32 * 0.005,
            (i % 4) as u8,
            (i % 10) as f32 * 18.0,
            1.0 + (i % 7) as f32 * 15.0,
            5.0 + (i % 5) as f32 * 4.5,
            70.0 + (i % 6) as f32 * 15.0,
            0.5 + (i % 4) as f32 * 0.35,
            10.0 + (i % 4) as f32 * 12.0,
            25.0 + (i % 5) as f32 * 15.0,
            [((i % 3) as f32 - 1.0) * 0.8, ((i % 2) as f32) * 0.9],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave13_sable_kite_tether_recall_and_melee_knockback_monotonic".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 91 (Wave 13.5): Factorio O(1) Belt FIFO Conservation & KOTOR Co-op Vote
// ============================================================================

/// Validates that [`BeltTransportLine`] strictly conserves exact item count, slot-gap sum,
/// and FIFO order across arbitrary sequences of `try_push_back`, `advance`, and `try_pop_front`,
/// and that [`CinematicDlgSession`] co-op reply voting obeys skill gates and deterministic
/// tie-breaking across all [`CoopVoteTieBreak`] policies.
pub fn check_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote(
    total_slots: u32,
    belt_ops: &[(u8, u32)],
    tie_break_idx: u8,
    player_votes: &[u8],
    persuade_rank: i32,
) -> Result<(), String> {
    // 1. BeltTransportLine exact FIFO & item/slot conservation vs VecDeque oracle.
    let slots = total_slots.clamp(1, 256);
    let mut belt = BeltTransportLine::new(slots);
    let mut oracle: VecDeque<u32> = VecDeque::new();
    let mut expected_pushed = 0_u64;
    let mut expected_popped = 0_u64;

    for (step_idx, &(op_raw, arg)) in belt_ops.iter().enumerate() {
        match op_raw % 3 {
            0 => {
                let item_id = arg;
                let pushed = belt.try_push_back(item_id);
                if pushed {
                    oracle.push_back(item_id);
                    expected_pushed += 1;
                } else if belt.tail_gap() != 0 {
                    return Err(format!(
                        "try_push_back returned false at step {step_idx} despite tail_gap={}",
                        belt.tail_gap()
                    ));
                }
            }
            1 => {
                let steps = arg % (slots + 4);
                let _ = belt.advance(steps);
            }
            _ => {
                let popped = belt.try_pop_front();
                if let Some(got_id) = popped {
                    let exp_id = oracle.pop_front().ok_or_else(|| {
                        format!("Belt popped {got_id} at step {step_idx} when oracle was empty")
                    })?;
                    if got_id != exp_id {
                        return Err(format!(
                            "Belt FIFO violation at step {step_idx}: got {got_id}, expected {exp_id}"
                        ));
                    }
                    expected_popped += 1;
                } else if belt.is_front_ready() {
                    return Err(format!(
                        "try_pop_front returned None at step {step_idx} despite is_front_ready=true"
                    ));
                }
            }
        }

        if belt.len() != oracle.len()
            || belt.total_pushed() != expected_pushed
            || belt.total_popped() != expected_popped
            || (belt.len() as u64) != expected_pushed - expected_popped
            || (belt.len() as u32) > belt.total_slots()
        {
            return Err(format!(
                "Belt count conservation violated at step {step_idx}: belt.len={}, oracle.len={}",
                belt.len(),
                oracle.len()
            ));
        }

        let belt_items: Vec<u32> = belt.entries().iter().map(|e| e.item_id).collect();
        let oracle_items: Vec<u32> = oracle.iter().copied().collect();
        if belt_items != oracle_items {
            return Err(format!(
                "Belt FIFO order diverged at step {step_idx}: {belt_items:?} != {oracle_items:?}"
            ));
        }

        if belt.is_empty() {
            if belt.tail_gap() != belt.total_slots()
                || belt.head_gap() != belt.total_slots()
                || belt.internal_gap_sum() != 0
            {
                return Err(format!(
                    "Empty belt gap invariants violated at step {step_idx}"
                ));
            }
        } else {
            let slot_sum = belt
                .head_gap()
                .saturating_add(belt.internal_gap_sum())
                .saturating_add(belt.tail_gap())
                .saturating_add(belt.len() as u32);
            if slot_sum != belt.total_slots() {
                return Err(format!(
                    "Belt slot sum {slot_sum} != total_slots {} at step {step_idx}",
                    belt.total_slots()
                ));
            }
        }

        let positions = belt.item_positions();
        if positions.len() != belt.len() {
            return Err("Belt item_positions length mismatch".into());
        }
        for w in positions.windows(2) {
            if w[0].1 <= w[1].1 || w[0].1 >= belt.total_slots() {
                return Err(format!(
                    "Invalid belt item_positions ordering: {positions:?}"
                ));
            }
        }
    }

    // 2. KOTOR Co-op Reply Voting & Skill Gate Verification.
    let tie_break = match tie_break_idx % 3 {
        0 => CoopVoteTieBreak::LeaderWins,
        1 => CoopVoteTieBreak::EarliestVoter,
        _ => CoopVoteTieBreak::LowestReplyOrder,
    };

    let mut nodes = BTreeMap::new();
    nodes.insert(
        "root".into(),
        DlgEntryNode {
            id: "root".into(),
            speaker_tag: "Bastila".into(),
            listener_tag: "Party".into(),
            text: "The Sith patrol is closing in.".into(),
            camera_cut: CameraCutSpec::default(),
            duration_secs: 2.0,
            skippable: true,
            replies: vec![
                DlgReplyOption {
                    id: "r0".into(),
                    text: "Hold the perimeter.".into(),
                    next_entry_id: None,
                    skill_gate: None,
                    alignment_shift: 2,
                    influence_delta: 1,
                    set_flag: Some("held_perimeter".into()),
                },
                DlgReplyOption {
                    id: "r1".into(),
                    text: "Fall back to the Ebon Hawk.".into(),
                    next_entry_id: None,
                    skill_gate: None,
                    alignment_shift: 0,
                    influence_delta: 0,
                    set_flag: None,
                },
                DlgReplyOption {
                    id: "r2_persuade".into(),
                    text: "Convince them to stand down.".into(),
                    next_entry_id: None,
                    skill_gate: Some(SkillCheckGate {
                        skill: KotorSkill::Persuade,
                        min_rank: 5,
                        show_tag_prefix: true,
                    }),
                    alignment_shift: 5,
                    influence_delta: 2,
                    set_flag: Some("persuaded_patrol".into()),
                },
            ],
        },
    );

    let n_players = player_votes.len().clamp(2, 5);
    let participants: Vec<String> = (0..n_players).map(|p| format!("p{p}")).collect();
    let vote_cfg = CoopDialogueVoteConfig {
        participants: participants.clone(),
        leader_id: participants[0].clone(),
        tie_break,
        vote_timeout_secs: 10.0,
    };
    let mut session = CinematicDlgSession::new("root", nodes, vote_cfg)
        .map_err(|e| format!("CinematicDlgSession::new failed: {e}"))?;

    let mut skills = BTreeMap::new();
    skills.insert(KotorSkill::Persuade, persuade_rank.clamp(0, 10));

    // Reject unknown participant vote.
    if !matches!(
        session.cast_vote("intruder", "r0", &skills),
        Err(KotorImmersiveError::UnknownVoteParticipant(_))
    ) {
        return Err("CinematicDlgSession accepted vote from unknown participant".into());
    }

    // Skill check gating check.
    let gated_res = session.cast_vote(&participants[0], "r2_persuade", &skills);
    if persuade_rank.clamp(0, 10) < 5 {
        if !matches!(gated_res, Err(KotorImmersiveError::UnavailableDlgReply(..))) {
            return Err("Skill-gated reply succeeded below min_rank!".into());
        }
    } else if gated_res.is_err() {
        return Err(format!(
            "Skill-gated reply failed despite rank >= 5: {gated_res:?}"
        ));
    }

    let valid_replies: Vec<String> = session
        .available_replies(&skills)
        .into_iter()
        .map(|r| r.id.clone())
        .collect();

    let mut chosen_by_player: Vec<(String, String)> = Vec::with_capacity(n_players);
    for (idx, p) in participants.iter().enumerate() {
        let choice_raw = player_votes.get(idx).copied().unwrap_or(0) as usize;
        let reply_id = valid_replies[choice_raw % valid_replies.len()].clone();
        session
            .cast_vote(p, &reply_id, &skills)
            .map_err(|e| format!("cast_vote failed for {p}: {e}"))?;
        chosen_by_player.push((p.clone(), reply_id));
    }

    if !session.all_voted() {
        return Err("all_voted() returned false after every participant voted".into());
    }

    let tally = session
        .resolve_votes(false)
        .map_err(|e| format!("resolve_votes failed: {e}"))?
        .ok_or_else(|| "resolve_votes returned None when all_voted() == true".to_string())?;

    let counted_votes: usize = tally.votes_by_reply.values().map(Vec::len).sum();
    if counted_votes != participants.len() {
        return Err(format!(
            "Co-op vote tally count {counted_votes} != participants {}",
            participants.len()
        ));
    }

    // Verify deterministic winner against exact vote counts & tie-break policy.
    let max_votes = tally
        .votes_by_reply
        .values()
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    let top_replies: Vec<&String> = valid_replies
        .iter()
        .filter(|rid| {
            tally
                .votes_by_reply
                .get(*rid)
                .is_some_and(|v| v.len() == max_votes)
        })
        .collect();
    let expected_winner = if top_replies.len() == 1 {
        top_replies[0].clone()
    } else {
        match tie_break {
            CoopVoteTieBreak::LeaderWins => {
                let leader_choice = &chosen_by_player[0].1;
                if top_replies.contains(&leader_choice) {
                    leader_choice.clone()
                } else {
                    top_replies[0].clone()
                }
            }
            CoopVoteTieBreak::EarliestVoter => chosen_by_player
                .iter()
                .find(|(_, rid)| top_replies.contains(&rid))
                .map(|(_, rid)| rid.clone())
                .unwrap_or_else(|| top_replies[0].clone()),
            CoopVoteTieBreak::LowestReplyOrder => top_replies[0].clone(),
        }
    };
    if tally.winning_reply_id != expected_winner {
        return Err(format!(
            "Co-op tie-break ({tie_break:?}) chose '{}' instead of expected '{expected_winner}'",
            tally.winning_reply_id
        ));
    }

    Ok(())
}

pub fn verify_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;

    // Include a 10,000-slot Factorio O(1) conveyor stress case as case 0.
    let mut big_belt = BeltTransportLine::new(10_000);
    for id in 1..=200u32 {
        assert!(big_belt.try_push_back(id));
        big_belt.advance(1);
    }
    big_belt.advance(10_000);
    for id in 1..=200u32 {
        if big_belt.try_pop_front() != Some(id) {
            invariants_held = false;
        }
        big_belt.advance(1);
    }
    if !big_belt.is_empty() || big_belt.total_pushed() != 200 || big_belt.total_popped() != 200 {
        invariants_held = false;
    }
    cases_executed += 1;

    for i in 0..24usize {
        cases_executed += 1;
        let ops: Vec<(u8, u32)> = (0..40)
            .map(|k| (((k * 5 + i) % 3) as u8, ((k * 13 + i * 7) % 100) as u32))
            .collect();
        let votes = [(i % 3) as u8, ((i + 1) % 3) as u8, ((i + 2) % 3) as u8, 0];
        if check_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote(
            1 + (i as u32 % 16) * 4,
            &ops,
            (i % 3) as u8,
            &votes[..2 + (i % 3)],
            (i % 9) as i32,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave13_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 92 (Wave 13.6): FixedQ47_16 Deterministic Arithmetic & isqrt Bounds
// ============================================================================

fn oracle_round_shift_q16(product: i128) -> i128 {
    let half = 1_i128 << (Q47_16_FRAC_BITS - 1);
    if product >= 0 {
        (product + half) >> Q47_16_FRAC_BITS
    } else {
        -((-product + half) >> Q47_16_FRAC_BITS)
    }
}

/// Validates that [`FixedQ47_16`] `checked_mul`, `checked_div`, `checked_sqrt`/`sqrt`,
/// `checked_add`, `checked_sub`, and [`FixedVec3`] norms never overflow/panic across arbitrary
/// `i64` inputs, and satisfy exact `sqrt(x)^2 <= x` bounds.
pub fn check_fixed_q47_16_deterministic_arithmetic_and_isqrt(
    raw_a: i64,
    raw_b: i64,
    raw_c: i64,
) -> Result<(), String> {
    let a = FixedQ47_16::from_bits(raw_a);
    let b = FixedQ47_16::from_bits(raw_b);
    let c = FixedQ47_16::from_bits(raw_c);

    // 1. checked_mul exactness, commutativity, zero/one identities, zero panics.
    let mul_ab = a.checked_mul(b);
    let mul_ba = b.checked_mul(a);
    if mul_ab != mul_ba {
        return Err(format!("checked_mul not commutative for {raw_a}, {raw_b}"));
    }
    if a.checked_mul(FixedQ47_16::ZERO) != Some(FixedQ47_16::ZERO) {
        return Err(format!("a * 0 != 0 for {raw_a}"));
    }
    if a.checked_mul(FixedQ47_16::ONE) != Some(a) {
        return Err(format!("a * 1 != a for {raw_a}"));
    }
    let wide = (raw_a as i128) * (raw_b as i128);
    let expected_mul = oracle_round_shift_q16(wide);
    match mul_ab {
        Some(res) => {
            if (res.to_bits() as i128) != expected_mul {
                return Err(format!(
                    "checked_mul mismatch: got {}, expected {expected_mul}",
                    res.to_bits()
                ));
            }
        }
        None => {
            if expected_mul >= i64::MIN as i128 && expected_mul <= i64::MAX as i128 {
                return Err(format!(
                    "checked_mul returned None for in-range result {expected_mul}"
                ));
            }
        }
    }

    // 2. checked_div zero/one identities & zero-panic across arbitrary i64s.
    if a.checked_div(FixedQ47_16::ZERO).is_some() {
        return Err(format!("checked_div by zero returned Some for {raw_a}"));
    }
    if a.checked_div(FixedQ47_16::ONE) != Some(a) {
        return Err(format!("a / 1 != a for {raw_a}"));
    }
    if raw_b != 0 && FixedQ47_16::ZERO.checked_div(b) != Some(FixedQ47_16::ZERO) {
        return Err(format!("0 / b != 0 for {raw_b}"));
    }
    let _ = a.checked_div(b);
    let _ = a.saturating_div(b);

    // 3. checked_add / checked_sub / checked_neg / checked_abs never panic.
    let _ = a.checked_add(b);
    let _ = a.checked_sub(b);
    let _ = a.checked_neg();
    let _ = a.checked_abs();
    let _ = a.saturating_add(b);
    let _ = a.saturating_sub(b);
    let _ = a.saturating_mul(b);

    // 4. checked_sqrt & sqrt invariants: sqrt(x)^2 <= x < (sqrt(x) + eps)^2.
    if raw_a < 0 {
        if a.checked_sqrt().is_some() {
            return Err(format!("checked_sqrt returned Some for negative {raw_a}"));
        }
    } else {
        let root = a
            .checked_sqrt()
            .ok_or_else(|| format!("checked_sqrt returned None for non-negative {raw_a}"))?;
        if root != a.sqrt() || root.to_bits() < 0 {
            return Err(format!(
                "sqrt mismatch or negative root for {raw_a}: {root:?}"
            ));
        }
        let wide_sq = root.wide_mul(root);
        let scaled_x = (raw_a as i128) << Q47_16_FRAC_BITS;
        if wide_sq > scaled_x {
            return Err(format!(
                "isqrt upper bound violated: wide_sq={wide_sq} > scaled_x={scaled_x}"
            ));
        }
        let next_bits = (root.to_bits() as u128) + 1;
        let next_sq = next_bits * next_bits;
        if next_sq <= ((raw_a as u128) << Q47_16_FRAC_BITS) {
            return Err(format!(
                "isqrt lower bound violated: (root+1)^2={next_sq} <= scaled_x={scaled_x}"
            ));
        }
        // In Q47.16 checked_mul, rounding never exceeds `a` either!
        let sq = root
            .checked_mul(root)
            .ok_or_else(|| format!("root.checked_mul(root) overflowed for {raw_a}"))?;
        if sq > a {
            return Err(format!(
                "FixedQ47_16 sqrt(x)^2 > x: sqrt={root:?}, sq={sq:?}, x={a:?}"
            ));
        }
    }

    // 5. FixedVec3 length & normalize never panic on extreme i64s.
    let v = FixedVec3::new(a, b, c);
    let len = v.length();
    if len.to_bits() < 0 {
        return Err(format!("FixedVec3::length negative: {len:?}"));
    }
    let _ = v.normalize();

    Ok(())
}

pub fn verify_fixed_q47_16_deterministic_arithmetic_and_isqrt_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let edge_vals = [
        i64::MIN,
        i64::MIN + 1,
        -1_000_000_000_000,
        -65_536,
        -2,
        -1,
        0,
        1,
        2,
        3,
        65_536,
        1_000_000_000_000,
        i64::MAX - 1,
        i64::MAX,
    ];
    for &a in &edge_vals {
        for &b in &[i64::MIN, -65_536, -1, 0, 1, 65_536, i64::MAX] {
            cases_executed += 1;
            if check_fixed_q47_16_deterministic_arithmetic_and_isqrt(a, b, a ^ b).is_err() {
                invariants_held = false;
            }
        }
    }
    VerificationReceipt {
        suite_name: "wave13_fixed_q47_16_deterministic_arithmetic_and_isqrt".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 13)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Wave 13.1: Noir quality-tier monotonicity, culler hysteresis, fog opacity & beam bounds.
        #[test]
        fn prop_noir_detail_culler_hysteresis_and_fog_bounds(
            tier_idx in 0u8..5,
            detail_scale in 0.5f32..3.0,
            hysteresis_m in 2.0f32..40.0,
            fade_band_m in 2.0f32..60.0,
            cam_pos in prop::array::uniform3(-200.0f32..200.0),
            world_pos in prop::array::uniform3(-500.0f32..500.0),
            fog_density in 0.0005f32..0.015,
            fog_falloff in 0.002f32..0.10,
            fog_max_opacity in 0.0f32..1.0,
            rain_intensity in 0.0f32..1.5,
            beam_intensity in 0.0f32..5.0,
            beam_range_m in 10.0f32..300.0,
            beam_cone_tan in 0.02f32..0.6,
            time_s in 0.0f32..1000.0,
        ) {
            let res = check_noir_detail_culler_hysteresis_and_fog_bounds(
                tier_idx,
                detail_scale,
                hysteresis_m,
                fade_band_m,
                cam_pos,
                world_pos,
                fog_density,
                fog_falloff,
                fog_max_opacity,
                rain_intensity,
                beam_intensity,
                beam_range_m,
                beam_cone_tan,
                time_s,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 13.2: Cyberware capacity ceiling, OS mutual exclusivity & Sandevistan effective_dt.
        #[test]
        fn prop_cyberware_capacity_os_exclusivity_and_sandevistan_dt(
            max_capacity in 5u32..=160,
            ops in prop::collection::vec((0u8..4, 0u8..7, 0u8..3, 0u32..120), 1..=24),
            global_dilation in 0.05f32..0.90,
            player_time_scale in 0.5f32..1.5,
            enemy_personal_scale in 0.25f32..2.0,
            duration_s in 0.1f32..5.0,
            raw_dt in 0.001f32..0.05,
            step_count in 1usize..=64,
        ) {
            let res = check_cyberware_capacity_os_exclusivity_and_sandevistan_dt(
                max_capacity,
                &ops,
                global_dilation,
                player_time_scale,
                enemy_personal_scale,
                duration_s,
                raw_dt,
                step_count,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 13.3: GuestPagedMemory strict W^X guard + unmapped probes & iMUSE stem gains [0, 1].
        #[test]
        fn prop_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize(
            isa_idx in 0u8..4,
            base_page in 1u64..1024,
            probe_addrs in prop::collection::vec(any::<u64>(), 1..=16),
            payload_word in any::<u32>(),
            sample_rate in prop_oneof![Just(22_050u32), Just(44_100u32), Just(48_000u32)],
            bpm in 60.0f64..200.0,
            beats_per_bar in 1u32..=8,
            intensities in prop::collection::vec(-0.5f32..1.5, 1..=8),
            slew_ms in 0.0f32..200.0,
            quantize_mode in 0u8..3,
        ) {
            let res = check_nxrs_static_recomp_wx_guard_and_imuse_beat_quantize(
                isa_idx,
                base_page,
                &probe_addrs,
                payload_word,
                sample_rate,
                bpm,
                beats_per_bar,
                &intensities,
                slew_ms,
                quantize_mode,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 13.4: KITE tether/battery auto-recall & Melee knockback monotonicity with percent.
        #[test]
        fn prop_sable_kite_tether_recall_and_melee_knockback_monotonic(
            max_tether_range_m in 20.0f32..250.0,
            exceed_distance_m in 5.0f32..120.0,
            dt_s in 0.004f32..0.04,
            initial_state_idx in 0u8..4,
            percent_lo in 0.0f32..400.0,
            delta_percent in 0.0f32..300.0,
            damage in 0.0f32..100.0,
            weight in 40.0f32..250.0,
            growth in 0.0f32..3.0,
            base_kb in 0.0f32..150.0,
            launch_angle_deg in 0.0f32..180.0,
            di_stick in prop::array::uniform2(-1.0f32..1.0),
        ) {
            let res = check_sable_kite_tether_recall_and_melee_knockback_monotonic(
                max_tether_range_m,
                exceed_distance_m,
                dt_s,
                initial_state_idx,
                percent_lo,
                delta_percent,
                damage,
                weight,
                growth,
                base_kb,
                launch_angle_deg,
                di_stick,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 13.5: Factorio O(1) BeltTransportLine FIFO conservation & KOTOR co-op voting.
        #[test]
        fn prop_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote(
            total_slots in 1u32..=128,
            belt_ops in prop::collection::vec((0u8..3, 0u32..500), 1..=80),
            tie_break_idx in 0u8..3,
            player_votes in prop::collection::vec(0u8..12, 2..=5),
            persuade_rank in 0i32..=10,
        ) {
            let res = check_factorio_o1_belt_fifo_conservation_and_kotor_coop_vote(
                total_slots,
                &belt_ops,
                tie_break_idx,
                &player_votes,
                persuade_rank,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 13.6: FixedQ47_16 deterministic arithmetic & isqrt bounds across arbitrary i64s.
        #[test]
        fn prop_fixed_q47_16_deterministic_arithmetic_and_isqrt(
            raw_a in prop_oneof![
                any::<i64>(),
                Just(i64::MIN),
                Just(i64::MAX),
                Just(0_i64),
                Just(1_i64),
                Just(-1_i64),
                Just(65_536_i64),
            ],
            raw_b in prop_oneof![
                any::<i64>(),
                Just(i64::MIN),
                Just(i64::MAX),
                Just(0_i64),
                Just(1_i64),
                Just(-1_i64),
                Just(65_536_i64),
            ],
            raw_c in any::<i64>(),
        ) {
            let res = check_fixed_q47_16_deterministic_arithmetic_and_isqrt(raw_a, raw_b, raw_c);
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
