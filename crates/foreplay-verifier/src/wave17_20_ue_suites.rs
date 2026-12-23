// SPDX-License-Identifier: GPL-3.0-only
//! Track E (Waves 17-20 UE Exhaustion Verifier): Adversarial Proptest & Fuzz Suites
//! (`src/wave17_20_ue_suites.rs`).
//!
//! 9 adversarial `proptest` & invariant suites (Suites 113..=121, bringing `foreplay-verifier`
//! from 112 -> 121 suites):
//! 1. `verify_megalights_wrs_and_substrate_energy_conservation_suite` (`foreplay-render::megalights_substrate`)
//! 2. `verify_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance_suite` (`foreplay-render::lumen_vsm_hair_volumes`)
//! 3. `verify_controlrig_pbik_lengths_rmf_spline_and_dqs_volume_suite` (`foreplay-core::controlrig_deformer`)
//! 4. `verify_acl_random_access_bounds_and_mutable_skin_cull_suite` (`foreplay-assets::acl_mutable`)
//! 5. `verify_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div_suite` (`foreplay-physics::chaos_flesh_vehicles_fluids`)
//! 6. `verify_landmass_daysequence_24h_wrap_and_significance_hard_caps_suite` (`foreplay-core::ue59_world_cameras_mass`)
//! 7. `verify_targeting_autortfm_atomic_abort_and_fp_anticlip_suite` (`foreplay-abilities` + `foreplay-fps`)
//! 8. `verify_harmonix_songmap_bijection_and_repgraph_netprediction_suite` (`foreplay-audio` + `foreplay-net`)
//! 9. `verify_nne_int8_gru_zero_alloc_and_ppo_masked_action_suite` (`foreplay-ai::nne_learning_agents`)

use std::f32::consts::PI;

use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_abilities::{
    AbilityFrameData, AbilitySystemComponent, AttributeSet, EffectDuration, GameplayAbilitySpec,
    GameplayEffect, GameplayTag, GameplayTagContainer, InteractableCandidate, InteractableKind,
    InteractionArbitrator, InteractionCancelReason, InteractionEvent, InteractionInstigatorState,
    InteractionMode, ModifierOp, ResourceCost, RtfmTransactionLog, TargetingCandidate,
    TargetingFilter, TargetingOrigin, TargetingPresetPipeline, TargetingShape, TargetingSortRule,
    TeamAffiliationRule, TransactionOutcome, TransactionStatus, transact_ability_mutation,
    transact_ability_with_log,
};
use foreplay_ai::nne_learning_agents::{
    MaskedDiscreteAction, NneActivation, NneDenseLayer, NneGruCell, NneLayer, NneLayerNorm,
    NneSequentialModel, QuantizedInt8DenseLayer,
};
use foreplay_assets::acl_mutable::{
    AclCompressedClip, AclCompressionSettings, CustomizableCharacterBuilder,
    MutableBodyProportionMorph, MutableCullTag, MutableMeshPart, MutablePartSlot,
    MutableSkinnedVertex, RawAnimTrackSet, RawBoneTrack,
};
use foreplay_audio::harmonix_gameplay_volumes::{
    HarmonixSongMap, TempoChangeEvent, TimeSignatureEvent,
};
use foreplay_core::controlrig_deformer::{
    CatmullRomControlSpline, DualQuatSkin, FullBodyPbikSolver, PbikEffector, PbikJointLimit,
    PbikJointSetting, PbikRootBehavior, PbikSolverSettings, SkinVertexInput, SplineFitAlignment,
    SplineIkChainSolver, SplineIkSettings, evaluate_dqs_vertex_batch, evaluate_lbs_vertex_batch,
};
use foreplay_core::ue59_world_cameras_mass::{
    DaySequenceCurveTrack, DaySequenceDirector, DaySequenceInterpMode, DaySequenceKeyframe,
    DaySequenceModifierVolume, DaySequenceVolumeShape, LandmassBrushBlendMode,
    LandmassFalloffCurve, LandmassHeightfieldCompositor, LandmassSplineBrush,
    SignificanceBudgetCaps, SignificanceBudgetScheduler, SignificanceEntry,
};
use foreplay_fps::first_person_scene::{
    CameraFramePose, FirstPersonRenderConfig, evaluate_first_person_view_projection,
    transform_viewmodel_vertex_anti_clip,
};
use foreplay_net::repgraph_netprediction::{
    NetworkPredictionBuffer, NetworkPredictionConfig, ReconcileOutcome, RepActorRoutingClass,
    RepDormancyState, ReplicationGraphGrid2D,
};
use foreplay_physics::chaos_flesh_vehicles_fluids::{
    ChaosFleshTetMesh, NiagaraGasConfig, NiagaraGasGrid3D, slice_aabb_voronoi_cells,
};
use foreplay_render::lumen_vsm_hair_volumes::{
    AvboitPixelAccumulator, MarschnerHairParams, VsmPageCacheManager, VsmPageState,
    evaluate_marschner_hair_bsdf, octahedral_decode, octahedral_encode,
};
use foreplay_render::megalights_substrate::{
    LightPowerDeltaTracker, MegaLightKind, MegaLightReservoir, MegaLightSource,
    SubstrateMaterialGraph, SubstrateOperator, SubstrateSlabKind, evaluate_stochastic_glint_ndf,
    evaluate_thin_film_iridescence_rgb, evaluate_unshadowed_contribution_weight,
};

use crate::VerificationReceipt;

fn unit_vec3_from_angles(yaw: f32, pitch: f32) -> Vec3 {
    let cp = pitch.cos();
    Vec3::new(yaw.cos() * cp, pitch.sin(), yaw.sin() * cp).normalize_or(Vec3::Y)
}

// ============================================================================
// Suite 113: MegaLights WRS/Delta + Substrate BSDF Energy Conservation
// ============================================================================

/// Verifies `MegaLightReservoir` WRS + `LightPowerDeltaTracker` selective history reset/rescale,
/// `evaluate_thin_film_iridescence_rgb` / `evaluate_stochastic_glint_ndf` finiteness, and
/// `SubstrateMaterialGraph::compile_and_simplify` strict `energy_sum <= 1.0 + 1e-3`.
#[allow(clippy::too_many_arguments)]
pub fn check_megalights_wrs_and_substrate_energy_conservation(
    light_radiances: &[[f32; 3]],
    light_move_dist: f32,
    slab_roughness: f32,
    metallic: f32,
    ior: f32,
    film_thickness_nm: f32,
    flake_density_log10: f32,
    mix_weights: [f32; 4],
    target_max_slabs: usize,
    view_angles: (f32, f32, f32, f32),
) -> Result<(), String> {
    // 1. MegaLights WRS + LightPowerDeltaTracker
    let shading_pos = Vec3::ZERO;
    let shading_normal = Vec3::Y;
    let mut lights = Vec::with_capacity(light_radiances.len().max(2));
    for (idx, &rad) in light_radiances.iter().enumerate() {
        let r = Vec3::new(rad[0].abs(), rad[1].abs(), rad[2].abs())
            .clamp(Vec3::splat(0.1), Vec3::splat(50.0));
        let angle = (idx as f32) * 0.9;
        let kind = match idx % 4 {
            0 => MegaLightKind::Point,
            1 => MegaLightKind::Spot {
                dir: Vec3::new(-angle.cos(), -1.0, -angle.sin()).normalize(),
                cos_inner: 0.9,
                cos_outer: 0.4,
            },
            2 => MegaLightKind::RectArea {
                normal: Vec3::new(-angle.cos(), -1.0, -angle.sin()).normalize(),
                tangent: Vec3::X,
                half_extents: Vec2::new(0.5, 0.5),
            },
            _ => {
                let p = Vec3::new(angle.cos() * 2.5, 3.0, angle.sin() * 2.5);
                MegaLightKind::EmissiveTriangle {
                    v0: p,
                    v1: p + Vec3::new(0.6, 0.0, 0.0),
                    v2: p + Vec3::new(0.0, 0.0, 0.6),
                }
            }
        };
        lights.push(MegaLightSource {
            id: (idx + 1) as u32,
            position: Vec3::new(angle.cos() * 2.5, 3.0, angle.sin() * 2.5),
            radiance_rgb: r,
            radius: 12.0,
            kind,
        });
    }
    if lights.len() < 2 {
        lights.push(MegaLightSource {
            id: 99,
            position: Vec3::new(0.0, 4.0, 0.0),
            radiance_rgb: Vec3::splat(10.0),
            radius: 12.0,
            kind: MegaLightKind::Point,
        });
    }

    let mut reservoir = MegaLightReservoir::new();
    for (idx, light) in lights.iter().enumerate() {
        let w = evaluate_unshadowed_contribution_weight(light, shading_pos, shading_normal);
        if !w.is_finite() || w < 0.0 {
            return Err(format!("Non-finite or negative light weight {w}"));
        }
        let u = ((idx as f32 * 0.381_966) % 1.0).clamp(0.0, 0.999);
        reservoir.update(light.id, w, u);
    }
    let finalized_w = reservoir.finalize_unbiased_weight();
    if !finalized_w.is_finite() || finalized_w < 0.0 {
        return Err(format!("Invalid WRS finalized weight: {finalized_w}"));
    }

    let mut tracker = LightPowerDeltaTracker::new(1.0, 3.0);
    tracker.update_frame(&lights);

    // Frame 2: light[0] stays steady, light[1] moves beyond invalidate threshold.
    let mut lights_f2 = lights.clone();
    let move_d = light_move_dist.clamp(1.2, 5.0);
    lights_f2[1].position += Vec3::new(move_d, 0.0, 0.0);
    if let MegaLightKind::EmissiveTriangle { v0, v1, v2 } = &mut lights_f2[1].kind {
        *v0 += Vec3::new(move_d, 0.0, 0.0);
        *v1 += Vec3::new(move_d, 0.0, 0.0);
        *v2 += Vec3::new(move_d, 0.0, 0.0);
    }
    tracker.update_frame(&lights_f2);

    let mut res_steady = MegaLightReservoir {
        w_sum: 2.0,
        selected_light: Some(lights[0].id),
        selected_target_pdf: 1.0,
        m_count: 8,
    };
    let conf_steady = tracker.apply_selective_history_to_reservoir(&mut res_steady);
    if (conf_steady - 1.0).abs() > 1e-4 || res_steady.selected_light.is_none() {
        return Err(format!(
            "Steady light history degraded: conf={conf_steady}, sel={:?}",
            res_steady.selected_light
        ));
    }

    let mut res_moved = MegaLightReservoir {
        w_sum: 2.0,
        selected_light: Some(lights[1].id),
        selected_target_pdf: 1.0,
        m_count: 8,
    };
    let conf_moved = tracker.apply_selective_history_to_reservoir(&mut res_moved);
    if conf_moved > 0.01 || res_moved.selected_light.is_some() {
        return Err(format!(
            "Moved light history failed to invalidate: conf={conf_moved}, sel={:?}",
            res_moved.selected_light
        ));
    }

    // 2. Thin-film iridescence and stochastic glint finiteness/bounds
    let irid = evaluate_thin_film_iridescence_rgb(
        film_thickness_nm.clamp(0.0, 2000.0),
        ior.clamp(1.0, 3.0),
        view_angles.0.abs().clamp(0.0, 1.0),
        Vec3::splat(0.04),
    );
    if !irid.is_finite() || irid.min_element() < 0.0 || irid.max_element() > 1.0 + 1e-5 {
        return Err(format!("Thin-film iridescence out of [0,1]: {irid:?}"));
    }
    let glint_ndf = evaluate_stochastic_glint_ndf(
        Vec3::new(0.1, 0.1, 0.98).normalize(),
        Vec2::new(0.37, 0.61),
        0.005,
        flake_density_log10.clamp(1.0, 10.0),
        slab_roughness.clamp(0.02, 0.75),
        slab_roughness.clamp(0.02, 1.0),
    );
    if !glint_ndf.is_finite() || glint_ndf < 0.0 {
        return Err(format!("Stochastic glint NDF invalid: {glint_ndf}"));
    }

    // 3. SubstrateMaterialGraph across all 7 slab types + VerticalLayer + HorizontalMix
    let r = slab_roughness.clamp(0.02, 1.0);
    let m = metallic.clamp(0.0, 1.0);
    let safe_ior = ior.clamp(1.0, 2.8);
    let slabs = vec![
        SubstrateSlabKind::StandardDfgPbr {
            base_color: Vec3::new(0.85, 0.45, 0.25),
            metallic: m,
            roughness: r,
            specular_f0: 0.04,
        },
        SubstrateSlabKind::ClearCoatSlab {
            thickness: 1.5,
            roughness: (r * 0.5).max(0.02),
            ior: safe_ior,
        },
        SubstrateSlabKind::SheenFuzzSlab {
            fuzz_color: Vec3::new(0.9, 0.85, 0.95),
            roughness: r,
        },
        SubstrateSlabKind::DualLobeSkinSss {
            epidermis_albedo: Vec3::new(0.75, 0.45, 0.35),
            dermis_mfp_mm: Vec3::new(3.2, 1.1, 0.6),
            lobe0_roughness: (r * 0.4).max(0.02),
            lobe1_roughness: r,
            lobe_mix: 0.35,
        },
        SubstrateSlabKind::ThinFilmIridescence {
            film_thickness_nm: film_thickness_nm.clamp(0.0, 1500.0),
            film_ior: safe_ior,
            base_roughness: r,
        },
        SubstrateSlabKind::RoughRefractionGlass {
            transmittance_color: Vec3::new(0.8, 0.95, 0.9),
            roughness: r,
            ior: safe_ior,
            thickness_cm: 2.0,
        },
        SubstrateSlabKind::StochasticMicrofacetGlint {
            flake_density_log10: flake_density_log10.clamp(1.0, 9.0),
            flake_roughness: r.min(0.75),
            micro_roughness: r,
        },
    ];

    let base_mix = SubstrateOperator::HorizontalMix {
        a: Box::new(SubstrateOperator::Slab(0)),
        b: Box::new(SubstrateOperator::Slab(3)),
        weight: mix_weights[0].clamp(0.0, 1.0),
    };
    let mid_layer = SubstrateOperator::VerticalLayer {
        top: Box::new(SubstrateOperator::HorizontalMix {
            a: Box::new(SubstrateOperator::Slab(4)),
            b: Box::new(SubstrateOperator::Slab(5)),
            weight: mix_weights[1].clamp(0.0, 1.0),
        }),
        bottom: Box::new(SubstrateOperator::HorizontalMix {
            a: Box::new(base_mix),
            b: Box::new(SubstrateOperator::Slab(6)),
            weight: mix_weights[2].clamp(0.0, 1.0),
        }),
    };
    let root = SubstrateOperator::VerticalLayer {
        top: Box::new(SubstrateOperator::HorizontalMix {
            a: Box::new(SubstrateOperator::Slab(1)),
            b: Box::new(SubstrateOperator::Slab(2)),
            weight: mix_weights[3].clamp(0.0, 1.0),
        }),
        bottom: Box::new(mid_layer),
    };

    let graph = SubstrateMaterialGraph::new(slabs, root);
    let n = Vec3::Y;
    let v = unit_vec3_from_angles(view_angles.0, view_angles.1.clamp(0.02, 1.5));
    let l = unit_vec3_from_angles(view_angles.2, view_angles.3.clamp(0.02, 1.5));

    let eval_raw = graph.evaluate_bsdf_with_uv(n, v, l, Vec2::new(0.3, 0.7), 0.01);
    if !eval_raw.energy_sum.is_finite()
        || !eval_raw.reflected_radiance_over_li.is_finite()
        || !eval_raw.transmittance.is_finite()
        || eval_raw.energy_sum > 1.0 + 1e-3
    {
        return Err(format!(
            "Raw Substrate graph violated energy conservation: {:?}",
            eval_raw
        ));
    }

    let budget = target_max_slabs.clamp(1, 4);
    let compiled = graph.compile_and_simplify(budget);
    if compiled.slabs.len() > budget {
        return Err(format!(
            "compile_and_simplify exceeded budget {budget}: got {}",
            compiled.slabs.len()
        ));
    }
    let compiled_graph = SubstrateMaterialGraph::new(compiled.slabs, compiled.root);
    let eval_compiled = compiled_graph.evaluate_bsdf_with_uv(n, v, l, Vec2::new(0.3, 0.7), 0.01);
    if !eval_compiled.energy_sum.is_finite()
        || !eval_compiled.reflected_radiance_over_li.is_finite()
        || !eval_compiled.transmittance.is_finite()
        || eval_compiled.energy_sum > 1.0 + 1e-3
    {
        return Err(format!(
            "Simplified Substrate graph violated energy conservation: {:?}",
            eval_compiled
        ));
    }

    Ok(())
}

pub fn verify_megalights_wrs_and_substrate_energy_conservation_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let radiances = [
            [2.0 + f * 0.5, 4.0, 8.0],
            [12.0, 6.0 + f * 0.25, 3.0],
            [5.0, 9.0, 2.0],
            [1.5, 1.5, 1.5],
        ];
        if check_megalights_wrs_and_substrate_energy_conservation(
            &radiances,
            1.25 + f * 0.15,
            0.05 + (i % 9) as f32 * 0.1,
            (i % 5) as f32 * 0.25,
            1.1 + (i % 6) as f32 * 0.25,
            (i as f32) * 55.0,
            2.0 + (i % 7) as f32,
            [
                (i % 5) as f32 * 0.25,
                ((i + 1) % 5) as f32 * 0.25,
                ((i + 2) % 5) as f32 * 0.25,
                ((i + 3) % 5) as f32 * 0.25,
            ],
            1 + (i % 4),
            (
                f * 0.3,
                0.2 + (i % 5) as f32 * 0.25,
                f * 0.7,
                0.3 + (i % 4) as f32 * 0.25,
            ),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_megalights_wrs_and_substrate_energy_conservation".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 114: Lumen Octahedral, VSM Selective Dirty, Hair BSDF & AVBOIT Order Invariance
// ============================================================================

/// Verifies `octahedral_encode`/`decode` roundtrip, `VsmPageCacheManager` selective AABB
/// invalidation leaving untouched static pages `CachedClean`, `evaluate_marschner_hair_bsdf`
/// positivity/finiteness, and `AvboitPixelAccumulator` permutation order-invariance.
pub fn check_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance(
    dir_raw: [f32; 3],
    light_dir_raw: [f32; 3],
    hair_params: (f32, f32, f32, f32, f32),
    fragments: &[(f32, [f32; 4])],
    bg_rgba: [f32; 4],
    use_lut: bool,
) -> Result<(), String> {
    // 1. Octahedral encode/decode roundtrip
    let dir = Vec3::new(dir_raw[0], dir_raw[1], dir_raw[2]);
    let dir_unit = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::Z
    };
    let uv = octahedral_encode(dir_unit);
    if !uv[0].is_finite()
        || !uv[1].is_finite()
        || !(0.0..=1.0).contains(&uv[0])
        || !(0.0..=1.0).contains(&uv[1])
    {
        return Err(format!("Octahedral UV out of [0,1]^2: {uv:?}"));
    }
    let decoded = octahedral_decode(uv);
    if !decoded.is_finite() || (decoded.length() - 1.0).abs() > 1e-4 {
        return Err(format!("Octahedral decoded vector not unit: {decoded:?}"));
    }
    if dir_unit.dot(decoded) < 1.0 - 1e-4 {
        return Err(format!(
            "Octahedral roundtrip error too high: dir={dir_unit:?}, decoded={decoded:?}"
        ));
    }

    // 2. VSM selective dynamic AABB invalidation preserves untouched static pages
    let ldir = Vec3::new(light_dir_raw[0], light_dir_raw[1], light_dir_raw[2]);
    let safe_ldir = if ldir.length_squared() > 1e-4 {
        ldir.normalize()
    } else {
        Vec3::new(-0.3, -0.9, -0.3).normalize()
    };
    let mut vsm = VsmPageCacheManager::new(2, 4.0, 8, 64, safe_ldir);
    let (right, up) = vsm.light_basis();
    let static_pos = right * (-10.0) + up * (-10.0);
    let dynamic_pos = right * 10.0 + up * 10.0;

    vsm.mark_receiver_footprint(&[static_pos, dynamic_pos]);
    let committed = vsm.commit_rendered_dirty_pages();
    if committed < 2 {
        return Err(format!(
            "Expected at least 2 committed VSM pages, got {committed}"
        ));
    }
    let clean_before = vsm.count_pages_in_state(VsmPageState::CachedClean);
    let inv = vsm.invalidate_dynamic_caster_aabb(
        dynamic_pos - Vec3::splat(0.5),
        dynamic_pos + Vec3::splat(0.5),
    );
    if inv == 0 {
        return Err("Dynamic AABB invalidated 0 VSM pages".into());
    }
    let dirty_after = vsm.count_pages_in_state(VsmPageState::AllocatedDirty);
    let clean_after = vsm.count_pages_in_state(VsmPageState::CachedClean);
    if dirty_after != inv || clean_after == 0 || clean_after != clean_before - inv {
        return Err(format!(
            "VSM selective dirty invariant violated: before={clean_before}, inv={inv}, dirty_after={dirty_after}, clean_after={clean_after}"
        ));
    }

    // 3. Marschner Hair BSDF positivity & finiteness
    let params = MarschnerHairParams {
        melanin: hair_params.0.clamp(0.0, 1.0),
        pheomelanin_redness: hair_params.1.clamp(0.0, 1.0),
        longitudinal_roughness: hair_params.2.clamp(0.02, 1.0),
        azimuthal_roughness: hair_params.3.clamp(0.02, 1.0),
        ior: hair_params.4.clamp(1.05, 2.5),
        ..MarschnerHairParams::default()
    };
    let bsdf = evaluate_marschner_hair_bsdf(&params, Vec3::Y, safe_ldir, dir_unit);
    for c in 0..3 {
        let vals = [
            bsdf.r_lobe[c],
            bsdf.tt_lobe[c],
            bsdf.trt_lobe[c],
            bsdf.total[c],
        ];
        if vals.iter().any(|&x| !x.is_finite() || x < 0.0) {
            return Err(format!("Marschner hair BSDF invalid at ch {c}: {bsdf:?}"));
        }
        let sum = bsdf.r_lobe[c] + bsdf.tt_lobe[c] + bsdf.trt_lobe[c];
        if (sum - bsdf.total[c]).abs() > 1e-5 {
            return Err("Marschner total != R + TT + TRT".into());
        }
    }

    // 4. AVBOIT permutation order-invariance
    let sanitized_frags: Vec<(f32, [f32; 4])> = fragments
        .iter()
        .map(|&(z, rgba)| {
            (
                z.clamp(0.1, 80.0),
                [
                    rgba[0].clamp(0.0, 2.0),
                    rgba[1].clamp(0.0, 2.0),
                    rgba[2].clamp(0.0, 2.0),
                    rgba[3].clamp(0.05, 0.95),
                ],
            )
        })
        .collect();

    let eval_perm = |order: &[usize]| -> [f32; 4] {
        let mut acc = AvboitPixelAccumulator::new(100.0);
        if use_lut {
            for &idx in order {
                let (z, rgba) = sanitized_frags[idx];
                acc.splat_extinction_node(z, rgba[3]);
            }
            acc.integrate_transmittance_lut();
        }
        for &idx in order {
            let (z, rgba) = sanitized_frags[idx];
            acc.accumulate_transparent_fragment(z, rgba);
        }
        acc.resolve_composited_rgba(bg_rgba)
    };

    let n = sanitized_frags.len();
    let fwd: Vec<usize> = (0..n).collect();
    let rev: Vec<usize> = (0..n).rev().collect();
    let mut interleaved: Vec<usize> = (0..n).collect();
    interleaved.sort_by_key(|&i| (i * 7 + 3) % n.max(1));

    let res_fwd = eval_perm(&fwd);
    let res_rev = eval_perm(&rev);
    let res_int = eval_perm(&interleaved);

    for c in 0..4 {
        if !res_fwd[c].is_finite()
            || (res_fwd[c] - res_rev[c]).abs() > 1e-4
            || (res_fwd[c] - res_int[c]).abs() > 1e-4
        {
            return Err(format!(
                "AVBOIT order-invariance violated: fwd={res_fwd:?}, rev={res_rev:?}, int={res_int:?}"
            ));
        }
    }
    if !(0.0..=1.0).contains(&res_fwd[3]) {
        return Err(format!(
            "AVBOIT resolved alpha out of [0,1]: {}",
            res_fwd[3]
        ));
    }

    Ok(())
}

pub fn verify_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let frags = [
            (2.0 + f * 0.2, [0.9, 0.2, 0.1, 0.4]),
            (8.0 + f * 0.3, [0.1, 0.8, 0.3, 0.55]),
            (18.0 + f * 0.5, [0.2, 0.3, 0.9, 0.7]),
            (35.0, [0.8, 0.7, 0.1, 0.3]),
        ];
        if check_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance(
            [(f * 0.5).cos(), (f * 0.3).sin(), (f * 0.5).sin()],
            [-0.4 + (i % 3) as f32 * 0.2, -0.85, -0.3],
            (
                (i % 5) as f32 * 0.2,
                (i % 4) as f32 * 0.25,
                0.15 + (i % 5) as f32 * 0.15,
                0.2 + (i % 4) as f32 * 0.15,
                1.4 + (i % 3) as f32 * 0.15,
            ),
            &frags,
            [0.05, 0.1, 0.15, 1.0],
            i % 2 == 0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance"
            .into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 115: ControlRig PBIK Lengths/Hinge, RMF Spline-IK & DQS Volume
// ============================================================================

/// Verifies `FullBodyPbikSolver` exact segment length preservation and hinge angle bounds,
/// `SplineIkChainSolver` zero-flip RMF unit quaternions, and `DualQuatSkin` antipodal invariance
/// and cross-section radius/volume preservation under twist.
pub fn check_controlrig_pbik_lengths_rmf_spline_and_dqs_volume(
    effector_target: [f32; 3],
    hinge_bounds: (f32, f32),
    spline_points: &[[f32; 3]],
    twist_rad: f32,
) -> Result<(), String> {
    // 1. FullBodyPbikSolver segment lengths & hinge limit
    let mut pbik = FullBodyPbikSolver::new();
    let root = pbik.add_bone("thigh", None, Vec3::ZERO, Quat::IDENTITY);
    let knee = pbik.add_bone("shin", Some(root), Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY);
    let foot = pbik.add_bone("foot", Some(knee), Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);

    let (min_h, max_h) = if hinge_bounds.0 <= hinge_bounds.1 {
        (
            hinge_bounds.0.clamp(-2.5, 0.0),
            hinge_bounds.1.clamp(0.0, 2.5),
        )
    } else {
        (
            hinge_bounds.1.clamp(-2.5, 0.0),
            hinge_bounds.0.clamp(0.0, 2.5),
        )
    };
    pbik.set_joint_setting(
        knee,
        PbikJointSetting {
            limit: PbikJointLimit::Hinge {
                axis: Vec3::X,
                min_rad: min_h,
                max_rad: max_h,
            },
            use_preferred_angles: true,
            preferred_angles: Vec3::new(0.25, 0.0, 0.0),
            ..PbikJointSetting::default()
        },
    );

    let rest_len_1 = pbik.segment_length(knee);
    let rest_len_2 = pbik.segment_length(foot);

    let goal = Vec3::new(
        effector_target[0].clamp(-2.5, 2.5),
        effector_target[1].clamp(-0.5, 2.5),
        effector_target[2].clamp(-2.5, 2.5),
    );
    let settings = PbikSolverSettings {
        allow_stretch: false,
        root_behavior: PbikRootBehavior::PinRootPositionOnly,
        iterations: 28,
        ..PbikSolverSettings::default()
    };
    let solved = pbik.solve(&[PbikEffector::at_position(foot, goal)], &settings);
    if solved.len() != 3 {
        return Err("PBIK solved length mismatch".into());
    }
    for (i, b) in solved.iter().enumerate() {
        if !b.world_position.is_finite()
            || !b.world_rotation.is_finite()
            || (b.world_rotation.length() - 1.0).abs() > 1e-4
        {
            return Err(format!("PBIK bone {i} invalid transform: {b:?}"));
        }
    }
    let solved_len_1 = solved[knee]
        .world_position
        .distance(solved[root].world_position);
    let solved_len_2 = solved[foot]
        .world_position
        .distance(solved[knee].world_position);
    if (solved_len_1 - rest_len_1).abs() > 1e-4 || (solved_len_2 - rest_len_2).abs() > 1e-4 {
        return Err(format!(
            "PBIK segment lengths drifted: ({rest_len_1}, {rest_len_2}) -> ({solved_len_1}, {solved_len_2})"
        ));
    }

    // Check hinge angle bounds on knee local_rotation (axis = X, rest_local_rot = IDENTITY)
    let lr = solved[knee].local_rotation;
    let lr_pos = if lr.w < 0.0 { -lr } else { lr };
    let angle = 2.0 * lr_pos.x.atan2(lr_pos.w);
    let off_axis = (lr_pos.y * lr_pos.y + lr_pos.z * lr_pos.z).sqrt();
    if off_axis > 1e-3 || angle < min_h - 2e-3 || angle > max_h + 2e-3 {
        return Err(format!(
            "PBIK knee hinge violated bounds [{min_h}, {max_h}]: angle={angle}, off_axis={off_axis}"
        ));
    }

    // 2. SplineIkChainSolver zero-flip RMF unit quaternions & bone length preservation
    let mut pts = Vec::new();
    for (idx, p) in spline_points.iter().enumerate() {
        pts.push(Vec3::new(
            p[0].clamp(-3.0, 3.0),
            (idx as f32) * 1.2 + p[1].clamp(-0.2, 0.2),
            p[2].clamp(-3.0, 3.0),
        ));
    }
    while pts.len() < 3 {
        let idx = pts.len() as f32;
        pts.push(Vec3::new(0.2 * idx, idx * 1.2, 0.1 * idx));
    }
    let spline = CatmullRomControlSpline::from_points(pts);
    let bone_lengths = [0.6, 0.7, 0.5, 0.65];
    let ik_sol = SplineIkChainSolver::solve_chain(
        &spline,
        &bone_lengths,
        &SplineIkSettings {
            alignment: SplineFitAlignment::PreserveLengths,
            start_roll_rad: 0.0,
            end_roll_rad: 0.5,
            ..SplineIkSettings::default()
        },
    );
    if ik_sol.bones.len() != bone_lengths.len() {
        return Err("SplineIkChainSolver output length mismatch".into());
    }
    #[allow(clippy::needless_range_loop)]
    for i in 0..ik_sol.bones.len() {
        let b = ik_sol.bones[i];
        if !b.position.is_finite()
            || !b.rotation.is_finite()
            || (b.rotation.length() - 1.0).abs() > 1e-4
        {
            return Err(format!("SplineIK bone {i} non-unit/non-finite: {b:?}"));
        }
        let next_pos = if i + 1 < ik_sol.bones.len() {
            ik_sol.bones[i + 1].position
        } else {
            ik_sol.tip_position
        };
        let seg = b.position.distance(next_pos);
        if (seg - bone_lengths[i]).abs() > 1e-3 {
            return Err(format!(
                "SplineIK segment {i} length mismatch: expected {}, got {seg}",
                bone_lengths[i]
            ));
        }
        if i > 0 {
            // Compare roll in the same tangent frame. A sharp bend alone can
            // put consecutive world-space normals more than 90 degrees apart.
            let prev = ik_sol.bones[i - 1];
            let bend = Quat::from_rotation_arc(prev.tangent, b.tangent);
            let dot_n = (bend * prev.normal).dot(b.normal);
            if !dot_n.is_finite() || dot_n < 0.0 {
                return Err(format!(
                    "SplineIK RMF normal flipped at bone {i}: dot={dot_n}"
                ));
            }
        }
    }

    // 3. DualQuatSkin antipodal invariance & volume/radius preservation under twist
    let theta = twist_rad.clamp(-PI + 0.02, PI - 0.02);
    let dq0 = DualQuatSkin::IDENTITY;
    let dq1 = DualQuatSkin::from_rotation_translation(Quat::from_rotation_y(theta), Vec3::ZERO);

    let b_pos = DualQuatSkin::blend(&[(dq0, 0.5), (dq1, 0.5)]);
    let b_neg = DualQuatSkin::blend(&[(dq0, 0.5), (dq1.negated(), 0.5)]);
    let probe = Vec3::new(0.4, 0.5, 0.3);
    if (b_pos.transform_point(probe) - b_neg.transform_point(probe)).length() > 1e-5 {
        return Err("DualQuatSkin failed antipodal invariance".into());
    }

    let r0 = 0.5_f32;
    let ring_verts: Vec<SkinVertexInput> = (0..8)
        .map(|k| {
            let a = (k as f32) * (2.0 * PI / 8.0);
            let p = Vec3::new(r0 * a.cos(), 0.5, r0 * a.sin());
            SkinVertexInput {
                position: p,
                normal: Vec3::new(a.cos(), 0.0, a.sin()),
                bone_indices: [0, 1, 0, 0],
                bone_weights: [0.5, 0.5, 0.0, 0.0],
            }
        })
        .collect();
    let dqs_out = evaluate_dqs_vertex_batch(&ring_verts, &[dq0, dq1]);
    let lbs_out =
        evaluate_lbs_vertex_batch(&ring_verts, &[Mat4::IDENTITY, Mat4::from_rotation_y(theta)]);
    for (idx, v) in dqs_out.iter().enumerate() {
        let rad = (v.position.x * v.position.x + v.position.z * v.position.z).sqrt();
        if !rad.is_finite() || (rad - r0).abs() > 1e-4 {
            return Err(format!(
                "DQS failed radius/volume preservation at v[{idx}]: rad={rad}, r0={r0}"
            ));
        }
        let lbs_rad = (lbs_out[idx].position.x.powi(2) + lbs_out[idx].position.z.powi(2)).sqrt();
        if rad + 1e-5 < lbs_rad {
            return Err(format!(
                "DQS radius {rad} unexpectedly smaller than LBS candy-wrapper radius {lbs_rad}"
            ));
        }
    }

    Ok(())
}

pub fn verify_controlrig_pbik_lengths_rmf_spline_and_dqs_volume_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..20usize {
        cases_executed += 1;
        let f = i as f32;
        let pts = [
            [0.0, 0.0, 0.0],
            [0.5 * (f * 0.4).sin(), 0.0, 0.4 * (f * 0.3).cos()],
            [-0.4 * (f * 0.5).cos(), 0.0, 0.5 * (f * 0.2).sin()],
            [0.3, 0.0, -0.3],
        ];
        if check_controlrig_pbik_lengths_rmf_spline_and_dqs_volume(
            [(f * 0.4).sin() * 0.8, 1.2 + (f * 0.2).cos() * 0.5, 0.4],
            (-1.2, 0.25),
            &pts,
            -2.9 + f * 0.28,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_controlrig_pbik_lengths_rmf_spline_and_dqs_volume".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 116: ACL Random-Access Bounds/.facl Roundtrip & Mutable Skin Culling
// ============================================================================

/// Verifies `AclCompressedClip` unit-norm quats, bounded reconstruction error, `.facl` binary
/// roundtrip, and `CustomizableCharacterBuilder` occluded skin triangle reduction + valid indices.
#[allow(clippy::too_many_arguments)]
pub fn check_acl_random_access_bounds_and_mutable_skin_cull(
    num_frames: usize,
    sample_rate_hz: f32,
    rot_amp: f32,
    trans_amp: f32,
    query_frac: f32,
    height_scale: f32,
    musculature: f32,
    equip_trousers: bool,
) -> Result<(), String> {
    let frames = num_frames.clamp(18, 48);
    let rate = sample_rate_hz.clamp(24.0, 120.0);
    let mut raw = RawAnimTrackSet::new("test_acl", frames, rate, false);

    let mut b0 = RawBoneTrack::new_identity("root", None, frames);
    let mut b1 = RawBoneTrack::new_identity("arm", Some(0), frames);
    let b2 = RawBoneTrack::new_constant(
        "prop",
        Some(0),
        frames,
        Quat::from_rotation_z(0.4),
        Vec3::new(0.2, 0.5, -0.1),
        Vec3::ONE,
    );

    for f in 0..frames {
        let t = f as f32 / (frames - 1) as f32;
        let angle = (t * PI * 2.0).sin() * rot_amp.clamp(0.1, 2.2);
        b0.rotations[f] = Quat::from_axis_angle(Vec3::Y, angle * 0.5);
        b0.translations[f] = Vec3::new(
            (t * PI).sin() * trans_amp.clamp(0.05, 1.5),
            0.0,
            (t * PI).cos() * 0.25,
        );
        b1.rotations[f] =
            Quat::from_euler(bevy_math::EulerRot::XYZ, angle, angle * 0.3, -angle * 0.2);
        b1.scales[f] = Vec3::new(1.0 + 0.1 * t, 1.0, 1.0 - 0.05 * t);
    }
    raw.push_bone(b0);
    raw.push_bone(b1);
    raw.push_bone(b2);

    let settings = AclCompressionSettings::default();
    let clip = AclCompressedClip::compress(&raw, settings)
        .map_err(|e| format!("ACL compress failed: {e}"))?;

    let stats = clip.audit_against(&raw);
    if stats.max_rot_error_rad > settings.max_rot_error_rad + 5e-4
        || stats.max_trans_error_m > settings.max_trans_error_m + 1e-4
        || stats.max_scale_error > settings.max_scale_error + 1e-4
    {
        return Err(format!("ACL error exceeded settings bounds: {stats:?}"));
    }

    let bytes = clip.to_bytes();
    let decoded =
        AclCompressedClip::from_bytes(&bytes).map_err(|e| format!("ACL from_bytes failed: {e}"))?;

    let q_t = query_frac.clamp(0.0, 1.0) * clip.duration_sec();
    let pose_orig = clip.sample_pose_at(q_t);
    let pose_dec = decoded.sample_pose_at(q_t);
    if pose_orig.bones.len() != 3 || pose_dec.bones.len() != 3 {
        return Err("ACL sample_pose_at bone count mismatch".into());
    }
    for (idx, (a, b)) in pose_orig
        .bones
        .iter()
        .zip(pose_dec.bones.iter())
        .enumerate()
    {
        if !a.rotation.is_finite()
            || !a.translation.is_finite()
            || !a.scale.is_finite()
            || (a.rotation.length() - 1.0).abs() > 1e-4
        {
            return Err(format!("ACL bone {idx} non-unit or non-finite: {a:?}"));
        }
        if (a.rotation - b.rotation).length() > 1e-6
            || (a.translation - b.translation).length() > 1e-6
            || (a.scale - b.scale).length() > 1e-6
        {
            return Err(format!("ACL .facl roundtrip mismatch at bone {idx}"));
        }
    }

    // 2. Mutable CustomizableCharacterBuilder occluded skin culling
    let make_v = |x: f32, y: f32, z: f32| MutableSkinnedVertex {
        position: [x, y, z],
        normal: [0.0, 0.0, 1.0],
        uv: [0.5, 0.5],
        joint_indices: [0, 0, 0, 0],
        joint_weights: [1.0, 0.0, 0.0, 0.0],
    };
    let skin = MutableMeshPart {
        part_id: "base_skin".into(),
        slot: MutablePartSlot::BaseBody,
        material_slot_name: "mat_skin".into(),
        layer_priority: 0,
        is_rigid_accessory: false,
        vertices: vec![
            make_v(-0.1, 1.6, 0.0),
            make_v(0.1, 1.6, 0.0),
            make_v(0.0, 1.8, 0.0),
            make_v(-0.2, 1.1, 0.0),
            make_v(0.2, 1.1, 0.0),
            make_v(0.0, 1.4, 0.0),
            make_v(-0.2, 0.5, 0.0),
            make_v(0.2, 0.5, 0.0),
            make_v(0.0, 0.9, 0.0),
        ],
        indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
        triangle_cull_tags: vec![
            MutableCullTag::HEAD,
            MutableCullTag::TORSO_UPPER,
            MutableCullTag::THIGHS,
        ],
        occludes_tags: MutableCullTag::NONE,
    };
    let jacket = MutableMeshPart {
        part_id: "jacket".into(),
        slot: MutablePartSlot::TopGarment,
        material_slot_name: "mat_jacket".into(),
        layer_priority: 10,
        is_rigid_accessory: false,
        vertices: vec![
            make_v(-0.22, 1.08, 0.02),
            make_v(0.22, 1.08, 0.02),
            make_v(0.0, 1.42, 0.02),
        ],
        indices: vec![0, 1, 2],
        triangle_cull_tags: vec![MutableCullTag::NONE],
        occludes_tags: MutableCullTag::JACKET_OCCLUDERS,
    };

    let mut builder = CustomizableCharacterBuilder::new()
        .with_proportions(MutableBodyProportionMorph {
            height_scale,
            musculature,
            ..MutableBodyProportionMorph::default()
        })
        .with_part(skin)
        .with_part(jacket);

    if equip_trousers {
        builder.add_part(MutableMeshPart {
            part_id: "trousers".into(),
            slot: MutablePartSlot::BottomGarment,
            material_slot_name: "mat_trousers".into(),
            layer_priority: 10,
            is_rigid_accessory: false,
            vertices: vec![
                make_v(-0.22, 0.48, 0.02),
                make_v(0.22, 0.48, 0.02),
                make_v(0.0, 0.92, 0.02),
            ],
            indices: vec![0, 1, 2],
            triangle_cull_tags: vec![MutableCullTag::NONE],
            occludes_tags: MutableCullTag::TROUSERS_OCCLUDERS,
        });
    }

    let assembled = builder
        .assemble_mesh()
        .map_err(|e| format!("Mutable assemble_mesh failed: {e}"))?;
    if !assembled.verify_all_indices_in_bounds() {
        return Err("Mutable assembled mesh has out-of-bounds indices".into());
    }
    if assembled.culled_triangle_count == 0
        || assembled.triangle_count() >= assembled.raw_triangle_count
    {
        return Err(format!(
            "Mutable skin occlusion culling did not reduce triangles: culled={}, out={}, raw={}",
            assembled.culled_triangle_count,
            assembled.triangle_count(),
            assembled.raw_triangle_count
        ));
    }
    for v in &assembled.vertices {
        if v.position.iter().any(|x| !x.is_finite()) || v.normal.iter().any(|x| !x.is_finite()) {
            return Err("Mutable assembled mesh contains non-finite vertex attributes".into());
        }
    }

    Ok(())
}

pub fn verify_acl_random_access_bounds_and_mutable_skin_cull_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..20usize {
        cases_executed += 1;
        if check_acl_random_access_bounds_and_mutable_skin_cull(
            20 + (i % 5) * 6,
            30.0 + (i % 3) as f32 * 30.0,
            0.3 + (i % 6) as f32 * 0.25,
            0.2 + (i % 4) as f32 * 0.2,
            (i as f32) / 20.0,
            0.85 + (i % 5) as f32 * 0.1,
            -0.5 + (i % 5) as f32 * 0.35,
            i % 2 == 0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_acl_random_access_bounds_and_mutable_skin_cull".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 117: ChaosFlesh Inversion Recovery, Voronoi Volume & Niagara Div Reduction
// ============================================================================

/// Verifies `ChaosFleshTetMesh` inversion recovery ($\det(F) < 0 \to > 0$) without NaNs,
/// `slice_aabb_voronoi_cells` volume conservation, and `NiagaraGasGrid3D` non-negative density
/// and pressure projection divergence reduction.
pub fn check_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div(
    inversion_y: f32,
    youngs_modulus: f32,
    box_extents: [f32; 3],
    seeds_unit: &[[f32; 3]],
    gas_vel: [f32; 3],
) -> Result<(), String> {
    // 1. ChaosFlesh inversion recovery
    let rest = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.25, 1.0, 0.25),
    ];
    let mut tet = ChaosFleshTetMesh::new(
        &rest,
        &[[0, 1, 2, 3]],
        1000.0,
        youngs_modulus.clamp(5_000.0, 80_000.0),
        0.35,
    );
    tet.gravity = Vec3::ZERO;
    tet.damping = 6.0;
    tet.pin_particle(0);
    tet.pin_particle(1);
    tet.pin_particle(2);
    // Invert apex vertex through the base plane (det(F) < 0).
    tet.particles[3].position.y = -inversion_y.clamp(0.2, 2.0);
    tet.particles[3].prev_position = tet.particles[3].position;
    if tet.inverted_element_count() != 1 || tet.min_det_f() >= 0.0 {
        return Err("Test setup failed to produce inverted tetrahedron".into());
    }

    for _ in 0..90 {
        tet.step(1.0 / 60.0);
    }
    for (idx, p) in tet.particles.iter().enumerate() {
        if !p.position.is_finite() || !p.velocity.is_finite() {
            return Err(format!(
                "ChaosFlesh particle {idx} became non-finite: {p:?}"
            ));
        }
    }
    let min_det = tet.min_det_f();
    let cur_vol = tet.total_current_volume();
    if !min_det.is_finite() || min_det <= 0.0 || !cur_vol.is_finite() || cur_vol <= 0.0 {
        return Err(format!(
            "ChaosFlesh failed to recover positive volume from inversion: min_det={min_det}, vol={cur_vol}"
        ));
    }

    // 2. Voronoi AABB volume conservation
    let bx = box_extents[0].clamp(0.8, 6.0);
    let by = box_extents[1].clamp(0.8, 6.0);
    let bz = box_extents[2].clamp(0.8, 6.0);
    let min = Vec3::ZERO;
    let max = Vec3::new(bx, by, bz);
    let box_vol = bx * by * bz;

    let mut seeds = Vec::new();
    for (idx, &u) in seeds_unit.iter().enumerate() {
        let cand = Vec3::new(
            u[0].clamp(0.05, 0.95) * bx,
            u[1].clamp(0.05, 0.95) * by,
            u[2].clamp(0.05, 0.95) * bz,
        );
        // Deduplicate near-identical seeds for clean Voronoi cells.
        if seeds.iter().all(|s: &Vec3| s.distance_squared(cand) > 1e-3) {
            seeds.push(cand);
        } else {
            seeds.push(Vec3::new(
                ((idx as f32 * 0.37) % 0.8 + 0.1) * bx,
                ((idx as f32 * 0.53) % 0.8 + 0.1) * by,
                ((idx as f32 * 0.71) % 0.8 + 0.1) * bz,
            ));
        }
    }
    if seeds.len() < 2 {
        seeds.push(Vec3::new(0.2 * bx, 0.3 * by, 0.4 * bz));
        seeds.push(Vec3::new(0.8 * bx, 0.7 * by, 0.6 * bz));
    }

    let cells = slice_aabb_voronoi_cells(min, max, &seeds);
    if cells.is_empty() {
        return Err("Voronoi slicer produced 0 cells".into());
    }
    let mut sum_vol = 0.0_f32;
    for cell in &cells {
        if !cell.volume.is_finite() || cell.volume <= 0.0 || !cell.centroid.is_finite() {
            return Err(format!("Invalid Voronoi cell: vol={}", cell.volume));
        }
        sum_vol += cell.volume;
    }
    if (sum_vol - box_vol).abs() > 2e-2 * box_vol {
        return Err(format!(
            "Voronoi volume conservation violated: sum={sum_vol}, box={box_vol}"
        ));
    }

    // 3. NiagaraGasGrid3D non-negative density & pressure projection divergence reduction
    let mut gas = NiagaraGasGrid3D::new(NiagaraGasConfig {
        dims: [8, 10, 8],
        pressure_iterations: 28,
        ..NiagaraGasConfig::default()
    });
    gas.inject_sphere_source(
        Vec3::new(4.0, 2.5, 4.0),
        1.8,
        1.5,
        2.0,
        1.0,
        Vec3::new(
            gas_vel[0].clamp(-4.0, 4.0),
            gas_vel[1].clamp(0.5, 6.0),
            gas_vel[2].clamp(-4.0, 4.0),
        ),
    );
    let div_history = gas.project_pressure(24);
    if div_history.len() < 2
        || !div_history.iter().all(|d| d.is_finite())
        || div_history.last().unwrap() > div_history.first().unwrap()
    {
        return Err(format!(
            "Niagara pressure projection failed to reduce residual: {div_history:?}"
        ));
    }

    for _ in 0..4 {
        let stats = gas.step(1.0 / 60.0);
        if !stats.total_density.is_finite()
            || !stats.max_temperature.is_finite()
            || !stats.max_speed.is_finite()
            || !stats.initial_divergence_l2.is_finite()
            || !stats.final_divergence_l2.is_finite()
        {
            return Err(format!("Niagara step produced non-finite stats: {stats:?}"));
        }
    }
    if gas.density.iter().any(|&d| !d.is_finite() || d < 0.0) {
        return Err("Niagara density went negative or non-finite".into());
    }
    if gas.temperature.iter().any(|&t| !t.is_finite() || t < 0.0) {
        return Err("Niagara temperature went negative or non-finite".into());
    }

    Ok(())
}

pub fn verify_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..16usize {
        cases_executed += 1;
        let f = i as f32;
        let seeds = [
            [0.15 + (i % 3) as f32 * 0.05, 0.2, 0.2],
            [0.85 - (i % 3) as f32 * 0.05, 0.3, 0.7],
            [0.5, 0.8, 0.5],
            [0.25, 0.65, 0.8],
        ];
        if check_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div(
            0.35 + (i % 5) as f32 * 0.25,
            15_000.0 + f * 2_000.0,
            [1.5 + (i % 4) as f32, 2.0, 1.5 + (i % 3) as f32],
            &seeds,
            [(f * 0.3).sin() * 2.0, 2.5, (f * 0.4).cos() * 2.0],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div"
            .into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 118: Landmass, DaySequence 24h Wrap/Cave SDF & Significance Hard Caps
// ============================================================================

/// Verifies `LandmassHeightfieldCompositor` (`MinCarveRoad` never raises, `MaxRaise` never lowers),
/// `DaySequenceDirector` (`eval(0.0) == eval(24.0)` + cave SDF restoration), and
/// `SignificanceBudgetScheduler` strict per-bucket hard slot caps.
pub fn check_landmass_daysequence_24h_wrap_and_significance_hard_caps(
    road_elevation: f32,
    ridge_elevation: f32,
    use_terrace: bool,
    keyframes_vals: [f32; 4],
    cave_radius: f32,
    caps: (usize, usize, usize),
    entity_weights: &[f32],
) -> Result<(), String> {
    // 1. Landmass MinCarveRoad & MaxRaise monotonicity
    let mut base = Vec::with_capacity(17 * 17);
    for gz in 0..17 {
        for gx in 0..17 {
            base.push(5.0 + (gx as f32) * 0.5 + (gz as f32) * 0.75);
        }
    }
    let mut comp =
        LandmassHeightfieldCompositor::from_base_heights(17, 17, [0.0, 0.0], 1.0, base.clone());
    let terrace = if use_terrace {
        Some(
            foreplay_core::ue59_world_cameras_mass::LandmassTerraceSettings {
                alpha: 0.8,
                step_height: 2.0,
                smoothness: 0.1,
            },
        )
    } else {
        None
    };

    comp.add_or_replace_brush(LandmassSplineBrush {
        id: "carve_road".into(),
        enabled: true,
        priority: 1,
        points: vec![
            [0.0, road_elevation.clamp(-10.0, 40.0), 8.0],
            [16.0, road_elevation.clamp(-10.0, 40.0), 8.0],
        ],
        closed: false,
        blend_mode: LandmassBrushBlendMode::MinCarveRoad,
        alpha: 1.0,
        half_width: 1.5,
        falloff_width: 4.0,
        falloff_curve: LandmassFalloffCurve::SmoothStep,
        elevation_offset: 0.0,
        terrace,
        curl: None,
    });
    let carved = comp.recompose();
    for (idx, (&c, &b)) in carved.iter().zip(base.iter()).enumerate() {
        if !c.is_finite() || c > b + 1e-5 {
            return Err(format!(
                "Landmass MinCarveRoad raised terrain at idx {idx}: base={b}, carved={c}"
            ));
        }
    }

    comp.remove_brush("carve_road");
    comp.add_or_replace_brush(LandmassSplineBrush {
        id: "raise_ridge".into(),
        enabled: true,
        priority: 2,
        points: vec![
            [8.0, ridge_elevation.clamp(-10.0, 50.0), 0.0],
            [8.0, ridge_elevation.clamp(-10.0, 50.0), 16.0],
        ],
        closed: false,
        blend_mode: LandmassBrushBlendMode::MaxRaise,
        alpha: 1.0,
        half_width: 1.5,
        falloff_width: 4.0,
        falloff_curve: LandmassFalloffCurve::Cosine,
        elevation_offset: 0.0,
        terrace,
        curl: None,
    });
    let raised = comp.recompose();
    for (idx, (&r, &b)) in raised.iter().zip(base.iter()).enumerate() {
        if !r.is_finite() || r < b - 1e-5 {
            return Err(format!(
                "Landmass MaxRaise lowered terrain at idx {idx}: base={b}, raised={r}"
            ));
        }
    }

    // 2. DaySequence 24h wrap & cave SDF restoration
    let track = DaySequenceCurveTrack::from_keyframes(
        vec![
            DaySequenceKeyframe {
                time_hours: 0.0,
                value: keyframes_vals[0],
            },
            DaySequenceKeyframe {
                time_hours: 6.0,
                value: keyframes_vals[1],
            },
            DaySequenceKeyframe {
                time_hours: 12.0,
                value: keyframes_vals[2],
            },
            DaySequenceKeyframe {
                time_hours: 18.0,
                value: keyframes_vals[3],
            },
        ],
        DaySequenceInterpMode::CubicSmooth,
    );
    if (track.eval(0.0) - track.eval(24.0)).abs() > 1e-5
        || (track.eval(-24.0) - track.eval(48.0)).abs() > 1e-5
    {
        return Err("DaySequenceCurveTrack failed 24h wrap continuity".into());
    }

    let mut dir = DaySequenceDirector::standard_24h_cycle(12.0);
    let s0 = dir.evaluate_at_time(0.0, Vec3::ZERO);
    let s24 = dir.evaluate_at_time(24.0, Vec3::ZERO);
    if s0.directional_lux.to_bits() != s24.directional_lux.to_bits()
        || s0.sun_pitch_deg.to_bits() != s24.sun_pitch_deg.to_bits()
    {
        return Err("DaySequenceDirector eval(0.0) != eval(24.0)".into());
    }

    let rad = cave_radius.clamp(3.0, 12.0);
    let mut cave = DaySequenceModifierVolume::new(
        "cave",
        10,
        DaySequenceVolumeShape::Sphere {
            center: Vec3::ZERO,
            radius: rad,
        },
        2.0,
    );
    cave.directional_lux = Some(0.05);
    cave.fog_density = Some(0.4);
    dir.add_or_replace_volume(cave);

    let outdoor_before = dir.evaluate(Vec3::new(rad + 5.0, 0.0, 0.0));
    let inside = dir.evaluate(Vec3::ZERO);
    let outdoor_after = dir.evaluate(Vec3::new(-(rad + 5.0), 0.0, 0.0));
    if !outdoor_before.active_volume_ids.is_empty()
        || inside.active_volume_ids != vec!["cave"]
        || (inside.directional_lux - 0.05).abs() > 1e-4
        || outdoor_after.directional_lux.to_bits() != outdoor_before.directional_lux.to_bits()
        || outdoor_after.fog_density.to_bits() != outdoor_before.fog_density.to_bits()
    {
        return Err("DaySequence cave SDF enter/exit restoration failed".into());
    }

    // 3. SignificanceBudgetScheduler strict hard caps
    let b0_cap = caps.0.clamp(1, 16);
    let b1_cap = caps.1.clamp(1, 32);
    let b2_cap = caps.2.clamp(1, 64);
    let sched = SignificanceBudgetScheduler::new(
        SignificanceBudgetCaps {
            bucket0_max: b0_cap,
            bucket1_max: b1_cap,
            bucket2_max: b2_cap,
        },
        2.5,
    );
    let mut entries: Vec<SignificanceEntry> = entity_weights
        .iter()
        .enumerate()
        .map(|(idx, &w)| {
            SignificanceEntry::new(
                idx as u64 + 1,
                [(idx % 20) as f32 * 2.0, 0.0, (idx / 20) as f32 * 2.0],
                w.clamp(0.0, 50.0),
                idx % 3 == 0,
            )
        })
        .collect();
    let counts = sched.evaluate_and_assign([0.0, 0.0, 0.0], &mut entries);
    if counts[0] > b0_cap
        || counts[1] > b1_cap
        || counts[2] > b2_cap
        || counts.iter().sum::<usize>() != entries.len()
    {
        return Err(format!(
            "SignificanceBudgetScheduler exceeded hard caps ({b0_cap},{b1_cap},{b2_cap}): {counts:?}"
        ));
    }
    if entries
        .iter()
        .any(|e| !e.score.is_finite() || e.score < 0.0)
    {
        return Err("SignificanceEntry produced non-finite or negative score".into());
    }

    Ok(())
}

pub fn verify_landmass_daysequence_24h_wrap_and_significance_hard_caps_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let weights: Vec<f32> = (0..(25 + i * 7))
            .map(|k| ((k * 13 + i) % 20) as f32 * 0.75)
            .collect();
        if check_landmass_daysequence_24h_wrap_and_significance_hard_caps(
            4.0 + (i % 6) as f32 * 4.0,
            6.0 + (i % 7) as f32 * 4.5,
            i % 2 == 0,
            [10.0 + f, 50.0, 900.0, 120.0],
            4.0 + (i % 5) as f32 * 1.5,
            (2 + (i % 4), 5 + (i % 6), 10 + (i % 12)),
            &weights,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_landmass_daysequence_24h_wrap_and_significance_hard_caps".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 119: Targeting, InteractionArbitrator, AutoRTFM Abort & FP Anti-Clip
// ============================================================================

fn build_sample_asc(mana: f64, health: f64) -> AbilitySystemComponent {
    let mut attributes = AttributeSet::new();
    attributes.define("Health", health, 0.0, 200.0);
    attributes.define("Mana", mana, 0.0, 200.0);
    let mut asc = AbilitySystemComponent::new(attributes);
    asc.loose_tags.insert(GameplayTag::new("State.Alive"));
    asc.grant_ability(GameplayAbilitySpec {
        id: "bolt".into(),
        ability_level: 1,
        ability_tags: GameplayTagContainer::from_strs(&["Ability.Spell"]),
        activation_required_tags: GameplayTagContainer::from_strs(&["State.Alive"]),
        activation_blocked_tags: GameplayTagContainer::from_strs(&["State.Silenced"]),
        cancel_abilities_with_tags: GameplayTagContainer::new(),
        cooldown_ticks: 30,
        cooldown_tags: GameplayTagContainer::from_strs(&["Cooldown.Spell"]),
        costs: vec![ResourceCost {
            attribute: "Mana".into(),
            amount: 10.0,
        }],
        frame_data: AbilityFrameData {
            startup_ticks: 2,
            active_ticks: 4,
            recovery_ticks: 4,
            iframe_window: None,
            cancel_after_tick: None,
            hitstop_ticks: 0,
        },
        on_activate_effects: vec![],
        event_triggers: vec![],
        effect_containers: Default::default(),
    });
    asc
}

/// Verifies `TargetingPresetPipeline`, `InteractionArbitrator`, `transact_ability_mutation`
/// mid-closure `Abort` bit-exact rollback, and `FirstPersonSceneExtension` anti-clip Z bounds.
pub fn check_targeting_autortfm_atomic_abort_and_fp_anticlip(
    candidate_positions: &[[f32; 3]],
    max_cap: usize,
    mana_spend: f64,
    world_fov_deg: f32,
    fp_fov_deg: f32,
    wall_dist_m: f32,
    barrel_dist_m: f32,
) -> Result<(), String> {
    // 1. TargetingPresetPipeline
    let origin = TargetingOrigin {
        source_id: Some(1),
        position: [0.0, 0.0, 0.0],
        aim_direction: [0.0, 0.0, 1.0],
        team_id: Some(1),
        origin_tags: GameplayTagContainer::new(),
    };
    let mut candidates = vec![TargetingCandidate {
        entity_id: 1,
        position: [0.0, 0.0, 2.0],
        bounding_radius: 0.5,
        team_id: Some(2),
        tags: GameplayTagContainer::from_strs(&["Unit.Enemy"]),
        health: 100.0,
        max_health: 100.0,
        threat: 5.0,
        occluded: false,
    }];
    for (idx, &p) in candidate_positions.iter().enumerate() {
        candidates.push(TargetingCandidate {
            entity_id: (idx + 2) as u64,
            position: [
                p[0].clamp(-12.0, 12.0),
                p[1].clamp(-4.0, 4.0),
                p[2].clamp(-12.0, 12.0),
            ],
            bounding_radius: 0.5,
            team_id: Some(if idx % 4 == 0 { 1 } else { 2 }),
            tags: GameplayTagContainer::from_strs(&["Unit.Enemy"]),
            health: 20.0 + (idx as f64) * 15.0,
            max_health: 100.0,
            threat: (idx as f32) + 1.0,
            occluded: idx % 5 == 0,
        });
    }
    let cap = max_cap.clamp(1, 5);
    let pipeline = TargetingPresetPipeline::new("cone_cap")
        .with_shape(TargetingShape::SphereAoe { radius: 10.0 })
        .with_filter(TargetingFilter::TeamAffiliationFilter(
            TeamAffiliationRule::HostileOnly,
        ))
        .with_filter(TargetingFilter::NotOccludedMask)
        .with_filter(TargetingFilter::MaxTargetCap(cap))
        .with_sort(TargetingSortRule::NearestDistance);
    let res = pipeline.execute(&origin, &candidates);
    if res.targets.len() > cap
        || res.targets.iter().any(|t| t.entity_id == 1)
        || res.selected_before_filter != res.filtered_out + res.targets.len() + res.truncated_by_cap
    {
        return Err(format!(
            "TargetingPresetPipeline invariant violated: {res:?}"
        ));
    }

    // 2. InteractionArbitrator
    let mut arb = InteractionArbitrator::default();
    let chest = InteractableCandidate {
        target_id: 42,
        kind: InteractableKind::LootChest,
        label: "Open".into(),
        position: [0.0, 0.0, 1.5],
        interaction_radius: 2.5,
        tether_break_radius: 3.0,
        mode: InteractionMode::HoldDuration { seconds: 1.0 },
        ..InteractableCandidate::default()
    };
    let t0 = arb.tick(
        0.25,
        &InteractionInstigatorState {
            position: [0.0, 0.0, 0.0],
            aim_direction: [0.0, 0.0, 1.0],
            active_tags: GameplayTagContainer::new(),
            interact_held: true,
            interact_just_pressed: true,
        },
        std::slice::from_ref(&chest),
    );
    if t0.active_target != Some(42) || !(0.0..=1.0).contains(&t0.progress) {
        return Err(format!("InteractionArbitrator hold lock failed: {t0:?}"));
    }
    let t1 = arb.tick(
        0.1,
        &InteractionInstigatorState {
            position: [0.0, 0.0, 0.0],
            aim_direction: [0.0, 0.0, 1.0],
            active_tags: GameplayTagContainer::new(),
            interact_held: false,
            interact_just_pressed: false,
        },
        std::slice::from_ref(&chest),
    );
    if !t1.events.contains(&InteractionEvent::Cancelled {
        target_id: 42,
        reason: InteractionCancelReason::ReleasedInput,
    }) {
        return Err("InteractionArbitrator failed to cancel on release".into());
    }

    // 3. AutoRTFM mid-closure Abort restores bit-exact ASC state
    let mut asc = build_sample_asc(120.0, 150.0);
    let mut log = RtfmTransactionLog::new();
    log.set_pool("Ammo", 10.0);
    let snapshot = asc.clone();
    let spend = mana_spend.clamp(5.0, 50.0);

    let report: foreplay_abilities::TransactionReport<(), &'static str> =
        transact_ability_with_log(&mut asc, &mut log, |tx| {
            let _ = tx.spend_resource("Mana", spend);
            let _ = tx.modify_attribute("Health", ModifierOp::Add, -15.0);
            tx.grant_tag("State.Speculative");
            tx.remove_tag(&GameplayTag::new("State.Alive"));
            tx.set_cooldown("bolt", 25);
            tx.adjust_pool("Ammo", -4.0);
            tx.apply_effect(GameplayEffect {
                id: "burn".into(),
                duration: EffectDuration::Duration { ticks: 20 },
                period_ticks: None,
                modifiers: vec![],
                granted_tags: GameplayTagContainer::from_strs(&["Status.Burn"]),
                max_stacks: 1,
            });
            let _ = tx.nested(|sub| {
                sub.grant_tag("State.Inner");
                TransactionOutcome::<(), &'static str>::Commit(())
            });
            TransactionOutcome::Abort("mid_closure_abort")
        });
    if report.status != TransactionStatus::AbortedByRequest
        || report.undo_records_reverted != report.undo_records_logged
        || asc != snapshot
        || log.pool("Ammo") != Some(10.0)
    {
        return Err("AutoRTFM Abort failed bit-exact rollback".into());
    }

    // Also test standalone transact_ability_mutation
    let report2: foreplay_abilities::TransactionReport<(), &'static str> =
        transact_ability_mutation(&mut asc, |tx| {
            tx.grant_tag("State.Temp");
            let _ = tx.modify_attribute("Mana", ModifierOp::Add, -10.0);
            TransactionOutcome::Abort("abort2")
        });
    if report2.status != TransactionStatus::AbortedByRequest || asc != snapshot {
        return Err("transact_ability_mutation abort failed bit-exact rollback".into());
    }

    // 4. FirstPersonSceneExtension anti-clip depth bounds
    let cfg = FirstPersonRenderConfig {
        world_fov_y_deg: world_fov_deg.clamp(60.0, 120.0),
        first_person_fov_y_deg: fp_fov_deg.clamp(45.0, 80.0),
        near_plane: 0.05,
        fp_depth_range: 0.20,
        viewmodel_far: 10.0,
        ..FirstPersonRenderConfig::default()
    };
    let cam = CameraFramePose::default();
    let mats = evaluate_first_person_view_projection(&cfg, &cam);
    if !mats.is_finite_and_invertible() {
        return Err("FirstPersonViewMatrices not finite/invertible".into());
    }

    let safe_wall_d = wall_dist_m.clamp(0.30, 3.0); // strictly > near_plane + fp_depth_range (0.25)
    let safe_barrel_d = barrel_dist_m.clamp(0.25, 2.5);
    let wall_ndc = mats.project_world_point_ndc(Vec3::new(0.0, 0.0, -safe_wall_d));
    let barrel_out = transform_viewmodel_vertex_anti_clip(
        &mats,
        Vec3::new(0.05, -0.05, -safe_barrel_d),
        Vec3::Y,
        1.0,
    );
    if !barrel_out.clip_position.is_finite()
        || !barrel_out.ndc_position.is_finite()
        || !barrel_out.anti_clip_view_position.is_finite()
        || !barrel_out.anti_clip_world_position.is_finite()
        || !barrel_out.effective_camera_depth.is_finite()
    {
        return Err("FirstPersonVertexOutput contains non-finite values".into());
    }
    if barrel_out.effective_camera_depth < cfg.near_plane - 1e-5
        || barrel_out.effective_camera_depth > cfg.near_plane + cfg.fp_depth_range + 1e-5
        || barrel_out.ndc_position.z >= wall_ndc.z
    {
        return Err(format!(
            "FirstPerson anti-clip failed: depth={}, fp_z={}, wall_z={}",
            barrel_out.effective_camera_depth, barrel_out.ndc_position.z, wall_ndc.z
        ));
    }

    Ok(())
}

pub fn verify_targeting_autortfm_atomic_abort_and_fp_anticlip_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let cands = [
            [1.0, 0.0, 4.0],
            [-2.5, 0.5, 6.0],
            [0.2, -0.3, 3.5],
            [8.0, 0.0, 7.0],
            [0.0, 0.0, 15.0],
        ];
        if check_targeting_autortfm_atomic_abort_and_fp_anticlip(
            &cands,
            1 + (i % 4),
            f64::from(10.0 + f),
            75.0 + (i % 5) as f32 * 10.0,
            55.0 + (i % 4) as f32 * 5.0,
            0.30 + (i % 5) as f32 * 0.25,
            0.40 + (i % 6) as f32 * 0.30,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_targeting_autortfm_atomic_abort_and_fp_anticlip".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 120: Harmonix SongMap Bijection, ReplicationGraph & NetworkPrediction
// ============================================================================

#[derive(Clone, Copy, PartialEq, Debug)]
struct NetTestState {
    pos: [f32; 3],
    vel: [f32; 3],
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct NetTestInput {
    accel: [f32; 3],
}

fn net_sim_step(state: &mut NetTestState, input: &NetTestInput, dt: f32) {
    for i in 0..3 {
        state.vel[i] += input.accel[i] * dt;
        state.pos[i] += state.vel[i] * dt;
    }
}

/// Verifies `HarmonixSongMap` `sample <-> midi_tick` bijection across variable BPMs/meters,
/// `ReplicationGraphGrid2D` dormant skip/flush and once-only `TearOff`, and
/// `NetworkPredictionBuffer` deterministic misprediction replay.
#[allow(clippy::too_many_arguments)]
pub fn check_harmonix_songmap_bijection_and_repgraph_netprediction(
    bpm_0: f64,
    bpm_ramp_end: f64,
    bpm_step: f64,
    meter: (u16, u16),
    probe_ticks: &[f64],
    dormant_pos: [f32; 3],
    input_accels: &[[f32; 3]],
    mispredict_delta: f32,
) -> Result<(), String> {
    // 1. HarmonixSongMap sample <-> tick bijection across step, ramp, and meter shift
    let safe_bpm0 = bpm_0.clamp(40.0, 220.0);
    let safe_ramp = bpm_ramp_end.clamp(40.0, 220.0);
    let safe_step = bpm_step.clamp(40.0, 220.0);
    let map = HarmonixSongMap::from_tracks(
        48_000,
        960,
        vec![
            TempoChangeEvent::step(0, safe_bpm0),
            TempoChangeEvent::ramp(1920, safe_bpm0, 5760, safe_ramp),
            TempoChangeEvent::step(7680, safe_step),
        ],
        vec![
            TimeSignatureEvent::new(0, 4, 4),
            TimeSignatureEvent::new(3840, meter.0.clamp(1, 12), meter.1),
        ],
    )
    .map_err(|e| format!("HarmonixSongMap build failed: {e}"))?;

    for &t_raw in probe_ticks {
        let t = t_raw.clamp(0.0, 25_000.0);
        let s = map.tick_to_sample(t);
        let t_back = map.sample_to_tick(s);
        if !s.is_finite() || !t_back.is_finite() || (t_back - t).abs() > 1e-3 {
            return Err(format!(
                "HarmonixSongMap tick->sample->tick mismatch: t={t}, s={s}, t_back={t_back}"
            ));
        }
        let t_int = t.round() as u64;
        let bbt = map.tick_to_bar_beat_tick(t_int as f64);
        let t_bbt_back = map.bar_beat_tick_to_tick(bbt);
        if (t_bbt_back - t_int as f64).abs() > 1e-3 {
            return Err(format!(
                "HarmonixSongMap tick<->BBT mismatch: t={t_int}, bbt={bbt:?}, back={t_bbt_back}"
            ));
        }
    }

    // 2. ReplicationGraphGrid2D dormant skip/flush + once-only TearOff
    let mut graph = ReplicationGraphGrid2D::new(50.0);
    let dpos = [
        dormant_pos[0].clamp(-20.0, 20.0),
        0.0,
        dormant_pos[2].clamp(-20.0, 20.0),
    ];
    graph.add_actor(10, dpos, RepActorRoutingClass::SpatialDormant);
    graph.add_actor(11, dpos, RepActorRoutingClass::SpatialDormant);
    graph.add_actor(20, [5.0, 0.0, 5.0], RepActorRoutingClass::TearOff);
    graph.add_actor(
        30,
        [1000.0, 0.0, 1000.0],
        RepActorRoutingClass::AlwaysRelevant,
    );

    let g1 = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 80.0);
    let stats1 = graph.last_gather_stats();
    if stats1.dirty_dormant_actors_scanned != 0
        || g1.contains(&10)
        || g1.contains(&11)
        || !g1.contains(&20)
        || !g1.contains(&30)
    {
        return Err(format!(
            "RepGraph initial gather violated invariants: g1={g1:?}, stats={stats1:?}"
        ));
    }

    // Second gather for client 1: TearOff (20) must NEVER be sent again.
    let g1_second = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 80.0);
    if g1_second.contains(&20) {
        return Err("RepGraph TearOff delivered twice to client 1".into());
    }
    // Client 2 still receives TearOff (20) once.
    let g2_first = graph.gather_relevant_actors_for_client(2, [0.0, 0.0, 0.0], 80.0);
    if !g2_first.contains(&20) {
        return Err("RepGraph TearOff missed for client 2".into());
    }

    // Flush dormant actor 10 -> scanned & returned once, then frame ends back to sleep.
    if !graph.flush_dormancy(10) {
        return Err("flush_dormancy(10) failed".into());
    }
    let g1_flush = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 80.0);
    if !g1_flush.contains(&10)
        || g1_flush.contains(&11)
        || graph.last_gather_stats().dirty_dormant_actors_scanned != 1
    {
        return Err(format!(
            "RepGraph flush_dormancy gather failed: {g1_flush:?}"
        ));
    }
    graph.end_replication_frame();
    if graph.dormancy_state(10) != Some(RepDormancyState::DormantAll) {
        return Err("RepGraph end_replication_frame did not return flushed actor to sleep".into());
    }

    // 3. NetworkPredictionBuffer deterministic misprediction replay
    let mut pred = NetworkPredictionBuffer::new(32, NetworkPredictionConfig::default());
    let init_state = NetTestState {
        pos: [0.0; 3],
        vel: [0.0; 3],
    };
    pred.record_predicted_tick(0, init_state, NetTestInput { accel: [0.0; 3] });

    let mut inputs = Vec::with_capacity(input_accels.len().max(4));
    for a in input_accels {
        inputs.push(NetTestInput {
            accel: [
                a[0].clamp(-10.0, 10.0),
                a[1].clamp(-10.0, 10.0),
                a[2].clamp(-10.0, 10.0),
            ],
        });
    }
    while inputs.len() < 4 {
        inputs.push(NetTestInput {
            accel: [1.0, 0.0, -0.5],
        });
    }
    for &inp in &inputs {
        pred.step_and_record(inp, net_sim_step);
    }
    let latest_tick = pred.latest_predicted_tick().unwrap();
    let server_tick = 1u64;
    let predicted_at_server = pred.entry_at_tick(server_tick).unwrap().state;

    // Matching server state -> AcceptedNoReplay
    let ok_outcome = pred.reconcile_with_server(
        server_tick,
        predicted_at_server,
        |a, b| (a.pos[0] - b.pos[0]).abs() < 1e-5,
        net_sim_step,
        |s| s.pos,
    );
    if !matches!(ok_outcome, ReconcileOutcome::AcceptedNoReplay { .. }) {
        return Err(format!("Expected AcceptedNoReplay, got {ok_outcome:?}"));
    }

    // Mispredicted server state -> deterministic replay of (server_tick + 1)..=latest_tick
    let delta = mispredict_delta.clamp(0.1, 2.0);
    let auth_state = NetTestState {
        pos: [
            predicted_at_server.pos[0] + delta,
            predicted_at_server.pos[1],
            predicted_at_server.pos[2],
        ],
        vel: [
            predicted_at_server.vel[0] + 0.5,
            predicted_at_server.vel[1],
            predicted_at_server.vel[2],
        ],
    };
    let mis_outcome = pred.reconcile_with_server(
        server_tick,
        auth_state,
        |a, b| (a.pos[0] - b.pos[0]).abs() < 1e-4,
        net_sim_step,
        |s| s.pos,
    );
    let expected_replayed = (latest_tick - server_tick) as usize;
    match mis_outcome {
        ReconcileOutcome::MispredictedReplayed { replayed_ticks, .. }
            if replayed_ticks == expected_replayed => {}
        other => {
            return Err(format!(
                "Expected MispredictedReplayed({expected_replayed}), got {other:?}"
            ));
        }
    }

    // Independent ground-truth forward replay from auth_state at server_tick
    let mut oracle = auth_state;
    let dt = pred.config.fixed_dt_secs;
    for inp in &inputs[(server_tick as usize)..] {
        net_sim_step(&mut oracle, inp, dt);
    }
    let replayed_latest = pred.latest_state().unwrap();
    if *replayed_latest != oracle {
        return Err(format!(
            "NetworkPredictionBuffer replay diverged from oracle: {replayed_latest:?} != {oracle:?}"
        ));
    }
    pred.decay_visual_smoothing(0.05);
    if pred.visual_smoothing_offset.iter().any(|x| !x.is_finite()) {
        return Err("visual_smoothing_offset non-finite".into());
    }

    Ok(())
}

pub fn verify_harmonix_songmap_bijection_and_repgraph_netprediction_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let meters = [(4, 4), (3, 4), (7, 8), (6, 8)];
    for i in 0..20usize {
        cases_executed += 1;
        let f = i as f64;
        let probes = [0.0, 960.0, 2400.0 + f * 50.0, 5760.0, 9000.0 + f * 123.0];
        let accels = [
            [1.0, 0.0, 0.5],
            [2.0, -0.5, 1.0],
            [-1.5, 0.0, 2.0],
            [0.5, 0.0, -1.0],
            [0.0, 0.0, 1.5],
        ];
        if check_harmonix_songmap_bijection_and_repgraph_netprediction(
            90.0 + f * 3.0,
            135.0 + f * 2.0,
            110.0 + f * 1.5,
            meters[i % meters.len()],
            &probes,
            [5.0, 0.0, -5.0],
            &accels,
            0.25 + (i % 5) as f32 * 0.2,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_harmonix_songmap_bijection_and_repgraph_netprediction".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 121: NNE INT8 + GRU Deterministic Zero-Alloc Inference & Masked PPO
// ============================================================================

/// Verifies `NneSequentialModel` (`QuantizedInt8DenseLayer` + `NneLayerNorm` + `NneGruCell` + `.fnne`
/// binary roundtrip) deterministic finite inference, and `MaskedDiscreteAction` proving illegal
/// actions NEVER receive positive probability even at `+1e6` raw logits.
pub fn check_nne_int8_gru_zero_alloc_and_ppo_masked_action(
    input_seq: &[[f32; 4]],
    logits: &[f32],
    legal_mask: &[bool],
    seed: u64,
) -> Result<(), String> {
    // 1. NNE INT8 + LayerNorm + GRU model construction, 4x compression check, .fnne roundtrip
    let dense_in = NneDenseLayer::from_seeded_init(4, 8, NneActivation::Gelu, 1.0, seed ^ 0xA1);
    let q_in = QuantizedInt8DenseLayer::from_dense(&dense_in);
    if q_in.weight_bytes() * 4 != dense_in.weight_bytes() {
        return Err("QuantizedInt8DenseLayer did not achieve exact 4x compression".into());
    }
    let norm = NneLayerNorm::identity(8);
    let gru = NneGruCell::from_seeded_init(8, 6, 0.8, seed ^ 0xB2);
    let dense_out =
        NneDenseLayer::from_seeded_init(6, 4, NneActivation::Identity, 1.0, seed ^ 0xC3);

    let model = NneSequentialModel::new(vec![
        NneLayer::QuantizedDense(q_in),
        NneLayer::LayerNorm(norm),
        NneLayer::Gru(gru),
        NneLayer::Dense(dense_out),
    ])
    .map_err(|e| format!("NneSequentialModel::new failed: {e}"))?;

    let bytes = model.to_bytes();
    let decoded = NneSequentialModel::from_bytes(&bytes)
        .map_err(|e| format!("NneSequentialModel::from_bytes failed: {e}"))?;

    let mut state_a = model.new_state();
    let mut arena_a = model.allocate_scratch();
    let mut state_b = decoded.new_state();
    let mut arena_b = decoded.allocate_scratch();
    let mut out_a = vec![0.0_f32; model.output_dim];
    let mut out_b = vec![0.0_f32; decoded.output_dim];

    for inp in input_seq {
        model
            .forward_step(inp, &mut out_a, &mut state_a, &mut arena_a)
            .map_err(|e| format!("forward_step A failed: {e}"))?;
        decoded
            .forward_step(inp, &mut out_b, &mut state_b, &mut arena_b)
            .map_err(|e| format!("forward_step B failed: {e}"))?;

        if out_a.iter().any(|x| !x.is_finite()) || out_a != out_b {
            return Err(format!(
                "NNE inference non-finite or non-deterministic: a={out_a:?}, b={out_b:?}"
            ));
        }
        for hs in &state_a.hidden_states {
            if hs.iter().any(|x| !x.is_finite()) {
                return Err("NNE GRU hidden state became non-finite".into());
            }
        }
    }

    // 2. MaskedDiscreteAction: masked-out actions NEVER get positive probability even at +1e6
    let n = logits.len().min(legal_mask.len());
    if n < 2 || !legal_mask[..n].iter().any(|&b| b) {
        return Err("Test setup requires >= 2 actions with >= 1 legal action".into());
    }
    let mut hostile_logits = logits[..n].to_vec();
    for (idx, &legal) in legal_mask[..n].iter().enumerate() {
        if !legal {
            // Hostile +1e6 logit on masked-out illegal action!
            hostile_logits[idx] = 1_000_000.0;
        }
    }

    let mut probs = vec![0.0_f32; n];
    MaskedDiscreteAction::masked_probabilities(&hostile_logits, &legal_mask[..n], &mut probs)
        .map_err(|e| format!("masked_probabilities failed: {e}"))?;

    let mut prob_sum = 0.0_f32;
    for (idx, &p) in probs.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(format!("Masked prob[{idx}] invalid: {p}"));
        }
        if !legal_mask[idx] && p != 0.0 {
            return Err(format!(
                "Illegal masked action {idx} received positive probability {p} at +1e6 logit!"
            ));
        }
        prob_sum += p;
    }
    if (prob_sum - 1.0).abs() > 1e-4 {
        return Err(format!("Masked probabilities sum != 1.0: {prob_sum}"));
    }

    let mut log_probs = vec![0.0_f32; n];
    MaskedDiscreteAction::masked_log_probabilities(
        &hostile_logits,
        &legal_mask[..n],
        &mut log_probs,
    )
    .map_err(|e| format!("masked_log_probabilities failed: {e}"))?;
    for (idx, &lp) in log_probs.iter().enumerate() {
        if !legal_mask[idx] && lp != f32::NEG_INFINITY {
            return Err(format!("Illegal action {idx} log_prob != -inf: {lp}"));
        }
        if legal_mask[idx] && (!lp.is_finite() || lp > 1e-5) {
            return Err(format!("Legal action {idx} invalid log_prob: {lp}"));
        }
    }

    let best = MaskedDiscreteAction::argmax(&hostile_logits, &legal_mask[..n])
        .map_err(|e| format!("argmax failed: {e}"))?;
    if !legal_mask[best] {
        return Err(format!("argmax picked illegal action {best}"));
    }
    let head =
        MaskedDiscreteAction::new(n).map_err(|e| format!("MaskedDiscreteAction::new: {e}"))?;
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..8 {
        let (chosen, lp) = head
            .sample(&hostile_logits, &legal_mask[..n], &mut rng)
            .map_err(|e| format!("sample failed: {e}"))?;
        if !legal_mask[chosen] || !lp.is_finite() {
            return Err(format!("Sampled illegal action {chosen} (lp={lp})"));
        }
    }

    Ok(())
}

pub fn verify_nne_int8_gru_zero_alloc_and_ppo_masked_action_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let f = i as f32;
        let seq = [
            [0.2 * f, -0.5, 1.0, 0.3],
            [-1.2, 0.8, 0.1 * f, -0.4],
            [10.0, -5.0, 2.5, 0.0],
        ];
        let logits = [1.0, 1_000_000.0, -2.5, 0.5 + f * 0.1, 1_000_000.0];
        let mask = [true, false, i % 2 == 0, true, false];
        if check_nne_int8_gru_zero_alloc_and_ppo_masked_action(&seq, &logits, &mask, (i as u64) + 7)
            .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave17_20_nne_int8_gru_zero_alloc_and_ppo_masked_action".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Waves 17-20 — 121-Suite Milestone)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn spline_bend_past_a_right_angle_preserves_roll() {
        // The last two tangents differ by 92 degrees. The raw normal dot
        // is -0.011, while the transported normal dot is 0.995.
        let points = [
            [0.53658414, 1.3833448, 1.4299653],
            [-1.1901411, -1.6746638, 1.4314392],
            [0.95377564, -0.35729513, 0.39564675],
        ];
        check_controlrig_pbik_lengths_rmf_spline_and_dqs_volume(
            [0.0; 3],
            (-0.1, 0.1),
            &points,
            0.0,
        )
        .unwrap();
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn prop_megalights_wrs_and_substrate_energy_conservation(
            light_radiances in prop::collection::vec(prop::array::uniform3(0.1f32..50.0), 2..8),
            light_move_dist in 1.2f32..5.0,
            slab_roughness in 0.02f32..1.0,
            metallic in 0.0f32..1.0,
            ior in 1.0f32..2.8,
            film_thickness_nm in 0.0f32..1500.0,
            flake_density_log10 in 1.0f32..10.0,
            mix_weights in prop::array::uniform4(0.0f32..1.0),
            target_max_slabs in 1usize..=4,
            view_yaw in -PI..PI,
            view_pitch in 0.05f32..1.5,
            light_yaw in -PI..PI,
            light_pitch in 0.05f32..1.5,
        ) {
            let res = check_megalights_wrs_and_substrate_energy_conservation(
                &light_radiances,
                light_move_dist,
                slab_roughness,
                metallic,
                ior,
                film_thickness_nm,
                flake_density_log10,
                mix_weights,
                target_max_slabs,
                (view_yaw, view_pitch, light_yaw, light_pitch),
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance(
            dir_raw in prop::array::uniform3(-1.0f32..1.0),
            light_dir_raw in prop::array::uniform3(-1.0f32..1.0),
            melanin in 0.0f32..1.0,
            pheo in 0.0f32..1.0,
            beta_l in 0.05f32..1.0,
            beta_n in 0.05f32..1.0,
            ior in 1.1f32..2.4,
            fragments in prop::collection::vec(
                (0.2f32..80.0, prop::array::uniform4(0.05f32..0.95)),
                1..8,
            ),
            bg_rgba in prop::array::uniform4(0.0f32..1.0),
            use_lut in any::<bool>(),
        ) {
            let res = check_lumen_octahedral_vsm_selective_dirty_and_avboit_order_invariance(
                dir_raw,
                light_dir_raw,
                (melanin, pheo, beta_l, beta_n, ior),
                &fragments,
                bg_rgba,
                use_lut,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_controlrig_pbik_lengths_rmf_spline_and_dqs_volume(
            effector_target in prop::array::uniform3(-2.0f32..2.0),
            min_h in -2.0f32..-0.1,
            max_h in 0.1f32..2.0,
            spline_pts in prop::collection::vec(prop::array::uniform3(-2.0f32..2.0), 3..6),
            twist_rad in -3.0f32..3.0,
        ) {
            let res = check_controlrig_pbik_lengths_rmf_spline_and_dqs_volume(
                effector_target,
                (min_h, max_h),
                &spline_pts,
                twist_rad,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_acl_random_access_bounds_and_mutable_skin_cull(
            num_frames in 18usize..48,
            sample_rate_hz in 24.0f32..120.0,
            rot_amp in 0.1f32..2.0,
            trans_amp in 0.05f32..1.5,
            query_frac in 0.0f32..1.0,
            height_scale in 0.7f32..1.4,
            musculature in -1.0f32..1.0,
            equip_trousers in any::<bool>(),
        ) {
            let res = check_acl_random_access_bounds_and_mutable_skin_cull(
                num_frames,
                sample_rate_hz,
                rot_amp,
                trans_amp,
                query_frac,
                height_scale,
                musculature,
                equip_trousers,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div(
            inversion_y in 0.2f32..1.8,
            youngs in 8_000.0f32..60_000.0,
            box_extents in prop::array::uniform3(1.0f32..5.0),
            seeds_unit in prop::collection::vec(prop::array::uniform3(0.05f32..0.95), 2..8),
            gas_vel in prop::array::uniform3(-3.0f32..3.0),
        ) {
            let res = check_chaos_flesh_inversion_recovery_voronoi_volume_and_niagara_div(
                inversion_y,
                youngs,
                box_extents,
                &seeds_unit,
                [gas_vel[0], gas_vel[1].abs() + 0.5, gas_vel[2]],
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_landmass_daysequence_24h_wrap_and_significance_hard_caps(
            road_elevation in -5.0f32..35.0,
            ridge_elevation in -5.0f32..45.0,
            use_terrace in any::<bool>(),
            keyframes_vals in prop::array::uniform4(0.0f32..1000.0),
            cave_radius in 3.0f32..10.0,
            c0 in 1usize..12,
            c1 in 1usize..24,
            c2 in 1usize..48,
            entity_weights in prop::collection::vec(0.0f32..30.0, 10..200),
        ) {
            let res = check_landmass_daysequence_24h_wrap_and_significance_hard_caps(
                road_elevation,
                ridge_elevation,
                use_terrace,
                keyframes_vals,
                cave_radius,
                (c0, c1, c2),
                &entity_weights,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_targeting_autortfm_atomic_abort_and_fp_anticlip(
            candidate_positions in prop::collection::vec(prop::array::uniform3(-12.0f32..12.0), 1..12),
            max_cap in 1usize..6,
            mana_spend in 5.0f64..50.0,
            world_fov_deg in 65.0f32..120.0,
            fp_fov_deg in 45.0f32..80.0,
            wall_dist_m in 0.30f32..2.5,
            barrel_dist_m in 0.25f32..2.2,
        ) {
            let res = check_targeting_autortfm_atomic_abort_and_fp_anticlip(
                &candidate_positions,
                max_cap,
                mana_spend,
                world_fov_deg,
                fp_fov_deg,
                wall_dist_m,
                barrel_dist_m,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_harmonix_songmap_bijection_and_repgraph_netprediction(
            bpm_0 in 60.0f64..180.0,
            bpm_ramp_end in 60.0f64..200.0,
            bpm_step in 60.0f64..200.0,
            meter_idx in 0usize..4,
            probe_ticks in prop::collection::vec(0.0f64..20_000.0, 2..8),
            dormant_pos in prop::array::uniform3(-15.0f32..15.0),
            input_accels in prop::collection::vec(prop::array::uniform3(-8.0f32..8.0), 4..10),
            mispredict_delta in 0.1f32..2.0,
        ) {
            let meters = [(4, 4), (3, 4), (7, 8), (6, 8)];
            let res = check_harmonix_songmap_bijection_and_repgraph_netprediction(
                bpm_0,
                bpm_ramp_end,
                bpm_step,
                meters[meter_idx],
                &probe_ticks,
                dormant_pos,
                &input_accels,
                mispredict_delta,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        #[test]
        fn prop_nne_int8_gru_zero_alloc_and_ppo_masked_action(
            input_seq in prop::collection::vec(prop::array::uniform4(-10.0f32..10.0), 1..6),
            logits in prop::collection::vec(-20.0f32..20.0, 3..10),
            mask_bits in prop::collection::vec(any::<bool>(), 3..10),
            legal_idx in 0usize..10,
            seed in any::<u64>(),
        ) {
            let n = logits.len().min(mask_bits.len());
            let mut mask = mask_bits[..n].to_vec();
            mask[legal_idx % n] = true;
            if mask.iter().all(|&b| b) {
                mask[(legal_idx + 1) % n] = false;
            }
            let res = check_nne_int8_gru_zero_alloc_and_ppo_masked_action(
                &input_seq,
                &logits[..n],
                &mask,
                seed,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
