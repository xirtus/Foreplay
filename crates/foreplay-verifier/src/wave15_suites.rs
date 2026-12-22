//! Track 15D (Wave 15): Adversarial Verifier Proptest & Fuzz Suites (`src/wave15_suites.rs`).
//!
//! 5 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 100 -> 105 suites):
//! 1. `prop_mannequin_6_dialect_retarget_identity_and_unit_quats` (`foreplay-assets::mannequins`)
//! 2. `prop_wardrobe_garment_shell_and_spec_gloss_pbr_bounds` (`foreplay-assets::mannequins`)
//! 3. `prop_bollo_quintic_inertializer_zero_overshoot_and_c2_decay` (`foreplay-core::locomotion_crafter`)
//! 4. `prop_locomotion_feather_mask_sync_phase_and_look_clamps` (`foreplay-core::locomotion_crafter`)
//! 5. `prop_clip_crafter_periodicity_and_showcase_hydration` (`foreplay-core::locomotion_crafter` + `foreplay-player::hydration`)

use bevy_math::{Quat, Vec3};
use foreplay_assets::mannequins::{
    BindStance, BodyRegion, CanonicalBone, OwnSkinRetargeter, RigDialect, RigSkeletonBind,
    StandardCharacterId, WardrobeLook, build_dialect_bind_skeleton, build_procedural_bind_skeleton,
    build_procedural_bind_skeleton_with_stance, classify_skinned_vertex_regions,
    convert_spec_gloss_to_metallic_roughness, extract_garment_shell_mesh, resolve_canonical_bone,
};
use foreplay_core::locomotion_crafter::{
    AnatomicalLookAtConfig, AnatomicalLookAtSolver, BoneFeatherMask, BonePoseInertializer,
    FootPhaseSyncGroup, FootSyncEventKind, FootSyncMarker, GaitArchetype, GaitStyleKnobs,
    HumanoidBone, HumanoidPoseTrs, HumanoidRigMap, JointVelocity, LocomotionClipCrafter,
    QuinticScalarDecay, StrideWarper, blend_layered_per_bone,
};
use foreplay_ir::IrScene;
use foreplay_player::hydration::HydratedGameSession;

use crate::VerificationReceipt;

const SHOWCASE_FSCN: &str =
    include_str!("../../../templates/standard-heroes/mannequin_locomotion_showcase.fscn");

fn quat_equiv_close(a: Quat, b: Quat, eps: f32) -> bool {
    let an = a.normalize();
    let bn = b.normalize();
    let d1 = (an - bn).length();
    let d2 = (an + bn).length();
    d1.min(d2) <= eps
}

fn axis_from_seed(seed: u32) -> Vec3 {
    let x = ((seed & 0xFF) as f32) / 127.5 - 1.0;
    let y = (((seed >> 8) & 0xFF) as f32) / 127.5 - 1.0;
    let z = (((seed >> 16) & 0xFF) as f32) / 127.5 - 1.0;
    Vec3::new(x, y, z).normalize_or(Vec3::Y)
}

// ============================================================================
// Suite 101 (Wave 15.1): 6-Dialect OwnSkinRetargeter Identity & Unit Quats
// ============================================================================

fn build_wave15_dialect_skeletons() -> Vec<RigSkeletonBind> {
    let andreas_spec = StandardCharacterId::AndreasXirtus.spec();
    let hipster_spec = StandardCharacterId::BlondeHipsterFemale.spec();
    let rosebud_spec = StandardCharacterId::RosebudFemaleMhx.spec();

    vec![
        build_procedural_bind_skeleton_with_stance(&andreas_spec, BindStance::TPose),
        build_procedural_bind_skeleton_with_stance(&andreas_spec, BindStance::APose45),
        build_procedural_bind_skeleton(&hipster_spec),
        build_procedural_bind_skeleton(&rosebud_spec),
        build_dialect_bind_skeleton(RigDialect::Anima44, BindStance::TPose, 1.75),
        build_dialect_bind_skeleton(RigDialect::Motifect, BindStance::TPose, 1.80),
        build_dialect_bind_skeleton(RigDialect::RigifyDef, BindStance::APose45, 1.72),
    ]
}

/// Verifies 6-dialect `OwnSkinRetargeter` bind-pose identity reproduction, unit-norm quaternion
/// output under arbitrary perturbations, proportional hip scaling, and colliding bone disambiguation.
pub fn check_mannequin_6_dialect_retarget_identity_and_unit_quats(
    src_idx_raw: usize,
    dst_idx_raw: usize,
    rot_axis_seed: u32,
    rot_angle_rad: f32,
    hip_delta: [f32; 3],
) -> Result<(), String> {
    // Colliding bone-name disambiguation: Mixamo LeftLeg = calf vs Motifect LeftLeg = thigh.
    if resolve_canonical_bone("LeftLeg", RigDialect::Mixamo) != Some(CanonicalBone::LeftCalf) {
        return Err("Mixamo LeftLeg did not resolve to CanonicalBone::LeftCalf".into());
    }
    if resolve_canonical_bone("LeftLeg", RigDialect::Motifect) != Some(CanonicalBone::LeftThigh) {
        return Err("Motifect LeftLeg did not resolve to CanonicalBone::LeftThigh".into());
    }

    let skeletons = build_wave15_dialect_skeletons();
    let src_bind = &skeletons[src_idx_raw % skeletons.len()];
    let dst_bind = &skeletons[dst_idx_raw % skeletons.len()];

    let retargeter = OwnSkinRetargeter::calibrate(src_bind, dst_bind);
    let leg_scale = retargeter.leg_length_scale();
    if !leg_scale.is_finite() || leg_scale <= 0.0 {
        return Err(format!("Invalid leg_length_scale: {leg_scale}"));
    }

    // 1. Bind-pose input reproduces target bind pose within 1e-4.
    let src_bind_rots = src_bind.local_rotations();
    let src_bind_hips = src_bind.root_translation();
    let bind_out = retargeter.retarget_pose(&src_bind_rots, src_bind_hips);

    let dst_bind_rots = dst_bind.local_rotations();
    if bind_out.local_rotations.len() != dst_bind_rots.len()
        || bind_out.world_rotations.len() != dst_bind_rots.len()
    {
        return Err("RetargetedPose joint count mismatch".into());
    }
    for (i, (&got, &expected)) in bind_out
        .local_rotations
        .iter()
        .zip(dst_bind_rots.iter())
        .enumerate()
    {
        if !got.is_finite() || (got.length() - 1.0).abs() > 1e-4 {
            return Err(format!(
                "Bind output local quat[{i}] not unit-norm: {got:?}"
            ));
        }
        if !quat_equiv_close(got, expected, 1e-4) {
            return Err(format!(
                "Bind pose local quat[{i}] mismatch ({:?} -> {:?}): got {got:?}, expected {expected:?}",
                src_bind.dialect, dst_bind.dialect
            ));
        }
    }
    if (bind_out.hips_translation - dst_bind.root_translation()).length() > 1e-4 {
        return Err(format!(
            "Bind hips_translation mismatch: got {:?}, expected {:?}",
            bind_out.hips_translation,
            dst_bind.root_translation()
        ));
    }

    // 2. Arbitrary source local rotation perturbations produce finite unit-norm target quaternions
    //    and hip displacement scales proportionally with leg_length_scale.
    let axis = axis_from_seed(rot_axis_seed);
    let angle = if rot_angle_rad.is_finite() {
        rot_angle_rad.clamp(-std::f32::consts::PI, std::f32::consts::PI)
    } else {
        0.35
    };
    let mut perturbed_rots = src_bind_rots;
    for (idx, q) in perturbed_rots.iter_mut().enumerate() {
        let local_angle = angle * (0.25 + 0.75 * (((idx % 5) as f32) / 4.0));
        let dq = Quat::from_axis_angle(axis, local_angle);
        *q = (*q * dq).normalize();
    }

    let safe_delta = Vec3::new(
        if hip_delta[0].is_finite() {
            hip_delta[0].clamp(-2.0, 2.0)
        } else {
            0.0
        },
        if hip_delta[1].is_finite() {
            hip_delta[1].clamp(-1.0, 1.0)
        } else {
            0.0
        },
        if hip_delta[2].is_finite() {
            hip_delta[2].clamp(-2.0, 2.0)
        } else {
            0.0
        },
    );
    let out = retargeter.retarget_pose(&perturbed_rots, src_bind_hips + safe_delta);

    for (i, q) in out.local_rotations.iter().enumerate() {
        if !q.is_finite() || (q.length() - 1.0).abs() > 1e-4 {
            return Err(format!("Perturbed local quat[{i}] invalid: {q:?}"));
        }
    }
    for (i, q) in out.world_rotations.iter().enumerate() {
        if !q.is_finite() || (q.length() - 1.0).abs() > 1e-4 {
            return Err(format!("Perturbed world quat[{i}] invalid: {q:?}"));
        }
    }
    if !out.hips_translation.is_finite() {
        return Err("Non-finite retargeted hips_translation".into());
    }
    let expected_hips = dst_bind.root_translation() + safe_delta * leg_scale;
    if (out.hips_translation - expected_hips).length() > 1e-4 {
        return Err(format!(
            "Proportional hip scaling mismatch: got {:?}, expected {expected_hips:?}",
            out.hips_translation
        ));
    }

    Ok(())
}

pub fn verify_mannequin_6_dialect_retarget_identity_and_unit_quats_suite() -> VerificationReceipt {
    let skeletons = build_wave15_dialect_skeletons();
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for s in 0..skeletons.len() {
        for d in 0..skeletons.len() {
            cases_executed += 1;
            let seed = ((s as u32 + 1) * 73_856_093) ^ ((d as u32 + 1) * 19_349_663);
            if check_mannequin_6_dialect_retarget_identity_and_unit_quats(
                s,
                d,
                seed,
                0.45 * ((s + d) as f32 * 0.25 - 0.5),
                [0.15, -0.08, 0.25],
            )
            .is_err()
            {
                invariants_held = false;
            }
        }
    }

    VerificationReceipt {
        suite_name: "wave15_mannequin_6_dialect_retarget_identity_and_unit_quats".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 102 (Wave 15.2): Wardrobe Garment Shell & SpecGloss PBR Bounds
// ============================================================================

/// Verifies `classify_skinned_vertex_regions`, `extract_garment_shell_mesh`, and
/// `convert_spec_gloss_to_metallic_roughness` invariants across random weights, normals,
/// shell offsets, and glossiness inputs.
pub fn check_wardrobe_garment_shell_and_spec_gloss_pbr_bounds(
    weights: &[[f32; 4]],
    normals: &[[f32; 3]],
    shell_offset: f32,
    diffuse_factor: [f32; 4],
    specular_factor: [f32; 3],
    glossiness: f32,
    use_hipster_wardrobe: bool,
) -> Result<(), String> {
    let joint_regions = [
        BodyRegion::Hips,
        BodyRegion::Torso,
        BodyRegion::Shoulder,
        BodyRegion::UpperArm,
        BodyRegion::ForeArm,
        BodyRegion::Thigh,
        BodyRegion::Calf,
        BodyRegion::Head,
    ];

    let vert_count = weights.len().clamp(3, 24);
    let mut j_indices = Vec::with_capacity(vert_count);
    let mut j_weights = Vec::with_capacity(vert_count);
    let mut positions = Vec::with_capacity(vert_count);
    let mut safe_normals = Vec::with_capacity(vert_count);

    for i in 0..vert_count {
        let base_j = (i % joint_regions.len()) as u16;
        j_indices.push([
            base_j,
            ((base_j + 1) % joint_regions.len() as u16),
            ((base_j + 2) % joint_regions.len() as u16),
            ((base_j + 3) % joint_regions.len() as u16),
        ]);
        let raw_w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        j_weights.push([
            if raw_w[0].is_finite() {
                raw_w[0].clamp(0.0, 1.0)
            } else {
                0.5
            },
            if raw_w[1].is_finite() {
                raw_w[1].clamp(0.0, 1.0)
            } else {
                0.0
            },
            if raw_w[2].is_finite() {
                raw_w[2].clamp(0.0, 1.0)
            } else {
                0.0
            },
            if raw_w[3].is_finite() {
                raw_w[3].clamp(0.0, 1.0)
            } else {
                0.0
            },
        ]);

        positions.push([
            (i as f32) * 0.12,
            1.0 + ((i % 4) as f32) * 0.15,
            ((i % 3) as f32) * 0.08,
        ]);
        let raw_n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        safe_normals.push([
            if raw_n[0].is_finite() {
                raw_n[0].clamp(-10.0, 10.0)
            } else {
                0.0
            },
            if raw_n[1].is_finite() {
                raw_n[1].clamp(-10.0, 10.0)
            } else {
                1.0
            },
            if raw_n[2].is_finite() {
                raw_n[2].clamp(-10.0, 10.0)
            } else {
                0.0
            },
        ]);
    }

    let regions = classify_skinned_vertex_regions(&j_indices, &j_weights, &joint_regions);
    if regions.len() != vert_count {
        return Err(format!(
            "classify_skinned_vertex_regions length mismatch: {} != {vert_count}",
            regions.len()
        ));
    }

    // Build triangles covering consecutive triples and same-region triples so extraction runs
    // both on filtered and matching triangles.
    let mut indices = Vec::new();
    for i in 0..vert_count.saturating_sub(2) {
        indices.push(i as u32);
        indices.push((i + 1) as u32);
        indices.push((i + 2) as u32);
    }
    // Include at least one uniform triangle from vertex 0..3 when regions match.
    for i in 0..vert_count {
        indices.push(i as u32);
        indices.push(i as u32);
        indices.push(i as u32);
    }

    let look = if use_hipster_wardrobe {
        WardrobeLook::blonde_hipster_colorful()
    } else {
        WardrobeLook::andreas_graphene_default()
    };
    let safe_offset = if shell_offset.is_finite() {
        shell_offset.clamp(-0.05, 0.05)
    } else {
        0.005
    };

    for target_regions in [look.top_target_regions(), look.bottom_target_regions()] {
        let (shell_pos, shell_idx) = extract_garment_shell_mesh(
            &positions,
            &safe_normals,
            &indices,
            &regions,
            &target_regions,
            safe_offset,
        );
        if shell_idx.len() % 3 != 0 {
            return Err("Garment shell index buffer is not triangle-aligned".into());
        }
        for (vi, p) in shell_pos.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(format!("Non-finite garment shell vertex[{vi}]: {p:?}"));
            }
        }
        for &idx in &shell_idx {
            if (idx as usize) >= shell_pos.len() {
                return Err(format!(
                    "Garment shell index {idx} out of bounds (positions.len() = {})",
                    shell_pos.len()
                ));
            }
        }
    }

    let safe_diff = [
        if diffuse_factor[0].is_finite() {
            diffuse_factor[0]
        } else {
            0.5
        },
        if diffuse_factor[1].is_finite() {
            diffuse_factor[1]
        } else {
            0.5
        },
        if diffuse_factor[2].is_finite() {
            diffuse_factor[2]
        } else {
            0.5
        },
        if diffuse_factor[3].is_finite() {
            diffuse_factor[3]
        } else {
            1.0
        },
    ];
    let safe_spec = [
        if specular_factor[0].is_finite() {
            specular_factor[0]
        } else {
            0.5
        },
        if specular_factor[1].is_finite() {
            specular_factor[1]
        } else {
            0.5
        },
        if specular_factor[2].is_finite() {
            specular_factor[2]
        } else {
            0.5
        },
    ];
    let safe_gloss = if glossiness.is_finite() {
        glossiness
    } else {
        0.5
    };

    let converted = convert_spec_gloss_to_metallic_roughness(safe_diff, safe_spec, safe_gloss);
    if !converted.metallic_factor.is_finite() || !(0.0..=1.0).contains(&converted.metallic_factor) {
        return Err(format!(
            "PBR metallic_factor out of [0,1]: {}",
            converted.metallic_factor
        ));
    }
    if !converted.roughness_factor.is_finite() || !(0.0..=1.0).contains(&converted.roughness_factor)
    {
        return Err(format!(
            "PBR roughness_factor out of [0,1]: {}",
            converted.roughness_factor
        ));
    }
    for (ci, c) in converted.base_color_factor.iter().enumerate() {
        if !c.is_finite() || !(0.0..=1.0).contains(c) {
            return Err(format!("PBR base_color_factor[{ci}] out of [0,1]: {c}"));
        }
    }

    Ok(())
}

pub fn verify_wardrobe_garment_shell_and_spec_gloss_pbr_bounds_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..16 {
        cases_executed += 1;
        let w = [
            [0.8, 0.2, 0.0, 0.0],
            [0.1, 0.7, 0.2, 0.0],
            [0.0, 0.1, 0.9, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0, 0.0],
            [0.6, 0.3, 0.1, 0.0],
        ];
        let n = [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.5, 0.25],
            [0.2, -0.8, 0.5],
        ];
        let g = (i as f32) / 15.0;
        let diff = [0.05 * (i as f32), 0.1, 0.8 - 0.04 * (i as f32), 1.0];
        let spec = [1.0 - g * 0.5, 0.85, g];
        if check_wardrobe_garment_shell_and_spec_gloss_pbr_bounds(
            &w,
            &n,
            0.004 * (1.0 + (i % 4) as f32),
            diff,
            spec,
            g,
            i % 2 == 0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave15_wardrobe_garment_shell_and_spec_gloss_pbr_bounds".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 103 (Wave 15.3): Bollo Quintic Inertializer Zero Overshoot & C2 Decay
// ============================================================================

/// Verifies Bollo GDC 2018 `QuinticScalarDecay` zero sign-flip overshoot, initial match `at(0) ~= x0`,
/// exact `0.0` at `t >= t1`, and `BonePoseInertializer` finite unit-norm TRS output.
pub fn check_bollo_quintic_inertializer_zero_overshoot_and_c2_decay(
    x0: f32,
    v0: f32,
    duration: f32,
    rot_axis_seed: u32,
    rot_angle_rad: f32,
    pelvis_offset: [f32; 3],
) -> Result<(), String> {
    let safe_x0 = if x0.is_finite() {
        let clamped = x0.clamp(-50.0, 50.0);
        if clamped.abs() < 1e-3 {
            if clamped < 0.0 { -0.05 } else { 0.05 }
        } else {
            clamped
        }
    } else {
        1.0
    };
    let safe_v0 = if v0.is_finite() {
        v0.clamp(-100.0, 100.0)
    } else {
        0.0
    };
    let safe_dur = if duration.is_finite() {
        duration.clamp(0.02, 2.0)
    } else {
        0.25
    };

    let decay = QuinticScalarDecay::new(safe_x0, safe_v0, safe_dur);
    if decay.t1 <= 1e-6 {
        return Err(format!(
            "Expected active decay for x0={safe_x0}, dur={safe_dur}"
        ));
    }

    let at_zero = decay.evaluate_at(0.0);
    if (at_zero - safe_x0).abs() > 1e-4 {
        return Err(format!(
            "QuinticScalarDecay::evaluate_at(0.0) mismatch: got {at_zero}, expected {safe_x0}"
        ));
    }

    // Exact zero for t >= t1 (and t >= duration).
    for t_end in [decay.t1, decay.t1 + 0.001, safe_dur, safe_dur + 0.5] {
        let v_end = decay.evaluate_at(t_end);
        if v_end != 0.0 {
            return Err(format!(
                "QuinticScalarDecay::evaluate_at({t_end}) != 0.0 (t1={}): got {v_end}",
                decay.t1
            ));
        }
        if decay.derivative_at(t_end) != 0.0 || decay.second_derivative_at(t_end) != 0.0 {
            return Err(format!("Non-zero derivative at t={t_end} >= t1"));
        }
    }

    // Zero sign-flip overshoot across [0, duration] and C2 boundary decay as t -> t1-.
    let sgn = safe_x0.signum();
    let samples = 64;
    for k in 0..=samples {
        let t = (k as f32 / samples as f32) * safe_dur;
        let val = decay.evaluate_at(t);
        let d1 = decay.derivative_at(t);
        let d2 = decay.second_derivative_at(t);
        if !val.is_finite() || !d1.is_finite() || !d2.is_finite() {
            return Err(format!(
                "Non-finite quintic sample at t={t}: ({val}, {d1}, {d2})"
            ));
        }
        if val * sgn < -1e-5 {
            return Err(format!(
                "Bollo quintic overshoot sign-flip at t={t}: val={val}, x0={safe_x0}, v0={safe_v0}, t1={}",
                decay.t1
            ));
        }
    }
    if decay.t1 > 1e-3 {
        let t_near_end = decay.t1 * (1.0 - 1e-4);
        let v_near = decay.evaluate_at(t_near_end).abs();
        if v_near > safe_x0.abs() * 1e-3 + 1e-4 {
            return Err(format!(
                "Quintic did not decay smoothly near t1: |x(t1-eps)| = {v_near}"
            ));
        }
    }

    // 3D BonePoseInertializer switch across full humanoid rig.
    let rig = HumanoidRigMap::standard_humanoid();
    let mut out_pose = rig.rest_pose();
    let in_pose = rig.rest_pose();

    let axis = axis_from_seed(rot_axis_seed);
    let angle = if rot_angle_rad.is_finite() {
        rot_angle_rad.clamp(-std::f32::consts::PI, std::f32::consts::PI)
    } else {
        0.6
    };
    let safe_pelvis = Vec3::new(
        if pelvis_offset[0].is_finite() {
            pelvis_offset[0].clamp(-1.0, 1.0)
        } else {
            0.1
        },
        if pelvis_offset[1].is_finite() {
            pelvis_offset[1].clamp(-0.5, 0.5)
        } else {
            -0.05
        },
        if pelvis_offset[2].is_finite() {
            pelvis_offset[2].clamp(-1.0, 1.0)
        } else {
            0.2
        },
    );

    if let Some(p_idx) = rig.bone_index(HumanoidBone::Pelvis) {
        out_pose.joints[p_idx].translation += safe_pelvis;
        out_pose.joints[p_idx].rotation =
            (Quat::from_axis_angle(axis, angle) * out_pose.joints[p_idx].rotation).normalize();
    }
    for (idx, j) in out_pose.joints.iter_mut().enumerate().skip(1) {
        let dq = Quat::from_axis_angle(axis, angle * (0.3 + 0.1 * ((idx % 4) as f32)));
        j.rotation = (dq * j.rotation).normalize();
    }

    let out_vel: Vec<JointVelocity> = (0..rig.bone_count())
        .map(|i| JointVelocity {
            linear: Vec3::new(0.2, -0.1, 0.3) * (1.0 + (i % 3) as f32 * 0.2),
            angular: axis * (safe_v0 * 0.05),
        })
        .collect();
    let in_vel = vec![JointVelocity::default(); rig.bone_count()];

    let mut inertializer = BonePoseInertializer::new(rig.bone_count());
    inertializer.trigger_transition(&out_pose, &out_vel, &in_pose, &in_vel, safe_dur);

    let p0 = inertializer.evaluate_at(&in_pose, 0.0);
    for (i, (got, exp)) in p0.joints.iter().zip(out_pose.joints.iter()).enumerate() {
        if (got.translation - exp.translation).length() > 1e-4
            || !quat_equiv_close(got.rotation, exp.rotation, 1e-3)
        {
            return Err(format!(
                "BonePoseInertializer evaluate_at(0.0) joint[{i}] did not match outgoing pose"
            ));
        }
    }

    let step_dt = safe_dur / 16.0;
    for s in 0..=20 {
        let pose = if s == 0 {
            inertializer.evaluate_at(&in_pose, 0.0)
        } else {
            inertializer.advance_and_apply(step_dt, &in_pose)
        };
        for (i, j) in pose.joints.iter().enumerate() {
            if !j.translation.is_finite() || !j.scale.is_finite() || !j.rotation.is_finite() {
                return Err(format!("Non-finite inertialized joint[{i}] at step {s}"));
            }
            if (j.rotation.length() - 1.0).abs() > 1e-4 {
                return Err(format!(
                    "Inertialized joint[{i}] rotation not unit-norm at step {s}: {:?}",
                    j.rotation
                ));
            }
        }
    }

    let p_done = inertializer.evaluate_at(&in_pose, safe_dur + 0.05);
    for (i, (got, exp)) in p_done.joints.iter().zip(in_pose.joints.iter()).enumerate() {
        if (got.translation - exp.translation).length() > 1e-5
            || !quat_equiv_close(got.rotation, exp.rotation, 1e-5)
        {
            return Err(format!(
                "BonePoseInertializer post-duration joint[{i}] did not converge to incoming pose"
            ));
        }
    }

    Ok(())
}

pub fn verify_bollo_quintic_inertializer_zero_overshoot_and_c2_decay_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let pairs = [
        (1.0, 0.0, 0.2),
        (-1.0, 5.0, 0.35),
        (0.8, -12.0, 0.4),
        (-0.5, 25.0, 0.5),
        (2.5, -40.0, 0.15),
        (-3.0, -10.0, 0.25),
    ];
    for (i, &(x0, v0, dur)) in pairs.iter().enumerate() {
        cases_executed += 1;
        if check_bollo_quintic_inertializer_zero_overshoot_and_c2_decay(
            x0,
            v0,
            dur,
            0x1234_5678u32.wrapping_add(i as u32 * 997),
            0.3 * (i as f32 + 1.0),
            [0.05 * i as f32, -0.02, 0.04],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave15_bollo_quintic_inertializer_zero_overshoot_and_c2_decay".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 104 (Wave 15.4): Feather Mask, Sync Phase, Stride Warp & Look Clamps
// ============================================================================

/// Verifies `BoneFeatherMask::upper_body_feathered` locks pelvis & leg joints 100% to lower-body
/// pose, `FootPhaseSyncGroup` keeps phase in `[0.0, 1.0)`, `StrideWarper` stays bounded, and
/// `AnatomicalLookAtSolver` obeys yaw `±66°` & pitch `[-26°, +20°]` limits with unit-norm quats.
pub fn check_locomotion_feather_mask_sync_phase_and_look_clamps(
    upper_rot_angle: f32,
    global_weight: f32,
    sync_weights: [f32; 3],
    dt_steps: &[f32],
    actual_speed: f32,
    gaze_dir: [f32; 3],
) -> Result<(), String> {
    let rig = HumanoidRigMap::standard_humanoid();
    let mask = BoneFeatherMask::upper_body_feathered(&rig);

    let mut lower_pose = rig.rest_pose();
    let mut upper_pose = rig.rest_pose();
    let angle = if upper_rot_angle.is_finite() {
        upper_rot_angle.clamp(-3.0, 3.0)
    } else {
        0.7
    };
    let gw = if global_weight.is_finite() {
        global_weight.clamp(0.0, 1.0)
    } else {
        1.0
    };

    // Perturb both poses distinctly; lower-body bones in blended pose MUST stay identical to lower_pose!
    for (idx, j) in lower_pose.joints.iter_mut().enumerate() {
        j.rotation = Quat::from_rotation_x(0.25 * ((idx % 3) as f32 + 1.0)).normalize();
    }
    for (idx, j) in upper_pose.joints.iter_mut().enumerate() {
        j.translation += Vec3::new(0.03, -0.02, 0.04);
        j.rotation = Quat::from_euler(
            bevy_math::EulerRot::YXZ,
            angle,
            angle * 0.5,
            0.15 * ((idx % 4) as f32),
        )
        .normalize();
    }

    let blended = blend_layered_per_bone(&lower_pose, &upper_pose, &mask, gw);
    let locked_lower_bones = [
        HumanoidBone::Pelvis,
        HumanoidBone::LeftThigh,
        HumanoidBone::LeftShin,
        HumanoidBone::LeftFoot,
        HumanoidBone::LeftToe,
        HumanoidBone::RightThigh,
        HumanoidBone::RightShin,
        HumanoidBone::RightFoot,
        HumanoidBone::RightToe,
    ];
    for bone in locked_lower_bones {
        let idx = rig
            .bone_index(bone)
            .ok_or_else(|| format!("Missing bone {bone:?}"))?;
        let got = blended.joints[idx];
        let exp = lower_pose.joints[idx];
        if (got.translation - exp.translation).length() > 1e-5
            || !quat_equiv_close(got.rotation, exp.rotation, 1e-5)
        {
            return Err(format!(
                "Upper-body feather mask leaked onto lower-body bone {bone:?}"
            ));
        }
    }
    for (i, j) in blended.joints.iter().enumerate() {
        if !j.rotation.is_finite() || (j.rotation.length() - 1.0).abs() > 1e-4 {
            return Err(format!("Blended joint[{i}] rotation not unit-norm"));
        }
    }

    // FootPhaseSyncGroup: phase strictly in [0.0, 1.0) across arbitrary positive dt and weights.
    let mut sync = FootPhaseSyncGroup::new("Wave15Sync");
    let markers_a = vec![
        FootSyncMarker::new(FootSyncEventKind::LeftHeelStrike, 0.0),
        FootSyncMarker::new(FootSyncEventKind::RightHeelStrike, 0.5),
    ];
    let markers_b = vec![
        FootSyncMarker::new(FootSyncEventKind::LeftHeelStrike, 0.15),
        FootSyncMarker::new(FootSyncEventKind::RightHeelStrike, 0.65),
    ];
    sync.add_clip("Walk", 1.15, 1.5, markers_a.clone());
    sync.add_clip("Jog", 0.72, 3.5, markers_b);
    sync.add_clip("Sprint", 0.54, 6.0, markers_a);

    sync.set_weights(&[
        (
            "Walk",
            if sync_weights[0].is_finite() {
                sync_weights[0].max(0.0)
            } else {
                1.0
            },
        ),
        (
            "Jog",
            if sync_weights[1].is_finite() {
                sync_weights[1].max(0.0)
            } else {
                0.5
            },
        ),
        (
            "Sprint",
            if sync_weights[2].is_finite() {
                sync_weights[2].max(0.0)
            } else {
                0.0
            },
        ),
    ]);

    for &raw_dt in dt_steps {
        let dt = if raw_dt.is_finite() {
            raw_dt.clamp(0.0, 5.0)
        } else {
            0.016
        };
        let (phase, _events) = sync.advance_with_events(dt);
        if !phase.is_finite() || !(0.0..1.0).contains(&phase) {
            return Err(format!("FootPhaseSyncGroup phase out of [0, 1): {phase}"));
        }
        for idx in 0..sync.entries.len() {
            let st = sync
                .clip_sample_time(idx)
                .ok_or("Missing sync clip sample time")?;
            if !st.is_finite() || st < 0.0 || st > sync.entries[idx].duration_s + 1e-5 {
                return Err(format!("Invalid clip_sample_time({idx}): {st}"));
            }
        }
    }

    // StrideWarper: bounded stride scale and finite unit-norm IK output.
    let warper = StrideWarper::default();
    let spd = if actual_speed.is_finite() {
        actual_speed.clamp(0.0, 12.0)
    } else {
        2.5
    };
    let scale = warper.compute_stride_scale(spd, 1.8);
    if !scale.is_finite()
        || scale < warper.config.min_scale - 1e-6
        || scale > warper.config.max_scale + 1e-6
    {
        return Err(format!("StrideWarper scale out of bounds: {scale}"));
    }
    let mut warped_pose = rig.rest_pose();
    let warp_out = warper
        .apply_to_pose(&mut warped_pose, &rig, Vec3::Z, spd, 1.8)
        .ok_or("StrideWarper::apply_to_pose returned None")?;
    if !warp_out.hip_drop_y.is_finite() || warp_out.hip_drop_y > 1e-5 {
        return Err(format!(
            "Invalid StrideWarper hip_drop_y: {}",
            warp_out.hip_drop_y
        ));
    }
    for (i, j) in warped_pose.joints.iter().enumerate() {
        if !j.rotation.is_finite() || (j.rotation.length() - 1.0).abs() > 1e-4 {
            return Err(format!("StrideWarped joint[{i}] rotation not unit-norm"));
        }
    }

    // AnatomicalLookAtSolver: extreme gaze targets clamped to yaw ±66°, pitch [-26°, +20°].
    let cfg = AnatomicalLookAtConfig::default();
    let mut look_at = AnatomicalLookAtSolver::new(cfg);
    let safe_dir = Vec3::new(
        if gaze_dir[0].is_finite() {
            gaze_dir[0]
        } else {
            1.0
        },
        if gaze_dir[1].is_finite() {
            gaze_dir[1]
        } else {
            0.0
        },
        if gaze_dir[2].is_finite() {
            gaze_dir[2]
        } else {
            1.0
        },
    );
    for step_dt in [0.016_f32, 0.05, 0.0] {
        let out = look_at.solve_direction(safe_dir, step_dt);
        if !out.clamped_yaw_rad.is_finite() || !out.clamped_pitch_rad.is_finite() {
            return Err("Non-finite AnatomicalLookAtOutput angles".into());
        }
        if out.clamped_yaw_rad.abs() > cfg.max_yaw_rad + 1e-4 {
            return Err(format!(
                "LookAt yaw exceeded ±66°: {} > {}",
                out.clamped_yaw_rad.to_degrees(),
                cfg.max_yaw_rad.to_degrees()
            ));
        }
        if out.clamped_pitch_rad < cfg.min_pitch_rad - 1e-4
            || out.clamped_pitch_rad > cfg.max_pitch_rad + 1e-4
        {
            return Err(format!(
                "LookAt pitch out of [-26°, +20°]: {} deg",
                out.clamped_pitch_rad.to_degrees()
            ));
        }
        if !out.neck_rotation.is_finite()
            || (out.neck_rotation.length() - 1.0).abs() > 1e-4
            || !out.head_rotation.is_finite()
            || (out.head_rotation.length() - 1.0).abs() > 1e-4
        {
            return Err("LookAt neck/head rotation not unit-norm".into());
        }
    }

    Ok(())
}

pub fn verify_locomotion_feather_mask_sync_phase_and_look_clamps_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let dirs = [
        [10.0, 20.0, -5.0],
        [-50.0, -40.0, 0.01],
        [0.0, 100.0, 0.1],
        [0.0, -100.0, -1.0],
        [0.0, 0.0, 1.0],
        [-3.0, 0.5, -10.0],
    ];
    for (i, &dir) in dirs.iter().enumerate() {
        cases_executed += 1;
        if check_locomotion_feather_mask_sync_phase_and_look_clamps(
            0.3 * (i as f32 + 1.0),
            (i as f32 + 1.0) / dirs.len() as f32,
            [1.0, (i % 3) as f32 * 0.5, 0.25],
            &[0.016, 0.12, 0.85, 2.3],
            0.5 + i as f32 * 1.4,
            dir,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave15_locomotion_feather_mask_sync_phase_and_look_clamps".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 105 (Wave 15.5): Clip Crafter Periodicity & Showcase Hydration
// ============================================================================

const ALL_GAIT_ARCHETYPES: [GaitArchetype; 8] = [
    GaitArchetype::NeutralWalk,
    GaitArchetype::AthleticJog,
    GaitArchetype::HeroicSprint,
    GaitArchetype::HipsterSwaggerWalk,
    GaitArchetype::HeavyBrawlerStride,
    GaitArchetype::StealthCrouchWalk,
    GaitArchetype::ExhaustedTrudge,
    GaitArchetype::BoardRideTrim,
];

fn verify_clip_loop_periodicity(frames: &[HumanoidPoseTrs], label: &str) -> Result<(), String> {
    let first = frames.first().ok_or("Empty synthesized clip frames")?;
    let last = frames.last().ok_or("Empty synthesized clip frames")?;
    if first.joints.len() != last.joints.len() {
        return Err(format!("{label}: first/last frame joint count mismatch"));
    }

    for (k, frame) in frames.iter().enumerate() {
        for (j_idx, j) in frame.joints.iter().enumerate() {
            if !j.translation.is_finite() || !j.scale.is_finite() || !j.rotation.is_finite() {
                return Err(format!(
                    "{label}: non-finite TRS at frame {k} joint {j_idx}"
                ));
            }
            if (j.rotation.length() - 1.0).abs() > 1e-4 {
                return Err(format!(
                    "{label}: non-unit quat at frame {k} joint {j_idx}: {:?}",
                    j.rotation
                ));
            }
        }
    }

    for (j_idx, (a, b)) in first.joints.iter().zip(last.joints.iter()).enumerate() {
        if (a.translation - b.translation).length() > 1e-4 {
            return Err(format!(
                "{label}: loop translation discontinuity at joint {j_idx}: {:?} vs {:?}",
                a.translation, b.translation
            ));
        }
        if !quat_equiv_close(a.rotation, b.rotation, 1e-4) {
            return Err(format!(
                "{label}: loop rotation discontinuity at joint {j_idx}: {:?} vs {:?}",
                a.rotation, b.rotation
            ));
        }
    }
    Ok(())
}

/// Verifies `LocomotionClipCrafter::synthesize_clip` + `restyle_existing_clip` exact loop
/// periodicity across all `GaitArchetype` variants and random `GaitStyleKnobs`, and deterministic
/// `HydratedGameSession` execution on `templates/standard-heroes/mannequin_locomotion_showcase.fscn`.
pub fn check_clip_crafter_periodicity_and_showcase_hydration(
    archetype_idx: usize,
    cadence_hz: f32,
    stride_length_m: f32,
    hip_sway_rad: f32,
    crouch_depth_m: f32,
    restyle_weight: f32,
    showcase_ticks: u32,
) -> Result<(), String> {
    let rig = HumanoidRigMap::standard_humanoid();
    let archetype = ALL_GAIT_ARCHETYPES[archetype_idx % ALL_GAIT_ARCHETYPES.len()];
    let mut knobs = GaitStyleKnobs::from_archetype(archetype);
    if cadence_hz.is_finite() {
        knobs.cadence_hz = cadence_hz.clamp(0.3, 3.0);
    }
    if stride_length_m.is_finite() {
        knobs.stride_length_m = stride_length_m.clamp(0.4, 5.0);
    }
    if hip_sway_rad.is_finite() {
        knobs.hip_sway_rad = hip_sway_rad.clamp(0.0, 0.35);
    }
    if crouch_depth_m.is_finite() {
        knobs.crouch_depth_m = crouch_depth_m.clamp(0.0, 0.45);
    }

    let clip = LocomotionClipCrafter::synthesize_clip("Wave15Synth", knobs, &rig, 30.0, 1);
    verify_clip_loop_periodicity(&clip.frames, "synthesize_clip")?;

    let overlay_knobs = GaitStyleKnobs {
        hip_sway_rad: (knobs.hip_sway_rad + 0.08).clamp(0.0, 0.4),
        torso_lean_rad: (knobs.torso_lean_rad + 0.1).clamp(-0.3, 0.5),
        crouch_depth_m: (knobs.crouch_depth_m * 0.5).clamp(0.0, 0.45),
        ..GaitStyleKnobs::from_archetype(GaitArchetype::HipsterSwaggerWalk)
    };
    let w = if restyle_weight.is_finite() {
        restyle_weight.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let restyled = LocomotionClipCrafter::restyle_existing_clip(&clip, &overlay_knobs, w);
    verify_clip_loop_periodicity(&restyled.frames, "restyle_existing_clip")?;

    // Hydrate mannequin_locomotion_showcase.fscn twice via IrScene -> HydratedGameSession::from_ir_scene
    // and assert bit-identical state hashes across deterministic 120 Hz steps.
    let scene = IrScene::from_fscn_str(SHOWCASE_FSCN)
        .map_err(|e| format!("Failed parsing mannequin_locomotion_showcase.fscn: {e}"))?;
    let ticks = showcase_ticks.clamp(1, 180);

    let mut session_a = HydratedGameSession::from_ir_scene(scene.clone());
    let mut session_b = HydratedGameSession::from_ir_scene(scene);

    let receipt_a = session_a.run_headless_ticks(ticks);
    let receipt_b = session_b.run_headless_ticks(ticks);

    if receipt_a.state_hash_u64 != receipt_b.state_hash_u64
        || session_a.compute_state_hash() != session_b.compute_state_hash()
        || receipt_a != receipt_b
    {
        return Err(format!(
            "Showcase hydration non-deterministic: {:#x} vs {:#x}",
            receipt_a.state_hash_u64, receipt_b.state_hash_u64
        ));
    }
    if receipt_a.frame_count != u64::from(ticks) {
        return Err(format!(
            "Showcase frame_count mismatch: {} != {ticks}",
            receipt_a.frame_count
        ));
    }

    Ok(())
}

pub fn verify_clip_crafter_periodicity_and_showcase_hydration_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for (i, _) in ALL_GAIT_ARCHETYPES.iter().enumerate() {
        cases_executed += 1;
        if check_clip_crafter_periodicity_and_showcase_hydration(
            i,
            0.7 + (i as f32) * 0.15,
            1.1 + (i as f32) * 0.35,
            0.03 + (i as f32) * 0.02,
            (i % 3) as f32 * 0.12,
            0.2 + ((i % 4) as f32) * 0.25,
            15 + (i as u32) * 15,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave15_clip_crafter_periodicity_and_showcase_hydration".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 15 — 105-Suite Milestone)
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

        /// Wave 15.1: 6-dialect OwnSkinRetargeter identity, unit quats, hip scaling, and colliding bone resolution.
        #[test]
        fn prop_mannequin_6_dialect_retarget_identity_and_unit_quats(
            src_idx in 0usize..7,
            dst_idx in 0usize..7,
            rot_axis_seed in any::<u32>(),
            rot_angle_rad in -std::f32::consts::PI..std::f32::consts::PI,
            hip_delta in prop::array::uniform3(-1.5f32..1.5),
        ) {
            let res = check_mannequin_6_dialect_retarget_identity_and_unit_quats(
                src_idx,
                dst_idx,
                rot_axis_seed,
                rot_angle_rad,
                hip_delta,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 15.2: Wardrobe skin-region classification, garment shell indexing, and SpecGloss PBR bounds.
        #[test]
        fn prop_wardrobe_garment_shell_and_spec_gloss_pbr_bounds(
            weights in prop::collection::vec(prop::array::uniform4(0.0f32..1.0), 3..16),
            normals in prop::collection::vec(prop::array::uniform3(-2.0f32..2.0), 3..16),
            shell_offset in -0.04f32..0.04,
            diffuse_factor in prop::array::uniform4(-0.5f32..1.5),
            specular_factor in prop::array::uniform3(-0.5f32..1.5),
            glossiness in -0.5f32..1.5,
            use_hipster in any::<bool>(),
        ) {
            let res = check_wardrobe_garment_shell_and_spec_gloss_pbr_bounds(
                &weights,
                &normals,
                shell_offset,
                diffuse_factor,
                specular_factor,
                glossiness,
                use_hipster,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 15.3: Bollo GDC 2018 QuinticScalarDecay zero overshoot, C2 decay, and BonePoseInertializer unit quats.
        #[test]
        fn prop_bollo_quintic_inertializer_zero_overshoot_and_c2_decay(
            x0 in prop_oneof![-20.0f32..-0.01, 0.01f32..20.0],
            v0 in -60.0f32..60.0,
            duration in 0.05f32..1.5,
            rot_axis_seed in any::<u32>(),
            rot_angle_rad in -std::f32::consts::PI..std::f32::consts::PI,
            pelvis_offset in prop::array::uniform3(-0.5f32..0.5),
        ) {
            let res = check_bollo_quintic_inertializer_zero_overshoot_and_c2_decay(
                x0,
                v0,
                duration,
                rot_axis_seed,
                rot_angle_rad,
                pelvis_offset,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 15.4: Upper-body feather mask lower-body isolation, FootPhaseSyncGroup [0,1), StrideWarper, and LookAt clamps.
        #[test]
        fn prop_locomotion_feather_mask_sync_phase_and_look_clamps(
            upper_rot_angle in -3.0f32..3.0,
            global_weight in 0.0f32..1.0,
            sync_weights in prop::array::uniform3(0.0f32..5.0),
            dt_steps in prop::collection::vec(0.0f32..3.0, 1..12),
            actual_speed in 0.0f32..12.0,
            gaze_dir in prop::array::uniform3(-50.0f32..50.0),
        ) {
            let res = check_locomotion_feather_mask_sync_phase_and_look_clamps(
                upper_rot_angle,
                global_weight,
                sync_weights,
                &dt_steps,
                actual_speed,
                gaze_dir,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 15.5: LocomotionClipCrafter loop periodicity and showcase .fscn deterministic hydration.
        #[test]
        fn prop_clip_crafter_periodicity_and_showcase_hydration(
            archetype_idx in 0usize..8,
            cadence_hz in 0.4f32..2.8,
            stride_length_m in 0.5f32..4.5,
            hip_sway_rad in 0.0f32..0.3,
            crouch_depth_m in 0.0f32..0.4,
            restyle_weight in 0.0f32..1.0,
            showcase_ticks in 1u32..=90,
        ) {
            let res = check_clip_crafter_periodicity_and_showcase_hydration(
                archetype_idx,
                cadence_hz,
                stride_length_m,
                hip_sway_rad,
                crouch_depth_m,
                restyle_weight,
                showcase_ticks,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
