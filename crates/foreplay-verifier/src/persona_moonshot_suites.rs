// SPDX-License-Identifier: GPL-3.0-only
//! Adversarial `proptest!` & End-to-End Pipeline Verification Suites for all
//! Foreplay Persona Moonshots (`src/persona_moonshot_suites.rs`).
//!
//! Covers:
//! 1. `prop_pga_motor3d_unitarity_and_sclerp`: `PgaMotor3D` Study-manifold unitarity,
//!    `from_pos_quat` -> `to_pos_quat` / `to_mat4` / `compose` / `sclerp` accuracy,
//!    and exact byte layouts (`size_of::<PgaMotor3D>() == 32`,
//!    `size_of::<FourierHermiteGait448>() == 448`).
//! 2. `prop_neptune_wetness_and_packed_strain`: `NeptuneWetnessField::step_wetness`
//!    `[0.0, 1.0]` bounds, `PackedClothStrainWetness::pack_2x16` & 8-byte GPU payload
//!    round-trip, and `ParametricPatternGrader::grade_for_body` positive finite panels
//!    & articulated collision capsules.
//! 3. `prop_hair_groom_abi_and_volume_grid`: `HairCurveXpbdAttrs` ABI 101 pack/unpack,
//!    `GroomNodeGraph` non-destructive evaluation + `HairAgingMelanin`, and
//!    `HairVolumeVoxelGrid` finite density/pressure & `vkhr` 32-bit voxel pack/unpack.
//! 4. `verify_all_persona_moonshot_pipelines`: deterministic `UnifiedAnimRigPipeline`,
//!    `PhysiologicalSkinState::modulate_complexion`, `ChebyshevKanFasciaModel` (`38,672` B),
//!    `TightGarmentContactVertex`, `PersonaHairGpuPipeline` + WGSL/Metal validation,
//!    and `verify_workspace_mpl_gpl_license_boundary`.

#![forbid(unsafe_code)]

use std::f32::consts::PI;

use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_core::persona_anim_rig::{
    AnimLodTier, FourierHermiteGait448, GaitLimb, HUMANOID_RIG_BONE_COUNT, PgaMotor3D,
    UnifiedAnimRigPipeline,
};
use foreplay_core::{
    ContextualAnimScene, ContextualRole, ContextualSelectionCriterion, ContextualTransform,
    ContextualWarpTrack, IkContactTarget, MotionSample,
};
use foreplay_persona::dna_codec::DnaEndianness;
use foreplay_persona::rea_ingest::{MhpkgParityReport, audit_mhpkg_manifest_and_filelist};
use foreplay_persona::{
    ANY_HAIR_ABI_VERSION, AnatomicalBodySegmentDeformer, BodyBoneSegment, BodyMeasurements,
    GroomModifierKind, GroomNodeGraph, HairCurveXpbdAttrs, HairStrand, HairVolumeVoxelGrid,
    NeptuneBodyRegion, NeptuneFluidSample, NeptuneWetnessField, PackedClothStrainWetness,
    ParametricPatternGrader, PatternPanel2D, PersonaBodyPreset, PhysiologicalSkinState,
    SkinComplexionParams, evaluate_hair_aging_tint,
};
use foreplay_render::lumen_vsm_hair_volumes::MarschnerHairParams;
use foreplay_render::persona_hair_gpu::{
    HairCurveSegGpu, HairParticleGpu, HairStrandMetaGpu, HairVoxelPressureGpu,
    HairXpbdSimUniformsGpu, MarschnerHairUniformsGpu, PERSONA_HAIR_FTL_XPBD_WGSL,
    PERSONA_HAIR_MARSCHNER_WGSL, PersonaHairGpuPipeline,
    evaluate_energy_conserving_marschner_dual_scatter,
};
use foreplay_render::persona_skin_eye_gpu::{
    CORNEA_IOR, ChebyshevKanFasciaModel, KAN_FASCIA_WEIGHT_BYTES, ML_DEFORMER_BASELINE_BYTES,
    PERSONA_EYE_WGSL, PERSONA_KAN_FASCIA_WGSL, PERSONA_SKIN_MICRO_WGSL, PersonaEyeUniforms,
    PersonaFasciaVertexInGpu, PersonaFasciaVertexOutGpu, PersonaKanFasciaUniforms,
    PersonaSkinMicroUniforms, TEAR_FILM_IOR, TightGarmentContactVertex,
    eval_chebyshev_deg4_clenshaw, pack_tight_garment_contact_u32, unpack_tight_garment_contact_u32,
};
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};
use wgpu::util::DeviceExt;

use crate::{
    VerificationReceipt, audit_workspace_mpl_gpl_license_boundary,
    verify_workspace_mpl_gpl_license_boundary_suite,
};

/// Summary receipt returned by [`run_persona_moonshot_pipelines_verification`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersonaMoonshotReport {
    /// Deterministic 64-bit state digest emitted by `UnifiedAnimRigPipeline` after 60 frames.
    pub anim_rig_digest: u64,
    /// Total actor ticks executed across all 4 LOD tiers over 60 frames.
    pub anim_rig_total_ticks: usize,
    /// Exact parameter buffer size of `ChebyshevKanFasciaModel::new_anatomical_default()`.
    pub kan_fascia_bytes: usize,
    /// `true` when hardware `wgpu` Metal/Vulkan validation & compute dispatches ran on device.
    pub gpu_hardware_validated: bool,
    /// Number of workspace crates scanned by the `MPL-2.0` / `GPL-3.0-only` license gate.
    pub license_crates_scanned: usize,
    /// `true` iff every Persona moonshot invariant and license boundary held.
    pub passed: bool,
}

// ============================================================================
// 1. PGA Motor3D & FourierHermiteGait448 Property Checker
// ============================================================================

/// Verifies `PgaMotor3D` byte size (`32` B), `FourierHermiteGait448` byte size (`448` B),
/// Study-manifold unitarity, `from_pos_quat` -> `to_pos_quat` / `to_mat4` / `compose` /
/// `sclerp` accuracy, and `FourierHermiteGait448` finite motor synthesis.
pub fn check_pga_motor3d_unitarity_and_sclerp(
    pos_a: Vec3,
    euler_a: (f32, f32, f32),
    pos_b: Vec3,
    euler_b: (f32, f32, f32),
    sample_pt: Vec3,
    t: f32,
) -> Result<(), String> {
    if std::mem::size_of::<PgaMotor3D>() != 32 {
        return Err(format!(
            "expected size_of::<PgaMotor3D>() == 32, got {}",
            std::mem::size_of::<PgaMotor3D>()
        ));
    }
    if std::mem::size_of::<FourierHermiteGait448>() != 448 {
        return Err(format!(
            "expected size_of::<FourierHermiteGait448>() == 448, got {}",
            std::mem::size_of::<FourierHermiteGait448>()
        ));
    }

    let rot_a =
        Quat::from_euler(bevy_math::EulerRot::XYZ, euler_a.0, euler_a.1, euler_a.2).normalize();
    let rot_b =
        Quat::from_euler(bevy_math::EulerRot::XYZ, euler_b.0, euler_b.1, euler_b.2).normalize();

    let motor_a = PgaMotor3D::from_pos_quat(pos_a, rot_a);
    let motor_b = PgaMotor3D::from_pos_quat(pos_b, rot_b);

    let assert_unit_motor = |m: &PgaMotor3D, label: &str| -> Result<(), String> {
        if !m.real.iter().chain(m.dual.iter()).all(|v| v.is_finite()) {
            return Err(format!("{label}: non-finite motor coordinates: {m:?}"));
        }
        let norm2 = m.real[0] * m.real[0]
            + m.real[1] * m.real[1]
            + m.real[2] * m.real[2]
            + m.real[3] * m.real[3];
        if (norm2 - 1.0).abs() > 1e-4 {
            return Err(format!("{label}: rotor norm^2 {norm2} != 1.0"));
        }
        let res = m.study_residual().abs();
        if res > 1e-4 {
            return Err(format!("{label}: Study residual {res} exceeds 1e-4"));
        }
        Ok(())
    };

    assert_unit_motor(&motor_a, "motor_a")?;
    assert_unit_motor(&motor_b, "motor_b")?;

    // Roundtrip `from_pos_quat` -> `to_pos_quat`.
    let (rec_pos_a, rec_rot_a) = motor_a.to_pos_quat();
    if rec_pos_a.distance(pos_a) > 1e-4 {
        return Err(format!(
            "to_pos_quat position mismatch: expected {pos_a:?}, got {rec_pos_a:?}"
        ));
    }
    if !rec_rot_a.is_normalized() || rec_rot_a.dot(rot_a).abs() < 1.0 - 1e-5 {
        return Err(format!(
            "to_pos_quat rotation mismatch: expected {rot_a:?}, got {rec_rot_a:?}"
        ));
    }

    // Roundtrip `to_mat4` against `Mat4::from_rotation_translation`.
    let mat_a = motor_a.to_mat4();
    let ref_mat_a = Mat4::from_rotation_translation(rot_a, pos_a);
    for col in 0..4 {
        if mat_a.col(col).distance(ref_mat_a.col(col)) > 1e-4 {
            return Err(format!(
                "to_mat4 column {col} mismatch: got {:?}, expected {:?}",
                mat_a.col(col),
                ref_mat_a.col(col)
            ));
        }
    }

    let p_motor = motor_a.transform_point(sample_pt);
    let p_ref = ref_mat_a.transform_point3(sample_pt);
    if p_motor.distance(p_ref) > 1e-3 {
        return Err(format!(
            "transform_point mismatch: got {p_motor:?}, expected {p_ref:?}"
        ));
    }

    // Rigid composition matches Mat4 multiplication.
    let composed = motor_a.compose(&motor_b);
    assert_unit_motor(&composed, "composed")?;
    let ref_mat_ab = ref_mat_a * Mat4::from_rotation_translation(rot_b, pos_b);
    let p_comp = composed.transform_point(sample_pt);
    let p_comp_ref = ref_mat_ab.transform_point3(sample_pt);
    if p_comp.distance(p_comp_ref) > 1e-3 {
        return Err(format!(
            "compose transform mismatch: got {p_comp:?}, expected {p_comp_ref:?}"
        ));
    }

    // ScLERP endpoints, unitarity, midpoint screw composition, and antipodal invariance.
    let interp = motor_a.sclerp(&motor_b, t);
    assert_unit_motor(&interp, "sclerp(t)")?;

    let s0 = motor_a.sclerp(&motor_b, 0.0);
    assert_unit_motor(&s0, "sclerp(0)")?;
    if s0.transform_point(sample_pt).distance(p_motor) > 1e-3 {
        return Err("sclerp(0.0) diverged from start motor transform".into());
    }

    let s1 = motor_a.sclerp(&motor_b, 1.0);
    assert_unit_motor(&s1, "sclerp(1)")?;
    let p_b = motor_b.transform_point(sample_pt);
    if s1.transform_point(sample_pt).distance(p_b) > 1e-3 {
        return Err("sclerp(1.0) diverged from end motor transform".into());
    }

    // Half-step screw composition property: (A * delta^{1/2}) * delta^{1/2} == B.
    let s_half = motor_a.sclerp(&motor_b, 0.5);
    assert_unit_motor(&s_half, "sclerp(0.5)")?;
    let half_delta = motor_a.reversed().compose(&s_half);
    let double_half = s_half.compose(&half_delta);
    let p_double_half = double_half.transform_point(sample_pt);
    if p_double_half.distance(p_b) > 2e-3 {
        return Err(format!(
            "sclerp(0.5) doubled screw diverged from motor_b: {p_double_half:?} vs {p_b:?}"
        ));
    }

    // Antipodal motor invariance away from the exact 180-degree cut locus.
    if rot_a.dot(rot_b).abs() > 1e-2 {
        let interp_neg = motor_a.sclerp(&motor_b.negated(), t);
        assert_unit_motor(&interp_neg, "sclerp_negated(t)")?;
        let d = interp
            .transform_point(sample_pt)
            .distance(interp_neg.transform_point(sample_pt));
        if d > 1e-3 {
            return Err(format!("sclerp failed antipodal invariance: diff={d}"));
        }
    }

    // FourierHermiteGait448 produces finite unit motors across arbitrary phase/speed/grade.
    let gait = FourierHermiteGait448::default_humanoid();
    let gait_motors = gait.synthesize_motors(euler_a.0, pos_a.x.abs(), euler_b.0 * 0.2);
    for (idx, gm) in gait_motors.iter().enumerate() {
        assert_unit_motor(gm, &format!("gait_motor[{idx}]"))?;
    }

    Ok(())
}

// ============================================================================
// 2. Neptune Wetness, PackedClothStrainWetness & ParametricPatternGrader
// ============================================================================

/// Input parameters for [`check_neptune_wetness_and_packed_strain`].
#[derive(Clone, Copy, Debug)]
pub struct NeptuneStrainCheckInput {
    pub initial_regions: [f32; 4],
    pub sample: NeptuneFluidSample,
    pub dt: f32,
    pub drying_rate: f32,
    pub raw_low: u16,
    pub raw_high: u16,
    pub strain: f32,
    pub wetness: f32,
    pub tangent: Vec3,
    pub tangent_sign: f32,
    pub body: BodyMeasurements,
}

/// Verifies `NeptuneWetnessField::step_wetness` bounds `[0.0, 1.0]`,
/// `PackedClothStrainWetness::pack_2x16` + 8-byte GPU payload round-trips,
/// and `ParametricPatternGrader::grade_for_body` positive finite panels & capsules.
pub fn check_neptune_wetness_and_packed_strain(
    input: NeptuneStrainCheckInput,
) -> Result<(), String> {
    let NeptuneStrainCheckInput {
        initial_regions,
        sample,
        dt,
        drying_rate,
        raw_low,
        raw_high,
        strain,
        wetness,
        tangent,
        tangent_sign,
        body,
    } = input;
    if std::mem::size_of::<PackedClothStrainWetness>() != 8 {
        return Err(format!(
            "expected PackedClothStrainWetness == 8 B, got {}",
            std::mem::size_of::<PackedClothStrainWetness>()
        ));
    }

    // 1. `NeptuneWetnessField::step_wetness` bounds `[0.0, 1.0]`.
    let mut field = NeptuneWetnessField::from_regions(initial_regions);
    for _ in 0..4 {
        field.step_wetness(&sample, dt, drying_rate);
        for region in NeptuneBodyRegion::ALL {
            let w = field.region(region);
            if !w.is_finite() || !(0.0..=1.0).contains(&w) {
                return Err(format!(
                    "NeptuneWetnessField region {region:?} out of [0, 1]: {w}"
                ));
            }
        }
    }

    let mean_w = field.mean_wetness();
    let max_w = field.max_wetness();
    let skin_w = field.effective_skin_wetness();
    let h_w = field.wetness_at_height(sample.submersion_height_m);
    for (label, val) in [
        ("mean_wetness", mean_w),
        ("max_wetness", max_w),
        ("effective_skin_wetness", skin_w),
        ("wetness_at_height", h_w),
    ] {
        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
            return Err(format!("{label} out of [0, 1]: {val}"));
        }
    }

    let modulated_skin = field.apply_to_skin(&SkinComplexionParams::default());
    if !modulated_skin.sweat_amount.is_finite()
        || !(0.0..=1.0).contains(&modulated_skin.sweat_amount)
        || !modulated_skin.oil_sheen.is_finite()
        || !(0.0..=1.0).contains(&modulated_skin.oil_sheen)
    {
        return Err(format!(
            "apply_to_skin produced out-of-range optics: {modulated_skin:?}"
        ));
    }

    // Dry weather with positive drying rate must never increase wetness.
    if dt > 0.0 && drying_rate > 0.0 {
        let pre_mean = field.mean_wetness();
        let dry = NeptuneFluidSample::default();
        field.step_wetness(&dry, dt, drying_rate);
        let post_mean = field.mean_wetness();
        if post_mean > pre_mean + 1e-6 {
            return Err(format!(
                "drying increased mean wetness: {pre_mean} -> {post_mean}"
            ));
        }
    }

    // 2. `PackedClothStrainWetness::pack_2x16` exact bit round-trip & 8B payload fidelity.
    let word = PackedClothStrainWetness::pack_2x16(raw_low, raw_high);
    let (dec_low, dec_high) = PackedClothStrainWetness::unpack_2x16(word);
    if (dec_low, dec_high) != (raw_low, raw_high) {
        return Err(format!(
            "pack_2x16 round-trip failed: ({raw_low}, {raw_high}) -> ({dec_low}, {dec_high})"
        ));
    }

    let packed = PackedClothStrainWetness::pack(strain, wetness, tangent, tangent_sign);
    let (u_strain, u_wetness, u_tangent, u_sign) = packed.unpack();
    let expected_strain = if strain == 0.0 { 0.0 } else { strain };
    let strain_tol = expected_strain.abs() * 2e-3 + 1e-4;
    if !u_strain.is_finite() || (u_strain - expected_strain).abs() > strain_tol {
        return Err(format!(
            "f16 compression_strain round-trip error: in={strain}, out={u_strain}"
        ));
    }
    let expected_wet = wetness.clamp(0.0, 1.0);
    if !u_wetness.is_finite() || (u_wetness - expected_wet).abs() > (1.0 / 65_535.0) + 1e-6 {
        return Err(format!(
            "unorm16 wetness round-trip error: in={expected_wet}, out={u_wetness}"
        ));
    }
    if tangent.length_squared() > 1e-4 {
        let dir_err = (u_tangent - tangent.normalize()).length();
        if !u_tangent.is_finite() || dir_err > 0.03 {
            return Err(format!(
                "snorm8x3 tangent round-trip error {dir_err}: in={tangent:?}, out={u_tangent:?}"
            ));
        }
    }
    let expected_sign = tangent_sign.clamp(-1.0, 1.0);
    if !u_sign.is_finite() || (u_sign - expected_sign).abs() > (1.0 / 127.0) + 1e-5 {
        return Err(format!(
            "snorm8 tangent_sign round-trip error: in={expected_sign}, out={u_sign}"
        ));
    }

    // 3. `ParametricPatternGrader::grade_for_body` positive finite panels & capsules.
    let base_panels = vec![
        PatternPanel2D {
            name: "front_bodice".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.22, 1.42),
                Vec2::new(0.22, 1.42),
                Vec2::new(0.22, 0.88),
                Vec2::new(-0.22, 0.88),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.95,
            bend_stiffness: 0.5,
        },
        PatternPanel2D {
            name: "left_sleeve".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.14, 0.45),
                Vec2::new(0.14, 0.45),
                Vec2::new(0.11, -0.10),
                Vec2::new(-0.11, -0.10),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.9,
            bend_stiffness: 0.4,
        },
        PatternPanel2D {
            name: "trousers_front".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.20, 0.82),
                Vec2::new(0.20, 0.82),
                Vec2::new(0.15, 0.12),
                Vec2::new(-0.15, 0.12),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.92,
            bend_stiffness: 0.45,
        },
    ];

    let (graded_panels, capsules) = ParametricPatternGrader::grade_for_body(&base_panels, &body);
    if graded_panels.len() != base_panels.len() {
        return Err("graded panel count mismatch".into());
    }
    for panel in &graded_panels {
        let mut min_v = Vec2::splat(f32::INFINITY);
        let mut max_v = Vec2::splat(f32::NEG_INFINITY);
        for &v in &panel.vertices_2d {
            if !v.is_finite() {
                return Err(format!(
                    "panel '{}' emitted non-finite vertex {v:?}",
                    panel.name
                ));
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span = max_v - min_v;
        if !span.is_finite() || span.x <= 0.0 || span.y <= 0.0 {
            return Err(format!(
                "panel '{}' has non-positive graded bounds {span:?}",
                panel.name
            ));
        }
    }

    if capsules.is_empty() {
        return Err("ParametricPatternGrader returned 0 collision capsules".into());
    }
    for (idx, cap) in capsules.iter().enumerate() {
        if !cap.a.is_finite() || !cap.b.is_finite() {
            return Err(format!("capsule {idx} endpoints non-finite: {cap:?}"));
        }
        if !cap.radius.is_finite() || cap.radius <= 0.0 {
            return Err(format!("capsule {idx} radius non-positive: {}", cap.radius));
        }
        if cap.a.distance(cap.b) <= 0.0 {
            return Err(format!("capsule {idx} degenerate zero-length axis"));
        }
    }

    Ok(())
}

// ============================================================================
// 3. HairCurveXpbdAttrs ABI 101, GroomNodeGraph & HairVolumeVoxelGrid
// ============================================================================

/// Input parameters for [`check_hair_groom_abi_and_volume_grid`].
#[derive(Clone, Copy, Debug)]
pub struct HairGroomCheckInput {
    pub tie_group: u16,
    pub structure_id: u16,
    pub tail_u: f32,
    pub surface_hold: f32,
    pub base_tint: Vec3,
    pub age_factor: f32,
    pub gray_ratio: f32,
    pub grid_dims: [u32; 3],
    pub target_density: f32,
    pub pressure_stiffness: f32,
    pub vkhr_tangent: Vec3,
    pub vkhr_density: f32,
    pub vkhr_coherence: f32,
}

/// Verifies `HairCurveXpbdAttrs` ABI 101 pack/unpack, `GroomNodeGraph` non-destructive
/// evaluation + `HairAgingMelanin`, and `HairVolumeVoxelGrid` finite density/pressure
/// & `vkhr` 32-bit voxel pack/unpack.
pub fn check_hair_groom_abi_and_volume_grid(input: HairGroomCheckInput) -> Result<(), String> {
    let HairGroomCheckInput {
        tie_group,
        structure_id,
        tail_u,
        surface_hold,
        base_tint,
        age_factor,
        gray_ratio,
        grid_dims,
        target_density,
        pressure_stiffness,
        vkhr_tangent,
        vkhr_density,
        vkhr_coherence,
    } = input;
    // 1. `HairCurveXpbdAttrs` ABI 101 pack/unpack & constraint weights.
    let attrs = HairCurveXpbdAttrs {
        tie_group,
        tail_u: tail_u.clamp(0.0, 1.0),
        structure_id,
        surface_hold: surface_hold.clamp(0.0, 1.0),
    };
    let words = attrs.pack_abi_words();
    if words[3] != ANY_HAIR_ABI_VERSION {
        return Err(format!(
            "expected ABI version {}, got {}",
            ANY_HAIR_ABI_VERSION, words[3]
        ));
    }
    let unpacked = HairCurveXpbdAttrs::unpack_abi_words(words)
        .ok_or_else(|| "valid ABI 101 HairCurveXpbdAttrs words failed to unpack".to_string())?;
    if unpacked != attrs {
        return Err(format!(
            "ABI 101 unpack mismatch: expected {attrs:?}, got {unpacked:?}"
        ));
    }
    let mut bad_words = words;
    bad_words[3] = ANY_HAIR_ABI_VERSION.wrapping_add(1);
    if HairCurveXpbdAttrs::unpack_abi_words(bad_words).is_some() {
        return Err("unpack_abi_words accepted mismatched ABI version".into());
    }
    let hold_w = attrs.vertex_hold_weight(0.5);
    let band_w = attrs.tie_band_weight(attrs.tail_u, 0.05);
    if !hold_w.is_finite()
        || !(0.0..=1.0).contains(&hold_w)
        || !band_w.is_finite()
        || !(0.0..=1.0).contains(&band_w)
    {
        return Err(format!("invalid XPBD weights hold={hold_w}, band={band_w}"));
    }

    // 2. `GroomNodeGraph` non-destructive evaluation + `HairAgingMelanin`.
    let clamped_tint = base_tint.clamp(Vec3::ZERO, Vec3::ONE);
    let guides = vec![
        HairStrand {
            root_pos: Vec3::new(-0.04, 1.70, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(-0.04, 1.62, -0.02),
                Vec3::new(-0.04, 1.52, -0.04),
                Vec3::new(-0.04, 1.40, -0.05),
            ],
            widths: vec![0.0022, 0.0018, 0.0014, 0.001],
            tint: clamped_tint,
        },
        HairStrand {
            root_pos: Vec3::new(0.04, 1.70, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(0.04, 1.62, -0.02),
                Vec3::new(0.04, 1.52, -0.04),
                Vec3::new(0.04, 1.40, -0.05),
            ],
            widths: vec![0.0022, 0.0018, 0.0014, 0.001],
            tint: clamped_tint,
        },
    ];
    let guides_snapshot = guides.clone();

    let mut young_graph = GroomNodeGraph::new();
    young_graph.push_node(
        "scatter",
        GroomModifierKind::Scatter {
            count: 6,
            radius: 0.02,
            seed: 42,
        },
    );
    young_graph.push_node(
        "clump",
        GroomModifierKind::MultiLevelClump {
            levels: 2,
            clump_strength: 0.5,
            tip_tightness: 1.4,
        },
    );
    young_graph.push_node(
        "curl",
        GroomModifierKind::Curl {
            amplitude: 0.006,
            frequency: 2.0,
            phase: 0.25,
        },
    );

    let (young_strands, young_attrs) =
        young_graph.evaluate_with_xpbd_attrs(&guides, &[attrs, attrs]);
    if guides != guides_snapshot {
        return Err("GroomNodeGraph mutated caller's base_guides".into());
    }
    if young_strands.len() != young_attrs.len() || young_strands.len() <= guides.len() {
        return Err("GroomNodeGraph produced unexpected strand/attr counts".into());
    }

    let mut aged_graph = young_graph;
    aged_graph.push_node(
        "aging",
        GroomModifierKind::HairAgingMelanin {
            age_factor,
            gray_ratio,
        },
    );
    let (aged_strands, aged_attrs) = aged_graph.evaluate_with_xpbd_attrs(&guides, &[attrs, attrs]);
    if guides != guides_snapshot {
        return Err("aged GroomNodeGraph mutated caller's base_guides".into());
    }
    if aged_strands.len() != young_strands.len() || aged_attrs.len() != aged_strands.len() {
        return Err("HairAgingMelanin altered strand/attr count".into());
    }

    for (idx, strand) in aged_strands.iter().enumerate() {
        if !strand.root_pos.is_finite()
            || !strand.root_normal.is_finite()
            || !strand.tint.is_finite()
            || strand.tint.cmplt(Vec3::ZERO).any()
            || strand.tint.cmpgt(Vec3::ONE).any()
        {
            return Err(format!(
                "aged strand {idx} produced invalid state: {strand:?}"
            ));
        }
        if strand.control_points.iter().any(|cp| !cp.is_finite()) {
            return Err(format!("aged strand {idx} has non-finite control points"));
        }
    }

    let (aged_tint, residual_melanin) =
        evaluate_hair_aging_tint(clamped_tint, 0, age_factor, gray_ratio);
    if !aged_tint.is_finite()
        || aged_tint.cmplt(Vec3::ZERO).any()
        || aged_tint.cmpgt(Vec3::ONE).any()
        || !residual_melanin.is_finite()
        || !(0.0..=1.0).contains(&residual_melanin)
    {
        return Err(format!(
            "evaluate_hair_aging_tint out of bounds: tint={aged_tint:?}, residual={residual_melanin}"
        ));
    }

    let luma_weights = Vec3::new(0.2126, 0.7152, 0.0722);
    let avg_luma = |strands: &[HairStrand]| -> f32 {
        strands
            .iter()
            .map(|s| s.tint.dot(luma_weights))
            .sum::<f32>()
            / strands.len() as f32
    };
    if clamped_tint.dot(luma_weights) < 0.5 && age_factor > 0.4 && gray_ratio > 0.4 {
        let young_luma = avg_luma(&young_strands);
        let aged_luma = avg_luma(&aged_strands);
        if aged_luma <= young_luma {
            return Err(format!(
                "HairAgingMelanin did not brighten dark/medium hair: young={young_luma}, aged={aged_luma}"
            ));
        }
    }

    // Verify Braid node propagates ABI 101 HairCurveXpbdAttrs cleanly without mutating guides.
    let mut braid_graph = GroomNodeGraph::new();
    braid_graph.push_node(
        "braid",
        GroomModifierKind::Braid {
            sub_strands: 3,
            twist_turns: 2.0,
            braid_radius: 0.01,
            tie_u: tail_u.clamp(0.05, 1.0),
        },
    );
    let (braided_strands, braided_attrs) = braid_graph.evaluate_with_xpbd_attrs(&guides, &[]);
    if guides != guides_snapshot || braided_strands.len() != braided_attrs.len() {
        return Err(
            "braid GroomNodeGraph evaluation broke non-destructiveness or attr parity".into(),
        );
    }
    for (idx, b_attr) in braided_attrs.iter().enumerate() {
        if !b_attr.is_tied() {
            return Err(format!("braid strand {idx} lost tie_group"));
        }
        let b_words = b_attr.pack_abi_words();
        if HairCurveXpbdAttrs::unpack_abi_words(b_words) != Some(*b_attr) {
            return Err(format!("braid strand {idx} ABI 101 round-trip failed"));
        }
    }

    // 3. `HairVolumeVoxelGrid` finite density/pressure & `vkhr` pack/unpack.
    let grid = HairVolumeVoxelGrid::from_strands(
        &aged_strands,
        grid_dims,
        0.05,
        target_density,
        pressure_stiffness,
    );
    if grid.density.iter().any(|d| !d.is_finite() || *d < 0.0) {
        return Err("HairVolumeVoxelGrid produced non-finite or negative density".into());
    }
    if grid.pressure.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err("HairVolumeVoxelGrid produced non-finite or negative pressure".into());
    }
    if grid.pressure_gradient.iter().any(|g| !g.is_finite()) {
        return Err("HairVolumeVoxelGrid produced non-finite pressure gradient".into());
    }
    if !grid.total_density().is_finite()
        || grid.total_density() <= 0.0
        || !grid.max_pressure().is_finite()
        || grid.max_pressure() < 0.0
    {
        return Err(format!(
            "HairVolumeVoxelGrid aggregate metrics invalid: total={}, max_p={}",
            grid.total_density(),
            grid.max_pressure()
        ));
    }

    let center = (grid.bounds_min + grid.bounds_max) * 0.5;
    let (sample_d, sample_grad) = grid.sample_density_and_pressure_grad(center);
    let (vkhr_t, vkhr_d, vkhr_c) = grid.sample_vkhr_lod(center);
    if !sample_d.is_finite()
        || sample_d < 0.0
        || !sample_grad.is_finite()
        || !vkhr_t.is_finite()
        || !vkhr_d.is_finite()
        || !(0.0..=1.0).contains(&vkhr_d)
        || !vkhr_c.is_finite()
        || !(0.0..=1.0).contains(&vkhr_c)
    {
        return Err("HairVolumeVoxelGrid sampling returned invalid non-finite values".into());
    }

    // `vkhr` 32-bit voxel pack/unpack round-trip.
    let packed_vkhr =
        HairVolumeVoxelGrid::pack_vkhr_tangent_density(vkhr_tangent, vkhr_density, vkhr_coherence);
    let (u_tan, u_den, u_coh) = HairVolumeVoxelGrid::unpack_vkhr_tangent_density(packed_vkhr);
    if !u_tan.is_finite() || (u_tan.length() - 1.0).abs() > 1e-4 {
        return Err(format!(
            "unpacked vkhr tangent is not unit length: {u_tan:?}"
        ));
    }
    if vkhr_tangent.length_squared() > 1e-4 {
        let tan_err = u_tan.distance(vkhr_tangent.normalize());
        if tan_err > 0.06 {
            return Err(format!(
                "vkhr octahedral tangent error {tan_err} exceeded tolerance: in={vkhr_tangent:?}, out={u_tan:?}"
            ));
        }
    }
    if (u_den - vkhr_density.clamp(0.0, 1.0)).abs() > (1.0 / 255.0) + 1e-6 {
        return Err(format!(
            "vkhr density round-trip mismatch: in={vkhr_density}, out={u_den}"
        ));
    }
    if (u_coh - vkhr_coherence.clamp(0.0, 1.0)).abs() > (1.0 / 255.0) + 1e-6 {
        return Err(format!(
            "vkhr coherence round-trip mismatch: in={vkhr_coherence}, out={u_coh}"
        ));
    }

    Ok(())
}

// ============================================================================
// 4. End-to-End Persona Moonshot Pipeline Verification
// ============================================================================

fn verify_unified_anim_rig_subpipeline() -> (u64, usize) {
    assert_eq!(std::mem::size_of::<PgaMotor3D>(), 32);
    assert_eq!(std::mem::size_of::<FourierHermiteGait448>(), 448);

    let build_pipeline = || {
        let mut pipe = UnifiedAnimRigPipeline::new();
        pipe.pose_db.add_sample(MotionSample {
            sample_id: 101,
            anim_id: "WalkFwd".into(),
            time: 0.25,
            velocity: Vec3::new(0.0, 0.0, 1.5),
            future_trajectory_200ms: Vec3::new(0.0, 0.0, 0.30),
            left_foot_offset: Vec3::new(-0.12, 0.0, 0.15),
            right_foot_offset: Vec3::new(0.12, 0.0, -0.15),
        });
        pipe.pose_db.add_sample(MotionSample {
            sample_id: 202,
            anim_id: "RunFwd".into(),
            time: 0.60,
            velocity: Vec3::new(0.0, 0.0, 4.5),
            future_trajectory_200ms: Vec3::new(0.0, 0.0, 0.90),
            left_foot_offset: Vec3::new(-0.12, 0.0, 0.35),
            right_foot_offset: Vec3::new(0.12, 0.0, -0.35),
        });

        let scene_idx = pipe.register_contextual_scene(ContextualAnimScene {
            name: "HandshakeSync".into(),
            interaction_tag: "interact.greet".into(),
            duration: 1.0,
            roles: vec![ContextualRole::Initiator, ContextualRole::Target],
            criterion: ContextualSelectionCriterion::default(),
            warp_track: ContextualWarpTrack {
                warp_start_time: 0.0,
                sync_time: 0.5,
                sync_offset_in_target_space: ContextualTransform::from_pos_yaw(
                    Vec3::new(0.0, 0.0, 1.0),
                    PI,
                ),
                entry_tangent_scale: 0.5,
                sync_approach_velocity_local: Vec3::ZERO,
            },
            prop_sync_local: None,
            ik_contacts: vec![IkContactTarget {
                goal_name: "RightHand".into(),
                source_role: ContextualRole::Initiator,
                target_role: ContextualRole::Target,
                target_socket_local: ContextualTransform::from_pos_yaw(
                    Vec3::new(-0.2, 1.2, 0.45),
                    0.0,
                ),
                start_time: 0.2,
                end_time: 0.9,
                blend_in_s: 0.1,
                blend_out_s: 0.1,
            }],
        });

        let hero = pipe.add_humanoid_actor(
            1,
            AnimLodTier::HeroLod0,
            Vec3::new(0.0, 0.0, -1.6),
            Quat::IDENTITY,
            true,
        );
        let near = pipe.add_humanoid_actor(
            2,
            AnimLodTier::NearLod1,
            Vec3::new(0.0, 0.0, 0.0),
            Quat::IDENTITY,
            true,
        );
        let crowd = pipe.add_humanoid_actor(
            3,
            AnimLodTier::CrowdLod2,
            Vec3::new(25.0, 0.0, 10.0),
            Quat::IDENTITY,
            false,
        );
        let impostor = pipe.add_humanoid_actor(
            4,
            AnimLodTier::ImpostorLod3,
            Vec3::new(90.0, 0.0, 30.0),
            Quat::IDENTITY,
            false,
        );

        pipe.set_actor_motion(
            hero,
            Vec3::new(0.0, 0.0, 1.6),
            Vec3::new(0.0, 0.0, 1.6),
            0.0,
        );
        pipe.set_actor_balance_state(hero, [0.08, -0.04, 0.15, -0.1, 0.05, -0.03], true);
        pipe.bind_contextual_scene(hero, scene_idx, ContextualRole::Initiator, Some(near));
        pipe.set_actor_motion(
            crowd,
            Vec3::new(0.0, 0.0, 3.2),
            Vec3::new(0.0, 0.0, 3.2),
            0.05,
        );
        pipe.set_actor_motion(
            impostor,
            Vec3::new(1.4, 0.0, 0.0),
            Vec3::new(1.4, 0.0, 0.0),
            0.0,
        );

        pipe
    };

    let mut p1 = build_pipeline();
    let mut p2 = build_pipeline();

    let mut total_ticks = 0_usize;
    let mut total_fourier = 0_usize;
    let mut total_pose_queries = 0_usize;
    let mut total_contextual = 0_usize;
    let mut total_pbik = 0_usize;

    for _ in 0..60 {
        let s1 = p1.step(1.0 / 60.0);
        let s2 = p2.step(1.0 / 60.0);
        assert_eq!(s1, s2, "UnifiedAnimRigPipeline step must be deterministic");
        total_ticks += s1.ticked_actors;
        total_fourier += s1.fourier_gait_evals;
        total_pose_queries += s1.pose_search_queries;
        total_contextual += s1.contextual_evals;
        total_pbik += s1.pbik_solves;
    }

    assert_eq!(total_ticks, 110);
    assert_eq!(total_fourier, 20);
    assert_eq!(total_pose_queries, 90);
    assert_eq!(total_contextual, 60);
    assert!(total_pbik >= 30);

    let digest = p1.state_digest();
    assert_eq!(digest, p2.state_digest());

    let mut skin_mats = Vec::new();
    p1.export_actor_skin_matrices(0, &mut skin_mats);
    assert_eq!(skin_mats.len(), HUMANOID_RIG_BONE_COUNT);
    assert!(skin_mats.iter().all(|m| m.is_finite()));
    for m in &p1.world_joint_motors {
        assert!(m.study_residual().abs() < 1e-4);
    }

    // Also verify 4-wide batch Fourier-Hermite gait parity.
    let gait = FourierHermiteGait448::default_humanoid();
    let phases = [0.0, 0.7, 1.4, 2.1, 2.8];
    let mut out = [0.0_f32; 5];
    gait.batch_eval_phases_4wide(GaitLimb::LeftLeg, &phases, 3.0, 0.0, &mut out);
    for (p, o) in phases.iter().zip(out.iter()) {
        assert!((*o - gait.eval_limb(GaitLimb::LeftLeg, *p, 3.0, 0.0)).abs() < 1e-6);
    }

    (digest, total_ticks)
}

fn verify_skin_eye_kan_subpipeline(render_device: &WgpuRenderDevice) -> usize {
    // 1. PhysiologicalSkinState::modulate_complexion oscillation & clamping.
    let base = SkinComplexionParams::default();
    let active = PhysiologicalSkinState {
        heart_rate_bpm: 120.0,
        adrenaline: 0.65,
        exertion_sweat: 0.55,
        blush_intensity: 0.35,
        oral_jaw_open: 0.40,
        eye_blink_left: 0.25,
        eye_blink_right: 0.25,
        pupil_dilation: 0.80,
    };
    let peak = active.modulate_complexion(&base, 0.125);
    let trough = active.modulate_complexion(&base, 0.375);
    assert!(peak.hemoglobin_flush > trough.hemoglobin_flush + 0.04);
    assert!((0.0..=1.0).contains(&peak.sweat_amount));
    assert!((0.0..=1.0).contains(&peak.oil_sheen));

    let eye_u = PersonaEyeUniforms::from_physiological(&active, [0.2, 0.5, 0.4]);
    let micro_u = PersonaSkinMicroUniforms::from_physiological(&active, 0.125);
    assert_eq!(std::mem::size_of::<PersonaEyeUniforms>(), 240);
    assert_eq!(std::mem::size_of::<PersonaSkinMicroUniforms>(), 32);
    assert!((eye_u.cornea_ior - CORNEA_IOR).abs() < 1e-6);
    assert!((eye_u.tear_ior - TEAR_FILM_IOR).abs() < 1e-6);
    assert!((micro_u.micro_physiology[0] - 0.40).abs() < 1e-6);

    // 2. ChebyshevKanFasciaModel exact 38,672-byte footprint + Clenshaw CPU evaluation.
    let model = ChebyshevKanFasciaModel::new_anatomical_default();
    let kan_bytes = model.footprint_bytes();
    assert_eq!(kan_bytes, 38_672);
    assert_eq!(kan_bytes, KAN_FASCIA_WEIGHT_BYTES);
    assert!(ML_DEFORMER_BASELINE_BYTES / kan_bytes > 4_000);
    assert_eq!(std::mem::size_of::<PersonaKanFasciaUniforms>(), 32);
    assert_eq!(std::mem::size_of::<PersonaFasciaVertexInGpu>(), 96);
    assert_eq!(std::mem::size_of::<PersonaFasciaVertexOutGpu>(), 64);

    let clenshaw_v = eval_chebyshev_deg4_clenshaw([0.2, -0.3, 0.5, -0.1, 0.4], 0.5);
    assert!(clenshaw_v.is_finite());

    let joint_inputs: Vec<f32> = (0..model.input_dim)
        .map(|i| ((i as f32) * 0.23 - 1.1).sin())
        .collect();
    let cpu_modes = model.evaluate_modes_cpu(&joint_inputs);
    assert_eq!(cpu_modes.len(), model.output_dim);
    assert!(cpu_modes.iter().all(|v| v.is_finite()));
    assert!(cpu_modes.iter().any(|v| v.abs() > 1e-3));

    // 3. TightGarmentContactVertex u32 pack/unpack roundtrip.
    let contacts = [
        TightGarmentContactVertex {
            strain: 0.42,
            wetness: 0.77,
            contact_pressure: 0.88,
            oral_cavity_weight: 0.15,
        },
        TightGarmentContactVertex {
            strain: 1.0,
            wetness: 0.0,
            contact_pressure: 0.5,
            oral_cavity_weight: 0.95,
        },
    ];
    let packed = pack_tight_garment_contact_u32(&contacts);
    let unpacked = unpack_tight_garment_contact_u32(&packed);
    assert_eq!(unpacked.len(), contacts.len());
    for (a, b) in contacts.iter().zip(unpacked.iter()) {
        assert!((a.strain - b.strain).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((a.wetness - b.wetness).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((a.contact_pressure - b.contact_pressure).abs() <= 0.5 / 255.0 + 1e-6);
        assert!((a.oral_cavity_weight - b.oral_cavity_weight).abs() <= 0.5 / 255.0 + 1e-6);
    }

    assert!(PERSONA_EYE_WGSL.contains("fn fs_persona_eye"));
    assert!(PERSONA_SKIN_MICRO_WGSL.contains("fn fs_persona_skin_micro"));
    assert!(PERSONA_KAN_FASCIA_WGSL.contains("fn cs_kan_fascia_eval"));
    assert!(PERSONA_KAN_FASCIA_WGSL.contains("fn cs_kan_fascia_deform"));

    // 4. Optional live hardware Naga/Metal compute validation + GPU-vs-CPU parity.
    if let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for (label, src) in [
            ("moonshot_eye_wgsl", PERSONA_EYE_WGSL),
            ("moonshot_skin_micro_wgsl", PERSONA_SKIN_MICRO_WGSL),
            ("moonshot_kan_fascia_wgsl", PERSONA_KAN_FASCIA_WGSL),
        ] {
            let _sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        }

        let kan_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("moonshot_kan_fascia_exec"),
            source: wgpu::ShaderSource::Wgsl(PERSONA_KAN_FASCIA_WGSL.into()),
        });
        let kan_eval_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("moonshot_kan_eval"),
            layout: None,
            module: &kan_sm,
            entry_point: Some("cs_kan_fascia_eval"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let uniforms = model.uniforms(1);
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("moonshot_kan_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("moonshot_kan_w"),
            contents: bytemuck::cast_slice(&model.packed_weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let j_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("moonshot_kan_j"),
            contents: bytemuck::cast_slice(&joint_inputs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let modes_size = (model.output_dim * std::mem::size_of::<f32>()) as u64;
        let m_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moonshot_kan_m"),
            size: modes_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moonshot_kan_read"),
            size: modes_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("moonshot_kan_bg"),
            layout: &kan_eval_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: j_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: m_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("moonshot_kan_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moonshot_kan_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&kan_eval_pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups((model.output_dim as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&m_buf, 0, &read_buf, 0, modes_size);
        queue.submit(Some(encoder.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "KAN GPU validation error: {err:?}");

        let (tx, rx) = std::sync::mpsc::channel();
        read_buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("KAN device poll must succeed");
        rx.recv()
            .expect("KAN readback channel must receive")
            .expect("KAN map_async must succeed");

        let mapped = read_buf
            .slice(..)
            .get_mapped_range()
            .expect("KAN mapped range must succeed");
        let gpu_modes: &[f32] = bytemuck::cast_slice(&mapped);
        assert_eq!(gpu_modes.len(), cpu_modes.len());
        for (i, (&g, &c)) in gpu_modes.iter().zip(cpu_modes.iter()).enumerate() {
            assert!(
                (g - c).abs() < 1e-4,
                "KAN GPU/CPU parity mismatch at mode[{i}]: gpu={g}, cpu={c}"
            );
        }
    }

    kan_bytes
}

fn verify_hair_gpu_subpipeline(render_device: &WgpuRenderDevice) -> bool {
    assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("@compute @workgroup_size(64)"));
    assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("fn cs_persona_hair_ftl_xpbd"));
    assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("tie_group"));
    assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("tail_u"));
    assert!(PERSONA_HAIR_FTL_XPBD_WGSL.contains("surface_hold"));

    assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn eval_marschner_r_tt_trt"));
    assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn raymarch_vkhr_hair_volume"));
    assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn trace_hair_cwbvh8_curves"));
    assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn cs_persona_hair_marschner_trace"));
    assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn vs_persona_hair_strand"));
    assert!(PERSONA_HAIR_MARSCHNER_WGSL.contains("fn fs_persona_hair_marschner"));

    assert_eq!(std::mem::size_of::<HairXpbdSimUniformsGpu>() % 16, 0);
    assert_eq!(std::mem::size_of::<HairParticleGpu>() % 16, 0);
    assert_eq!(std::mem::size_of::<HairStrandMetaGpu>() % 16, 0);
    assert_eq!(std::mem::size_of::<HairVoxelPressureGpu>() % 16, 0);
    assert_eq!(std::mem::size_of::<MarschnerHairUniformsGpu>() % 16, 0);
    assert_eq!(std::mem::size_of::<HairCurveSegGpu>() % 16, 0);

    let blonde = evaluate_energy_conserving_marschner_dual_scatter(
        &MarschnerHairParams::blonde_hipster_preset(),
        Vec3::Y,
        Vec3::new(0.2, 0.3, 0.9),
        Vec3::new(0.0, 0.1, -1.0),
        0.8,
    );
    assert!(
        blonde
            .total
            .iter()
            .all(|v| v.is_finite() && (0.0..=4.0).contains(v))
    );

    let mut strands = Vec::new();
    let mut attrs = Vec::new();
    for i in 0..8 {
        let x = (i as f32 - 3.5) * 0.015;
        strands.push(HairStrand {
            root_pos: Vec3::new(x, 1.72, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(x * 0.6, 1.70, -0.04),
                Vec3::new(x * 0.3, 1.66, -0.08),
                Vec3::new(x * 0.2, 1.60, -0.11),
                Vec3::new(x * 0.5, 1.50, -0.12),
                Vec3::new(x * 0.8, 1.38, -0.13),
            ],
            widths: vec![0.004; 6],
            tint: Vec3::new(0.82, 0.64, 0.32),
        });
        attrs.push(HairCurveXpbdAttrs::ponytail(1, 0.55, 0.90));
    }

    let grid = HairVolumeVoxelGrid::from_strands(&strands, [8, 8, 8], 0.08, 0.02, 8.0);
    let mut upload = PersonaHairGpuPipeline::pack_xpbd_upload(&strands, &attrs, &grid);
    let cwbvh_upload = PersonaHairGpuPipeline::build_cwbvh8_curve_buffer(&strands);
    assert!(!upload.particles.is_empty());
    assert!(!cwbvh_upload.segments.is_empty());
    assert!(!cwbvh_upload.nodes.is_empty());

    let (Some(device), Some(queue)) = (render_device.device(), render_device.queue()) else {
        return false;
    };

    let pipeline = PersonaHairGpuPipeline::new(device, wgpu::TextureFormat::Rgba16Float)
        .expect("PersonaHairGpuPipeline Naga/Metal validation must succeed");

    let sim_uniforms = HairXpbdSimUniformsGpu {
        voxel_bounds_min_pressure: [grid.bounds_min.x, grid.bounds_min.y, grid.bounds_min.z, 1.0],
        voxel_bounds_max_hold: [
            grid.bounds_max.x,
            grid.bounds_max.y,
            grid.bounds_max.z,
            0.85,
        ],
        voxel_dims_and_counts: [
            grid.dims[0],
            grid.dims[1],
            grid.dims[2],
            strands.len() as u32,
        ],
        tie_anchor_pos_stiffness: [0.0, 1.60, -0.11, 0.95],
        ..Default::default()
    };
    pipeline
        .dispatch_ftl_xpbd_step(device, queue, &sim_uniforms, &mut upload)
        .expect("GPU FTL-XPBD step must succeed");
    assert!(
        upload
            .particles
            .iter()
            .all(|p| p.pos_inv_mass.iter().all(|v| v.is_finite()))
    );
    assert!((upload.particles[0].pos_inv_mass[1] - 1.72).abs() < 1e-5);

    let cam_pos = Vec3::new(0.0, 1.62, 0.35);
    let mut cam = PerspectiveCamera3D::new(cam_pos, 45.0, 1.0);
    cam.near = 0.05;
    cam.far = 20.0;
    cam.look_at(Vec3::new(0.0, 1.60, -0.08), Vec3::Y);
    let vp = cam.view_projection_matrix();
    let marschner_uniforms = MarschnerHairUniformsGpu::from_params(
        &MarschnerHairParams::blonde_hipster_preset(),
        vp,
        cam_pos,
        Vec3::new(0.3, 0.8, 0.5),
        &grid,
        16,
        16,
        cwbvh_upload.segments.len() as u32,
        cwbvh_upload.nodes.len() as u32,
    );
    let pixels = pipeline
        .dispatch_marschner_trace(
            device,
            queue,
            &marschner_uniforms,
            &cwbvh_upload,
            &grid,
            16,
            16,
        )
        .expect("GPU Marschner CWBVH8 + vkhr trace must succeed");
    assert_eq!(pixels.len(), 256);
    assert!(
        pixels
            .iter()
            .all(|px| px.iter().all(|v| v.is_finite() && *v >= 0.0))
    );
    assert!(
        pixels
            .iter()
            .any(|px| px[3] > 0.0 && (px[0] + px[1] + px[2]) > 0.0)
    );

    true
}

/// Runs the end-to-end Persona Moonshot verification pipeline across:
/// - `foreplay-core::persona_anim_rig` (`UnifiedAnimRigPipeline`)
/// - `foreplay-render::persona_skin_eye_gpu` (`PhysiologicalSkinState::modulate_complexion`,
///   `ChebyshevKanFasciaModel`, `TightGarmentContactVertex`)
/// - `foreplay-render::persona_hair_gpu` (`PersonaHairGpuPipeline`, `PERSONA_HAIR_FTL_XPBD_WGSL`,
///   `PERSONA_HAIR_MARSCHNER_WGSL`)
/// - Workspace `MPL-2.0` / `GPL-3.0-only` license boundary gate
pub fn run_persona_moonshot_pipelines_verification() -> PersonaMoonshotReport {
    let (anim_rig_digest, anim_rig_total_ticks) = verify_unified_anim_rig_subpipeline();

    let render_device = WgpuRenderDevice::new_or_fallback();
    if cfg!(target_os = "macos") {
        assert!(
            render_device.device().is_some(),
            "macOS Metal hardware device must be available for Persona moonshot GPU validation"
        );
    }

    let kan_fascia_bytes = verify_skin_eye_kan_subpipeline(&render_device);
    let gpu_hardware_validated = verify_hair_gpu_subpipeline(&render_device);

    let license_crates_scanned = audit_workspace_mpl_gpl_license_boundary()
        .expect("Workspace MPL-2.0 / GPL-3.0-only license boundary must hold");
    assert!(license_crates_scanned >= 15);
    let license_receipt = verify_workspace_mpl_gpl_license_boundary_suite();
    assert!(license_receipt.invariants_held);

    PersonaMoonshotReport {
        anim_rig_digest,
        anim_rig_total_ticks,
        kan_fascia_bytes,
        gpu_hardware_validated,
        license_crates_scanned,
        passed: true,
    }
}

/// Suite wrapper emitting a [`VerificationReceipt`] for Persona moonshot pipelines.
pub fn verify_persona_moonshot_pipelines_suite() -> VerificationReceipt {
    let report = run_persona_moonshot_pipelines_verification();
    VerificationReceipt {
        suite_name: "persona_moonshot_pipelines".into(),
        cases_executed: report.license_crates_scanned + report.anim_rig_total_ticks,
        invariants_held: report.passed,
    }
}

// ============================================================================
// 5. `.mhpkg` REA Parity Gate & AnatomicalBodySegmentDeformer Checker
// ============================================================================

/// Runs the `.mhpkg` REA parity gate against both a single-uasset `MHC_NR`-style
/// manifest and a 282-entry multi-groom/outfit `MC_Tina`-style manifest with an
/// embedded UE 5.8 little-endian `DNA\0` stream, plus malformed/BE edge cases.
pub fn run_mhpkg_rea_parity_gate() -> Result<(MhpkgParityReport, MhpkgParityReport), String> {
    let mhc_nr_manifest = r#"{
        "name": "MHC_NR",
        "assetType": "MetaHumanCharacter",
        "details": {
            "engineVersion": "5.8.0-39481024+++UE5+Release-5.8",
            "bIsEditableCharacter": true
        },
        "totalSize": 184320512,
        "dependentPackages": [
            "/Game/MetaHumans/MHC_NR/Face/MHC_NR_FaceMesh",
            "/Game/MetaHumans/MHC_NR/Body/MHC_NR_BodyMesh"
        ]
    }"#;
    let mhc_nr_files = ["Manifest.json", "MHC_NR/MHC_NR.uasset"];
    let mhc_nr = audit_mhpkg_manifest_and_filelist(mhc_nr_manifest, &mhc_nr_files, None)?;

    if mhc_nr.package_name != "MHC_NR" {
        return Err(format!(
            "unexpected MHC_NR package_name: {}",
            mhc_nr.package_name
        ));
    }
    if mhc_nr.texture_asset_count != 0
        || mhc_nr.groom_asset_count != 0
        || mhc_nr.outfit_asset_count != 0
    {
        return Err(format!(
            "expected zero aux assets for MHC_NR, got {mhc_nr:?}"
        ));
    }
    if mhc_nr.has_embedded_dna || mhc_nr.dna_endianness.is_some() {
        return Err("MHC_NR without sample uasset must not report embedded DNA".into());
    }
    if !mhc_nr.compression_ratio.is_finite() || mhc_nr.compression_ratio <= 1_000.0 {
        return Err(format!(
            "MHC_NR compression ratio unexpectedly low: {}",
            mhc_nr.compression_ratio
        ));
    }
    let check_flag = |report: &MhpkgParityReport, key: &str| -> Result<bool, String> {
        report
            .parity_checklist
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("missing checklist key '{key}' in {}", report.package_name))
    };
    if !check_flag(&mhc_nr, "manifest_parsed")?
        || !check_flag(&mhc_nr, "ue58_engine_version")?
        || !check_flag(&mhc_nr, "has_uasset_payload")?
        || check_flag(&mhc_nr, "has_groom_assets")?
        || check_flag(&mhc_nr, "has_outfit_assets")?
        || check_flag(&mhc_nr, "has_embedded_dna")?
    {
        return Err(format!(
            "MHC_NR checklist mismatch: {:?}",
            mhc_nr.parity_checklist
        ));
    }

    let mc_tina_manifest = r#"{
        "name": "MC_Tina",
        "assetType": "MetaHumanCharacter",
        "details": {
            "engineVersion": "5.8.0-39481024+++UE5+Release-5.8",
            "bIsEditableCharacter": true
        },
        "totalSize": 524288000,
        "dependentPackages": [
            "/Game/MetaHumans/MC_Tina/MC_Tina",
            "/Game/MetaHumans/MC_Tina/Grooms/Hair_Long/Hair_Long",
            "/Game/MetaHumans/MC_Tina/Outfits/Jacket/Outfit_Jacket"
        ]
    }"#;

    let mut tina_paths = Vec::with_capacity(282);
    tina_paths.push("Manifest.json".to_string());
    tina_paths.push("MC_Tina/MC_Tina.uasset".to_string());
    tina_paths.push("Tex/head".to_string());
    tina_paths.push("MC_Tina/Grooms/Hair_Long/Tex/hair_albedo.uasset".to_string());
    tina_paths.push("MC_Tina/Outfits/Jacket/Tex/jacket_diff.uasset".to_string());
    tina_paths.push("MC_Tina/Face/T_Head_Normal.uasset".to_string());
    for i in 0..36 {
        tina_paths.push(format!("MC_Tina/Tex/head_lod_{i:02}.uasset"));
    }
    for groom in [
        "Hair_Long",
        "Hair_Cap",
        "Eyebrows_L",
        "Eyebrows_R",
        "Eyelashes_Upper",
        "Eyelashes_Lower",
        "Peachfuzz",
        "Groom_Temple",
    ] {
        tina_paths.push(format!("MC_Tina/Grooms/{groom}/{groom}.uasset"));
    }
    for outfit in [
        "Outfit_Jacket",
        "Outfit_Trousers",
        "Clothing_Top",
        "Garment_Belt",
        "Wardrobe_Boots",
        "Apparel_Gloves",
    ] {
        tina_paths.push(format!("MC_Tina/Outfits/{outfit}/{outfit}.uasset"));
    }
    tina_paths.push("MC_Tina/Grooms/Hair_Long/Hair_Long.uexp".to_string());
    tina_paths.push("MC_Tina/Outfits/Outfit_Jacket/Outfit_Jacket.ubulk".to_string());
    let mut pad = 0_usize;
    while tina_paths.len() < 282 {
        tina_paths.push(format!("MC_Tina/Rig/Node_{pad:03}.uasset"));
        pad += 1;
    }
    let tina_refs: Vec<&str> = tina_paths.iter().map(String::as_str).collect();

    let mut le_uasset = vec![0xC1, 0x83, 0x2A, 0x9E];
    le_uasset.extend_from_slice(b"DNA\0\xFF\xFF\xFF\xFF"); // invalid decoy skipped
    le_uasset.extend(vec![0x22; 16]);
    le_uasset.extend_from_slice(&[b'D', b'N', b'A', 0x00, 0x02, 0x00, 0x05, 0x00]);
    le_uasset.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);

    let mc_tina =
        audit_mhpkg_manifest_and_filelist(mc_tina_manifest, &tina_refs, Some(&le_uasset))?;
    if mc_tina.package_name != "MC_Tina"
        || mc_tina.texture_asset_count != 40
        || mc_tina.groom_asset_count != 8
        || mc_tina.outfit_asset_count != 6
        || !mc_tina.has_embedded_dna
        || mc_tina.dna_endianness != Some(DnaEndianness::Little)
        || mc_tina.persona_equivalent_bytes <= mhc_nr.persona_equivalent_bytes
        || !mc_tina.compression_ratio.is_finite()
        || mc_tina.compression_ratio <= 500.0
    {
        return Err(format!(
            "MC_Tina parity report failed assertions: {mc_tina:?}"
        ));
    }
    if !mc_tina.parity_checklist.iter().all(|(_, ok)| *ok) {
        return Err(format!(
            "MC_Tina parity checklist had failing entries: {:?}",
            mc_tina.parity_checklist
        ));
    }

    // Adversarial checks: malformed manifest fails, and BE DNA\0 clears UE 5.8 LE flag.
    if audit_mhpkg_manifest_and_filelist("{\"name\":\"broken\"}", &mhc_nr_files, None).is_ok() {
        return Err("malformed Manifest.json unexpectedly succeeded".into());
    }
    let be_uasset = [b'D', b'N', b'A', 0x00, 0x00, 0x02, 0x00, 0x05];
    let be_report =
        audit_mhpkg_manifest_and_filelist(mc_tina_manifest, &tina_refs, Some(&be_uasset))?;
    if be_report.dna_endianness != Some(DnaEndianness::Big)
        || check_flag(&be_report, "dna_little_endian_ue58")?
    {
        return Err(format!("BE DNA classification mismatch: {be_report:?}"));
    }

    Ok((mhc_nr, mc_tina))
}

/// Perturbation parameters for [`check_segment_deformer_all_presets`].
#[derive(Clone, Copy, Debug)]
pub struct SegmentDeformerCheckInput {
    pub arm_abduction_deg: f32,
    pub foot_x_offset: f32,
    pub foot_z_heel: f32,
    pub foot_z_toe: f32,
    pub ring_radius_scale: f32,
    pub normal_yaw: f32,
    pub normal_pitch: f32,
    pub degenerate_normal_mode: u8,
}

fn perp_basis(axis: Vec3) -> (Vec3, Vec3) {
    let ref_fwd = if axis.dot(Vec3::Z).abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let fwd = (ref_fwd - axis * ref_fwd.dot(axis)).normalize_or(Vec3::Z);
    let lat = axis.cross(fwd).normalize_or(Vec3::X);
    (fwd, lat)
}

/// Verifies [`AnatomicalBodySegmentDeformer`] across all 6 [`PersonaBodyPreset`]s for
/// strictly finite positions, exact foot grounding (`min_y == 0.0`), standing height
/// accuracy, and zero NaN / non-unit normals under both `deform_mesh` and `deform_indexed_mesh`.
pub fn check_segment_deformer_all_presets(input: SegmentDeformerCheckInput) -> Result<(), String> {
    let deformer = AnatomicalBodySegmentDeformer::with_arm_abduction_deg(
        BodyMeasurements::default(),
        Default::default(),
        input.arm_abduction_deg,
    );

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    let (sy, cy) = input.normal_yaw.sin_cos();
    let (sp, cp) = input.normal_pitch.sin_cos();
    let perturbed_nrm = Vec3::new(cp * cy, sp, cp * sy).normalize_or(Vec3::Y);

    let mut push_ring =
        |seg: BodyBoneSegment, t: f32, r_fwd: f32, r_lat: f32, count: usize| -> usize {
            let spec = deformer.segments[seg.index()];
            let axis = (spec.end - spec.start).normalize_or(Vec3::Y);
            let (fwd, lat) = perp_basis(axis);
            let center = spec.start.lerp(spec.end, t);
            let base = positions.len();
            for k in 0..count {
                let theta = std::f32::consts::TAU * (k as f32) / (count as f32);
                let (s, c) = theta.sin_cos();
                let rf = r_fwd * input.ring_radius_scale;
                let rl = r_lat * input.ring_radius_scale;
                positions.push(center + fwd * (c * rf) + lat * (s * rl));
                let n = match (input.degenerate_normal_mode, k % 4) {
                    (1, 0) => Vec3::ZERO,
                    (2, 0) => Vec3::NAN,
                    (3, 0) => perturbed_nrm * 100.0,
                    _ => (fwd * (c / rf.max(1e-4)) + lat * (s / rl.max(1e-4)))
                        .normalize_or(perturbed_nrm),
                };
                normals.push(n);
            }
            base
        };

    let stitch_rings = |indices: &mut Vec<u32>, a: usize, b: usize, count: usize| {
        for k in 0..count {
            let k_next = (k + 1) % count;
            let a0 = (a + k) as u32;
            let a1 = (a + k_next) as u32;
            let b0 = (b + k) as u32;
            let b1 = (b + k_next) as u32;
            indices.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
        }
    };

    let r_hip = push_ring(BodyBoneSegment::Pelvis, 0.35, 0.12, 0.17, 12);
    let r_waist = push_ring(BodyBoneSegment::LowerSpine, 0.55, 0.10, 0.14, 12);
    let r_chest = push_ring(BodyBoneSegment::UpperSpine, 0.65, 0.125, 0.175, 12);
    let r_neck = push_ring(BodyBoneSegment::Neck, 0.50, 0.055, 0.055, 12);
    stitch_rings(&mut indices, r_hip, r_waist, 12);
    stitch_rings(&mut indices, r_waist, r_chest, 12);
    stitch_rings(&mut indices, r_chest, r_neck, 12);

    // Limb rings for both sides.
    for (ua, fa, th, ca) in [
        (
            BodyBoneSegment::UpperArmL,
            BodyBoneSegment::ForearmL,
            BodyBoneSegment::ThighL,
            BodyBoneSegment::CalfL,
        ),
        (
            BodyBoneSegment::UpperArmR,
            BodyBoneSegment::ForearmR,
            BodyBoneSegment::ThighR,
            BodyBoneSegment::CalfR,
        ),
    ] {
        let a0 = push_ring(ua, 0.30, 0.052, 0.052, 8);
        let a1 = push_ring(fa, 0.45, 0.038, 0.038, 8);
        stitch_rings(&mut indices, a0, a1, 8);
        let l0 = push_ring(th, 0.35, 0.086, 0.082, 8);
        let l1 = push_ring(ca, 0.40, 0.058, 0.054, 8);
        stitch_rings(&mut indices, l0, l1, 8);
    }

    // Head apex + base triangle anchored at exact standing height.
    let head = deformer.segments[BodyBoneSegment::Head.index()];
    let head_base = positions.len();
    positions.push(head.end);
    normals.push(Vec3::Y);
    positions.push(head.start + Vec3::new(-0.06, 0.04, 0.0));
    normals.push(Vec3::new(-0.7, -0.7, 0.0).normalize());
    positions.push(head.start + Vec3::new(0.06, 0.04, 0.0));
    normals.push(Vec3::new(0.7, -0.7, 0.0).normalize());
    indices.extend_from_slice(&[
        head_base as u32,
        (head_base + 1) as u32,
        (head_base + 2) as u32,
    ]);

    // Grounded bilateral foot sole quads strictly at y = 0.0.
    for foot_seg in [BodyBoneSegment::FootL, BodyBoneSegment::FootR] {
        let foot = deformer.segments[foot_seg.index()];
        let fx = foot.start.x + input.foot_x_offset * foot.start.x.signum();
        let fb = positions.len() as u32;
        positions.push(Vec3::new(fx - 0.035, 0.0, input.foot_z_heel));
        positions.push(Vec3::new(fx + 0.035, 0.0, input.foot_z_heel));
        positions.push(Vec3::new(fx + 0.035, 0.0, input.foot_z_toe));
        positions.push(Vec3::new(fx - 0.035, 0.0, input.foot_z_toe));
        normals.extend_from_slice(&[Vec3::NEG_Y; 4]);
        indices.extend_from_slice(&[fb, fb + 2, fb + 1, fb, fb + 3, fb + 2]);
    }

    for preset in PersonaBodyPreset::ALL {
        let meas = preset.measurements();
        let pheno = preset.phenotype();
        let target_h = meas.height_cm * 0.01;

        let (out_pos, out_nrm) = deformer.deform_mesh(&positions, &normals, &pheno, &meas);
        if out_pos.len() != positions.len() || out_nrm.len() != normals.len() {
            return Err(format!("preset {preset:?}: deform_mesh length mismatch"));
        }
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (idx, (v, n)) in out_pos.iter().zip(out_nrm.iter()).enumerate() {
            if !v.is_finite() {
                return Err(format!(
                    "preset {preset:?}: non-finite deform_mesh pos[{idx}]={v:?}"
                ));
            }
            if !n.is_finite() || (n.length() - 1.0).abs() > 1e-3 {
                return Err(format!(
                    "preset {preset:?}: invalid deform_mesh normal[{idx}]={n:?}"
                ));
            }
            min_y = min_y.min(v.y);
            max_y = max_y.max(v.y);
        }
        if min_y.abs() > 1e-4 {
            return Err(format!(
                "preset {preset:?}: deform_mesh feet not grounded: min_y={min_y}"
            ));
        }
        if (max_y - target_h).abs() > 5e-3 {
            return Err(format!(
                "preset {preset:?}: deform_mesh height mismatch: max_y={max_y}, target_h={target_h}"
            ));
        }

        let (idx_pos, idx_nrm) = deformer.deform_indexed_mesh(&positions, &indices, &pheno, &meas);
        if idx_pos.len() != positions.len() || idx_nrm.len() != positions.len() {
            return Err(format!(
                "preset {preset:?}: deform_indexed_mesh length mismatch"
            ));
        }
        let mut idx_min_y = f32::INFINITY;
        for (idx, (v, n)) in idx_pos.iter().zip(idx_nrm.iter()).enumerate() {
            if !v.is_finite() {
                return Err(format!(
                    "preset {preset:?}: non-finite deform_indexed_mesh pos[{idx}]={v:?}"
                ));
            }
            if !n.is_finite() || (n.length() - 1.0).abs() > 1e-3 {
                return Err(format!(
                    "preset {preset:?}: invalid deform_indexed_mesh normal[{idx}]={n:?}"
                ));
            }
            idx_min_y = idx_min_y.min(v.y);
        }
        if idx_min_y.abs() > 1e-4 {
            return Err(format!(
                "preset {preset:?}: deform_indexed_mesh feet not grounded: min_y={idx_min_y}"
            ));
        }
    }

    Ok(())
}

// ============================================================================
// Adversarial Proptest & Pipeline Tests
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

        /// 1. `PgaMotor3D` Study-manifold unitarity, `to_pos_quat` / `to_mat4` / `sclerp`
        ///    accuracy, and exact `PgaMotor3D` (32 B) / `FourierHermiteGait448` (448 B) sizes.
        #[test]
        fn prop_pga_motor3d_unitarity_and_sclerp(
            px_a in -20.0f32..20.0,
            py_a in -20.0f32..20.0,
            pz_a in -20.0f32..20.0,
            rx_a in -PI..PI,
            ry_a in -1.55f32..1.55,
            rz_a in -PI..PI,
            px_b in -20.0f32..20.0,
            py_b in -20.0f32..20.0,
            pz_b in -20.0f32..20.0,
            rx_b in -PI..PI,
            ry_b in -1.55f32..1.55,
            rz_b in -PI..PI,
            sx in -5.0f32..5.0,
            sy in -5.0f32..5.0,
            sz in -5.0f32..5.0,
            t in 0.0f32..=1.0,
        ) {
            let res = check_pga_motor3d_unitarity_and_sclerp(
                Vec3::new(px_a, py_a, pz_a),
                (rx_a, ry_a, rz_a),
                Vec3::new(px_b, py_b, pz_b),
                (rx_b, ry_b, rz_b),
                Vec3::new(sx, sy, sz),
                t,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// 2. `NeptuneWetnessField::step_wetness` bounds `[0.0, 1.0]`,
        ///    `PackedClothStrainWetness::pack_2x16` round-trip, and
        ///    `ParametricPatternGrader::grade_for_body` positive finite panels & capsules.
        #[test]
        fn prop_neptune_wetness_and_packed_strain(
            w0 in -0.5f32..1.5,
            w1 in -0.5f32..1.5,
            w2 in -0.5f32..1.5,
            w3 in -0.5f32..1.5,
            water_depth_m in -0.5f32..5.0,
            rain_intensity in -0.2f32..1.4,
            splash_velocity in -1.0f32..8.0,
            submersion_height_m in -0.2f32..2.5,
            dt in -0.1f32..0.5,
            drying_rate in -0.5f32..4.0,
            raw_low in any::<u16>(),
            raw_high in any::<u16>(),
            strain in -50.0f32..50.0,
            wetness in 0.0f32..=1.0,
            tx in -1.0f32..1.0,
            ty in -1.0f32..1.0,
            tz in -1.0f32..1.0,
            tangent_sign in -1.0f32..=1.0,
            height_cm in 100.0f32..240.0,
            chest_cm in 55.0f32..160.0,
            waist_cm in 45.0f32..150.0,
            hips_cm in 55.0f32..160.0,
            inseam_cm in 45.0f32..120.0,
            shoulder_width_cm in 25.0f32..70.0,
            arm_length_cm in 35.0f32..95.0,
        ) {
            let sample = NeptuneFluidSample {
                water_depth_m,
                rain_intensity,
                splash_velocity,
                submersion_height_m,
            };
            let body = BodyMeasurements {
                height_cm,
                chest_cm,
                waist_cm,
                hips_cm,
                inseam_cm,
                shoulder_width_cm,
                arm_length_cm,
            };
            let res = check_neptune_wetness_and_packed_strain(NeptuneStrainCheckInput {
                initial_regions: [w0, w1, w2, w3],
                sample,
                dt,
                drying_rate,
                raw_low,
                raw_high,
                strain,
                wetness,
                tangent: Vec3::new(tx, ty, tz),
                tangent_sign,
                body,
            });
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// 3. `HairCurveXpbdAttrs` ABI 101 pack/unpack, `GroomNodeGraph` non-destructive
        ///    evaluation + `HairAgingMelanin`, and `HairVolumeVoxelGrid` finite
        ///    density/pressure & `vkhr` pack/unpack.
        #[test]
        fn prop_hair_groom_abi_and_volume_grid(
            tie_group in any::<u16>(),
            structure_id in any::<u16>(),
            tail_u in 0.0f32..=1.0,
            surface_hold in 0.0f32..=1.0,
            tint_r in 0.05f32..0.95,
            tint_g in 0.05f32..0.95,
            tint_b in 0.05f32..0.95,
            age_factor in 0.0f32..=1.0,
            gray_ratio in 0.0f32..=1.0,
            nx in 2u32..=8,
            ny in 2u32..=8,
            nz in 2u32..=8,
            target_density in 0.0f32..1.5,
            pressure_stiffness in 0.0f32..20.0,
            vx in -1.0f32..1.0,
            vy in -1.0f32..1.0,
            vz in -1.0f32..1.0,
            vkhr_d in 0.0f32..=1.0,
            vkhr_c in 0.0f32..=1.0,
        ) {
            let res = check_hair_groom_abi_and_volume_grid(HairGroomCheckInput {
                tie_group,
                structure_id,
                tail_u,
                surface_hold,
                base_tint: Vec3::new(tint_r, tint_g, tint_b),
                age_factor,
                gray_ratio,
                grid_dims: [nx, ny, nz],
                target_density,
                pressure_stiffness,
                vkhr_tangent: Vec3::new(vx, vy, vz),
                vkhr_density: vkhr_d,
                vkhr_coherence: vkhr_c,
            });
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }

    /// 4. Deterministic verification across `UnifiedAnimRigPipeline`,
    ///    `PhysiologicalSkinState::modulate_complexion` + `ChebyshevKanFasciaModel` (`38,672` B)
    ///    + `TightGarmentContactVertex`, `PersonaHairGpuPipeline` + WGSL, and license boundary.
    #[test]
    fn verify_all_persona_moonshot_pipelines() {
        let report = run_persona_moonshot_pipelines_verification();
        assert!(report.passed);
        assert_eq!(report.anim_rig_total_ticks, 110);
        assert_eq!(report.kan_fascia_bytes, 38_672);
        assert!(report.license_crates_scanned >= 15);
        if cfg!(target_os = "macos") {
            assert!(report.gpu_hardware_validated);
        }
    }

    /// 5. Verifier gate for `MetaHumanParityAuditor` (`audit_metahuman_dna_parity`) across
    ///    a complete 52-FACS synthetic MetaHuman `.dna`, a partial `.dna`, and corrupt bytes.
    #[test]
    fn metahuman_parity_auditor_scores_full_and_partial_dna() {
        use foreplay_core::metahuman_contextual::FACS_CHANNEL_COUNT;
        use foreplay_persona::{
            DnaBehaviorData, DnaBlendshapeDrive, DnaBlendshapeVertexDelta, DnaDefinitionData,
            DnaError, DnaGeometryData, DnaJointDrive, DnaPsdEntry, DnaWrinkleCurveMapping,
            DnaWriter, MetaHumanParityScorecard, SkinOpticsVertex, audit_metahuman_dna_parity,
        };

        let def_full = DnaDefinitionData {
            joint_names: vec![
                "FACIAL_C_Skull".to_string(),
                "FACIAL_C_Jaw".to_string(),
                "FACIAL_L_LipCorner".to_string(),
            ],
            mesh_names: vec!["head_lod0_mesh".to_string(), "teeth_lod0_mesh".to_string()],
            parent_indices: vec![-1, 0, 0],
            rest_positions_m: vec![
                Vec3::new(0.0, 1.65, 0.0),
                Vec3::new(0.0, -0.05, 0.04),
                Vec3::new(0.03, -0.04, 0.08),
            ],
            rest_rotations: vec![Quat::IDENTITY; 3],
        };
        let behv_full = DnaBehaviorData {
            psd_entries: vec![
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 0,
                    weight: 1.0,
                },
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 1,
                    weight: 0.75,
                },
                DnaPsdEntry {
                    psd_row: 1,
                    raw_col: 17,
                    weight: 0.9,
                },
            ],
            joint_drives: vec![DnaJointDrive {
                joint_index: 1,
                control_channel: 17,
                translation_m: [0.0, -0.02, 0.005],
                rotation_deg: [18.0, 0.0, 0.0],
                scale: [0.0, 0.0, 0.0],
            }],
            blendshape_count: FACS_CHANNEL_COUNT,
            blendshape_drives: (0..FACS_CHANNEL_COUNT)
                .map(|ch| DnaBlendshapeDrive {
                    blendshape_index: ch as u16,
                    control_channel: ch as u16,
                    weight: 1.0,
                })
                .collect(),
            wrinkle_mappings: vec![DnaWrinkleCurveMapping {
                curve_name: "wrinkle_brow_down".to_string(),
                wrinkle_map_index: 0,
                control_channel: 4,
                from_value: 0.1,
                to_value: 1.0,
                slope: 1.0,
                cut: 0.0,
            }],
        };
        let geom_full = DnaGeometryData {
            mesh_vertex_counts: vec![24_000, 3_200],
            blendshape_deltas: vec![DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 0,
                vertex_index: 128,
                delta_m: Vec3::new(0.003, -0.005, 0.001),
            }],
        };

        let full_bytes = DnaWriter::write_synthetic_full_dna(&def_full, &behv_full, &geom_full);
        let full: MetaHumanParityScorecard =
            audit_metahuman_dna_parity("fernbank_hero_full", &full_bytes)
                .expect("complete synthetic DNA must audit cleanly");

        assert_eq!(full.character_name, "fernbank_hero_full");
        assert_eq!(full.joint_count, 3);
        assert_eq!(full.psd_rule_count, 2);
        assert_eq!(full.blendshape_count, FACS_CHANNEL_COUNT);
        assert_eq!(full.wrinkle_curve_count, 1);
        assert_eq!(
            full.skin_bytes_per_vertex,
            std::mem::size_of::<SkinOpticsVertex>()
        );
        assert_eq!(full.kan_fascia_bytes, KAN_FASCIA_WEIGHT_BYTES);
        assert!(full.missing_features.is_empty());
        assert!((full.parity_percent - 100.0).abs() < f32::EPSILON);

        let ratio = |card: &MetaHumanParityScorecard, label: &str| -> f32 {
            card.superiority_ratios
                .iter()
                .find(|(k, _)| k == label)
                .map(|(_, v)| *v)
                .expect("expected superiority ratio entry")
        };
        assert!(ratio(&full, "skin_optics_compression_x") > 1_000.0);
        assert!(ratio(&full, "fascia_deformer_compression_x") > 4_000.0);
        assert!(ratio(&full, "hair_voxel_compression_x") >= 5.0);
        assert!(ratio(&full, "rig_sparse_csr_compression_x") > 100.0);
        assert!(
            full.superiority_ratios
                .iter()
                .all(|(_, v)| v.is_finite() && *v > 1.0)
        );

        // Partial DNA missing blendshapes, wrinkle curves, geometry deltas, and most FACS channels.
        let def_partial = DnaDefinitionData {
            joint_names: vec!["FACIAL_C_Skull".to_string(), "FACIAL_C_Jaw".to_string()],
            mesh_names: vec!["head_lod0_mesh".to_string()],
            parent_indices: vec![-1, 0],
            rest_positions_m: vec![Vec3::new(0.0, 1.65, 0.0), Vec3::new(0.0, -0.05, 0.04)],
            rest_rotations: vec![Quat::IDENTITY; 2],
        };
        let behv_partial = DnaBehaviorData {
            psd_entries: vec![DnaPsdEntry {
                psd_row: 0,
                raw_col: 0,
                weight: 1.0,
            }],
            joint_drives: vec![DnaJointDrive {
                joint_index: 1,
                control_channel: 1,
                translation_m: [0.0, -0.01, 0.0],
                rotation_deg: [10.0, 0.0, 0.0],
                scale: [0.0, 0.0, 0.0],
            }],
            blendshape_count: 0,
            blendshape_drives: vec![],
            wrinkle_mappings: vec![],
        };
        let partial_bytes = DnaWriter::write_synthetic_full_dna(
            &def_partial,
            &behv_partial,
            &DnaGeometryData::default(),
        );
        let partial = audit_metahuman_dna_parity("fernbank_partial", &partial_bytes)
            .expect("partial synthetic DNA must audit cleanly");

        assert_eq!(partial.character_name, "fernbank_partial");
        assert_eq!(partial.blendshape_count, 0);
        assert_eq!(partial.wrinkle_curve_count, 0);
        assert_eq!(
            partial.missing_features,
            vec![
                "missing_blendshapes".to_string(),
                "incomplete_facs_channels:2/52".to_string(),
                "missing_wrinkle_curves".to_string(),
                "missing_geometry_blendshape_deltas".to_string(),
            ]
        );
        assert!((partial.parity_percent - 50.0).abs() < f32::EPSILON);

        // Invalid magic bytes propagate DnaError cleanly.
        assert!(matches!(
            audit_metahuman_dna_parity("corrupt", b"BAD\x00\x02\x00\x05"),
            Err(DnaError::InvalidMagic { .. })
        ));
    }

    /// 6. Verifier gate for `.mhpkg` REA parity extraction across both `MHC_NR`-style
    ///    single-uasset and `MC_Tina`-style 282-entry multi-groom/outfit manifests.
    #[test]
    fn verify_mhpkg_rea_parity_gate() {
        let (mhc_nr, mc_tina) =
            run_mhpkg_rea_parity_gate().expect(".mhpkg REA parity gate must pass");
        assert_eq!(mhc_nr.package_name, "MHC_NR");
        assert_eq!(mc_tina.package_name, "MC_Tina");
        assert!(mc_tina.has_embedded_dna);
        assert_eq!(mc_tina.dna_endianness, Some(DnaEndianness::Little));
        assert!(mc_tina.groom_asset_count > 0);
        assert!(mc_tina.outfit_asset_count > 0);
        assert!(mc_tina.texture_asset_count > 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 48,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// 7. Adversarial `proptest!` across all 6 `PersonaBodyPreset`s verifying
        ///    `AnatomicalBodySegmentDeformer` emits finite positions, exact grounding
        ///    (`min_y == 0.0`), standing height accuracy, and zero NaN / unit normals.
        #[test]
        fn prop_segment_deformer_all_presets_grounded_finite_normals(
            arm_abduction_deg in 0.0f32..=85.0,
            foot_x_offset in -0.025f32..=0.025,
            foot_z_heel in -0.045f32..=-0.015,
            foot_z_toe in 0.12f32..=0.21,
            ring_radius_scale in 0.78f32..=1.22,
            normal_yaw in -PI..PI,
            normal_pitch in -1.4f32..=1.4,
            degenerate_normal_mode in 0u8..=3,
        ) {
            let res = check_segment_deformer_all_presets(SegmentDeformerCheckInput {
                arm_abduction_deg,
                foot_x_offset,
                foot_z_heel,
                foot_z_toe,
                ring_radius_scale,
                normal_yaw,
                normal_pitch,
                degenerate_normal_mode,
            });
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
