// SPDX-License-Identifier: GPL-3.0-only
//! Phase 5 Independent Adversarial & Hot-Path Budget Verifier for `foreplay-persona`
//! (`src/persona_suites.rs`).
//!
//! Covers:
//! 1. Hostile DNA Gen 2 v5 binary fuzzing (`DnaReader::parse_header_and_transforms`).
//! 2. Pose- and sign-invariant MHR neutral body identity hashing (`PersonaBodyParams::identity_key`).
//! 3. XPBD garment sewing & draping stability under random stiffness, gravity, and capsule radii.
//! 4. 263 -> 808 PSD RigLogic hero rig zero-alloc evaluation and latency budget verification.
//! 5. End-to-end cross-crate zero-gaps gate across `foreplay-persona`, `foreplay-assets`,
//!    `foreplay-physics`, `foreplay-harness`, and `foreplay-render`.
//!
//! Zero `unsafe` code.

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use foreplay_assets::{PERSONA_PACK_MAGIC, PersonaCookedPack, cook_persona_pack_from_dna};
use foreplay_harness::persona_mcp::PersonaMcpSession;
use foreplay_persona::dna_codec::{DNA_MAGIC, DNA_VERSION_MAJOR, DNA_VERSION_MINOR};
use foreplay_persona::{
    BodyMeasurements, DnaBehaviorData, DnaBlendshapeDrive, DnaBlendshapeVertexDelta,
    DnaDefinitionData, DnaGeometryData, DnaJointDrive, DnaPsdEntry, DnaReader,
    DnaWrinkleCurveMapping, DnaWriter, ExtremityProfile, GarmentDrapeSolver, PatternPanel2D,
    PersonaBodyParams, PersonaJointDelta9, PersonaLodTier, PersonaPsdEntry, PersonaRigOutput,
    PersonaRigSolver, PersonaToolCommand, RAW_EXPRESSION_COUNT, SeamEdge, SkinWgslUniforms,
    TOTAL_PSD_CHANNELS, pack_skin_optics_vertices,
};
use foreplay_physics::persona_cloth::{PersonaBodyCapsule, PersonaClothRig};
use foreplay_render::{
    PersonaDeformUniforms, PersonaGpuFrameDispatch, PersonaHairCardQuadGpu, PersonaHairUniforms,
    PersonaSkinFrameUniforms,
};

#[cfg(not(debug_assertions))]
const HERO_EVAL_MAX_AVG_NS: u64 = 50_000;
#[cfg(debug_assertions)]
const HERO_EVAL_MAX_AVG_NS: u64 = 500_000;

/// Summary report produced by Phase 5 `foreplay-persona` adversarial and budget verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersonaVerificationReport {
    /// Number of hostile DNA fuzz cases executed.
    pub dna_fuzz_cases: usize,
    /// Number of MHR body identity key invariance cases executed.
    pub body_identity_cases: usize,
    /// Number of XPBD cloth draping stability cases executed.
    pub cloth_stability_cases: usize,
    /// Measured average nanoseconds per 263 -> 808 PSD RigLogic evaluation over 1,000 iterations.
    pub hero_eval_avg_ns: u64,
    /// `true` iff every adversarial invariant, zero-alloc check, and latency budget held.
    pub passed: bool,
}

fn check_dna_reader_hostile_bytes(bytes: &[u8]) -> Result<(), String> {
    let mut reader = DnaReader::new(bytes);
    match reader.parse_header_and_transforms() {
        Ok(parsed) => {
            if parsed.rest_positions_m.len() != parsed.joint_count
                || parsed.rest_rotations.len() != parsed.joint_count
                || parsed.parent_indices.len() != parsed.joint_count
            {
                return Err("parsed joint array lengths do not match joint_count".to_string());
            }
            if !parsed.rest_positions_m.iter().all(|v| v.is_finite()) {
                return Err("parsed DNA contained non-finite rest position".to_string());
            }
            if !parsed
                .rest_rotations
                .iter()
                .all(|q| q.is_finite() && q.is_normalized())
            {
                return Err(
                    "parsed DNA contained invalid or unnormalized rest rotation".to_string()
                );
            }
            let jc = parsed.joint_count as i32;
            if parsed.parent_indices.iter().any(|&p| p < -1 || p >= jc) {
                return Err("parsed DNA contained out-of-range parent index".to_string());
            }
            for (idx, layer) in parsed.layers.iter().enumerate() {
                let end = layer.offset.checked_add(layer.byte_len);
                if end.is_none_or(|e| e > bytes.len()) {
                    return Err(format!("parsed DNA layer {idx} exceeds stream bounds"));
                }
            }
            Ok(())
        }
        Err(_) => Ok(()),
    }
}

fn canonical_neg_zero(v: f32) -> f32 {
    if v == 0.0 { -0.0 } else { v }
}

fn canonical_pos_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn with_zero_sign(params: &PersonaBodyParams, negative: bool) -> PersonaBodyParams {
    let map = if negative {
        canonical_neg_zero
    } else {
        canonical_pos_zero
    };
    PersonaBodyParams {
        measurements: BodyMeasurements {
            height_cm: map(params.measurements.height_cm),
            chest_cm: map(params.measurements.chest_cm),
            waist_cm: map(params.measurements.waist_cm),
            hips_cm: map(params.measurements.hips_cm),
            inseam_cm: map(params.measurements.inseam_cm),
            shoulder_width_cm: map(params.measurements.shoulder_width_cm),
            arm_length_cm: map(params.measurements.arm_length_cm),
        },
        extremities: ExtremityProfile {
            hand_scale: map(params.extremities.hand_scale),
            finger_taper: map(params.extremities.finger_taper),
            nail_length: map(params.extremities.nail_length),
            foot_arch: map(params.extremities.foot_arch),
            toe_spread: map(params.extremities.toe_spread),
        },
        shape_weights: params.shape_weights.iter().copied().map(map).collect(),
        shoulder_balance: map(params.shoulder_balance),
        crease_intensity: map(params.crease_intensity),
    }
}

fn check_body_identity_key_invariants(
    params: &PersonaBodyParams,
    raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
) -> Result<(), String> {
    let key_first = params.identity_key();
    let key_second = params.identity_key();
    if key_first != key_second {
        return Err("PersonaBodyParams::identity_key is not deterministic".to_string());
    }

    let pos_params = with_zero_sign(params, false);
    let neg_params = with_zero_sign(params, true);
    if pos_params.identity_key() != neg_params.identity_key() {
        return Err("PersonaBodyParams::identity_key failed +0.0 vs -0.0 invariance".to_string());
    }

    // Explicitly verify sign invariance when every numeric field is +0.0 vs -0.0.
    let all_pos_zero = PersonaBodyParams {
        measurements: BodyMeasurements {
            height_cm: 0.0,
            chest_cm: 0.0,
            waist_cm: 0.0,
            hips_cm: 0.0,
            inseam_cm: 0.0,
            shoulder_width_cm: 0.0,
            arm_length_cm: 0.0,
        },
        extremities: ExtremityProfile {
            hand_scale: 0.0,
            finger_taper: 0.0,
            nail_length: 0.0,
            foot_arch: 0.0,
            toe_spread: 0.0,
        },
        shape_weights: vec![0.0; params.shape_weights.len().max(1)],
        shoulder_balance: 0.0,
        crease_intensity: 0.0,
    };
    let all_neg_zero = with_zero_sign(&all_pos_zero, true);
    if all_pos_zero.identity_key() != all_neg_zero.identity_key() {
        return Err("all-zero PersonaBodyParams failed +0.0 vs -0.0 invariance".to_string());
    }

    // Verify pose evaluation never alters neutral body identity.
    let rig = PersonaRigSolver::default();
    let _pose_output = rig.evaluate(raw_expressions);
    if params.identity_key() != key_first {
        return Err("PersonaBodyParams::identity_key changed across pose evaluation".to_string());
    }

    Ok(())
}

fn build_bodice_garment_solver(stretch_stiffness: f32, bend_stiffness: f32) -> GarmentDrapeSolver {
    let make_panel = |name: &str| PatternPanel2D {
        name: name.to_string(),
        vertices_2d: vec![
            Vec2::new(-0.22, 1.42),
            Vec2::new(0.22, 1.42),
            Vec2::new(0.22, 0.88),
            Vec2::new(-0.22, 0.88),
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        stretch_stiffness,
        bend_stiffness,
    };

    let panels = [make_panel("front_bodice"), make_panel("back_bodice")];
    let seams = [
        SeamEdge {
            panel_a: 0,
            edge_a: [0, 3],
            panel_b: 1,
            edge_b: [0, 3],
        },
        SeamEdge {
            panel_a: 0,
            edge_a: [1, 2],
            panel_b: 1,
            edge_b: [1, 2],
        },
    ];

    let mut solver = GarmentDrapeSolver::from_patterns(&panels, &seams);
    solver.pin_particle(0);
    solver.pin_particle(1);
    solver
}

fn check_garment_drape_stability(
    stretch_stiffness: f32,
    bend_stiffness: f32,
    gravity: Vec3,
    capsule_radius: f32,
    frames: usize,
) -> Result<(), String> {
    let mut solver = build_bodice_garment_solver(stretch_stiffness, bend_stiffness);

    let torso_capsule = (
        Vec3::new(0.0, 0.72, 0.0),
        Vec3::new(0.0, 1.44, 0.0),
        capsule_radius,
    );

    for frame in 0..frames {
        solver.step_xpbd(1.0 / 60.0, 4, &[torso_capsule], gravity);
        for (idx, &p) in solver.particles.iter().enumerate() {
            if !p.is_finite() {
                return Err(format!(
                    "particle {idx} became non-finite at frame {frame}: {p:?}"
                ));
            }
        }
        for (idx, &prev) in solver.prev_particles.iter().enumerate() {
            if !prev.is_finite() {
                return Err(format!(
                    "prev_particle {idx} became non-finite at frame {frame}: {prev:?}"
                ));
            }
        }
    }

    if !solver.seam_gap_rms().is_finite() {
        return Err("seam_gap_rms became non-finite".to_string());
    }

    Ok(())
}

fn build_hero_263_to_808_solver() -> PersonaRigSolver {
    let mut psd_entries = Vec::with_capacity((TOTAL_PSD_CHANNELS - RAW_EXPRESSION_COUNT) * 2);
    for row in RAW_EXPRESSION_COUNT..TOTAL_PSD_CHANNELS {
        let col_a = ((row * 7) % RAW_EXPRESSION_COUNT) as u16;
        let col_b = ((row * 13 + 5) % RAW_EXPRESSION_COUNT) as u16;
        psd_entries.push(PersonaPsdEntry {
            psd_row: row as u16,
            raw_col: col_a,
            weight: 1.0,
        });
        psd_entries.push(PersonaPsdEntry {
            psd_row: row as u16,
            raw_col: col_b,
            weight: 1.05,
        });
    }

    let joint_count = 64usize;
    let drives_per_joint = 4usize;
    let mut joint_control_offsets = Vec::with_capacity(joint_count + 1);
    let mut joint_channels = Vec::with_capacity(joint_count * drives_per_joint);
    let mut joint_values = Vec::with_capacity(joint_count * drives_per_joint);

    for j in 0..joint_count {
        joint_control_offsets.push(joint_channels.len() as u32);
        for d in 0..drives_per_joint {
            // Channels >= RAW_EXPRESSION_COUNT index `psd_values[ch - RAW_EXPRESSION_COUNT]`;
            // corrective PSD rows start at `RAW_EXPRESSION_COUNT` (263..808).
            let psd_row =
                RAW_EXPRESSION_COUNT + ((j * 5 + d) % (TOTAL_PSD_CHANNELS - RAW_EXPRESSION_COUNT));
            let channel = if d % 2 == 0 {
                (j * 3 + d) % RAW_EXPRESSION_COUNT
            } else {
                RAW_EXPRESSION_COUNT + psd_row
            };
            joint_channels.push(channel as u16);
            joint_values.push(PersonaJointDelta9 {
                tx: 0.002 * ((d + 1) as f32),
                ty: -0.0015 * ((j % 5) as f32),
                tz: 0.001,
                rx: 2.5,
                ry: -1.5,
                rz: 0.75,
                sx: 0.0,
                sy: 0.0,
                sz: 0.0,
            });
        }
    }
    joint_control_offsets.push(joint_channels.len() as u32);

    let blendshape_count = 52usize;
    let drives_per_bs = 2usize;
    let mut bs_offsets = Vec::with_capacity(blendshape_count + 1);
    let mut bs_channels = Vec::with_capacity(blendshape_count * drives_per_bs);
    let mut bs_weights = Vec::with_capacity(blendshape_count * drives_per_bs);

    for b in 0..blendshape_count {
        bs_offsets.push(bs_channels.len() as u32);
        bs_channels.push(((b * 4) % RAW_EXPRESSION_COUNT) as u16);
        bs_weights.push(0.85);
        bs_channels.push(
            (RAW_EXPRESSION_COUNT
                + RAW_EXPRESSION_COUNT
                + ((b * 9) % (TOTAL_PSD_CHANNELS - RAW_EXPRESSION_COUNT))) as u16,
        );
        bs_weights.push(0.5);
    }
    bs_offsets.push(bs_channels.len() as u32);

    PersonaRigSolver {
        psd_entries,
        joint_control_offsets,
        joint_channels,
        joint_values,
        bs_offsets,
        bs_channels,
        bs_weights,
        blendshape_count,
        rest_positions_m: vec![Vec3::new(0.0, 1.6, 0.0); joint_count],
        rest_rotations: vec![Quat::IDENTITY; joint_count],
    }
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

/// Benchmarks 1,000 evaluations of a 263 -> 808 PSD [`PersonaRigSolver`], verifies
/// deterministic zero-allocation execution and Phase 5 adversarial invariants, and
/// asserts that the average evaluation latency stays within release/debug-safe bounds.
pub fn verify_persona_100_hero_eval_budget() -> PersonaVerificationReport {
    let mut rng = 0x5045_5253_4f4e_4135_u64;

    // 1. Deterministic hostile DNA checks (including valid-magic mutated streams).
    let dna_fuzz_cases = 64usize;
    let mut dna_ok = true;
    for case in 0..dna_fuzz_cases {
        let mut bytes = match case {
            0 => Vec::new(),
            1 => b"DNA".to_vec(),
            2 => {
                let mut v = Vec::from(DNA_MAGIC);
                v.extend_from_slice(&DNA_VERSION_MAJOR.to_be_bytes());
                v.extend_from_slice(&DNA_VERSION_MINOR.to_be_bytes());
                v.extend_from_slice(&u32::MAX.to_be_bytes());
                v
            }
            3 => DnaReader::build_synthetic_test_dna(
                &[Vec3::new(0.0, 150.0, 0.0)],
                &[Vec3::new(10.0, -20.0, 5.0)],
                &[-1],
            ),
            _ => {
                let len = (lcg_next(&mut rng) % 1024) as usize;
                let mut v = Vec::with_capacity(len + 8);
                if case % 2 == 0 {
                    v.extend_from_slice(&DNA_MAGIC);
                    v.extend_from_slice(&DNA_VERSION_MAJOR.to_be_bytes());
                    v.extend_from_slice(&DNA_VERSION_MINOR.to_be_bytes());
                }
                for _ in 0..len {
                    v.push((lcg_next(&mut rng) >> 24) as u8);
                }
                v
            }
        };
        if case > 3 && case % 7 == 0 && bytes.len() > 16 {
            let idx = (lcg_next(&mut rng) as usize) % bytes.len();
            bytes[idx] ^= 0xff;
        }
        if check_dna_reader_hostile_bytes(&bytes).is_err() {
            dna_ok = false;
        }
    }

    // 2. Deterministic body identity pose- and sign-invariance checks.
    let body_identity_cases = 64usize;
    let mut body_ok = true;
    for case in 0..body_identity_cases {
        let frac = (case as f32) * 0.03125;
        let params = PersonaBodyParams {
            measurements: BodyMeasurements {
                height_cm: 165.0 + frac * 20.0,
                chest_cm: 88.0 + frac * 12.0,
                waist_cm: 72.0 + frac * 14.0,
                hips_cm: 90.0 + frac * 10.0,
                inseam_cm: 76.0 + frac * 8.0,
                shoulder_width_cm: 40.0 + frac * 6.0,
                arm_length_cm: 58.0 + frac * 5.0,
            },
            extremities: ExtremityProfile {
                hand_scale: 0.9 + frac * 0.2,
                finger_taper: if case % 3 == 0 { 0.0 } else { -0.5 + frac },
                nail_length: frac.fract(),
                foot_arch: 0.5,
                toe_spread: if case % 2 == 0 { 0.0 } else { 0.25 },
            },
            shape_weights: vec![0.0, frac - 0.5, -0.0, 0.25],
            shoulder_balance: if case % 4 == 0 { 0.0 } else { -0.3 },
            crease_intensity: 0.5,
        };
        let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
        raw[case % RAW_EXPRESSION_COUNT] = 0.75;
        if check_body_identity_key_invariants(&params, &raw).is_err() {
            body_ok = false;
        }
    }

    // 3. Deterministic XPBD garment stability checks.
    let cloth_stability_cases = 32usize;
    let mut cloth_ok = true;
    for case in 0..cloth_stability_cases {
        let t = (case as f32) / (cloth_stability_cases as f32);
        let gravity = Vec3::new((t - 0.5) * 4.0, -9.81 * (0.2 + t * 2.0), 0.0);
        let radius = 0.05 + t * 0.35;
        if check_garment_drape_stability(t, 1.0 - t, gravity, radius, 12).is_err() {
            cloth_ok = false;
        }
    }

    // 4. 1,000 zero-alloc hero 263 -> 808 PSD RigLogic evaluations.
    let solver = build_hero_263_to_808_solver();
    let mut output = PersonaRigOutput::preallocated_for(&solver);
    let psd_ptr = output.psd_values.as_ptr();
    let psd_cap = output.psd_values.capacity();
    let joint_ptr = output.joint_deltas.as_ptr();
    let joint_cap = output.joint_deltas.capacity();
    let bs_ptr = output.blendshape_weights.as_ptr();
    let bs_cap = output.blendshape_weights.capacity();

    let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
    for (idx, slot) in raw.iter_mut().enumerate() {
        *slot = ((idx * 37) % 100) as f32 / 100.0;
    }

    // Warm up before timing.
    for _ in 0..32 {
        solver.evaluate_into(black_box(&raw), &mut output);
    }
    let baseline_output = output.clone();

    let mut deterministic_ok = true;
    let mut finite_ok = true;
    let iterations = 1_000usize;
    let start = Instant::now();
    for _ in 0..iterations {
        solver.evaluate_into(black_box(&raw), &mut output);
        if black_box(output.psd_values[0]).is_nan() {
            finite_ok = false;
        }
    }
    let elapsed = start.elapsed();

    if output != baseline_output {
        deterministic_ok = false;
    }
    if !output.psd_values.iter().any(|&v| v > 0.0)
        || !output.blendshape_weights.iter().any(|&v| v > 0.0)
    {
        finite_ok = false;
    }
    if !output
        .psd_values
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        || !output
            .blendshape_weights
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        finite_ok = false;
    }

    let zero_alloc_ok = output.psd_values.as_ptr() == psd_ptr
        && output.psd_values.capacity() == psd_cap
        && output.joint_deltas.as_ptr() == joint_ptr
        && output.joint_deltas.capacity() == joint_cap
        && output.blendshape_weights.as_ptr() == bs_ptr
        && output.blendshape_weights.capacity() == bs_cap;

    let hero_eval_avg_ns = (elapsed.as_nanos() / (iterations as u128)) as u64;
    let budget_ok = hero_eval_avg_ns < HERO_EVAL_MAX_AVG_NS;
    let passed = dna_ok
        && body_ok
        && cloth_ok
        && deterministic_ok
        && finite_ok
        && zero_alloc_ok
        && budget_ok;

    assert!(dna_ok, "DNA hostile fuzz check failed");
    assert!(body_ok, "Body identity invariance check failed");
    assert!(cloth_ok, "Garment XPBD stability check failed");
    assert!(
        deterministic_ok,
        "Hero rig evaluation was not deterministic"
    );
    assert!(
        finite_ok,
        "Hero rig output contained non-finite or out-of-range values"
    );
    assert!(
        zero_alloc_ok,
        "Hero rig evaluation reallocated output buffers"
    );
    assert!(
        budget_ok,
        "Hero 263->808 PSD evaluation avg {hero_eval_avg_ns} ns exceeded budget {HERO_EVAL_MAX_AVG_NS} ns"
    );

    PersonaVerificationReport {
        dna_fuzz_cases,
        body_identity_cases,
        cloth_stability_cases,
        hero_eval_avg_ns,
        passed,
    }
}

/// Summary report produced by [`verify_persona_end_to_end_pipeline`], spanning
/// DNA synthesis, clean-room asset cooking, XPBD cloth simulation, MCP undo/redo
/// editing, GPU frame dispatch staging, and the Phase 5 hero rig budget gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersonaEndToEndReport {
    /// Byte length of the synthesized full-layer DNA Gen 2 v5 stream.
    pub dna_bytes: usize,
    /// Byte length of the serialized `FPPERS01` cooked bundle.
    pub cooked_pack_bytes: usize,
    /// Deterministic 64-bit identity hash of the cooked Persona bundle.
    pub pack_identity_hash: u64,
    /// Number of cloth particles simulated by [`PersonaClothRig`].
    pub cloth_particles: usize,
    /// Number of quantized cloth frames captured in the bake cache.
    pub baked_cloth_frames: usize,
    /// Total [`PersonaToolCommand`] executions (including redo replay).
    pub mcp_commands_executed: usize,
    /// Number of packed `u32` skin-optics words staged for WGSL upload.
    pub gpu_packed_skin_words: usize,
    /// Number of hair card quads staged in [`PersonaGpuFrameDispatch`].
    pub gpu_hair_card_count: u32,
    /// Phase 5 adversarial & 263 -> 808 hero rig latency budget report.
    pub budget_report: PersonaVerificationReport,
    /// `true` iff every cross-crate invariant, provenance check, and budget passed.
    pub passed: bool,
}

fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn synthesize_full_layer_dna() -> (DnaDefinitionData, DnaBehaviorData, DnaGeometryData, Vec<u8>) {
    let def = DnaDefinitionData {
        joint_names: vec!["root".into(), "jaw".into(), "lip_l".into()],
        mesh_names: vec!["fernbank_head_lod0".into(), "fernbank_teeth_lod0".into()],
        parent_indices: vec![-1, 0, 0],
        rest_positions_m: vec![
            Vec3::new(0.0, 1.65, 0.0),
            Vec3::new(0.0, -0.05, 0.04),
            Vec3::new(0.03, -0.03, 0.07),
        ],
        rest_rotations: vec![
            Quat::IDENTITY,
            Quat::from_euler(EulerRot::ZYX, 0.05, -0.04, 0.08).normalize(),
            Quat::from_euler(EulerRot::ZYX, -0.06, 0.03, 0.02).normalize(),
        ],
    };
    let behv = DnaBehaviorData {
        psd_entries: vec![
            DnaPsdEntry {
                psd_row: 0,
                raw_col: 17,
                weight: 1.0,
            },
            DnaPsdEntry {
                psd_row: 0,
                raw_col: 23,
                weight: 1.5,
            },
        ],
        joint_drives: vec![
            DnaJointDrive {
                joint_index: 1,
                control_channel: 17,
                translation_m: [0.0, -0.02, 0.004],
                rotation_deg: [12.0, 0.0, 0.0],
                scale: [0.0, 0.0, 0.0],
            },
            DnaJointDrive {
                joint_index: 2,
                control_channel: RAW_EXPRESSION_COUNT as u16,
                translation_m: [0.01, 0.004, 0.0],
                rotation_deg: [0.0, 0.0, 5.0],
                scale: [0.0, 0.0, 0.0],
            },
        ],
        blendshape_count: 2,
        blendshape_drives: vec![
            DnaBlendshapeDrive {
                blendshape_index: 0,
                control_channel: 17,
                weight: 0.75,
            },
            DnaBlendshapeDrive {
                blendshape_index: 1,
                control_channel: RAW_EXPRESSION_COUNT as u16,
                weight: 0.9,
            },
        ],
        wrinkle_mappings: vec![DnaWrinkleCurveMapping {
            curve_name: "forehead_furrow".into(),
            wrinkle_map_index: 0,
            control_channel: 43,
            from_value: 0.0,
            to_value: 1.0,
            slope: 1.0,
            cut: 0.0,
        }],
    };
    let geom = DnaGeometryData {
        mesh_vertex_counts: vec![1_250, 320],
        blendshape_deltas: vec![
            DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 0,
                vertex_index: 100,
                delta_m: Vec3::new(0.002, -0.004, 0.001),
            },
            DnaBlendshapeVertexDelta {
                mesh_index: 1,
                blendshape_index: 1,
                vertex_index: 24,
                delta_m: Vec3::new(0.0, -0.003, 0.0015),
            },
        ],
    };

    let dna_bytes = DnaWriter::write_synthetic_full_dna(&def, &behv, &geom);
    assert!(dna_bytes.starts_with(&DNA_MAGIC));
    let mut reader = DnaReader::new(&dna_bytes);
    let (parsed_dna, decoded_def, decoded_behv, decoded_geom) = reader
        .parse_full_layers()
        .expect("synthesized full-layer DNA must parse cleanly");
    assert_eq!(parsed_dna.joint_count, def.joint_names.len());
    assert_eq!(decoded_def.joint_names, def.joint_names);
    assert_eq!(decoded_behv.psd_entries, behv.psd_entries);
    assert_eq!(decoded_geom.mesh_vertex_counts, geom.mesh_vertex_counts);

    (def, behv, geom, dna_bytes)
}

fn cook_and_verify_persona_pack(
    def: &DnaDefinitionData,
    geom: &DnaGeometryData,
    dna_bytes: &[u8],
) -> PersonaCookedPack {
    let pack = cook_persona_pack_from_dna("fernbank_resident_2855", dna_bytes)
        .expect("clean-room DNA cooking must succeed");
    pack.verify_zero_ue_eula_provenance()
        .expect("cooked pack must satisfy zero-UE-EULA provenance gate");
    assert!(pack.provenance.clean_room_verified);
    assert!(pack.provenance.zero_ue_eula);
    assert_eq!(pack.provenance.mhr_basis_license, "Apache-2.0");
    assert!(pack.source_license.contains("MPL-2.0"));
    assert!(pack.source_license.contains("Apache-2.0"));
    assert_eq!(
        pack.provenance.replaced_body_ids,
        vec!["2855", "2856", "2857", "2858"]
    );
    assert_eq!(pack.provenance.joint_names, def.joint_names);
    assert_eq!(pack.provenance.mesh_names, def.mesh_names);
    assert_eq!(pack.provenance.mesh_vertex_counts, geom.mesh_vertex_counts);
    assert_eq!(
        pack.provenance.blendshape_delta_count,
        geom.blendshape_deltas.len()
    );
    assert_ne!(pack.identity_hash, 0);

    // Verify proprietary/UE-EULA sources are rejected.
    assert!(cook_persona_pack_from_dna("SKM_Manny", dna_bytes).is_err());
    assert!(cook_persona_pack_from_dna("hero_UE-EULA.uasset", dna_bytes).is_err());

    let serialized_json = serde_json::to_string(&pack)
        .expect("PersonaCookedPack must serialize to JSON")
        .to_ascii_lowercase();
    for forbidden in [
        "skm_manny",
        "skm_quinn",
        "mi_manny",
        "mi_quinn",
        "sk_mannequin",
        ".uasset",
        ".uexp",
        ".umap",
        "ue-eula",
        "hyper-gamedev-suite",
    ] {
        assert!(
            !serialized_json.contains(forbidden),
            "cooked Persona pack leaked forbidden token '{forbidden}'"
        );
    }

    let initial_pack_bytes = pack.to_bytes();
    assert!(initial_pack_bytes.starts_with(PERSONA_PACK_MAGIC));
    let decoded_initial_pack = PersonaCookedPack::from_bytes(&initial_pack_bytes)
        .expect("initial FPPERS01 pack must decode cleanly");
    assert_eq!(decoded_initial_pack, pack);

    pack
}

fn step_and_verify_cloth_rig() -> PersonaClothRig {
    let cloth_solver = build_bodice_garment_solver(0.92, 0.45);
    let torso_capsule =
        PersonaBodyCapsule::new(Vec3::new(0.0, 0.72, 0.0), Vec3::new(0.0, 1.44, 0.0), 0.16);
    let mut cloth_rig = PersonaClothRig::new(cloth_solver, vec![torso_capsule], None);
    let cloth_base_positions = cloth_rig.solver.particles.clone();
    let initial_seam_rms = cloth_rig.solver.seam_gap_rms();
    let gravity = Vec3::new(0.0, -9.81, 0.0);

    for frame in 0..24_usize {
        cloth_rig.step_fixed(1.0 / 60.0, 4, gravity);
        if frame == 11 || frame == 23 {
            let _baked_idx = cloth_rig.bake_current_frame(&cloth_base_positions);
        }
    }

    for (idx, &pos) in cloth_rig.solver.particles.iter().enumerate() {
        assert!(pos.is_finite(), "cloth particle {idx} became non-finite");
        if idx >= 2 {
            let dist = point_to_segment_distance(pos, torso_capsule.a, torso_capsule.b);
            assert!(
                dist >= torso_capsule.radius - 1e-4,
                "free cloth particle {idx} penetrated torso capsule: dist={dist} < radius={}",
                torso_capsule.radius
            );
        }
    }
    let final_seam_rms = cloth_rig.solver.seam_gap_rms();
    assert!(final_seam_rms.is_finite());
    assert!(
        final_seam_rms < initial_seam_rms,
        "XPBD seam sewing should reduce seam gap RMS: initial={initial_seam_rms}, final={final_seam_rms}"
    );

    let cloth_cache = cloth_rig
        .bake_cache
        .as_ref()
        .expect("PersonaClothRig::bake_current_frame must initialize bake_cache");
    assert_eq!(cloth_cache.frames.len(), 2);
    let mut decoded_cloth = vec![Vec3::ZERO; cloth_base_positions.len()];
    cloth_cache.sample_frame(1, &mut decoded_cloth);
    for (sim, dec) in cloth_rig.solver.particles.iter().zip(decoded_cloth.iter()) {
        assert!(
            sim.distance(*dec) < 1e-3,
            "baked cloth particle drifted beyond i16 quantization tolerance: sim={sim:?}, dec={dec:?}"
        );
    }

    cloth_rig
}

fn exercise_persona_mcp_session(pack: &PersonaCookedPack) -> (PersonaMcpSession, usize) {
    let mut session = PersonaMcpSession::new(&pack.archetype_name);
    session.archetype.body = pack.body_params.clone();
    session.archetype.skin = pack.skin_complexion;
    session.archetype.identity_hash = session.archetype.body.identity_key();

    let base_height = session.archetype.body.measurements.height_cm;
    let base_hash = session.archetype.identity_hash;
    let base_melanin = session.archetype.skin.melanin;

    let mut mcp_commands_executed = 0usize;
    let edit_commands = [
        PersonaToolCommand::SetBodyMeasurement {
            height_cm: 181.0,
            waist_cm: 75.0,
        },
        PersonaToolCommand::SetComplexion {
            melanin: 0.58,
            flush: 0.41,
        },
        PersonaToolCommand::SetExpressionChannel {
            index: 17,
            value: 0.65,
        },
        PersonaToolCommand::SetExpressionChannel {
            index: 23,
            value: 0.80,
        },
    ];
    for cmd in edit_commands {
        session
            .execute(cmd)
            .expect("valid PersonaToolCommand must succeed");
        mcp_commands_executed += 1;
    }
    assert_eq!(session.undo_depth(), 4);
    assert!(!session.can_redo());
    assert_ne!(session.archetype.identity_hash, base_hash);

    // Undo all 4 edits back to baseline and verify exact snapshot restoration.
    for _ in 0..4 {
        assert!(session.undo(), "expected undo step to succeed");
    }
    assert!(!session.undo(), "undo stack should now be empty");
    assert_eq!(session.redo_depth(), 4);
    assert_eq!(session.archetype.body.measurements.height_cm, base_height);
    assert_eq!(session.archetype.identity_hash, base_hash);
    assert_eq!(session.archetype.skin.melanin, base_melanin);
    assert_eq!(session.expression.raw_expressions[17], 0.0);
    assert_eq!(session.expression.raw_expressions[23], 0.0);

    // Redo all 4 edits back to target state.
    for _ in 0..4 {
        assert!(session.redo(), "expected redo step to succeed");
        mcp_commands_executed += 1;
    }
    assert!(!session.can_redo());
    assert_eq!(session.archetype.body.measurements.height_cm, 181.0);
    assert_eq!(session.archetype.body.measurements.waist_cm, 75.0);
    assert!((session.archetype.skin.melanin - 0.58).abs() < 1e-6);
    assert!((session.archetype.skin.hemoglobin_flush - 0.41).abs() < 1e-6);
    assert!((session.expression.raw_expressions[17] - 0.65).abs() < 1e-6);
    assert!((session.expression.raw_expressions[23] - 0.80).abs() < 1e-6);

    session
        .execute(PersonaToolCommand::BakeHairCards {
            atlas_cols: 4,
            atlas_rows: 2,
        })
        .expect("BakeHairCards command must succeed");
    mcp_commands_executed += 1;
    assert_eq!(session.hair_atlas.atlas_cols, 4);
    assert_eq!(session.hair_atlas.atlas_rows, 2);
    assert!(!session.hair_atlas.quads.is_empty());

    // Invalid command must fail cleanly without mutating undo/redo depth.
    assert!(
        session
            .execute(PersonaToolCommand::SetExpressionChannel {
                index: RAW_EXPRESSION_COUNT,
                value: 0.5,
            })
            .is_err()
    );
    assert_eq!(session.undo_depth(), 5);
    assert_eq!(session.redo_depth(), 0);

    let inspect = session.inspect_json();
    assert_eq!(inspect["archetype"]["name"], "fernbank_resident_2855");
    assert_eq!(inspect["archetype"]["body"]["height_cm"], 181.0);
    assert_eq!(inspect["hair_atlas"]["atlas_cols"], 4);
    assert_eq!(inspect["hair_atlas"]["atlas_rows"], 2);
    assert_eq!(
        inspect["expression"]["active_channels"]
            .as_array()
            .expect("active_channels must be an array")
            .len(),
        2
    );

    (session, mcp_commands_executed)
}

fn verify_gpu_frame_dispatch(session: &PersonaMcpSession) -> PersonaGpuFrameDispatch {
    let skin_verts = pack_skin_optics_vertices(
        &[0.2, 0.55, 0.85, 0.4, 0.95],
        &[0.9, 0.65, 0.35, 0.75, 0.25],
    );
    let dispatch = PersonaGpuFrameDispatch::from_persona(
        &session.archetype.skin,
        PersonaLodTier::NearLod1,
        &skin_verts,
        &session.hair_atlas.quads,
    );

    assert!((dispatch.uniforms.pigment_scatter[0] - 0.58).abs() < 1e-6);
    assert!((dispatch.uniforms.pigment_scatter[1] - 0.41).abs() < 1e-6);
    assert_eq!(dispatch.vertex_count, skin_verts.len() as u32);
    assert_eq!(
        dispatch.packed_skin_optics.len(),
        skin_verts.len().div_ceil(2)
    );
    assert_eq!(
        PersonaGpuFrameDispatch::unpack_skin_optics_u32(
            &dispatch.packed_skin_optics,
            dispatch.vertex_count as usize,
        ),
        skin_verts
    );
    assert_eq!(
        dispatch.hair_card_count,
        session.hair_atlas.quads.len() as u32
    );

    let gpu_quads = PersonaGpuFrameDispatch::pack_hair_card_quads(&session.hair_atlas.quads);
    assert_eq!(gpu_quads.len(), session.hair_atlas.quads.len());
    assert!(gpu_quads.iter().all(|q| q.lock_id == 1));
    assert_eq!(
        PersonaGpuFrameDispatch::deform_workgroups(dispatch.vertex_count),
        1
    );
    assert_eq!(PersonaGpuFrameDispatch::deform_workgroups(1_250), 20);

    let hero_budget = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::HeroLod0);
    let near_budget = dispatch.lod_budget;
    let crowd_budget = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::CrowdLod2);
    let impostor_budget = PersonaGpuFrameDispatch::build_lod_budget(PersonaLodTier::ImpostorLod3);
    assert!(hero_budget.max_triangles > near_budget.max_triangles);
    assert!(near_budget.max_triangles > crowd_budget.max_triangles);
    assert!(crowd_budget.max_triangles > impostor_budget.max_triangles);
    assert!(near_budget.use_hair_cards);

    let wgsl_sources = PersonaGpuFrameDispatch::wgsl_sources();
    assert!(wgsl_sources[0].contains("fn cs_persona_deform"));
    assert!(wgsl_sources[1].contains("fn fs_persona_skin"));
    assert!(wgsl_sources[2].contains("fn fs_persona_hair_card"));
    assert_eq!(std::mem::size_of::<PersonaDeformUniforms>() % 16, 0);
    assert_eq!(std::mem::size_of::<PersonaSkinFrameUniforms>() % 16, 0);
    assert_eq!(std::mem::size_of::<SkinWgslUniforms>(), 128);
    assert_eq!(std::mem::size_of::<PersonaHairUniforms>() % 16, 0);
    assert_eq!(std::mem::size_of::<PersonaHairCardQuadGpu>() % 16, 0);

    dispatch
}

/// Runs the end-to-end cross-crate `Persona` integration and zero-gaps gate:
///
/// 1. Synthesizes a full-layer `.dna` stream via [`DnaWriter::write_synthetic_full_dna`] (`foreplay-persona`).
/// 2. Cooks [`PersonaCookedPack`] via [`cook_persona_pack_from_dna`] (`foreplay-assets`) and
///    verifies zero UE EULA provenance, EULA rejection, and `FPPERS01` round-trip serialization.
/// 3. Steps [`PersonaClothRig`] (`foreplay-physics`) with XPBD sewing, capsule collision, and
///    quantized `i16` frame baking.
/// 4. Executes [`PersonaMcpSession`] commands & undo/redo snapshots (`foreplay-harness`) and
///    evaluates the cooked RigLogic solver against the edited expressions.
/// 5. Builds [`PersonaGpuFrameDispatch`] (`foreplay-render`) with 2B/vertex skin optics,
///    hair card quads, LOD monotonicity, and WGSL entrypoint/alignment checks.
/// 6. Runs [`verify_persona_100_hero_eval_budget`].
pub fn verify_persona_end_to_end_pipeline() -> PersonaEndToEndReport {
    let (def, _behv, geom, dna_bytes) = synthesize_full_layer_dna();
    let mut pack = cook_and_verify_persona_pack(&def, &geom, &dna_bytes);

    let cloth_rig = step_and_verify_cloth_rig();
    let cloth_particles = cloth_rig.solver.particles.len();
    let cloth_cache = cloth_rig
        .bake_cache
        .as_ref()
        .expect("step_and_verify_cloth_rig guarantees bake_cache is populated");
    let baked_cloth_frames = cloth_cache.frames.len();
    pack.garment_cache = cloth_cache.clone();

    let (session, mcp_commands_executed) = exercise_persona_mcp_session(&pack);

    // Evaluate cooked RigLogic solver against MCP-edited expressions and verify FPPERS01 update.
    let rig_output = pack
        .rig_solver
        .evaluate(&session.expression.raw_expressions);
    assert!((rig_output.psd_values[0] - 0.78).abs() < 1e-5);
    assert!((rig_output.blendshape_weights[0] - 0.4875).abs() < 1e-5);
    assert!((rig_output.blendshape_weights[1] - 0.702).abs() < 1e-5);
    let (fitted_positions, fitted_rotations) =
        pack.rig_solver.fitted_bind(&rig_output.joint_deltas);
    assert_eq!(fitted_positions.len(), def.joint_names.len());
    assert!(fitted_positions.iter().all(|p| p.is_finite()));
    assert!(
        fitted_rotations
            .iter()
            .all(|q| q.is_finite() && q.is_normalized())
    );

    pack.body_params = session.archetype.body.clone();
    pack.skin_complexion = session.archetype.skin;
    pack.hair_atlas = session.hair_atlas.clone();
    let final_pack_bytes = pack.to_bytes();
    let decoded_final_pack = PersonaCookedPack::from_bytes(&final_pack_bytes)
        .expect("populated FPPERS01 pack must round-trip cleanly");
    assert_eq!(decoded_final_pack, pack);

    let dispatch = verify_gpu_frame_dispatch(&session);

    let budget_report = verify_persona_100_hero_eval_budget();
    assert!(budget_report.passed);

    PersonaEndToEndReport {
        dna_bytes: dna_bytes.len(),
        cooked_pack_bytes: final_pack_bytes.len(),
        pack_identity_hash: pack.identity_hash,
        cloth_particles,
        baked_cloth_frames,
        mcp_commands_executed,
        gpu_packed_skin_words: dispatch.packed_skin_optics.len(),
        gpu_hair_card_count: dispatch.hair_card_count,
        budget_report,
        passed: budget_report.passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn hero_eval_budget_report_passes() {
        let report = verify_persona_100_hero_eval_budget();
        assert!(report.passed);
        assert_eq!(report.dna_fuzz_cases, 64);
        assert_eq!(report.body_identity_cases, 64);
        assert_eq!(report.cloth_stability_cases, 32);
    }

    #[test]
    fn end_to_end_persona_pipeline_passes_all_crates() {
        let report = verify_persona_end_to_end_pipeline();
        assert!(report.passed);
        assert!(report.budget_report.passed);
        assert!(report.dna_bytes > 0);
        assert!(report.cooked_pack_bytes > PERSONA_PACK_MAGIC.len());
        assert_ne!(report.pack_identity_hash, 0);
        assert_eq!(report.cloth_particles, 8);
        assert_eq!(report.baked_cloth_frames, 2);
        assert_eq!(report.mcp_commands_executed, 9);
        assert_eq!(report.gpu_packed_skin_words, 3);
        assert!(report.gpu_hair_card_count > 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_dna_reader_never_panics_on_hostile_bytes(
            bytes in prop::collection::vec(any::<u8>(), 0..4096),
        ) {
            prop_assert_eq!(check_dna_reader_hostile_bytes(&bytes), Ok(()));
        }

        #[test]
        fn prop_body_identity_key_is_pose_and_sign_invariant(
            height_cm in -200.0_f32..=300.0_f32,
            chest_cm in -200.0_f32..=250.0_f32,
            waist_cm in -200.0_f32..=250.0_f32,
            hips_cm in -200.0_f32..=250.0_f32,
            inseam_cm in -150.0_f32..=200.0_f32,
            shoulder_width_cm in -100.0_f32..=150.0_f32,
            arm_length_cm in -100.0_f32..=150.0_f32,
            hand_scale in -2.0_f32..=3.0_f32,
            finger_taper in -2.0_f32..=2.0_f32,
            nail_length in -1.0_f32..=2.0_f32,
            foot_arch in -1.0_f32..=2.0_f32,
            toe_spread in -2.0_f32..=2.0_f32,
            shoulder_balance in -2.0_f32..=2.0_f32,
            crease_intensity in -1.0_f32..=2.0_f32,
            shape_weights in prop::collection::vec(-5.0_f32..=5.0_f32, 0..24),
            pose_channel in 0_usize..RAW_EXPRESSION_COUNT,
            pose_value in -1.0_f32..=2.0_f32,
        ) {
            let params = PersonaBodyParams {
                measurements: BodyMeasurements {
                    height_cm,
                    chest_cm,
                    waist_cm,
                    hips_cm,
                    inseam_cm,
                    shoulder_width_cm,
                    arm_length_cm,
                },
                extremities: ExtremityProfile {
                    hand_scale,
                    finger_taper,
                    nail_length,
                    foot_arch,
                    toe_spread,
                },
                shape_weights,
                shoulder_balance,
                crease_intensity,
            };
            let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
            raw[pose_channel] = pose_value;
            prop_assert_eq!(check_body_identity_key_invariants(&params, &raw), Ok(()));
        }

        #[test]
        fn prop_garment_drape_remains_finite_under_gravity(
            stretch_stiffness in -0.5_f32..=1.5_f32,
            bend_stiffness in -0.5_f32..=1.5_f32,
            gx in -25.0_f32..=25.0_f32,
            gy in -50.0_f32..=25.0_f32,
            gz in -25.0_f32..=25.0_f32,
            capsule_radius in 0.0_f32..=2.0_f32,
            frames in 1_usize..=20_usize,
        ) {
            prop_assert_eq!(
                check_garment_drape_stability(
                    stretch_stiffness,
                    bend_stiffness,
                    Vec3::new(gx, gy, gz),
                    capsule_radius,
                    frames,
                ),
                Ok(())
            );
        }
    }
}
