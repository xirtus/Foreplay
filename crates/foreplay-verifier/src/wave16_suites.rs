//! Track 16E (Wave 16): Adversarial Verifier Proptest & Fuzz Suites (`src/wave16_suites.rs`).
//!
//! 7 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 105 -> 112 suites):
//! 1. `prop_metahuman_riglogic_psd_bounds_and_viseme_coarticulation` (`foreplay-core::metahuman_contextual`)
//! 2. `prop_contextual_warp_hermite_sync_and_nleg_support_stability` (`foreplay-core::metahuman_contextual`)
//! 3. `prop_chaos_strain_destruction_mass_conservation` (`foreplay-physics::destruction_cloth_crush`)
//! 4. `prop_coachwork_crush_yield_gate_and_monotonic_plastic_dent` (`foreplay-physics::destruction_cloth_crush`)
//! 5. `prop_xpbd_lra_geodesic_tether_and_pendulum_web_energy` (`foreplay-physics::destruction_cloth_crush`)
//! 6. `prop_storm_drainage_non_negative_film_and_metasound_modal_decay` (`foreplay-physics` + `foreplay-audio`)
//! 7. `prop_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip` (`foreplay-net::iris_quantized`)

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_math::{Quat, Vec3};
use foreplay_audio::physical_metasound::{
    MetaSoundTriggerScheduler, ModalResonatorBank, SurfaceMaterialModalPreset, WaveguideStringVoice,
};
use foreplay_core::metahuman_contextual::{
    ActivationKind, CoarticulationConfig, ContextualAnimScene, ContextualSelectionCriterion,
    ContextualTransform, ContextualWarpTrack, EmotionValence, FACS_CHANNEL_COUNT, FacialPoseOutput,
    FlatGround, GaitSchedule, MultiLegLocomotor, NeuralMorphDeformer, PhonemeToken,
    PhonemeVisemeCoarticulator, RigLogicDnaRig, RigPreset, SlopedGround, TimedPhoneme,
};
use foreplay_net::iris_quantized::{
    BitPackReader, BitPackWriter, IrisSpatialPrioritizer, PrioritizedEntityCandidate,
    QuantizedVec3Bounds, ReplicatedTransformState, ReplicationCameraView, decode_delta_packet,
    encode_delta_packet, pack_quat_smallest_three_48, pack_quat_smallest_three_48_with_flag,
    unpack_quat_smallest_three_48, unpack_quat_smallest_three_48_with_flag,
};
use foreplay_physics::destruction_cloth_crush::{
    CapeGridConfig, CoachworkCrushRig, CrushZone, FractureChunkNode, HydroplaneConfig,
    PendulumWebTether, StormDrainageGrid, StrainBond, StrainDestructionGraph, WebTetherConfig,
    WebTetherInput, XpbdClothMesh,
};

use crate::VerificationReceipt;

fn axis_from_seed(seed: u32) -> Vec3 {
    let x = ((seed & 0xFF) as f32) / 127.5 - 1.0;
    let y = (((seed >> 8) & 0xFF) as f32) / 127.5 - 1.0;
    let z = (((seed >> 16) & 0xFF) as f32) / 127.5 - 1.0;
    Vec3::new(x, y, z).normalize_or(Vec3::Y)
}

fn quat_equiv_close(a: Quat, b: Quat, eps: f32) -> bool {
    let an = a.normalize();
    let bn = b.normalize();
    let d1 = (an - bn).length();
    let d2 = (an + bn).length();
    d1.min(d2) <= eps
}

fn quat_geodesic_error_rad(a: [f32; 4], b: [f32; 4]) -> f64 {
    let norm = |q: [f32; 4]| -> [f64; 4] {
        let q64 = [
            f64::from(q[0]),
            f64::from(q[1]),
            f64::from(q[2]),
            f64::from(q[3]),
        ];
        let len = (q64[0] * q64[0] + q64[1] * q64[1] + q64[2] * q64[2] + q64[3] * q64[3]).sqrt();
        [q64[0] / len, q64[1] / len, q64[2] / len, q64[3] / len]
    };
    let na = norm(a);
    let nb = norm(b);
    let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3])
        .abs()
        .clamp(0.0, 1.0);
    2.0 * dot.acos()
}

fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

// ============================================================================
// Suite 106 (Wave 16.1): RigLogic PSD Bounds, Coarticulation & NeuralMorph
// ============================================================================

const ALL_PHONEMES: [PhonemeToken; 15] = [
    PhonemeToken::Sil,
    PhonemeToken::PP,
    PhonemeToken::FF,
    PhonemeToken::TH,
    PhonemeToken::DD,
    PhonemeToken::KK,
    PhonemeToken::CH,
    PhonemeToken::SS,
    PhonemeToken::NN,
    PhonemeToken::RR,
    PhonemeToken::AA,
    PhonemeToken::EE,
    PhonemeToken::IH,
    PhonemeToken::OH,
    PhonemeToken::OU,
];

const ALL_EMOTIONS: [EmotionValence; 4] = [
    EmotionValence::Neutral,
    EmotionValence::Happy,
    EmotionValence::Angry,
    EmotionValence::Exhausted,
];

fn verify_facial_pose_output_bounds(out: &FacialPoseOutput, label: &str) -> Result<(), String> {
    for (i, &w) in out.psd_weights.iter().enumerate() {
        if !w.is_finite() || !(0.0..=1.0).contains(&w) {
            return Err(format!("{label}: psd_weights[{i}] out of [0,1]: {w}"));
        }
    }
    for (i, &w) in out.blendshape_weights.iter().enumerate() {
        if !w.is_finite() || !(0.0..=1.0).contains(&w) {
            return Err(format!(
                "{label}: blendshape_weights[{i}] out of [0,1]: {w}"
            ));
        }
    }
    for (i, jd) in out.facial_joint_deltas.iter().enumerate() {
        if !jd.translation.is_finite() || !jd.rotation_euler.is_finite() {
            return Err(format!("{label}: facial_joint_deltas[{i}] non-finite"));
        }
    }
    for (i, &m) in out.wrinkle_region_masks.iter().enumerate() {
        if !m.is_finite() || !(0.0..=1.0).contains(&m) {
            return Err(format!(
                "{label}: wrinkle_region_masks[{i}] out of [0,1]: {m}"
            ));
        }
    }
    Ok(())
}

/// Verifies `RigLogicDnaRig::standard_metahuman()` zero-alloc `evaluate_into` over hostile
/// out-of-range FACS vectors `[-0.5..1.5]`, `PhonemeVisemeCoarticulator` random phoneme timelines,
/// and `NeuralMorphDeformer` deterministic finite outputs.
pub fn check_metahuman_riglogic_psd_bounds_and_viseme_coarticulation(
    hostile_controls: &[f32; FACS_CHANNEL_COUNT],
    phoneme_indices: &[usize],
    phoneme_durations: &[f32],
    emotion_idx: usize,
    use_silu: bool,
) -> Result<(), String> {
    let rig = RigLogicDnaRig::standard_metahuman();
    let mut out = FacialPoseOutput::preallocated_for(&rig);

    // 1. Hostile out-of-range FACS vector [-0.5..1.5] -> zero-alloc evaluate_into
    rig.evaluate_into(hostile_controls, &mut out);
    verify_facial_pose_output_bounds(&out, "hostile_facs")?;

    // 2. Random phoneme timeline through PhonemeVisemeCoarticulator + rig evaluation
    let mut timeline = Vec::with_capacity(phoneme_indices.len().max(1));
    let mut cursor_t = 0.0_f32;
    let count = phoneme_indices.len().max(1);
    for i in 0..count {
        let tok = ALL_PHONEMES[phoneme_indices.get(i).copied().unwrap_or(i) % ALL_PHONEMES.len()];
        let dur = phoneme_durations
            .get(i)
            .copied()
            .filter(|d| d.is_finite())
            .unwrap_or(0.12)
            .clamp(0.02, 0.45);
        timeline.push(TimedPhoneme::new(tok, cursor_t, dur, 1.0));
        cursor_t += dur;
    }

    let mut coart = PhonemeVisemeCoarticulator::new(CoarticulationConfig::default());
    coart.set_emotion(ALL_EMOTIONS[emotion_idx % ALL_EMOTIONS.len()], 0.85);

    let steps = 16usize;
    let dt = (cursor_t / (steps as f32)).max(0.016);
    for s in 0..=steps {
        let t = (s as f32) * dt;
        let curve = coart.sample_viseme_curve(t, &timeline);
        for (c_idx, &v) in curve.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("sample_viseme_curve[{c_idx}] out of [0,1]: {v}"));
            }
        }
        let stepped = coart.step(dt, t, &timeline);
        for (c_idx, &v) in stepped.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("coarticulator.step[{c_idx}] out of [0,1]: {v}"));
            }
        }
        rig.evaluate_into(&stepped, &mut out);
        verify_facial_pose_output_bounds(&out, "coarticulated_facs")?;
    }

    // 3. NeuralMorphDeformer deterministic finite inference
    let input_dim = 6usize;
    let hidden_dim = 8usize;
    let output_dim = 4usize;
    let activation = if use_silu {
        ActivationKind::SiLU
    } else {
        ActivationKind::ReLU
    };
    let w_hidden: Vec<f32> = (0..(hidden_dim * input_dim))
        .map(|i| (((i % 7) as f32) - 3.0) * 0.15)
        .collect();
    let b_hidden: Vec<f32> = (0..hidden_dim).map(|i| (i as f32) * 0.05 - 0.1).collect();
    let w_out: Vec<f32> = (0..(output_dim * hidden_dim))
        .map(|i| (((i % 5) as f32) - 2.0) * 0.12)
        .collect();
    let b_out: Vec<f32> = (0..output_dim).map(|i| (i as f32) * 0.03).collect();

    let deformer = NeuralMorphDeformer::new(
        input_dim,
        hidden_dim,
        output_dim,
        activation,
        vec![0.0; input_dim],
        vec![1.0; input_dim],
        w_hidden,
        b_hidden,
        w_out,
        b_out,
        Some((-1.0, 1.0)),
    )
    .map_err(|e| format!("NeuralMorphDeformer::new failed: {e}"))?;

    let joint_slice = &hostile_controls[..input_dim];
    let mut scratch = vec![0.0_f32; hidden_dim];
    let mut out_a = vec![0.0_f32; output_dim];
    let mut out_b = vec![0.0_f32; output_dim];
    deformer
        .infer_into(joint_slice, &mut scratch, &mut out_a)
        .map_err(|e| format!("infer_into A failed: {e}"))?;
    deformer
        .infer_into(joint_slice, &mut scratch, &mut out_b)
        .map_err(|e| format!("infer_into B failed: {e}"))?;

    if out_a != out_b {
        return Err("NeuralMorphDeformer::infer_into not deterministic".into());
    }
    for (i, &v) in out_a.iter().enumerate() {
        if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
            return Err(format!("NeuralMorphDeformer output[{i}] invalid: {v}"));
        }
    }

    Ok(())
}

pub fn verify_metahuman_riglogic_psd_bounds_and_viseme_coarticulation_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for case in 0..24usize {
        cases_executed += 1;
        let mut controls = [0.0_f32; FACS_CHANNEL_COUNT];
        for (i, slot) in controls.iter_mut().enumerate() {
            // Span [-0.5, 1.5] deterministically to exercise out-of-range clamping.
            let u = (((case * 17 + i * 31) % 101) as f32) / 50.0 - 0.5;
            *slot = u;
        }
        let phonemes = [case, case + 3, case + 7, case + 11, case + 14];
        let durations = [0.08, 0.14, 0.10, 0.16, 0.09];
        if check_metahuman_riglogic_psd_bounds_and_viseme_coarticulation(
            &controls,
            &phonemes,
            &durations,
            case,
            case % 2 == 0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_metahuman_riglogic_psd_bounds_and_viseme_coarticulation".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 107 (Wave 16.2): Contextual Warp Hermite Sync & N-Leg Support Stability
// ============================================================================

/// Verifies `ContextualWarpTrack` convergence onto `SyncPoint` for `t >= sync_time` with unit-norm
/// quaternions, and `MultiLegLocomotor` (`QuadrupedHorse`, `OctopodSpider`) support stability.
pub fn check_contextual_warp_hermite_sync_and_nleg_support_stability(
    init_pose: ([f32; 3], f32),
    target_pose: ([f32; 3], f32),
    sync_offset_pos: [f32; 3],
    sync_time: f32,
    loco_params: (f32, f32, bool, bool),
) -> Result<(), String> {
    let (init_pos, init_yaw) = init_pose;
    let (target_pos, target_yaw) = target_pose;
    let (loco_speed, loco_yaw_rate, use_spider, use_slope) = loco_params;
    let safe_init_pos = Vec3::new(
        init_pos[0].clamp(-50.0, 50.0),
        init_pos[1].clamp(-10.0, 10.0),
        init_pos[2].clamp(-50.0, 50.0),
    );
    let safe_target_pos = Vec3::new(
        target_pos[0].clamp(-50.0, 50.0),
        target_pos[1].clamp(-10.0, 10.0),
        target_pos[2].clamp(-50.0, 50.0),
    );
    let safe_sync_offset = ContextualTransform::from_pos_yaw(
        Vec3::new(
            sync_offset_pos[0].clamp(-3.0, 3.0),
            sync_offset_pos[1].clamp(-1.0, 1.0),
            sync_offset_pos[2].clamp(-3.0, 3.0),
        ),
        0.5 * init_yaw,
    );
    let safe_sync_time = sync_time.clamp(0.15, 2.0);
    let track = ContextualWarpTrack {
        warp_start_time: 0.05,
        sync_time: safe_sync_time,
        sync_offset_in_target_space: safe_sync_offset,
        entry_tangent_scale: 1.0,
        sync_approach_velocity_local: Vec3::ZERO,
    };

    let init_tx = ContextualTransform::from_pos_yaw(safe_init_pos, init_yaw);
    let target_tx = ContextualTransform::from_pos_yaw(safe_target_pos, target_yaw);
    let expected_sync_world = target_tx.mul_transform(safe_sync_offset);

    for k in 0..=16 {
        let t = (k as f32 / 12.0) * (safe_sync_time + 0.3);
        let (tx, alpha) = track.evaluate(
            t,
            init_tx,
            Vec3::new(1.0, 0.0, 0.5),
            target_tx,
            Vec3::new(0.2, 0.0, 0.0),
        );
        if !tx.position.is_finite()
            || !tx.rotation.is_finite()
            || !alpha.is_finite()
            || !(0.0..=1.0).contains(&alpha)
        {
            return Err(format!(
                "ContextualWarpTrack produced invalid sample at t={t}"
            ));
        }
        if (tx.rotation.length() - 1.0).abs() > 1e-4 {
            return Err(format!(
                "ContextualWarpTrack rotation not unit-norm at t={t}: {:?}",
                tx.rotation
            ));
        }
        if t >= safe_sync_time {
            if (alpha - 1.0).abs() > 1e-6 {
                return Err(format!(
                    "Expected alpha==1.0 at t={t}>=sync_time, got {alpha}"
                ));
            }
            if (tx.position - expected_sync_world.position).length() > 1e-4
                || !quat_equiv_close(tx.rotation, expected_sync_world.rotation, 1e-4)
            {
                return Err(format!(
                    "ContextualWarpTrack failed exact SyncPoint convergence at t={t}"
                ));
            }
        }
    }

    let scene = ContextualAnimScene {
        name: "Wave16Contextual".into(),
        interaction_tag: "test.sync".into(),
        duration: safe_sync_time + 0.5,
        roles: vec![
            foreplay_core::metahuman_contextual::ContextualRole::Initiator,
            foreplay_core::metahuman_contextual::ContextualRole::Target,
        ],
        criterion: ContextualSelectionCriterion::default(),
        warp_track: track,
        prop_sync_local: None,
        ik_contacts: Vec::new(),
    };
    let eval_synced = scene.evaluate_at_time(
        safe_sync_time + 0.1,
        init_tx,
        Vec3::ZERO,
        target_tx,
        Vec3::ZERO,
        None,
    );
    if !eval_synced.is_synced
        || (eval_synced.initiator_world.position - expected_sync_world.position).length() > 1e-4
    {
        return Err("ContextualAnimScene::evaluate_at_time failed sync invariant".into());
    }

    // 2. MultiLegLocomotor support stability across QuadrupedHorse & OctopodSpider
    let flat = FlatGround { height_y: 0.0 };
    let sloped = SlopedGround {
        origin: Vec3::ZERO,
        normal: Vec3::new(0.15, 0.97, -0.18).normalize(),
    };
    let ground: &dyn foreplay_core::metahuman_contextual::GroundContactQuery =
        if use_slope { &sloped } else { &flat };

    let preset = if use_spider {
        RigPreset::OctopodSpider
    } else {
        RigPreset::QuadrupedHorse
    };
    let schedules = if use_spider {
        [
            GaitSchedule::ArachnidAlternatingTetrapod,
            GaitSchedule::WalkRipple,
        ]
    } else {
        [GaitSchedule::WalkRipple, GaitSchedule::TrotDiagonal]
    };

    let speed = loco_speed.clamp(0.5, 4.5);
    let yaw_rate = loco_yaw_rate.clamp(-1.5, 1.5);
    let dt = 1.0 / 60.0;

    for gait in schedules {
        let mut loco = MultiLegLocomotor::from_preset(preset, gait, Vec3::ZERO, 0.0, ground);
        let mut root_pos = Vec3::ZERO;
        let mut root_yaw = 0.0_f32;

        for step_idx in 0..90 {
            root_yaw += yaw_rate * dt;
            let fwd = Quat::from_rotation_y(root_yaw) * Vec3::Z;
            let vel = fwd * speed;
            root_pos += vel * dt;

            let report = loco.step(dt, root_pos, root_yaw, vel, ground);
            if !report.body_position.is_finite()
                || !report.support_centroid.is_finite()
                || !report.body_rotation.is_finite()
                || (report.body_rotation.length() - 1.0).abs() > 1e-4
            {
                return Err(format!("Non-finite locomotor report at step {step_idx}"));
            }
            if report.planted_count + report.swinging_count != loco.leg_states.len() {
                return Err("Locomotor planted + swinging != leg count".into());
            }

            // Contralateral partners must NEVER swing simultaneously.
            for (i, cfg) in loco.leg_configs.iter().enumerate() {
                let st = &loco.leg_states[i];
                if !st.current_world.is_finite()
                    || !st.planted_world.is_finite()
                    || !st.target_world.is_finite()
                {
                    return Err(format!(
                        "Non-finite leg[{i}] world position at step {step_idx}"
                    ));
                }
                if st.in_swing
                    && let Some(partner) = cfg.contralateral_partner
                    && loco.leg_states[partner].in_swing
                {
                    return Err(format!(
                        "Contralateral legs {i} and {partner} lifted simultaneously in {preset:?}/{gait:?}"
                    ));
                }
            }

            // Opposing support groups (0 vs 1) must NEVER lift simultaneously in TrotDiagonal or ArachnidAlternatingTetrapod.
            if matches!(
                gait,
                GaitSchedule::TrotDiagonal | GaitSchedule::ArachnidAlternatingTetrapod
            ) {
                let g0_swing = loco
                    .leg_configs
                    .iter()
                    .zip(loco.leg_states.iter())
                    .any(|(c, s)| s.in_swing && c.support_group == 0);
                let g1_swing = loco
                    .leg_configs
                    .iter()
                    .zip(loco.leg_states.iter())
                    .any(|(c, s)| s.in_swing && c.support_group == 1);
                if g0_swing && g1_swing {
                    return Err(format!(
                        "Opposing support groups lifted simultaneously in {preset:?}/{gait:?}"
                    ));
                }
            }
        }
    }

    Ok(())
}

pub fn verify_contextual_warp_hermite_sync_and_nleg_support_stability_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..16usize {
        cases_executed += 1;
        let f = i as f32;
        if check_contextual_warp_hermite_sync_and_nleg_support_stability(
            ([-3.0 + f * 0.4, 0.2, -5.0 + f * 0.3], -1.2 + f * 0.2),
            ([2.0 + f * 0.2, 0.0, 4.0 - f * 0.25], 0.8 - f * 0.15),
            [0.0, 0.0, -0.9],
            0.35 + (i % 5) as f32 * 0.15,
            (
                1.2 + (i % 4) as f32 * 0.7,
                ((i % 5) as f32 - 2.0) * 0.4,
                i % 2 == 0,
                i % 3 == 0,
            ),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_contextual_warp_hermite_sync_and_nleg_support_stability".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 108 (Wave 16.3): Chaos Strain Destruction Mass Conservation
// ============================================================================

/// Independent BFS reachability oracle proving a chunk is anchored iff a path of intact bonds
/// reaches an `anchored == true` chunk.
fn independent_anchored_chunk_set(graph: &StrainDestructionGraph) -> BTreeSet<u32> {
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for bond in graph.bonds() {
        if bond.intact {
            adj.entry(bond.chunk_a).or_default().push(bond.chunk_b);
            adj.entry(bond.chunk_b).or_default().push(bond.chunk_a);
        }
    }
    let mut visited = BTreeSet::new();
    let mut q = VecDeque::new();
    for c in graph.chunks() {
        if c.anchored {
            visited.insert(c.id);
            q.push_back(c.id);
        }
    }
    while let Some(u) = q.pop_front() {
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if visited.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }
    visited
}

type ImpactHit = ([f32; 3], [f32; 3], f32);

/// Verifies `StrainDestructionGraph` exact mass conservation and anchor connectivity invariants
/// under random multi-hit radial impulses and gravity island stepping.
pub fn check_chaos_strain_destruction_mass_conservation(
    impacts: &[ImpactHit],
) -> Result<(), String> {
    let mut graph = StrainDestructionGraph::new();
    // 2 anchored base piers (ids 1, 2) + 6 upper chunks (ids 3..=8) with redundant arch bonds.
    graph.add_chunk(FractureChunkNode::new(
        1,
        Vec3::new(-1.5, 0.5, 0.0),
        Vec3::splat(0.5),
        420.0,
        true,
    ));
    graph.add_chunk(FractureChunkNode::new(
        2,
        Vec3::new(1.5, 0.5, 0.0),
        Vec3::splat(0.5),
        420.0,
        true,
    ));
    graph.add_chunk(FractureChunkNode::new(
        3,
        Vec3::new(-1.5, 1.5, 0.0),
        Vec3::splat(0.5),
        280.0,
        false,
    ));
    graph.add_chunk(FractureChunkNode::new(
        4,
        Vec3::new(1.5, 1.5, 0.0),
        Vec3::splat(0.5),
        280.0,
        false,
    ));
    graph.add_chunk(FractureChunkNode::new(
        5,
        Vec3::new(-0.5, 2.5, 0.0),
        Vec3::splat(0.5),
        210.0,
        false,
    ));
    graph.add_chunk(FractureChunkNode::new(
        6,
        Vec3::new(0.5, 2.5, 0.0),
        Vec3::splat(0.5),
        210.0,
        false,
    ));
    graph.add_chunk(FractureChunkNode::new(
        7,
        Vec3::new(0.0, 3.5, 0.0),
        Vec3::splat(0.5),
        160.0,
        false,
    ));
    graph.add_chunk(FractureChunkNode::new(
        8,
        Vec3::new(0.0, 4.5, 0.0),
        Vec3::splat(0.5),
        125.0,
        false,
    ));

    let bonds = [
        (1, 3, 140.0),
        (2, 4, 140.0),
        (3, 5, 120.0),
        (4, 6, 120.0),
        (5, 6, 100.0),
        (5, 7, 110.0),
        (6, 7, 110.0),
        (7, 8, 90.0),
    ];
    for &(a, b, max_imp) in &bonds {
        if !graph.add_bond(StrainBond::new(a, b, max_imp, 1.0)) {
            return Err(format!("Failed adding bond ({a}, {b})"));
        }
    }

    let initial_total_mass = graph.total_mass();

    for (hit_idx, &(pt_arr, imp_arr, radius)) in impacts.iter().enumerate() {
        let pt = Vec3::new(
            pt_arr[0].clamp(-3.0, 3.0),
            pt_arr[1].clamp(0.0, 5.0),
            pt_arr[2].clamp(-2.0, 2.0),
        );
        let imp = Vec3::new(
            imp_arr[0].clamp(-300.0, 300.0),
            imp_arr[1].clamp(-300.0, 300.0),
            imp_arr[2].clamp(-300.0, 300.0),
        );
        let r = radius.clamp(0.25, 2.5);

        let receipt = graph.apply_impact_impulse(pt, imp, r);
        graph.step_islands(1.0 / 60.0, Vec3::new(0.0, -9.81, 0.0));

        let island_mass: f32 = graph.released_islands().iter().map(|i| i.mass_kg).sum();
        let anchored_mass = graph.anchored_mass();
        if (anchored_mass + island_mass - initial_total_mass).abs() > 1e-3 {
            return Err(format!(
                "Mass conservation violated at hit {hit_idx}: anchored={anchored_mass} + islands={island_mass} != {initial_total_mass}"
            ));
        }

        // Verify exact correspondence with independent BFS reachability from anchored chunks.
        let expected_anchored = independent_anchored_chunk_set(&graph);
        if receipt.anchored_chunk_count != expected_anchored.len() {
            return Err(format!(
                "anchored_chunk_count mismatch at hit {hit_idx}: {} != {}",
                receipt.anchored_chunk_count,
                expected_anchored.len()
            ));
        }

        let mut released_ids = BTreeSet::new();
        for island in graph.released_islands() {
            if !island.mass_kg.is_finite()
                || island.mass_kg <= 0.0
                || !island.center_of_mass.is_finite()
                || !island.linear_velocity.is_finite()
                || !island.angular_velocity.is_finite()
                || !island.bounding_half_extents.is_finite()
            {
                return Err(format!(
                    "Invalid released island telemetry at hit {hit_idx}"
                ));
            }
            for &cid in &island.chunk_ids {
                if expected_anchored.contains(&cid) {
                    return Err(format!(
                        "Anchored/connected chunk {cid} detached into island {}!",
                        island.island_id
                    ));
                }
                if !released_ids.insert(cid) {
                    return Err(format!("Duplicate chunk {cid} across released islands!"));
                }
            }
        }
        if expected_anchored.len() + released_ids.len() != graph.chunks().len() {
            return Err("Partition mismatch between anchored and released chunks".into());
        }
    }

    Ok(())
}

pub fn verify_chaos_strain_destruction_mass_conservation_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let hit_sequences: &[&[ImpactHit]] = &[
        &[
            ([-1.5, 1.0, 0.0], [180.0, 0.0, 0.0], 0.8),
            ([1.5, 1.0, 0.0], [-180.0, 0.0, 0.0], 0.8),
            ([0.0, 3.0, 0.0], [0.0, 220.0, 40.0], 1.2),
        ],
        &[
            ([0.0, 4.0, 0.0], [120.0, -30.0, 0.0], 0.9),
            ([-0.5, 2.0, 0.0], [250.0, 50.0, -20.0], 1.5),
            ([0.5, 2.0, 0.0], [-250.0, 50.0, 20.0], 1.5),
        ],
        &[
            ([0.0, 1.0, 0.0], [30.0, 0.0, 0.0], 0.5),
            ([0.0, 2.5, 0.0], [450.0, 100.0, 0.0], 2.2),
        ],
    ];

    for seq in hit_sequences {
        cases_executed += 1;
        if check_chaos_strain_destruction_mass_conservation(seq).is_err() {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_chaos_strain_destruction_mass_conservation".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 109 (Wave 16.4): Coachwork Crush Yield Gate & Monotonic Plastic Dent
// ============================================================================

/// Verifies `CoachworkCrushRig`: sub-yield hits produce `0.0` permanent dent, plastic dent is
/// monotonically non-decreasing in `[0.0, max_crush_m]`, and mechanical integrity stays in `[0.0, 1.0]`.
pub fn check_coachwork_crush_yield_gate_and_monotonic_plastic_dent(
    sub_yield_zone_idx: usize,
    sub_yield_fraction: f32,
    impacts: &[(usize, f32, [f32; 3])],
) -> Result<(), String> {
    let mut rig = CoachworkCrushRig::default();
    let max_crush = rig.config.max_crush_m;

    // 1. Sub-yield elastic hit must produce strictly 0.0 permanent dent on every zone.
    let sub_zone = CrushZone::ALL[sub_yield_zone_idx % CrushZone::ALL.len()];
    let sub_energy = rig.config.elastic_yield_energy_j * sub_yield_fraction.clamp(0.01, 1.0);
    let sub_out = rig.apply_impact(sub_zone, sub_energy, Vec3::Z);
    if sub_out.exceeded_elastic_yield || sub_out.plastic_dent_delta_m != 0.0 {
        return Err("Sub-yield impact unexpectedly caused plastic dent".into());
    }
    for z in rig.zones() {
        if z.plastic_dent_m != 0.0 {
            return Err(format!("Sub-yield hit left plastic dent on {:?}", z.zone));
        }
    }

    // 2. Sequential multi-directional impacts
    let mut prev_dents = [0.0_f32; 8];
    let mut prev_energy = 0.0_f32;
    let mut prev_rad = rig.radiator_integrity;
    let mut prev_front_axle = rig.front_axle_integrity;
    let mut prev_rear_axle = rig.rear_axle_integrity;

    for &(z_idx, energy_j, dir_arr) in impacts {
        let zone = CrushZone::ALL[z_idx % CrushZone::ALL.len()];
        let dir = Vec3::new(dir_arr[0], dir_arr[1], dir_arr[2]);
        let _out = rig.apply_impact(zone, energy_j.clamp(0.0, 250_000.0), dir);
        rig.step(1.0 / 60.0, 22.0);

        if !rig.total_absorbed_energy_j.is_finite()
            || rig.total_absorbed_energy_j + 1e-5 < prev_energy
        {
            return Err("total_absorbed_energy_j decreased or became non-finite".into());
        }
        prev_energy = rig.total_absorbed_energy_j;

        for (idx, z) in rig.zones().iter().enumerate() {
            if !z.plastic_dent_m.is_finite()
                || z.plastic_dent_m < 0.0
                || z.plastic_dent_m > max_crush + 1e-5
            {
                return Err(format!(
                    "Zone {:?} plastic_dent_m out of [0, {max_crush}]: {}",
                    z.zone, z.plastic_dent_m
                ));
            }
            if z.plastic_dent_m + 1e-6 < prev_dents[idx] {
                return Err(format!(
                    "Zone {:?} plastic_dent_m decreased: {} < {}",
                    z.zone, z.plastic_dent_m, prev_dents[idx]
                ));
            }
            if !z.normalized_crush.is_finite() || !(0.0..=1.0).contains(&z.normalized_crush) {
                return Err("normalized_crush out of [0, 1]".into());
            }
            if !z.elastic_deflection_m.is_finite() || z.elastic_deflection_m < 0.0 {
                return Err("elastic_deflection_m negative or non-finite".into());
            }
            prev_dents[idx] = z.plastic_dent_m;
        }

        for (label, val, prev) in [
            ("radiator", rig.radiator_integrity, &mut prev_rad),
            ("front_axle", rig.front_axle_integrity, &mut prev_front_axle),
            ("rear_axle", rig.rear_axle_integrity, &mut prev_rear_axle),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) || val > *prev + 1e-6 {
                return Err(format!("{label}_integrity invalid or increased: {val}"));
            }
            *prev = val;
        }

        for p in rig.panels() {
            if !p.latch_integrity.is_finite() || !(0.0..=1.0).contains(&p.latch_integrity) {
                return Err(format!("Panel {:?} latch_integrity invalid", p.panel));
            }
        }
    }

    Ok(())
}

pub fn verify_coachwork_crush_yield_gate_and_monotonic_plastic_dent_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..16usize {
        cases_executed += 1;
        let impacts = [
            (i, 1_500.0 + (i as f32) * 1_500.0, [0.0, 0.0, 1.0]),
            (i + 1, 22_000.0, [1.0, 0.0, -0.5]),
            (i + 3, 45_000.0, [-1.0, 0.2, 0.0]),
            (i + 6, 95_000.0, [0.0, -0.1, -1.0]),
        ];
        if check_coachwork_crush_yield_gate_and_monotonic_plastic_dent(
            i,
            0.2 + 0.75 * ((i % 4) as f32 / 3.0),
            &impacts,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_coachwork_crush_yield_gate_and_monotonic_plastic_dent".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 110 (Wave 16.5): XPBD LRA Geodesic Tether & Pendulum Web Energy
// ============================================================================

/// Verifies `XpbdClothMesh` Kim-2012 LRA geodesic tether bounds under extreme wind/gravity with
/// zero NaNs, and `PendulumWebTether` zero-energy-gain inextensible swing bounds.
pub fn check_xpbd_lra_geodesic_tether_and_pendulum_web_energy(
    tether_scale: f32,
    gravity_y: f32,
    wind: [f32; 3],
    rope_len_init: f32,
    initial_tan_speed: f32,
) -> Result<(), String> {
    let origin = Vec3::new(0.0, 3.0, 0.0);
    let safe_scale = tether_scale.clamp(0.85, 1.5);
    let mut cloth = XpbdClothMesh::new_cape_grid(
        origin,
        CapeGridConfig {
            cols: 4,
            rows: 6,
            spacing_m: 0.25,
            particle_mass_kg: 0.1,
            compliance_distance: 1e-6,
            compliance_bending: 1e-3,
            tether_scale: safe_scale,
        },
    );

    let safe_grav = Vec3::new(0.0, gravity_y.clamp(-60.0, -1.0), 0.0);
    let safe_wind = Vec3::new(
        wind[0].clamp(-40.0, 40.0),
        wind[1].clamp(-20.0, 20.0),
        wind[2].clamp(-40.0, 40.0),
    );

    let initial_pins: Vec<(usize, Vec3)> = cloth
        .particles
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_pinned())
        .map(|(i, p)| (i, p.position))
        .collect();

    for _ in 0..45 {
        cloth.step(1.0 / 60.0, 6, safe_grav, safe_wind);
    }

    for (idx, p) in cloth.particles.iter().enumerate() {
        if !p.position.is_finite() || !p.velocity.is_finite() {
            return Err(format!("Non-finite cloth particle[{idx}]"));
        }
    }
    for &(pin_idx, pin_pos) in &initial_pins {
        if (cloth.particles[pin_idx].position - pin_pos).length() > 1e-5 {
            return Err(format!("Pinned cloth vertex[{pin_idx}] moved"));
        }
    }
    for tether in &cloth.lra_tethers {
        let d = (cloth.particles[tether.dynamic_index].position
            - cloth.particles[tether.pinned_index].position)
            .length();
        if !d.is_finite() || d > tether.max_distance + 1e-3 {
            return Err(format!(
                "LRA tether exceeded max_distance: d={d} > {}",
                tether.max_distance
            ));
        }
    }

    // 2. PendulumWebTether zero-energy-gain inextensible swing bounds
    let mut web = PendulumWebTether::new(WebTetherConfig {
        gravity_mps2: 9.81,
        substeps: 16,
        ..WebTetherConfig::default()
    });
    let anchor = Vec3::new(0.0, 100.0, 0.0);
    let len = rope_len_init.clamp(8.0, 60.0);
    let mut pos = anchor + Vec3::new(len, 0.0, 0.0);
    let mut vel = Vec3::new(0.0, -initial_tan_speed.clamp(0.0, 15.0), 0.0);
    web.attach(pos, anchor);

    let e0 = 0.5 * vel.length_squared() + web.config.gravity_mps2 * pos.y;
    let input = WebTetherInput::default();
    for frame in 0..120 {
        let res = web.step(&mut pos, &mut vel, &input, 1.0 / 60.0);
        if !pos.is_finite()
            || !vel.is_finite()
            || !res.distance_to_anchor.is_finite()
            || res.distance_to_anchor > web.rope_length + 1e-3
        {
            return Err(format!(
                "PendulumWebTether violated radius bound at frame {frame}: dist={} > {}",
                res.distance_to_anchor, web.rope_length
            ));
        }
        let e = 0.5 * vel.length_squared() + web.config.gravity_mps2 * pos.y;
        if e > e0 + 0.5 {
            return Err(format!(
                "Passive PendulumWebTether gained energy at frame {frame}: e={e} > e0={e0}"
            ));
        }
    }

    Ok(())
}

pub fn verify_xpbd_lra_geodesic_tether_and_pendulum_web_energy_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..16usize {
        cases_executed += 1;
        let f = i as f32;
        if check_xpbd_lra_geodesic_tether_and_pendulum_web_energy(
            1.0 + (i % 4) as f32 * 0.05,
            -9.81 - (i % 5) as f32 * 10.0,
            [(f - 7.5) * 4.0, (i % 3) as f32 * 5.0, 12.0 + f],
            12.0 + f * 2.5,
            (i % 5) as f32 * 2.5,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_xpbd_lra_geodesic_tether_and_pendulum_web_energy".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 111 (Wave 16.6): Storm Drainage & MetaSound Modal Decay
// ============================================================================

/// Verifies `StormDrainageGrid` non-negative water film + NASA Horne hydroplaning bounds `[0, 1]`,
/// and `ModalResonatorBank` + `WaveguideStringVoice` + `MetaSoundTriggerScheduler` finite bounded
/// output and monotonic RMS decay after excitation stops.
pub fn check_storm_drainage_non_negative_film_and_metasound_modal_decay(
    rainfall_rate: f32,
    clog_factor: f32,
    tire_speed_mps: f32,
    preset_idx: usize,
    strike_vel: f32,
    size_scale: f32,
    string_freq_hz: f32,
) -> Result<(), String> {
    // 1. StormDrainageGrid + Hydroplane evaluation
    let mut grid = StormDrainageGrid::new_crowned_street(12, 12, 1.0, 0.12, 0.06);
    grid.set_grate(1, 5, 0.05, clog_factor.clamp(0.0, 1.0));
    grid.set_grate(10, 5, 0.05, (1.0 - clog_factor).clamp(0.0, 1.0));

    let rain = rainfall_rate.clamp(0.0, 0.02);
    for _ in 0..40 {
        grid.step(rain, 0.05);
    }

    for iz in 0..grid.height {
        for ix in 0..grid.width {
            let d = grid.cell_water_depth(ix, iz);
            if !d.is_finite() || d < 0.0 {
                return Err(format!(
                    "Negative/non-finite water depth at ({ix},{iz}): {d}"
                ));
            }
        }
    }

    let cfg = HydroplaneConfig::default();
    let sample_coords = [(0.0, 0.0), (-4.5, 0.0), (4.5, 0.0), (-100.0, 100.0)];
    for &(wx, wz) in &sample_coords {
        let film = grid.sample_film_depth(wx, wz);
        if !film.is_finite() || film < 0.0 {
            return Err(format!(
                "Negative/non-finite sampled film at ({wx},{wz}): {film}"
            ));
        }
        let hp = grid.evaluate_tire_hydroplane(wx, wz, tire_speed_mps.clamp(0.0, 60.0), &cfg);
        if !hp.horne_critical_speed_mps.is_finite()
            || hp.horne_critical_speed_mps <= 0.0
            || !hp.hydroplane_factor.is_finite()
            || !(0.0..=1.0).contains(&hp.hydroplane_factor)
            || !hp.traction_multiplier.is_finite()
            || !(0.0..=1.0).contains(&hp.traction_multiplier)
        {
            return Err(format!("Invalid TireHydroplaneState: {hp:?}"));
        }
    }

    // 2. ModalResonatorBank + MetaSoundTriggerScheduler + WaveguideStringVoice
    let sr = 48_000.0_f32;
    let preset =
        SurfaceMaterialModalPreset::ALL[preset_idx % SurfaceMaterialModalPreset::ALL.len()];
    let mut bank = ModalResonatorBank::new(sr, preset);
    let vel = strike_vel.clamp(0.25, 1.0);
    let scale = size_scale.clamp(0.5, 2.0);

    let mut sched = MetaSoundTriggerScheduler::new();
    let trig_offset = 64usize;
    sched.schedule_at_sample_offset(trig_offset as u64, vel);

    let mut fired_at = Vec::new();
    let mut first_block = vec![0.0_f32; 512];
    sched.execute_block(
        512,
        &mut bank,
        |b, offset, &v| {
            fired_at.push(offset);
            b.trigger_impact(v, scale);
        },
        |b, start, end| {
            b.process_block(&mut first_block[start..end]);
        },
    );
    if fired_at != vec![trig_offset] {
        return Err(format!("Trigger fired at unexpected offset: {fired_at:?}"));
    }
    if !first_block[..trig_offset].iter().all(|&s| s == 0.0) {
        return Err("Pre-trigger audio samples were non-zero".into());
    }
    for &s in &first_block {
        if !s.is_finite() || !(-1.05..=1.05).contains(&s) {
            return Err(format!("ModalResonatorBank sample out of bounds: {s}"));
        }
    }

    // After transient stops (<= 256 samples, finished by sample 512), verify monotonic RMS decay
    // across consecutive 8192-sample windows (~170 ms each).
    let mut modal_tail = vec![0.0_f32; 8192 * 3];
    bank.process_block(&mut modal_tail);
    for &s in &modal_tail {
        if !s.is_finite() || !(-1.05..=1.05).contains(&s) {
            return Err(format!("Modal tail sample out of bounds: {s}"));
        }
    }
    let m_rms_0 = rms_energy(&modal_tail[0..8192]);
    let m_rms_1 = rms_energy(&modal_tail[8192..16384]);
    let m_rms_2 = rms_energy(&modal_tail[16384..24576]);
    if m_rms_1 > m_rms_0 + 1e-5 || m_rms_2 > m_rms_1 + 1e-5 {
        return Err(format!(
            "ModalResonatorBank RMS failed monotonic decay for {preset:?}: {m_rms_0} -> {m_rms_1} -> {m_rms_2}"
        ));
    }

    // WaveguideStringVoice bounded output + monotonic RMS decay once burst completes
    let freq = string_freq_hz.clamp(80.0, 1200.0);
    let mut voice = WaveguideStringVoice::new(sr);
    voice.pluck(freq, vel, 0.75, 0.25, 1.2);
    // Burst length is <= round(48000 / 80) = 600 samples, so excitation finishes before 1024.
    let mut exc_buf = vec![0.0_f32; 1024];
    voice.process_block(&mut exc_buf);
    for &s in &exc_buf {
        if !s.is_finite() || !(-1.05..=1.05).contains(&s) {
            return Err(format!("Waveguide excitation sample out of bounds: {s}"));
        }
    }

    let mut string_tail = vec![0.0_f32; 8192 * 3];
    voice.process_block(&mut string_tail);
    for &s in &string_tail {
        if !s.is_finite() || !(-1.05..=1.05).contains(&s) {
            return Err(format!("Waveguide tail sample out of bounds: {s}"));
        }
    }
    let s_rms_0 = rms_energy(&string_tail[0..8192]);
    let s_rms_1 = rms_energy(&string_tail[8192..16384]);
    let s_rms_2 = rms_energy(&string_tail[16384..24576]);
    if s_rms_1 > s_rms_0 + 1e-4 || s_rms_2 > s_rms_1 + 1e-4 {
        return Err(format!(
            "WaveguideStringVoice RMS failed monotonic decay ({freq} Hz): {s_rms_0} -> {s_rms_1} -> {s_rms_2}"
        ));
    }

    Ok(())
}

pub fn verify_storm_drainage_non_negative_film_and_metasound_modal_decay_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..12usize {
        cases_executed += 1;
        if check_storm_drainage_non_negative_film_and_metasound_modal_decay(
            0.001 * ((i % 5) as f32),
            (i as f32) / 11.0,
            5.0 + (i as f32) * 3.5,
            i,
            0.35 + ((i % 4) as f32) * 0.2,
            0.6 + ((i % 3) as f32) * 0.4,
            110.0 + (i as f32) * 65.0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_storm_drainage_non_negative_film_and_metasound_modal_decay".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 112 (Wave 16.7): Iris Smallest-Three Quat48 & Delta BitPack Roundtrip
// ============================================================================

/// Verifies `BitPackWriter`/`BitPackReader` (`1..=32` bits), `pack_quat_smallest_three_48` /
/// `unpack_quat_smallest_three_48` (`< 2.5e-4` rad, antipodal canonicalization), `encode_delta_packet`
/// unchanged-baseline header compression (`<= 3` bytes), and `IrisSpatialPrioritizer` starvation liveness.
pub fn check_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip(
    bit_entries: &[(u8, u32)],
    raw_quat: [f32; 4],
    reserved_flag: bool,
    base_pos: [f32; 3],
    delta_pos: [f32; 3],
    entity_id_u16: u16,
    flags_pair: (u16, u16),
) -> Result<(), String> {
    // 1. BitPackWriter / BitPackReader roundtrip across 1..=32 bit widths
    let mut writer = BitPackWriter::new();
    let mut masked_entries = Vec::with_capacity(bit_entries.len().max(1));
    for &(w_raw, v_raw) in bit_entries {
        let w = (w_raw % 32) + 1;
        let mask = if w == 32 { u32::MAX } else { (1u32 << w) - 1 };
        let v = v_raw & mask;
        writer
            .write_bits(v, w)
            .map_err(|e| format!("write_bits({v}, {w}) failed: {e}"))?;
        masked_entries.push((w, v));
    }
    let total_bits = writer.bit_pos();
    let packed_bytes = writer.into_bytes();
    let mut reader = BitPackReader::with_bit_len(&packed_bytes, total_bits)
        .map_err(|e| format!("BitPackReader::with_bit_len failed: {e}"))?;
    for &(w, expected) in &masked_entries {
        let got = reader
            .read_bits(w)
            .map_err(|e| format!("read_bits({w}) failed: {e}"))?;
        if got != expected {
            return Err(format!(
                "BitPack roundtrip mismatch for width {w}: {got} != {expected}"
            ));
        }
    }
    if reader.bits_remaining() != 0 {
        return Err("BitPackReader had unread trailing bits".into());
    }

    // 2. Smallest-three 48-bit quaternion roundtrip + antipodal canonicalization
    let len_sq: f32 = raw_quat.iter().map(|c| c * c).sum();
    let q = if len_sq > 1e-4 && raw_quat.iter().all(|c| c.is_finite()) {
        let inv = 1.0 / len_sq.sqrt();
        [
            raw_quat[0] * inv,
            raw_quat[1] * inv,
            raw_quat[2] * inv,
            raw_quat[3] * inv,
        ]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let neg_q = [-q[0], -q[1], -q[2], -q[3]];
    let p_pos = pack_quat_smallest_three_48(q)
        .map_err(|e| format!("pack_quat_smallest_three_48 failed: {e}"))?;
    let p_neg = pack_quat_smallest_three_48(neg_q)
        .map_err(|e| format!("pack_quat_smallest_three_48(-q) failed: {e}"))?;
    if p_pos != p_neg {
        return Err("Antipodal quaternions q and -q did not canonicalize identically".into());
    }
    let unpacked = unpack_quat_smallest_three_48(p_pos);
    let unpacked_len: f32 = unpacked.iter().map(|c| c * c).sum::<f32>().sqrt();
    if !unpacked_len.is_finite() || (unpacked_len - 1.0).abs() > 1e-4 {
        return Err(format!("Unpacked quat not unit-norm: len={unpacked_len}"));
    }
    let ang_err = quat_geodesic_error_rad(q, unpacked);
    if !ang_err.is_finite() || ang_err >= 2.5e-4 {
        return Err(format!(
            "Smallest-three quat geodesic error too high: {ang_err} rad"
        ));
    }

    let flagged = pack_quat_smallest_three_48_with_flag(q, reserved_flag)
        .map_err(|e| format!("pack_quat_smallest_three_48_with_flag failed: {e}"))?;
    let (u_flag_q, u_flag) = unpack_quat_smallest_three_48_with_flag(flagged);
    if u_flag != reserved_flag || quat_geodesic_error_rad(q, u_flag_q) >= 2.5e-4 {
        return Err("Flagged quat_48 roundtrip mismatch".into());
    }

    // 3. Delta baseline compression (<= 3 bytes unchanged) & partial-dirty roundtrip
    let bounds = QuantizedVec3Bounds::arena_1km_mm();
    let safe_base_pos = [
        base_pos[0].clamp(-450.0, 450.0),
        base_pos[1].clamp(-450.0, 450.0),
        base_pos[2].clamp(-450.0, 450.0),
    ];
    let baseline = ReplicatedTransformState {
        entity_id: u32::from(entity_id_u16),
        position: safe_base_pos,
        rotation: q,
        velocity: [1.5, -0.5, 2.0],
        flags: flags_pair.0,
    };

    let unchanged_pkt = encode_delta_packet(&baseline, Some(&baseline), &bounds)
        .map_err(|e| format!("encode_delta_packet(unchanged) failed: {e}"))?;
    if !unchanged_pkt.has_baseline
        || unchanged_pkt.change_mask != 0
        || unchanged_pkt.bytes.len() > 3
    {
        return Err(format!(
            "Unchanged delta packet exceeded <=3 byte header budget: len={}, mask={}",
            unchanged_pkt.bytes.len(),
            unchanged_pkt.change_mask
        ));
    }
    let dec_unchanged = decode_delta_packet(&unchanged_pkt.bytes, Some(&baseline), &bounds)
        .map_err(|e| format!("decode_delta_packet(unchanged) failed: {e}"))?;
    if dec_unchanged != baseline {
        return Err("Unchanged delta packet decode mismatch".into());
    }

    let updated = ReplicatedTransformState {
        entity_id: u32::from(entity_id_u16),
        position: [
            (safe_base_pos[0] + delta_pos[0].clamp(-20.0, 20.0)).clamp(-500.0, 500.0),
            (safe_base_pos[1] + delta_pos[1].clamp(-20.0, 20.0)).clamp(-500.0, 500.0),
            (safe_base_pos[2] + delta_pos[2].clamp(-20.0, 20.0)).clamp(-500.0, 500.0),
        ],
        rotation: q,
        velocity: [1.5, -0.5, 2.0],
        flags: flags_pair.1,
    };
    let delta_pkt = encode_delta_packet(&updated, Some(&baseline), &bounds)
        .map_err(|e| format!("encode_delta_packet(updated) failed: {e}"))?;
    let dec_updated = decode_delta_packet(&delta_pkt.bytes, Some(&baseline), &bounds)
        .map_err(|e| format!("decode_delta_packet(updated) failed: {e}"))?;
    if dec_updated.entity_id != updated.entity_id || dec_updated.flags != updated.flags {
        return Err("Delta packet entity_id or flags mismatch".into());
    }
    for axis in 0..3 {
        if (dec_updated.position[axis] - updated.position[axis]).abs() > 0.002 {
            return Err(format!(
                "Delta packet position axis {axis} drift: {} vs {}",
                dec_updated.position[axis], updated.position[axis]
            ));
        }
    }

    // 4. IrisSpatialPrioritizer budget cap + starvation liveness
    let prioritizer = IrisSpatialPrioritizer::default();
    let view = ReplicationCameraView {
        position: [0.0, 0.0, 0.0],
        forward: [0.0, 0.0, 1.0],
    };
    let mut candidates: Vec<PrioritizedEntityCandidate> = (0..64u32)
        .map(|id| PrioritizedEntityCandidate {
            entity_id: id,
            position: if id < 8 {
                [0.0, 0.0, 8.0 + (id as f32)]
            } else {
                [((id % 8) as f32) * 4.0, 0.0, -120.0 - (id as f32)]
            },
            velocity: [if id < 8 { 6.0 } else { 0.0 }, 0.0, 0.0],
            prev_velocity: [0.0; 3],
            ticks_since_last_sent: 0,
            estimated_bytes: 16,
            dirty: true,
        })
        .collect();
    let budget = 64usize; // 4 entities per tick -> 16 ticks minimum, starvation guarantees all 64 within ~80 ticks.
    let mut sent_all = BTreeSet::new();
    for _ in 0..100 {
        let sel = prioritizer.select_within_budget(&view, &candidates, budget);
        let used: usize = sel.iter().map(|s| s.estimated_bytes).sum();
        if used > budget {
            return Err(format!(
                "IrisSpatialPrioritizer exceeded budget: {used} > {budget}"
            ));
        }
        for s in &sel {
            sent_all.insert(s.entity_id);
        }
        IrisSpatialPrioritizer::update_starvation_after_tick(&mut candidates, &sel);
    }
    if sent_all.len() != 64 {
        return Err(format!(
            "IrisSpatialPrioritizer starved entities: sent {}/64",
            sent_all.len()
        ));
    }

    Ok(())
}

pub fn verify_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;

    for i in 0..24usize {
        cases_executed += 1;
        let axis = axis_from_seed((i as u32 + 1).wrapping_mul(0x9E37_79B9));
        let q = Quat::from_axis_angle(axis, (i as f32) * 0.27 - 1.5).to_array();
        let bits: Vec<(u8, u32)> = (1..=32u8)
            .map(|w| (w, 0xDEAD_BEEF_u32.wrapping_mul(u32::from(w) + i as u32)))
            .collect();
        if check_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip(
            &bits,
            q,
            i % 2 == 0,
            [(i as f32) * 3.1, -12.34, 45.67],
            [0.25 * (i as f32), -0.5, 1.25],
            (i as u16) * 137,
            (0x00A5, 0x005A ^ (i as u16)),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave16_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 16 — 112-Suite Milestone)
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

        /// Wave 16.1: RigLogic 52-channel hostile FACS clamping, viseme coarticulation & NeuralMorph determinism.
        #[test]
        fn prop_metahuman_riglogic_psd_bounds_and_viseme_coarticulation(
            controls_vec in prop::collection::vec(-0.5f32..1.5, FACS_CHANNEL_COUNT..=FACS_CHANNEL_COUNT),
            phonemes in prop::collection::vec(0usize..15, 1..12),
            durations in prop::collection::vec(0.02f32..0.4, 1..12),
            emotion_idx in 0usize..4,
            use_silu in any::<bool>(),
        ) {
            let mut controls = [0.0_f32; FACS_CHANNEL_COUNT];
            controls.copy_from_slice(&controls_vec);
            let res = check_metahuman_riglogic_psd_bounds_and_viseme_coarticulation(
                &controls,
                &phonemes,
                &durations,
                emotion_idx,
                use_silu,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 16.2: ContextualWarpTrack Hermite sync convergence and N-leg locomotor contralateral/group stability.
        #[test]
        fn prop_contextual_warp_hermite_sync_and_nleg_support_stability(
            init_pos in prop::array::uniform3(-30.0f32..30.0),
            target_pos in prop::array::uniform3(-30.0f32..30.0),
            init_yaw in -std::f32::consts::PI..std::f32::consts::PI,
            target_yaw in -std::f32::consts::PI..std::f32::consts::PI,
            sync_offset_pos in prop::array::uniform3(-2.5f32..2.5),
            sync_time in 0.15f32..1.5,
            loco_speed in 0.5f32..4.5,
            loco_yaw_rate in -1.2f32..1.2,
            use_spider in any::<bool>(),
            use_slope in any::<bool>(),
        ) {
            let res = check_contextual_warp_hermite_sync_and_nleg_support_stability(
                (init_pos, init_yaw),
                (target_pos, target_yaw),
                sync_offset_pos,
                sync_time,
                (loco_speed, loco_yaw_rate, use_spider, use_slope),
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 16.3: Chaos StrainDestructionGraph mass conservation and anchor connectivity.
        #[test]
        fn prop_chaos_strain_destruction_mass_conservation(
            impacts in prop::collection::vec(
                (
                    prop::array::uniform3(-2.5f32..2.5),
                    prop::array::uniform3(-280.0f32..280.0),
                    0.3f32..2.2,
                ),
                1..8,
            ),
        ) {
            let res = check_chaos_strain_destruction_mass_conservation(&impacts);
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 16.4: CoachworkCrushRig elastic yield gate and monotonic plastic dent bounds.
        #[test]
        fn prop_coachwork_crush_yield_gate_and_monotonic_plastic_dent(
            sub_zone in 0usize..8,
            sub_frac in 0.05f32..1.0,
            impacts in prop::collection::vec(
                (0usize..8, 100.0f32..120_000.0, prop::array::uniform3(-1.0f32..1.0)),
                1..8,
            ),
        ) {
            let res = check_coachwork_crush_yield_gate_and_monotonic_plastic_dent(
                sub_zone,
                sub_frac,
                &impacts,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 16.5: XPBD LRA geodesic tether bounds and PendulumWebTether zero-energy-gain radius bounds.
        #[test]
        fn prop_xpbd_lra_geodesic_tether_and_pendulum_web_energy(
            tether_scale in 0.9f32..1.4,
            gravity_y in -45.0f32..-3.0,
            wind in prop::array::uniform3(-30.0f32..30.0),
            rope_len in 8.0f32..50.0,
            tan_speed in 0.0f32..12.0,
        ) {
            let res = check_xpbd_lra_geodesic_tether_and_pendulum_web_energy(
                tether_scale,
                gravity_y,
                wind,
                rope_len,
                tan_speed,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 16.6: StormDrainageGrid non-negative film + hydroplane bounds & MetaSound modal/waveguide decay.
        #[test]
        fn prop_storm_drainage_non_negative_film_and_metasound_modal_decay(
            rainfall in 0.0f32..0.02,
            clog in 0.0f32..1.0,
            speed in 0.0f32..50.0,
            preset_idx in 0usize..6,
            strike_vel in 0.25f32..1.0,
            size_scale in 0.5f32..2.0,
            string_freq in 80.0f32..1000.0,
        ) {
            let res = check_storm_drainage_non_negative_film_and_metasound_modal_decay(
                rainfall,
                clog,
                speed,
                preset_idx,
                strike_vel,
                size_scale,
                string_freq,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 16.7: Iris BitPackWriter/Reader, Smallest-Three Quat48, Delta baseline compression & Prioritizer liveness.
        #[test]
        fn prop_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip(
            bit_entries in prop::collection::vec((1u8..=32u8, any::<u32>()), 1..24),
            raw_quat in prop::array::uniform4(-10.0f32..10.0),
            reserved_flag in any::<bool>(),
            base_pos in prop::array::uniform3(-400.0f32..400.0),
            delta_pos in prop::array::uniform3(-15.0f32..15.0),
            entity_id_u16 in any::<u16>(),
            flags_pair in (any::<u16>(), any::<u16>()),
        ) {
            let res = check_iris_smallest_three_quat_48_and_delta_bitpack_roundtrip(
                &bit_entries,
                raw_quat,
                reserved_flag,
                base_pos,
                delta_pos,
                entity_id_u16,
                flags_pair,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
