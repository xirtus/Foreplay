//! Track E Wave 14: Adversarial Verifier Proptest & Fuzz Suites (`src/wave14_suites.rs`).
//!
//! 8 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 92 -> 100 suites):
//! 1. `prop_assets_glb_hostile_corruption_never_panics` (`foreplay-assets::glb`)
//! 2. `prop_assets_bvh_hostile_fuzz_and_mixamo_24_bounds` (`foreplay-assets::bvh`)
//! 3. `prop_assets_mod_overlay_vfs_delta_patch_and_tombstones` (`foreplay-assets::mod_vfs`)
//! 4. `prop_assets_oracle_trace_jsonl_first_divergence_exactness` (`foreplay-assets::oracle_trace`)
//! 5. `prop_player_fscn_hydration_bit_determinism` (`foreplay-player::hydration`)
//! 6. `prop_fighter3d_guard_crush_sidestep_and_juggle_proration` (`foreplay-abilities::fighter3d`)
//! 7. `prop_tactical_hotswap_momentum_preservation_and_fatal_autoswap` (`foreplay-ai::tactical_hotswap`)
//! 8. `prop_grandv_range_streamer_128kib_boot_and_pinned_lru` (`foreplay-export::range_streamer`)

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::Vec3;
use foreplay_abilities::fighter3d::{
    ArenaBounds3d, AttackHeight, ExchangeResultKind, Fighter3dState, GuardPosture,
    JuggleScalingConfig, MoveFrameSpec, SidestepDirection8, resolve_exchange,
};
use foreplay_ai::EntityId;
use foreplay_ai::tactical_hotswap::{
    TacticalHotswapConfig, TacticalUnitClass, TacticalUnitState, UnitControlMode, UnitFaction,
    UnitPossessionDirector,
};
use foreplay_assets::bvh::{
    MIXAMO_24_BONE_COUNT, MIXAMO_24_BONE_NAMES, evaluate_frame_world_positions,
    map_bvh_to_mixamo_24, parse_bvh,
};
use foreplay_assets::glb::load_glb_or_gltf_bytes;
use foreplay_assets::mod_vfs::{ModLayer, ModOverlayVfs, RecordOverlayStatus};
use foreplay_assets::oracle_trace::{
    OracleTolerance, OracleTraceSample, decode_trace_jsonl, encode_trace_jsonl,
    verify_trace_within_tolerance,
};
use foreplay_export::range_streamer::{
    BOOT_CRITICAL_MAX_BYTES, BrowserStreamCache, ByteRangeSlice, ChunkedRangeManifest,
    RangePartitionConfig, RangeStreamError, StreamPriorityTier,
};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_player::hydration::HydratedGameSession;

use crate::VerificationReceipt;

// ============================================================================
// Suite 93 (Wave 14.1): Hostile GLB / glTF Byte Corruption Never Panics
// ============================================================================

fn build_minimal_valid_glb() -> Vec<u8> {
    let json = br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"name":"Root"}]}"#;
    let json_padded_len = (json.len() + 3) & !3;
    let total_len = 12 + 8 + json_padded_len;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_padded_len as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(json);
    while out.len() < total_len {
        out.push(b' ');
    }
    out
}

/// Feeds arbitrary corrupted byte slices and mutated GLB headers into [`load_glb_or_gltf_bytes`]
/// and verifies it never panics and safely validates any successfully parsed asset.
pub fn check_assets_glb_hostile_corruption_never_panics(
    raw_bytes: &[u8],
    corrupt_offset: usize,
    corrupt_xor: u8,
) -> Result<(), String> {
    if let Ok(asset) = load_glb_or_gltf_bytes(raw_bytes) {
        let mats = asset.compute_node_world_matrices();
        if mats.len() != asset.nodes.len() {
            return Err("compute_node_world_matrices length mismatch".into());
        }
        let _scene = asset.to_ir_scene(Some("FuzzGlb"));
    }

    let mut mutated = build_minimal_valid_glb();
    if !mutated.is_empty() {
        let idx = corrupt_offset % mutated.len();
        mutated[idx] ^= corrupt_xor;
        if let Ok(asset) = load_glb_or_gltf_bytes(&mutated) {
            let mats = asset.compute_node_world_matrices();
            if mats.len() != asset.nodes.len() {
                return Err("mutated GLB compute_node_world_matrices length mismatch".into());
            }
        }
    }

    Ok(())
}

pub fn verify_assets_glb_hostile_corruption_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let valid_glb = build_minimal_valid_glb();
    let payloads: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"glTF".to_vec(),
        b"glTF\x02\x00\x00\x00\xff\xff\xff\xff".to_vec(),
        b"{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":999999,\"uri\":\"data:application/octet-stream;base64,AA==\"}]}".to_vec(),
        b"{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":4,\"uri\":\"external.bin\"}]}".to_vec(),
        valid_glb.clone(),
    ];

    for (i, payload) in payloads.iter().enumerate() {
        cases_executed += 1;
        if check_assets_glb_hostile_corruption_never_panics(payload, i * 7, 0xA5).is_err() {
            invariants_held = false;
        }
    }
    for offset in 0..valid_glb.len() {
        cases_executed += 1;
        if check_assets_glb_hostile_corruption_never_panics(&valid_glb[..offset], offset, 0xFF)
            .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave14_assets_glb_hostile_corruption_never_panics".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 94 (Wave 14.2): BVH Hostile Fuzz & Mixamo 24-Bone Bounds
// ============================================================================

/// Verifies that arbitrary hostile strings never panic [`parse_bvh`], and valid BVH clips
/// remap strictly within `< 24` Mixamo bone indices with finite FK world positions.
pub fn check_assets_bvh_hostile_fuzz_and_mixamo_24_bounds(
    hostile_bvh: &str,
    joint_subset_mask: u32,
    frame_count: usize,
    root_x: f32,
    angle_deg: f32,
) -> Result<(), String> {
    // 1. Hostile arbitrary text never panics.
    let _ = parse_bvh(hostile_bvh);
    let prefix_attack = format!("HIERARCHY\nROOT Hips\n{{\n{hostile_bvh}");
    let _ = parse_bvh(&prefix_attack);

    // 2. Valid synthetic BVH with arbitrary Mixamo/CMU/Bandai-style joint subset.
    let candidate_names = [
        "mixamorig:Spine",
        "Spine1",
        "Chest",
        "Neck",
        "Head",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightShoulder",
        "RightArm",
        "RightForeArm",
        "RightHand",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToeBase",
        "UnknownAccessoryJoint",
        "WeaponSocket",
    ];

    let mut selected = Vec::new();
    for (idx, name) in candidate_names.iter().enumerate() {
        if ((joint_subset_mask >> (idx % 24)) & 1) == 1 {
            selected.push(*name);
        }
    }
    if selected.is_empty() {
        selected.push("LeftArm");
        selected.push("RightFoot");
    }

    let mut bvh = String::from(
        "HIERARCHY\nROOT Hips\n{\n\tOFFSET 0.0 1.0 0.0\n\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n",
    );
    for name in &selected {
        bvh.push_str(&format!(
            "\tJOINT {name}\n\t{{\n\t\tOFFSET 0.1 0.1 0.0\n\t\tCHANNELS 3 Zrotation Yrotation Xrotation\n\t}}\n"
        ));
    }
    bvh.push_str("}\nMOTION\n");

    let frames = frame_count.clamp(1, 16);
    bvh.push_str(&format!("Frames: {frames}\nFrame Time: 0.0166667\n"));
    let rx = if root_x.is_finite() {
        root_x.clamp(-100.0, 100.0)
    } else {
        0.0
    };
    let ang = if angle_deg.is_finite() {
        angle_deg.clamp(-180.0, 180.0)
    } else {
        0.0
    };
    for f in 0..frames {
        bvh.push_str(&format!(
            "{:.4} 1.0 0.0 {:.4} 0.0 0.0",
            rx + (f as f32) * 0.05,
            ang
        ));
        for _ in &selected {
            bvh.push_str(&format!(" {:.4} 0.0 0.0", ang * 0.5));
        }
        bvh.push('\n');
    }

    let clip = parse_bvh(&bvh).map_err(|e| format!("valid synthetic BVH failed: {e}"))?;
    let mapping = map_bvh_to_mixamo_24(&clip);

    if mapping.bvh_joint_to_mixamo.len() != clip.joints.len() {
        return Err("bvh_joint_to_mixamo length mismatch".into());
    }

    let mut seen_slots = BTreeSet::new();
    for (bvh_idx, slot_opt) in mapping.bvh_joint_to_mixamo.iter().enumerate() {
        if let Some(slot) = *slot_opt {
            if slot >= MIXAMO_24_BONE_COUNT {
                return Err(format!(
                    "Mixamo bone index {slot} >= MIXAMO_24_BONE_COUNT ({MIXAMO_24_BONE_COUNT})"
                ));
            }
            if !seen_slots.insert(slot) {
                return Err(format!("Duplicate Mixamo bone slot {slot} mapped"));
            }
            if mapping.mixamo_to_bvh_joint[slot] != Some(bvh_idx) {
                return Err(format!(
                    "Asymmetric Mixamo mapping at bvh_idx={bvh_idx}, slot={slot}"
                ));
            }
            let mixamo_name = MIXAMO_24_BONE_NAMES[slot];
            if mapping.mixamo_name_for_bvh_joint(bvh_idx) != Some(mixamo_name) {
                return Err("mixamo_name_for_bvh_joint mismatch".into());
            }
        }
    }

    for (slot, bvh_opt) in mapping.mixamo_to_bvh_joint.iter().enumerate() {
        if let Some(bvh_idx) = *bvh_opt {
            if bvh_idx >= clip.joints.len() {
                return Err(format!(
                    "mixamo_to_bvh_joint[{slot}] out of bounds: {bvh_idx}"
                ));
            }
            if mapping.bvh_joint_to_mixamo[bvh_idx] != Some(slot) {
                return Err("Reverse Mixamo mapping mismatch".into());
            }
        }
    }

    for f in 0..clip.frames.len() {
        let positions = evaluate_frame_world_positions(&clip, f);
        if positions.len() != clip.joints.len() {
            return Err("evaluate_frame_world_positions length mismatch".into());
        }
        for p in positions {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(format!("Non-finite FK world position: {p:?}"));
            }
        }
    }

    Ok(())
}

pub fn verify_assets_bvh_hostile_fuzz_and_mixamo_24_bounds_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let hostile_samples = [
        "",
        "HIERARCHY",
        "HIERARCHY\nROOT",
        "HIERARCHY\nROOT Hips\n{\n\tOFFSET nan 0 0\n}",
        "HIERARCHY\nROOT Hips\n{\n\tOFFSET 0 0 0\n\tCHANNELS 99 Xposition\n}\nMOTION\nFrames: -5\nFrame Time: inf\n",
        "HIERARCHY\nROOT A\n{\n\tOFFSET 0 0 0\n\tCHANNELS 1 Xrotation\n\tEnd Site\n\t{\n\t\tOFFSET 1 2\n\t}\n}\n",
    ];
    for (i, sample) in hostile_samples.iter().enumerate() {
        cases_executed += 1;
        if check_assets_bvh_hostile_fuzz_and_mixamo_24_bounds(
            sample,
            0x00FF_FFFF >> (i * 2),
            1 + (i % 5),
            i as f32 * 0.5,
            i as f32 * 15.0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave14_assets_bvh_hostile_fuzz_and_mixamo_24_bounds".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 95 (Wave 14.3): ModOverlayVfs Delta Patching & Tombstones
// ============================================================================

/// Validates that [`ModOverlayVfs::override_field`] preserves untouched fields from lower layers,
/// tracks per-field layer provenance, and tombstones completely hide deleted records until re-inserted.
pub fn check_assets_mod_overlay_vfs_delta_patch_and_tombstones(
    base_damage: i64,
    base_weight: f64,
    patched_damage: i64,
    tombstone_in_mod2: bool,
    resurrect_in_mod3: bool,
) -> Result<(), String> {
    let mut vfs = ModOverlayVfs::new();
    let mut base = ModLayer::new("base");
    let mut dlc = ModLayer::new("dlc_balance");
    let mut mod2 = ModLayer::new("user_mod_tombstone");
    let mut mod3 = ModLayer::new("user_mod_resurrect");

    let base_w = if base_weight.is_finite() {
        base_weight.clamp(0.1, 500.0)
    } else {
        5.0
    };

    let mut base_fields = BTreeMap::new();
    base_fields.insert("damage".to_string(), IrValue::I64(base_damage));
    base_fields.insert("weight".to_string(), IrValue::F64(base_w));
    base_fields.insert("material".to_string(), IrValue::String("steel".into()));
    base.insert_record("sword_iron", "Weapon", base_fields);
    base.insert_file("res://weapons/sword.fscn", b"base_payload".to_vec())
        .map_err(|e| e.to_string())?;

    // Delta patch only `damage`; `weight` and `material` must remain untouched from `base`.
    dlc.override_field("sword_iron", "damage", IrValue::I64(patched_damage));

    if tombstone_in_mod2 {
        mod2.tombstone_delete("sword_iron");
        mod2.tombstone_delete_file("res://weapons/sword.fscn")
            .map_err(|e| e.to_string())?;
    }
    if resurrect_in_mod3 {
        let mut res_fields = BTreeMap::new();
        res_fields.insert(
            "damage".to_string(),
            IrValue::I64(patched_damage.saturating_add(10)),
        );
        res_fields.insert("material".to_string(), IrValue::String("mythril".into()));
        mod3.insert_record("sword_iron", "Weapon", res_fields);
        mod3.insert_file("res://weapons/sword.fscn", b"mythril_payload".to_vec())
            .map_err(|e| e.to_string())?;
    }

    vfs.push_layer(base).map_err(|e| e.to_string())?;
    vfs.push_layer(dlc).map_err(|e| e.to_string())?;
    vfs.push_layer(mod2).map_err(|e| e.to_string())?;
    vfs.push_layer(mod3).map_err(|e| e.to_string())?;

    if tombstone_in_mod2 && !resurrect_in_mod3 {
        if vfs.resolve_record("sword_iron").is_some() {
            return Err("Tombstoned record still resolved as active!".into());
        }
        if !matches!(
            vfs.record_status("sword_iron"),
            RecordOverlayStatus::Tombstoned { ref deleted_by_layer } if deleted_by_layer == "user_mod_tombstone"
        ) {
            return Err("Record status did not report Tombstoned by user_mod_tombstone".into());
        }
        if vfs.winning_layer_of_record("sword_iron").is_some()
            || vfs.winning_layer_of_field("sword_iron", "damage").is_some()
        {
            return Err("Tombstoned record still reported winning layer".into());
        }
        if vfs.resolve_file("res://weapons/sword.fscn").is_some() {
            return Err("Tombstoned file still resolved!".into());
        }
    } else if !tombstone_in_mod2 && !resurrect_in_mod3 {
        let rec = vfs
            .resolve_record("sword_iron")
            .ok_or_else(|| "Delta-patched record missing".to_string())?;
        if rec.fields.get("damage") != Some(&IrValue::I64(patched_damage)) {
            return Err("Delta override_field did not update `damage`".into());
        }
        if rec.fields.get("weight") != Some(&IrValue::F64(base_w)) {
            return Err("Delta override_field clobbered untouched `weight`".into());
        }
        if rec.fields.get("material") != Some(&IrValue::String("steel".into())) {
            return Err("Delta override_field clobbered untouched `material`".into());
        }
        if vfs.winning_layer_of_field("sword_iron", "damage") != Some("dlc_balance") {
            return Err("damage provenance should be dlc_balance".into());
        }
        if vfs.winning_layer_of_field("sword_iron", "weight") != Some("base") {
            return Err("untouched weight provenance should remain base".into());
        }
        if vfs.resolve_file("res://weapons/sword.fscn") != Some(b"base_payload".as_slice()) {
            return Err("Untouched file payload mismatch".into());
        }
    } else {
        // Resurrected in mod3.
        let rec = vfs
            .resolve_record("sword_iron")
            .ok_or_else(|| "Resurrected record missing".to_string())?;
        if rec.winning_layer != "user_mod_resurrect" {
            return Err("Resurrected record winning_layer mismatch".into());
        }
        if rec.fields.get("material") != Some(&IrValue::String("mythril".into())) {
            return Err("Resurrected record field mismatch".into());
        }
        if vfs.resolve_file("res://weapons/sword.fscn") != Some(b"mythril_payload".as_slice()) {
            return Err("Resurrected file payload mismatch".into());
        }
    }

    // Load-order digest is deterministic across repeated queries.
    if vfs.load_order_digest() != vfs.load_order_digest() {
        return Err("load_order_digest is non-deterministic".into());
    }

    Ok(())
}

pub fn verify_assets_mod_overlay_vfs_delta_patch_and_tombstones_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for tomb in [false, true] {
        for res in [false, true] {
            for idx in 0..4 {
                cases_executed += 1;
                if check_assets_mod_overlay_vfs_delta_patch_and_tombstones(
                    10 + idx,
                    2.5 + idx as f64,
                    40 + idx,
                    tomb,
                    res,
                )
                .is_err()
                {
                    invariants_held = false;
                }
            }
        }
    }
    VerificationReceipt {
        suite_name: "wave14_assets_mod_overlay_vfs_delta_patch_and_tombstones".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 96 (Wave 14.4): Oracle Trace JSONL Roundtrip & First-Divergence Exactness
// ============================================================================

/// Verifies JSONL encode/decode roundtrip fidelity and that injecting a perturbation at frame `k`
/// causes [`verify_trace_within_tolerance`] to report `first_divergent_frame == Some(k)`.
pub fn check_assets_oracle_trace_jsonl_first_divergence_exactness(
    frame_count: usize,
    diverge_idx: usize,
    perturb_kind: u8,
    eps: f32,
) -> Result<(), String> {
    let n = frame_count.clamp(2, 64);
    let k = diverge_idx % n;
    let tol_eps = if eps.is_finite() {
        eps.clamp(1e-5, 0.05)
    } else {
        1e-4
    };

    let mut golden = Vec::with_capacity(n);
    for i in 0..n {
        let fi = i as u64;
        let t = i as f32 * 0.016;
        golden.push(
            OracleTraceSample::new(
                fi,
                [t, 1.0 + t * 0.5, -t],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.5, -1.0],
            )
            .with_state_tag(if i % 2 == 0 { "ground" } else { "air" })
            .with_scalar("stamina", 100.0 - i as f32),
        );
    }

    let jsonl = encode_trace_jsonl(&golden).map_err(|e| format!("encode_trace_jsonl: {e}"))?;
    let decoded = decode_trace_jsonl(&jsonl).map_err(|e| format!("decode_trace_jsonl: {e}"))?;
    if decoded != golden {
        return Err("JSONL encode/decode roundtrip mismatch".into());
    }

    let tol = OracleTolerance::uniform(tol_eps);
    let exact_report = verify_trace_within_tolerance(&golden, &decoded, &tol);
    if !exact_report.passed
        || exact_report.first_divergent_frame.is_some()
        || exact_report.matched_frames != n
    {
        return Err(format!(
            "Unperturbed JSONL trace did not pass cleanly: {exact_report:?}"
        ));
    }

    // Inject perturbation strictly at frame index k.
    let mut candidate = decoded;
    let delta = tol_eps * 4.0 + 0.01;
    match perturb_kind % 4 {
        0 => candidate[k].pos[0] += delta,
        1 => candidate[k].lin_vel[1] += delta,
        2 => {
            candidate[k].state_tag = Some("diverged_state".to_string());
        }
        _ => {
            candidate[k]
                .custom_scalars
                .insert("stamina".to_string(), 9999.0);
        }
    }

    let report = verify_trace_within_tolerance(&golden, &candidate, &tol);
    if report.passed {
        return Err("Perturbed trace unexpectedly passed!".into());
    }
    if report.first_divergent_frame != Some(k as u64) {
        return Err(format!(
            "Expected first_divergent_frame == Some({k}), got {:?}",
            report.first_divergent_frame
        ));
    }
    if report.matched_frames != n - 1 {
        return Err(format!(
            "Expected matched_frames == {}, got {}",
            n - 1,
            report.matched_frames
        ));
    }

    Ok(())
}

pub fn verify_assets_oracle_trace_jsonl_first_divergence_exactness_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for n in [4usize, 12, 32] {
        for k in [0usize, 1, n / 2, n - 1] {
            for kind in 0..4u8 {
                cases_executed += 1;
                if check_assets_oracle_trace_jsonl_first_divergence_exactness(n, k, kind, 1e-4)
                    .is_err()
                {
                    invariants_held = false;
                }
            }
        }
    }
    VerificationReceipt {
        suite_name: "wave14_assets_oracle_trace_jsonl_first_divergence_exactness".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 97 (Wave 14.5): Player FSCN Hydration Bit-Determinism & Telemetry Bounds
// ============================================================================

fn build_hydrated_test_scene(wind_speed: f64, solar_hour: f64, pop_impulse: f64) -> IrScene {
    let mut scene = IrScene::new("Wave14HydrationDistrict");
    let root_id = NodeId::new(1, 1).unwrap();
    let skater_id = NodeId::new(2, 1).unwrap();
    let water_id = NodeId::new(3, 1).unwrap();
    let sky_id = NodeId::new(4, 1).unwrap();
    let noir_id = NodeId::new(5, 1).unwrap();
    let cam_id = NodeId::new(6, 1).unwrap();

    scene.nodes.insert(
        root_id,
        IrNode {
            id: root_id,
            name: "Root".into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: Vec::new(),
        },
    );
    scene.nodes.insert(
        skater_id,
        IrNode {
            id: skater_id,
            name: "PlayerSkater".into(),
            class_name: "SkateController".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: BTreeMap::from([("position".into(), IrValue::Vec3([0.0, 0.5, 0.0]))]),
            groups: vec!["skaters".into()],
        },
    );
    scene.nodes.insert(
        water_id,
        IrNode {
            id: water_id,
            name: "HarborOcean".into(),
            class_name: "OceanWater3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: BTreeMap::from([
                ("position".into(), IrValue::Vec3([0.0, 0.0, 0.0])),
                ("wind_speed".into(), IrValue::F64(wind_speed)),
            ]),
            groups: vec!["water".into()],
        },
    );
    scene.nodes.insert(
        sky_id,
        IrNode {
            id: sky_id,
            name: "SkyClock".into(),
            class_name: "WorldEnvironment".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: BTreeMap::from([("solar_time_hours".into(), IrValue::F64(solar_hour))]),
            groups: vec!["sky".into()],
        },
    );
    scene.nodes.insert(
        noir_id,
        IrNode {
            id: noir_id,
            name: "NoirAtmosphere".into(),
            class_name: "NoirAtmosphere3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: BTreeMap::from([("rain_intensity".into(), IrValue::F64(0.6))]),
            groups: vec!["noir".into()],
        },
    );
    scene.nodes.insert(
        cam_id,
        IrNode {
            id: cam_id,
            name: "FollowCam".into(),
            class_name: "Camera3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: BTreeMap::from([("arm_length".into(), IrValue::F64(5.5))]),
            groups: Vec::new(),
        },
    );

    scene
        .feel_overrides
        .insert("skate.pop_impulse".into(), pop_impulse);
    scene
        .feel_overrides
        .insert("water.wind_speed".into(), wind_speed);
    scene
}

/// Validates that hydrating two independent [`HydratedGameSession`] instances from `.fscn` text
/// and stepping both for `N` `120 Hz` ticks yields bit-identical `state_hash_u64` and finite
/// camera, water, and sky telemetry.
pub fn check_player_fscn_hydration_bit_determinism(
    ticks: u32,
    wind_speed: f64,
    solar_hour: f64,
    pop_impulse: f64,
) -> Result<(), String> {
    let w = if wind_speed.is_finite() {
        wind_speed.clamp(0.0, 35.0)
    } else {
        8.0
    };
    let hr = if solar_hour.is_finite() {
        solar_hour.clamp(0.0, 24.0)
    } else {
        12.0
    };
    let pop = if pop_impulse.is_finite() {
        pop_impulse.clamp(2.0, 15.0)
    } else {
        5.5
    };
    let n = ticks.clamp(1, 240);

    let scene = build_hydrated_test_scene(w, hr, pop);
    let fscn_text = scene.to_fscn_string();

    let mut s1 = HydratedGameSession::from_fscn_str(&fscn_text)
        .map_err(|e| format!("from_fscn_str #1 failed: {e}"))?;
    let mut s2 = HydratedGameSession::from_fscn_str(&fscn_text)
        .map_err(|e| format!("from_fscn_str #2 failed: {e}"))?;

    let r1 = s1.run_headless_ticks(n);
    let r2 = s2.run_headless_ticks(n);

    if r1.state_hash_u64 != r2.state_hash_u64 || r1 != r2 {
        return Err(format!(
            "HydratedGameSession non-deterministic: hash1={:#x} vs hash2={:#x}",
            r1.state_hash_u64, r2.state_hash_u64
        ));
    }
    if r1.frame_count != u64::from(n) {
        return Err(format!("frame_count {} != {n}", r1.frame_count));
    }
    for c in r1.camera_pos {
        if !c.is_finite() {
            return Err(format!("Non-finite camera_pos: {:?}", r1.camera_pos));
        }
    }
    match r1.water_height_at_origin {
        Some(wh) if wh.is_finite() => {}
        other => {
            return Err(format!(
                "Expected finite water_height_at_origin, got {other:?}"
            ));
        }
    }
    match r1.sky_daylight_factor {
        Some(dl) if dl.is_finite() && (0.0..=1.0).contains(&dl) => {}
        other => {
            return Err(format!(
                "Expected sky_daylight_factor in [0,1], got {other:?}"
            ));
        }
    }

    Ok(())
}

pub fn verify_player_fscn_hydration_bit_determinism_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..12u32 {
        cases_executed += 1;
        if check_player_fscn_hydration_bit_determinism(
            15 + i * 10,
            2.0 + f64::from(i) * 2.5,
            (f64::from(i) * 2.0) % 24.0,
            4.0 + f64::from(i % 5),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave14_player_fscn_hydration_bit_determinism".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 98 (Wave 14.6): Fighter3D Guard Crush, Sidestep & Juggle Proration
// ============================================================================

/// Validates that [`Fighter3dState`] `CrouchingGuard` crushes `High`/`Throw`, `StandingGuard`
/// blocks `Mid`, lateral `Sidestep3d` evades non-homing attacks, and [`JuggleScalingConfig`]
/// proration always stays in `[min_scale, 1.0]`.
pub fn check_fighter3d_guard_crush_sidestep_and_juggle_proration(
    damage: f64,
    min_scale: f64,
    juggle_hit_index: u16,
    sidestep_dir_idx: u8,
) -> Result<(), String> {
    let dmg = if damage.is_finite() {
        damage.clamp(1.0, 120.0)
    } else {
        20.0
    };
    let clamped_min = if min_scale.is_finite() {
        min_scale.clamp(0.01, 1.0)
    } else {
        0.15
    };

    // 1. CrouchingGuard crushes High and Throw.
    for height in [AttackHeight::High, AttackHeight::Throw] {
        let mut atk = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
        let mut def = Fighter3dState::new(2, [1.2, 0.0, 0.0], [-1.0, 0.0], 175.0);
        def.set_guard(Some(GuardPosture::Crouching))
            .map_err(|e| e.to_string())?;
        let spec = MoveFrameSpec {
            height,
            damage: dmg,
            reach_m: 2.5,
            ..MoveFrameSpec::default()
        };
        let res = resolve_exchange(&mut atk, &mut def, &spec, 0, None);
        if !matches!(res.kind, ExchangeResultKind::DuckedHighOrThrow) {
            return Err(format!(
                "CrouchingGuard failed to crush {height:?}: {:?}",
                res.kind
            ));
        }
        if (def.health - 175.0).abs() > 1e-9 {
            return Err("Crushed attack dealt damage to crouching defender".into());
        }
    }

    // 2. StandingGuard blocks Mid (and High / SpecialMid).
    for height in [
        AttackHeight::Mid,
        AttackHeight::High,
        AttackHeight::SpecialMid,
    ] {
        let mut atk = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
        let mut def = Fighter3dState::new(2, [1.2, 0.0, 0.0], [-1.0, 0.0], 175.0);
        def.set_guard(Some(GuardPosture::Standing))
            .map_err(|e| e.to_string())?;
        let spec = MoveFrameSpec {
            height,
            damage: dmg,
            chip_damage: 0.0,
            reach_m: 2.5,
            ..MoveFrameSpec::default()
        };
        let res = resolve_exchange(&mut atk, &mut def, &spec, 0, None);
        if !matches!(
            res.kind,
            ExchangeResultKind::Blocked {
                guard_used: GuardPosture::Standing,
                ..
            }
        ) {
            return Err(format!(
                "StandingGuard failed to block {height:?}: {:?}",
                res.kind
            ));
        }
    }

    // 3. Lateral Sidestep3d evades linear (!is_homing) attacks, while homing attacks track.
    let lateral_dirs = [
        SidestepDirection8::Foreground,
        SidestepDirection8::Background,
        SidestepDirection8::ForwardForeground,
        SidestepDirection8::ForwardBackground,
        SidestepDirection8::BackwardForeground,
        SidestepDirection8::BackwardBackground,
    ];
    let dir = lateral_dirs[sidestep_dir_idx as usize % lateral_dirs.len()];
    let mut atk = Fighter3dState::new(1, [0.0, 0.0, 0.0], [1.0, 0.0], 175.0);
    let mut def = Fighter3dState::new(2, [1.2, 0.0, 0.0], [-1.0, 0.0], 175.0);
    def.start_sidestep(dir).map_err(|e| e.to_string())?;
    // Advance into active evasion window (evade_start_frame = 2).
    for _ in 0..3 {
        def.step_frame(Some(atk.position), None);
    }
    let linear_mid = MoveFrameSpec {
        height: AttackHeight::Mid,
        is_homing: false,
        damage: dmg,
        reach_m: 3.0,
        ..MoveFrameSpec::default()
    };
    let evaded = resolve_exchange(&mut atk, &mut def, &linear_mid, 0, None);
    if !matches!(evaded.kind, ExchangeResultKind::EvadedBySidestep) {
        return Err(format!(
            "Lateral sidestep {dir:?} failed to evade linear attack: {:?}",
            evaded.kind
        ));
    }

    let homing_mid = MoveFrameSpec {
        is_homing: true,
        ..linear_mid
    };
    let tracked = resolve_exchange(&mut atk, &mut def, &homing_mid, 0, None);
    if !matches!(tracked.kind, ExchangeResultKind::Hit { .. }) {
        return Err(format!(
            "Homing attack failed to hit sidestepping defender: {:?}",
            tracked.kind
        ));
    }

    // 4. Juggle proration bounds [min_scale, 1.0].
    let cfg = JuggleScalingConfig {
        hit_scales: vec![1.0, 0.70, 0.50, 0.40, 0.30, 0.20],
        min_scale: clamped_min,
    };
    let scale = cfg.scale_for_hit(juggle_hit_index);
    if !scale.is_finite() || scale < clamped_min - 1e-12 || scale > 1.0 + 1e-12 {
        return Err(format!(
            "Juggle scale {scale} out of [{clamped_min}, 1.0] at hit {juggle_hit_index}"
        ));
    }

    // Also verify multi-hit aerial juggle exchange respects [min_scale, 1.0].
    let mut juggler = Fighter3dState::new(10, [0.0, 0.0, 0.0], [1.0, 0.0], 200.0);
    let mut victim = Fighter3dState::new(11, [1.0, 0.0, 0.0], [-1.0, 0.0], 500.0);
    victim.config.juggle_scaling = cfg;
    let launcher = MoveFrameSpec {
        height: AttackHeight::Mid,
        launches_on_normal_hit: true,
        damage: dmg,
        reach_m: 10.0,
        pushback_distance: 0.1,
        ..MoveFrameSpec::default()
    };
    let arena = ArenaBounds3d::Octagon { radius: 20.0 };
    let r0 = resolve_exchange(&mut juggler, &mut victim, &launcher, 0, Some(&arena));
    if !matches!(r0.kind, ExchangeResultKind::Hit { launched: true, .. }) {
        return Err("Launcher failed to launch victim".into());
    }
    for _ in 0..8 {
        let r_air = resolve_exchange(&mut juggler, &mut victim, &launcher, 0, Some(&arena));
        if let ExchangeResultKind::Hit { damage_scale, .. } = r_air.kind {
            if !damage_scale.is_finite()
                || damage_scale < clamped_min - 1e-12
                || damage_scale > 1.0 + 1e-12
            {
                return Err(format!(
                    "Aerial juggle damage_scale {damage_scale} out of [{clamped_min}, 1.0]"
                ));
            }
        } else {
            return Err(format!("Expected juggle Hit, got {:?}", r_air.kind));
        }
    }

    Ok(())
}

pub fn verify_fighter3d_guard_crush_sidestep_and_juggle_proration_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24u16 {
        cases_executed += 1;
        if check_fighter3d_guard_crush_sidestep_and_juggle_proration(
            5.0 + f64::from(i) * 3.0,
            0.05 + f64::from(i % 6) * 0.05,
            i,
            i as u8,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave14_fighter3d_guard_crush_sidestep_and_juggle_proration".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 99 (Wave 14.7): Tactical Hotswap Momentum Preservation & Fatal Autoswap
// ============================================================================

/// Validates that [`UnitPossessionDirector::hotswap_to_unit`] preserves target unit velocity,
/// heading, and cooldowns bit-for-bit, and fatal damage auto-swaps to a living squadmate when
/// one exists.
pub fn check_tactical_hotswap_momentum_preservation_and_fatal_autoswap(
    vel_a: [f32; 3],
    vel_b: [f32; 3],
    vel_c: [f32; 3],
    cd_b: (f32, f32),
    squad_size: usize,
) -> Result<(), String> {
    let sanitize_vel = |v: [f32; 3]| -> Vec3 {
        Vec3::new(
            if v[0].is_finite() {
                v[0].clamp(-40.0, 40.0)
            } else {
                0.0
            },
            if v[1].is_finite() {
                v[1].clamp(-40.0, 40.0)
            } else {
                0.0
            },
            if v[2].is_finite() {
                v[2].clamp(-40.0, 40.0)
            } else {
                0.0
            },
        )
    };

    let va = sanitize_vel(vel_a);
    let vb = sanitize_vel(vel_b);
    let vc = sanitize_vel(vel_c);
    let w_cd = if cd_b.0.is_finite() {
        cd_b.0.clamp(0.0, 10.0)
    } else {
        0.5
    };
    let a_cd = if cd_b.1.is_finite() {
        cd_b.1.clamp(0.0, 20.0)
    } else {
        1.0
    };

    let mut director = UnitPossessionDirector::new(TacticalHotswapConfig {
        auto_swap_on_fatal: true,
        ..TacticalHotswapConfig::default()
    });

    let count = squad_size.clamp(2, 5);
    let velocities = [va, vb, vc, va * 0.5, vb * 0.5];
    let classes = [
        TacticalUnitClass::RifleGrunt,
        TacticalUnitClass::HeavyTank,
        TacticalUnitClass::GunshipHeli,
        TacticalUnitClass::BazookaVet,
        TacticalUnitClass::Artillery,
    ];

    for idx in 0..count {
        let id = EntityId((idx + 1) as u64);
        let mut unit = TacticalUnitState::new(
            id,
            classes[idx],
            UnitFaction::Friendly,
            Vec3::new(idx as f32 * 10.0, 0.0, 0.0),
        )
        .with_kinematics(velocities[idx], Vec3::new(1.0, 0.0, (idx as f32) * 0.2));
        if idx == 1 {
            unit = unit.with_cooldowns(w_cd, a_cd);
        }
        director.spawn_unit(unit);
    }

    let id_a = EntityId(1);
    let id_b = EntityId(2);

    director
        .hotswap_to_unit(id_a)
        .map_err(|e| format!("initial hotswap_to_unit(A) failed: {e}"))?;
    let outcome = director
        .hotswap_to_unit(id_b)
        .map_err(|e| format!("hotswap_to_unit(B) failed: {e}"))?;

    if outcome.vacated_unit != Some(id_a) || outcome.possessed_unit != id_b {
        return Err(format!("Unexpected hotswap outcome: {outcome:?}"));
    }
    if !(0.0..=1.0).contains(&outcome.camera_alpha) {
        return Err(format!(
            "camera_alpha out of [0,1]: {}",
            outcome.camera_alpha
        ));
    }

    let unit_b = director.unit(id_b).ok_or("unit_b missing")?;
    if unit_b.velocity != vb {
        return Err(format!(
            "hotswap_to_unit altered target velocity: {:?} != {vb:?}",
            unit_b.velocity
        ));
    }
    if (unit_b.weapon_cooldown_secs - w_cd).abs() > 1e-6
        || (unit_b.ability_cooldown_secs - a_cd).abs() > 1e-6
    {
        return Err("hotswap_to_unit altered target cooldowns".into());
    }
    if unit_b.control_mode != UnitControlMode::PlayerPossessed {
        return Err("Target unit not marked PlayerPossessed".into());
    }

    let unit_a = director.unit(id_a).ok_or("unit_a missing")?;
    if unit_a.velocity != va || unit_a.control_mode != UnitControlMode::AutonomousAi {
        return Err("Vacated unit A lost momentum or AutonomousAi state".into());
    }

    // Fatal damage to currently possessed unit auto-swaps while living squadmates remain.
    let mut current_id = id_b;
    for remaining_after in (1..count).rev() {
        let hp = director.unit(current_id).ok_or("current missing")?.health;
        let dmg_out = director
            .apply_damage(current_id, hp + 50.0)
            .map_err(|e| format!("apply_damage failed: {e}"))?;
        if !dmg_out.destroyed || dmg_out.squad_wiped {
            return Err(format!(
                "Expected destroyed & not wiped with {remaining_after} living, got {dmg_out:?}"
            ));
        }
        let next_id = dmg_out
            .emergency_swapped_to
            .ok_or("Fatal damage failed to emergency auto-swap to living squadmate")?;
        if next_id == current_id || director.possessed_unit != Some(next_id) {
            return Err("Emergency auto-swap selected dead unit or desynced possessed_unit".into());
        }
        current_id = next_id;
    }

    // Killing the last remaining friendly unit sets squad_wiped = true.
    let last_hp = director.unit(current_id).ok_or("last missing")?.health;
    let final_out = director
        .apply_damage(current_id, last_hp + 50.0)
        .map_err(|e| format!("final apply_damage failed: {e}"))?;
    if !final_out.destroyed || !final_out.squad_wiped || final_out.emergency_swapped_to.is_some() {
        return Err(format!("Final squad wipe invariant failed: {final_out:?}"));
    }

    Ok(())
}

pub fn verify_tactical_hotswap_momentum_preservation_and_fatal_autoswap_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for sz in 2..=5 {
        for i in 0..4 {
            cases_executed += 1;
            let k = i as f32 + 1.0;
            if check_tactical_hotswap_momentum_preservation_and_fatal_autoswap(
                [k * 2.0, 0.0, -k],
                [-k * 3.5, k, k * 4.0],
                [k, -k * 2.0, k * 5.0],
                (0.25 * k, 1.5 * k),
                sz,
            )
            .is_err()
            {
                invariants_held = false;
            }
        }
    }
    VerificationReceipt {
        suite_name: "wave14_tactical_hotswap_momentum_preservation_and_fatal_autoswap".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 100 (Wave 14.8): Grand-V Range Streamer 128 KiB Boot & Pinned LRU
// ============================================================================

/// Validates that [`ChunkedRangeManifest`] strictly enforces `boot_critical_bytes <= 131_072`
/// (`BOOT_CRITICAL_MAX_BYTES`) and [`BrowserStreamCache`] never evicts pinned `BootCritical` slices.
pub fn check_grandv_range_streamer_128kib_boot_and_pinned_lru(
    boot_sizes: &[u64],
    deferred_sizes: &[u64],
    extra_budget_bytes: u64,
) -> Result<(), String> {
    let mut offset: u64 = 0;
    let mut slices = Vec::new();
    let mut total_boot: u64 = 0;

    for (idx, &raw_len) in boot_sizes.iter().enumerate() {
        let len = raw_len.clamp(64, 96 * 1024);
        total_boot = total_boot.saturating_add(len);
        slices.push(ByteRangeSlice {
            asset_path: format!("boot/chunk_{idx}.wgsl"),
            byte_offset: offset,
            byte_length: len,
            tier: StreamPriorityTier::BootCritical,
            codec: "wgsl".to_string(),
            fnv1a_64: (idx as u64).wrapping_add(1),
        });
        offset = offset.saturating_add(len);
    }

    for (idx, &raw_len) in deferred_sizes.iter().enumerate() {
        let len = raw_len.clamp(4096, 128 * 1024);
        slices.push(ByteRangeSlice {
            asset_path: format!("assets/hero_{idx}.glb"),
            byte_offset: offset,
            byte_length: len,
            tier: StreamPriorityTier::OnDemandHero,
            codec: "glb".to_string(),
            fnv1a_64: (idx as u64).wrapping_add(1000),
        });
        offset = offset.saturating_add(len);
    }

    let cfg = RangePartitionConfig::default();
    let manifest_res = ChunkedRangeManifest::from_slices(
        "https://cdn.example.invalid/game.fpck",
        offset,
        slices.clone(),
        &cfg,
    );

    if total_boot > BOOT_CRITICAL_MAX_BYTES {
        if !matches!(
            manifest_res,
            Err(RangeStreamError::BootCriticalBudgetExceeded { .. })
        ) {
            return Err(format!(
                "from_slices accepted boot_critical_bytes={total_boot} > {BOOT_CRITICAL_MAX_BYTES}"
            ));
        }
    } else {
        let manifest = manifest_res.map_err(|e| format!("Valid boot manifest rejected: {e}"))?;
        if manifest.boot_critical_bytes != total_boot
            || manifest.boot_critical_bytes > BOOT_CRITICAL_MAX_BYTES
        {
            return Err("boot_critical_bytes invariant mismatch".into());
        }
    }

    // Now test BrowserStreamCache pinned BootCritical immunity under intense LRU pressure.
    let pinned_slice = ByteRangeSlice {
        asset_path: "boot/manifest.json".to_string(),
        byte_offset: 0,
        byte_length: 32 * 1024,
        tier: StreamPriorityTier::BootCritical,
        codec: "json".to_string(),
        fnv1a_64: 0xDEAD_BEEF,
    };
    let slice_unit = 16 * 1024_u64;
    let cache_budget =
        pinned_slice.byte_length + slice_unit * 2 + (extra_budget_bytes % (slice_unit * 2));
    let mut cache = BrowserStreamCache::new(cache_budget, true);

    cache
        .insert_or_touch(&pinned_slice)
        .map_err(|e| format!("Failed inserting pinned BootCritical slice: {e}"))?;
    let pinned_key = pinned_slice.cache_key();

    // Stream many deferred slices exceeding total budget to force repeated LRU evictions.
    for idx in 0..16u64 {
        let deferred = ByteRangeSlice {
            asset_path: format!("world/chunk_{idx}.mlet"),
            byte_offset: 64 * 1024 + idx * slice_unit,
            byte_length: slice_unit,
            tier: if idx % 2 == 0 {
                StreamPriorityTier::NearRing
            } else {
                StreamPriorityTier::OnDemandHero
            },
            codec: "meshlet_dag".to_string(),
            fnv1a_64: idx + 10,
        };
        let out = cache
            .insert_or_touch(&deferred)
            .map_err(|e| format!("Deferred insert {idx} failed: {e}"))?;
        if out.evicted_keys.contains(&pinned_key) {
            return Err("Pinned BootCritical slice appeared in evicted_keys!".into());
        }
        if !cache.contains(&pinned_key) {
            return Err("Pinned BootCritical slice was evicted from BrowserStreamCache!".into());
        }
        if cache.resident_bytes() > cache.max_budget_bytes {
            return Err("BrowserStreamCache exceeded max_budget_bytes".into());
        }
        if cache.pinned_bytes() != pinned_slice.byte_length {
            return Err("BrowserStreamCache pinned_bytes drifted".into());
        }
    }

    // Even aggressive evict_to_budget(0) must never evict the pinned BootCritical entry!
    let evicted = cache.evict_to_budget(0);
    if evicted.contains(&pinned_key) || !cache.contains(&pinned_key) {
        return Err("evict_to_budget(0) evicted pinned BootCritical slice!".into());
    }

    Ok(())
}

pub fn verify_grandv_range_streamer_128kib_boot_and_pinned_lru_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let cases: &[(&[u64], &[u64], u64)] = &[
        (&[16_384, 32_768], &[32_768, 65_536], 0),
        (&[65_536, 65_536], &[16_384], 8_192),
        (&[65_536, 65_537], &[32_768], 4_096),
        (&[96 * 1024, 96 * 1024], &[64 * 1024, 64 * 1024], 16_384),
        (&[1024, 2048, 4096], &[8192, 16384, 32768], 12_288),
    ];
    for &(boots, deferred, extra) in cases {
        cases_executed += 1;
        if check_grandv_range_streamer_128kib_boot_and_pinned_lru(boots, deferred, extra).is_err() {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave14_grandv_range_streamer_128kib_boot_and_pinned_lru".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 14 — 100-Suite Milestone)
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

        /// Wave 14.1: Arbitrary corrupted byte slices never panic `load_glb_or_gltf_bytes`.
        #[test]
        fn prop_assets_glb_hostile_corruption_never_panics(
            raw_bytes in prop::collection::vec(any::<u8>(), 0..256),
            corrupt_offset in any::<usize>(),
            corrupt_xor in 1u8..=255,
        ) {
            let res = check_assets_glb_hostile_corruption_never_panics(
                &raw_bytes,
                corrupt_offset,
                corrupt_xor,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.2: Arbitrary hostile BVH strings never panic `parse_bvh`, and valid clips remap < 24 Mixamo bones.
        #[test]
        fn prop_assets_bvh_hostile_fuzz_and_mixamo_24_bounds(
            hostile_bvh in "\\PC{0,160}",
            joint_subset_mask in any::<u32>(),
            frame_count in 1usize..=12,
            root_x in -50.0f32..50.0,
            angle_deg in -180.0f32..180.0,
        ) {
            let res = check_assets_bvh_hostile_fuzz_and_mixamo_24_bounds(
                &hostile_bvh,
                joint_subset_mask,
                frame_count,
                root_x,
                angle_deg,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.3: ModOverlayVfs delta `override_field` preserves untouched fields and tombstones hide deleted records.
        #[test]
        fn prop_assets_mod_overlay_vfs_delta_patch_and_tombstones(
            base_damage in -1000i64..1000,
            base_weight in 0.1f64..200.0,
            patched_damage in -1000i64..1000,
            tombstone_in_mod2 in any::<bool>(),
            resurrect_in_mod3 in any::<bool>(),
        ) {
            let res = check_assets_mod_overlay_vfs_delta_patch_and_tombstones(
                base_damage,
                base_weight,
                patched_damage,
                tombstone_in_mod2,
                resurrect_in_mod3,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.4: Perturbation at frame `k` causes `verify_trace_within_tolerance` to report `first_divergent_frame == Some(k)`.
        #[test]
        fn prop_assets_oracle_trace_jsonl_first_divergence_exactness(
            frame_count in 2usize..=40,
            diverge_idx in 0usize..100,
            perturb_kind in 0u8..4,
            eps in 1e-5f32..0.05,
        ) {
            let res = check_assets_oracle_trace_jsonl_first_divergence_exactness(
                frame_count,
                diverge_idx,
                perturb_kind,
                eps,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.5: Running `HydratedGameSession` for `N` ticks twice produces identical `state_hash_u64` and finite telemetry.
        #[test]
        fn prop_player_fscn_hydration_bit_determinism(
            ticks in 1u32..=90,
            wind_speed in 0.0f64..35.0,
            solar_hour in 0.0f64..24.0,
            pop_impulse in 2.0f64..15.0,
        ) {
            let res = check_player_fscn_hydration_bit_determinism(
                ticks,
                wind_speed,
                solar_hour,
                pop_impulse,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.6: Fighter3D CrouchingGuard crushes High/Throw, StandingGuard blocks Mid, and juggle proration stays in [min_scale, 1.0].
        #[test]
        fn prop_fighter3d_guard_crush_sidestep_and_juggle_proration(
            damage in 1.0f64..100.0,
            min_scale in 0.01f64..0.8,
            juggle_hit_index in 0u16..32,
            sidestep_dir_idx in 0u8..12,
        ) {
            let res = check_fighter3d_guard_crush_sidestep_and_juggle_proration(
                damage,
                min_scale,
                juggle_hit_index,
                sidestep_dir_idx,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.7: `hotswap_to_unit` preserves exact target velocity, and fatal damage auto-swaps to a living squadmate.
        #[test]
        fn prop_tactical_hotswap_momentum_preservation_and_fatal_autoswap(
            vel_a in prop::array::uniform3(-30.0f32..30.0),
            vel_b in prop::array::uniform3(-30.0f32..30.0),
            vel_c in prop::array::uniform3(-30.0f32..30.0),
            w_cd in 0.0f32..10.0,
            a_cd in 0.0f32..20.0,
            squad_size in 2usize..=5,
        ) {
            let res = check_tactical_hotswap_momentum_preservation_and_fatal_autoswap(
                vel_a,
                vel_b,
                vel_c,
                (w_cd, a_cd),
                squad_size,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 14.8: `ChunkedRangeManifest` enforces `<= 131_072` boot budget and `BrowserStreamCache` never evicts pinned `BootCritical` slices.
        #[test]
        fn prop_grandv_range_streamer_128kib_boot_and_pinned_lru(
            boot_sizes in prop::collection::vec(64u64..98_304, 1..=5),
            deferred_sizes in prop::collection::vec(4096u64..131_072, 1..=4),
            extra_budget_bytes in 0u64..32_768,
        ) {
            let res = check_grandv_range_streamer_128kib_boot_and_pinned_lru(
                &boot_sizes,
                &deferred_sizes,
                extra_budget_bytes,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
