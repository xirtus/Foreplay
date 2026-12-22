// SPDX-License-Identifier: MPL-2.0
//! End-to-end Rust decoder verification for Hyper MST extracted SkeletalMeshes,
//! Animations, and Creature/AI catalog in `port_mounts/port-archives/hyper-mst/`.
//!
//! Skips gracefully when the private mount is absent (e.g. clean CI clones),
//! and verifies 100% of extracted `.fpa` (`FPSKIN01`/`FPSKIN02`), `.fpclip.fp`
//! (`MountedMotion`), `.fpcurves.fp` (`MountedCurves`), and `creatures.json`
//! when present locally.

use bevy_math::Mat4;
use foreplay_core::mounted_motion::{MountedCurves, MountedMotion};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn mst_archive_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/port-archives/hyper-mst")
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct SkeletalMeshRow {
    file: String,
    format: String,
    joints: usize,
    vertices: usize,
    triangles: usize,
}

#[derive(Deserialize)]
struct MotionClipRow {
    category: String,
    file: String,
    index_file: String,
    joints: usize,
    duration: f64,
}

#[derive(Deserialize)]
struct MotionCurveRow {
    file: String,
    index_file: String,
}

#[derive(Deserialize)]
struct MstMotionManifest {
    schema: String,
    skeletal_meshes: BTreeMap<String, SkeletalMeshRow>,
    clips: BTreeMap<String, MotionClipRow>,
    curves: BTreeMap<String, MotionCurveRow>,
}

#[derive(Deserialize)]
struct MstCreaturesFile {
    schema: String,
    controllers: BTreeMap<String, serde_json::Value>,
    archetypes: BTreeMap<String, serde_json::Value>,
    spawns: Vec<MstSpawnRow>,
}

#[derive(Deserialize)]
struct MstSpawnRow {
    archetype: String,
    position_fp_m: [f64; 3],
    rotation_quat_fp: [f64; 4],
    matrix_fp: [f64; 16],
}

fn verify_fpskin(bytes: &[u8], expected: &SkeletalMeshRow) {
    assert!(bytes.len() >= 24, "short fpa header for {}", expected.file);
    let (stride, influences) = match &bytes[..8] {
        b"FPSKIN01" => {
            assert_eq!(expected.format, "FPSKIN01");
            (64usize, 8usize)
        }
        b"FPSKIN02" => {
            assert_eq!(expected.format, "FPSKIN02");
            (80usize, 12usize)
        }
        other => panic!("unexpected fpa magic in {}: {other:?}", expected.file),
    };
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let i32_at = |off: usize| i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let u16_at = |off: usize| u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
    let f32_at = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());

    let joints = u32_at(8) as usize;
    let nv = u32_at(12) as usize;
    let ni = u32_at(16) as usize;
    let np = u32_at(20) as usize;
    assert_eq!(joints, expected.joints);
    assert_eq!(nv, expected.vertices);
    assert_eq!(ni, expected.triangles * 3);
    assert!((1..=256).contains(&np));

    let mut pos = 24usize;
    for i in 0..joints {
        let parent = i32_at(pos);
        assert!(parent < i as i32 && parent >= if i == 0 { -1 } else { 0 });
        for f in 0..10 {
            assert!(f32_at(pos + 4 + f * 4).is_finite());
        }
        let nlen = u16_at(pos + 44) as usize;
        pos += 46;
        assert!(std::str::from_utf8(&bytes[pos..pos + nlen]).is_ok());
        pos += nlen;
    }

    assert_eq!(pos + np * 8 + nv * stride + ni * 4, bytes.len());
    let mut covered = 0usize;
    for _ in 0..np {
        let cnt = u32_at(pos + 4) as usize;
        assert!(cnt > 0 && cnt % 3 == 0);
        covered += cnt;
        pos += 8;
    }
    assert_eq!(covered, ni);

    for v in 0..nv {
        let voff = pos + v * stride;
        for f in 0..8 {
            assert!(f32_at(voff + f * 4).is_finite());
        }
        let mut wsum = 0u32;
        for w in 0..influences {
            let packed = u32_at(voff + 32 + w * 4);
            let weight = packed & 65535;
            if weight > 0 {
                assert!(((packed >> 16) as usize) < joints);
            }
            wsum += weight;
        }
        assert_eq!(wsum, 65535);
    }

    let idx_base = pos + nv * stride;
    for idx in 0..ni {
        assert!((u32_at(idx_base + idx * 4) as usize) < nv);
    }
}

#[test]
fn mst_extracted_actors_motion_and_creatures_decode_cleanly() {
    let archive = mst_archive_dir();
    let manifest_path = archive.join("motion/manifest.json");
    if !manifest_path.is_file() {
        eprintln!(
            "SKIP: MST motion archive not present at {}",
            manifest_path.display()
        );
        return;
    }

    let motion_dir = archive.join("motion");
    let manifest: MstMotionManifest =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let skel_idx: BTreeMap<String, SkeletalMeshRow> =
        serde_json::from_slice(&std::fs::read(motion_dir.join("skeletal-index.json")).unwrap())
            .unwrap();
    assert_eq!(manifest.schema, "foreplay.mst_motion/1");
    assert_eq!(manifest.skeletal_meshes.len(), 57);
    assert_eq!(skel_idx, manifest.skeletal_meshes);
    assert_eq!(manifest.clips.len(), 1554);
    assert_eq!(manifest.curves.len(), 1180);

    for name in [
        "SKM_Echo",
        "SKM_Echo_Hair",
        "SKM_red_deer_buck_SKELMESH",
        "SKM_red_deer_doe_SKELMESH",
        "SKM_red_deer",
        "SKM_Teuthisan_rig_v001",
        "SKM_Khaimera",
        "SKM_Khaimera_Bengal",
        "SKM_Quinn",
        "SKM_Manny",
        "SKM_UEFN_Mannequin",
        "SKM_Manny_UE5_Mannequins",
        "SKM_Manny_Head_DarkRed",
        "SKM_Quinn_Head_Gray",
        "SKM_Backpack",
        "SKM_S_Chain",
        "SKM_cannon_01",
        "SKM_Fishing_Rod_BlendShaped",
        "SKM_Bow_Legend",
        "SKM_Pistol",
        "SKM_Rifle",
        "SKM_Shotgun",
    ] {
        assert!(
            manifest.skeletal_meshes.contains_key(name),
            "missing skeletal mesh {name}"
        );
    }

    for (name, row) in &manifest.skeletal_meshes {
        let bytes = std::fs::read(motion_dir.join(&row.file))
            .unwrap_or_else(|e| panic!("failed to read {} ({name}): {e}", row.file));
        verify_fpskin(&bytes, row);
    }

    let mut deer_count = 0usize;
    let mut teuthisan_count = 0usize;
    let mut echo_count = 0usize;

    for (key, row) in &manifest.clips {
        match row.category.as_str() {
            "deer" => deer_count += 1,
            "teuthisan" => teuthisan_count += 1,
            "echo_poses" => echo_count += 1,
            _ => {}
        }
        let idx_bytes = std::fs::read(motion_dir.join(&row.index_file)).unwrap();
        let pkt_bytes = std::fs::read(motion_dir.join(&row.file)).unwrap();
        let mut clip = MountedMotion::from_cooked(&idx_bytes, &pkt_bytes, true)
            .unwrap_or_else(|e| panic!("MountedMotion::from_cooked failed for {key}: {e}"));
        assert_eq!(clip.joint_names.len(), row.joints);
        let mut world = vec![Mat4::IDENTITY; row.joints];
        clip.sample_world(0.0, false, &mut world).unwrap();
        clip.sample_world(0.5 * row.duration, false, &mut world)
            .unwrap();
        assert!(world.iter().all(|m| m.is_finite()));
    }
    assert_eq!(deer_count, 14);
    assert_eq!(teuthisan_count, 4);
    assert_eq!(echo_count, 9);

    for (key, row) in &manifest.curves {
        let idx_bytes = std::fs::read(motion_dir.join(&row.index_file)).unwrap();
        let pkt_bytes = std::fs::read(motion_dir.join(&row.file)).unwrap();
        let curves = MountedCurves::from_cooked(&idx_bytes, &pkt_bytes)
            .unwrap_or_else(|e| panic!("MountedCurves::from_cooked failed for {key}: {e}"));
        for name in curves.names() {
            assert!(curves.sample(name, 0.25).is_some_and(f32::is_finite));
        }
    }

    let creatures: MstCreaturesFile =
        serde_json::from_slice(&std::fs::read(archive.join("scene/creatures.json")).unwrap())
            .unwrap();
    assert_eq!(creatures.schema, "foreplay.mst_creatures/1");
    assert!(
        creatures
            .controllers
            .contains_key("BP_AIController_Perception")
    );
    assert_eq!(creatures.archetypes.len(), 6);
    assert_eq!(creatures.spawns.len(), 18);
    for sp in &creatures.spawns {
        assert!(creatures.archetypes.contains_key(&sp.archetype));
        assert!(sp.position_fp_m.iter().all(|v| v.is_finite()));
        assert!(sp.rotation_quat_fp.iter().all(|v| v.is_finite()));
        assert!(sp.matrix_fp.iter().all(|v| v.is_finite()));
    }
}
