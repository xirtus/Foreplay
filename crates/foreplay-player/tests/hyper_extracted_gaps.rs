// SPDX-License-Identifier: MPL-2.0
//! End-to-end Rust loader verification for the Hyper additive gap extraction
//! in `port_mounts/port-archives/hyper-gamedev-suite/`.
//!
//! Skips gracefully when the private mount is absent (e.g., clean CI clones),
//! and verifies 100% of extracted `.fpa`, `.fpm`, `.fpclip.fp`, `.fpcurves.fp`,
//! `.fpt`, `.fpl`, and `world_gaps.json` assets via the real engine decoders
//! whenever mounted locally.

use bevy_math::Mat4;
use foreplay_core::mounted_motion::{MountedCurves, MountedMotion};
use foreplay_player::hyper::Project;
use foreplay_player::hyper::ground::{Heightfield, mesh::decode as decode_fpm};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn hyper_archive_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
}

#[derive(Deserialize)]
struct MeshExtraRow {
    sha256: String,
    vertices: usize,
    triangles: usize,
}

#[derive(Deserialize)]
struct SkeletalRow {
    file: String,
    existing: bool,
    joints: usize,
    vertices: usize,
    triangles: usize,
}

#[derive(Deserialize)]
struct MotionClipRow {
    file: String,
    joints: usize,
    duration: f64,
}

#[derive(Deserialize)]
struct MotionCurveRow {
    file: String,
}

#[derive(Deserialize)]
struct MotionExtraManifest {
    schema: String,
    native_existing_clips: usize,
    extra_clips: usize,
    total_clips_covered: usize,
    catalog_clips_total: usize,
    skeletal_newly_cooked: usize,
    skeletal_total: usize,
    clips: BTreeMap<String, MotionClipRow>,
    curves: BTreeMap<String, MotionCurveRow>,
}

#[derive(Deserialize)]
struct MainMenuTexture {
    file: String,
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
struct MainMenuVideo {
    file: String,
    bytes: u64,
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
struct MainMenuManifest {
    schema: String,
    textures: Vec<MainMenuTexture>,
    video: MainMenuVideo,
}

#[derive(Deserialize)]
struct WorldGapsLandscape {
    map_id: u32,
    file: String,
    width: usize,
    height: usize,
}

#[derive(Deserialize)]
struct WorldGapsCounts {
    child_actors: usize,
    skeletal_components: usize,
    light_components: usize,
    level_streaming: usize,
    pcg_managed_ism: usize,
    landscapes: usize,
}

#[derive(Deserialize)]
struct WorldGaps {
    schema: String,
    property_sha256: String,
    counts: WorldGapsCounts,
    landscapes: Vec<WorldGapsLandscape>,
}

fn verify_fpskin(
    bytes: &[u8],
    expected_joints: usize,
    expected_verts: usize,
    expected_tris: usize,
) {
    assert!(bytes.len() >= 24, "short fpa header");
    let (stride, influences) = match &bytes[..8] {
        b"FPSKIN01" => (64usize, 8usize),
        b"FPSKIN02" => (80usize, 12usize),
        other => panic!("unexpected fpa magic: {other:?}"),
    };
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let i32_at = |off: usize| i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let u16_at = |off: usize| u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
    let f32_at = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());

    let joints = u32_at(8) as usize;
    let nv = u32_at(12) as usize;
    let ni = u32_at(16) as usize;
    let np = u32_at(20) as usize;
    assert_eq!(joints, expected_joints);
    assert_eq!(nv, expected_verts);
    assert_eq!(ni, expected_tris * 3);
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

fn verify_fpt(path: &Path, expected_w: Option<u32>, expected_h: Option<u32>) {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(raw.len() >= 16 && &raw[..8] == b"FPUETEX1");
    let w = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let h = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    assert!(w > 0 && h > 0 && raw.len() == 16 + (w as usize) * (h as usize) * 4);
    if let (Some(ew), Some(eh)) = (expected_w, expected_h) {
        assert_eq!((w, h), (ew, eh));
    }
}

#[test]
fn hyper_extracted_gaps_load_cleanly_in_rust_decoders() {
    let archive = hyper_archive_dir();
    let extra_manifest_path = archive.join("motion/extra/manifest.json");
    if !extra_manifest_path.is_file() {
        eprintln!(
            "SKIP: Hyper extra gap archive not present at {}",
            extra_manifest_path.display()
        );
        return;
    }

    // 1. Existing Project::mount must remain 100% valid
    let project = Project::mount(&archive).expect("existing Project::mount must stay valid");
    assert_eq!(project.maps().count(), 71);

    // 2. Verify all 87 extra .fpm meshes + 122 extra .fpt textures
    let meshes_extra_dir = archive.join("scene/meshes_extra");
    let mesh_idx: BTreeMap<String, MeshExtraRow> = serde_json::from_slice(
        &std::fs::read(meshes_extra_dir.join("mesh-extra-index.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(mesh_idx.len(), 87);
    for (id, row) in &mesh_idx {
        let bytes = std::fs::read(meshes_extra_dir.join(format!("{id}.fpm"))).unwrap();
        assert!(!row.sha256.is_empty());
        let src = decode_fpm(&bytes).unwrap_or_else(|e| panic!("decode {id}.fpm: {e}"));
        assert_eq!(src.vertices.len(), row.vertices * 32);
        assert_eq!(src.indices.len(), row.triangles * 12);
    }
    let tex_idx: BTreeMap<String, serde_json::Value> = serde_json::from_slice(
        &std::fs::read(meshes_extra_dir.join("texture-extra-index.json")).unwrap(),
    )
    .unwrap();
    for id in tex_idx.keys() {
        verify_fpt(&meshes_extra_dir.join(format!("{id}.fpt")), None, None);
    }

    // 3. Verify all 62 SkeletalMeshes (.fpa)
    let motion_extra_dir = archive.join("motion/extra");
    let skel_idx: BTreeMap<String, SkeletalRow> = serde_json::from_slice(
        &std::fs::read(motion_extra_dir.join("skeletal-index.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(skel_idx.len(), 62);
    let mut newly_cooked_skm = 0usize;
    for (id, row) in &skel_idx {
        let fpa_path = motion_extra_dir.join(&row.file);
        let bytes = std::fs::read(&fpa_path)
            .unwrap_or_else(|e| panic!("read skeletal {id} ({}): {e}", fpa_path.display(),));
        verify_fpskin(&bytes, row.joints, row.vertices, row.triangles);
        if !row.existing {
            newly_cooked_skm += 1;
        }
    }
    assert_eq!(newly_cooked_skm, 58);

    // 4. Verify all 1,806 extra .fpclip.fp and 1,530 .fpcurves.fp via MountedMotion & MountedCurves
    let motion_dir = archive.join("motion");
    let manifest: MotionExtraManifest =
        serde_json::from_slice(&std::fs::read(&extra_manifest_path).unwrap()).unwrap();
    assert_eq!(manifest.schema, "foreplay.hyper_motion_extra/1");
    assert_eq!(manifest.native_existing_clips, 107);
    assert_eq!(manifest.extra_clips, 1806);
    assert_eq!(manifest.total_clips_covered, 1913);
    assert_eq!(manifest.catalog_clips_total, 1913);
    assert_eq!(manifest.skeletal_newly_cooked, 58);
    assert_eq!(manifest.skeletal_total, 62);

    for (idx_name, row) in &manifest.clips {
        let idx_bytes = std::fs::read(motion_dir.join(idx_name)).unwrap();
        let pkt_bytes = std::fs::read(motion_extra_dir.join(&row.file)).unwrap();
        let mut clip = MountedMotion::from_cooked(&idx_bytes, &pkt_bytes, true)
            .unwrap_or_else(|e| panic!("load {idx_name}: {e}"));
        assert_eq!(clip.joint_names.len(), row.joints);
        let mut world = vec![Mat4::IDENTITY; row.joints];
        clip.sample_world(0.0, false, &mut world).unwrap();
        clip.sample_world(0.5 * row.duration, false, &mut world)
            .unwrap();
        assert!(world.iter().all(|m| m.is_finite()));
    }

    for (idx_name, row) in &manifest.curves {
        let idx_bytes = std::fs::read(motion_dir.join(idx_name)).unwrap();
        let pkt_bytes = std::fs::read(motion_extra_dir.join(&row.file)).unwrap();
        let curves = MountedCurves::from_cooked(&idx_bytes, &pkt_bytes)
            .unwrap_or_else(|e| panic!("load {idx_name}: {e}"));
        for name in curves.names() {
            assert!(curves.sample(name, 0.25).is_some_and(f32::is_finite));
        }
    }

    // 5. Verify scene/world_gaps.json & all 3 Heightfields (.fpl including terrain-8875.fpl)
    let gaps: WorldGaps =
        serde_json::from_slice(&std::fs::read(archive.join("scene/world_gaps.json")).unwrap())
            .unwrap();
    assert_eq!(gaps.schema, "foreplay.hyper_world_gaps/1");
    assert_eq!(gaps.property_sha256.len(), 64);
    assert_eq!(gaps.counts.landscapes, 3);
    assert_eq!(gaps.counts.pcg_managed_ism, 14);
    assert_eq!(gaps.counts.level_streaming, 3);
    assert!(gaps.counts.child_actors >= 156);
    assert!(gaps.counts.skeletal_components >= 124);
    assert!(gaps.counts.light_components >= 244);

    for land in &gaps.landscapes {
        let hf = Heightfield::load(&archive.join(&land.file))
            .unwrap_or_else(|e| panic!("load {}: {e}", land.file));
        assert_eq!((hf.width, hf.height), (land.width, land.height));
        assert!(hf.vertex(0, 0).is_some());
        if land.map_id == 8875 {
            assert_eq!((hf.width, hf.height), (64, 64));
        }
    }

    // 6. Verify scene/mainmenu/ textures & MP4
    let mm_dir = archive.join("scene/mainmenu");
    let mm: MainMenuManifest =
        serde_json::from_slice(&std::fs::read(mm_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(mm.schema, "foreplay.hyper_mainmenu/1");
    assert_eq!(mm.textures.len(), 3);
    for t in &mm.textures {
        verify_fpt(&mm_dir.join(&t.file), Some(t.width), Some(t.height));
    }
    let mp4_meta = std::fs::metadata(mm_dir.join(&mm.video.file)).unwrap();
    assert_eq!(mp4_meta.len(), mm.video.bytes);
    assert_eq!((mm.video.width, mm.video.height), (5040, 2160));
}
