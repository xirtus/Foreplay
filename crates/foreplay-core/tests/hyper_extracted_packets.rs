// SPDX-License-Identifier: MPL-2.0
//! Pure `foreplay-core` verification of all extracted Hyper binary packets in
//! `port_mounts/port-archives/hyper-gamedev-suite/` (zero `foreplay-sim` dep).
//!
//! Gracefully skips when the local mount is not present (e.g. CI without local archive),
//! and verifies every `.fpclip.fp`, `.fpcurves.fp`, `.fpm`, `.fpa`, `.fpt`, `.fpl`,
//! `world_gaps.json`, and MainMenu MP4 when mounted locally.

use bevy_math::Mat4;
use foreplay_core::mounted_motion::{MountedCurves, MountedMotion};
use std::path::{Path, PathBuf};

fn hyper_archive_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
}

fn collect_ext(dir: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(suffix))
        {
            out.push(path);
        }
    }
    out.sort();
    out
}

fn word_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn verify_fpm(path: &Path) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        data.len() >= 20 && &data[..8] == b"FPUE5MSH",
        "bad fpm magic: {}",
        path.display()
    );
    let v = word_u32(&data, 8);
    let i = word_u32(&data, 12);
    let s = word_u32(&data, 16);
    assert!(
        (1..=10_000_000).contains(&v) && (3..=30_000_000).contains(&i) && (1..=65536).contains(&s)
    );
    let start = 20 + 12 * s as usize;
    let end = start + 32 * v as usize;
    assert_eq!(
        data.len(),
        end + 4 * i as usize,
        "fpm len mismatch {}",
        path.display()
    );
    let mut covered = 0u32;
    for chunk in data[20..start].chunks_exact(12) {
        let n = word_u32(chunk, 8);
        assert!(n > 0 && n % 3 == 0 && n <= i - covered);
        covered += n;
    }
    assert_eq!(covered, i);
    for w in data[start..end].chunks_exact(4) {
        assert!(f32::from_bits(u32::from_le_bytes(w.try_into().unwrap())).is_finite());
    }
    for w in data[end..].chunks_exact(4) {
        assert!(u32::from_le_bytes(w.try_into().unwrap()) < v);
    }
}

fn verify_fpa(path: &Path, allow_attached_bone: bool) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(bytes.len() >= 24, "short fpa {}", path.display());
    let (stride, influences) = match &bytes[..8] {
        b"FPSKIN01" => (64usize, 8usize),
        b"FPSKIN02" => (80usize, 12usize),
        other => panic!("unexpected fpa magic in {}: {other:?}", path.display()),
    };
    let i32_at = |off: usize| i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let u16_at = |off: usize| u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
    let f32_at = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let joints = word_u32(&bytes, 8) as usize;
    let nv = word_u32(&bytes, 12) as usize;
    let ni = word_u32(&bytes, 16) as usize;
    let np = word_u32(&bytes, 20) as usize;
    assert!(joints > 0 && nv > 0 && ni > 0 && ni % 3 == 0 && (1..=256).contains(&np));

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
        let cnt = word_u32(&bytes, pos + 4) as usize;
        assert!(cnt > 0 && cnt % 3 == 0);
        covered += cnt;
        pos += 8;
    }
    assert_eq!(covered, ni);
    let max_joints = if allow_attached_bone {
        joints + 1
    } else {
        joints
    };
    for v in 0..nv {
        let voff = pos + v * stride;
        for f in 0..8 {
            assert!(f32_at(voff + f * 4).is_finite());
        }
        let mut wsum = 0u32;
        for w in 0..influences {
            let packed = word_u32(&bytes, voff + 32 + w * 4);
            let weight = packed & 65535;
            if weight > 0 {
                assert!(
                    ((packed >> 16) as usize) < max_joints,
                    "out-of-range joint in {}",
                    path.display()
                );
            }
            wsum += weight;
        }
        assert_eq!(wsum, 65535);
    }
    let idx_base = pos + nv * stride;
    for idx in 0..ni {
        assert!((word_u32(&bytes, idx_base + idx * 4) as usize) < nv);
    }
}

fn verify_fpt(path: &Path) {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        raw.len() >= 16 && &raw[..8] == b"FPUETEX1",
        "bad fpt {}",
        path.display()
    );
    let w = word_u32(&raw, 8) as usize;
    let h = word_u32(&raw, 12) as usize;
    assert!(w > 0 && h > 0 && raw.len() == 16 + w * h * 4);
}

fn verify_fpl(path: &Path) -> (usize, usize) {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        raw.len() >= 64 && &raw[..8] == b"FPUE5LND",
        "bad fpl {}",
        path.display()
    );
    let w = word_u32(&raw, 56) as usize;
    let h = word_u32(&raw, 60) as usize;
    assert!(w >= 2 && h >= 2 && raw.len() == 64 + w * h * 2);
    for i in (8..56).step_by(8) {
        let f = f64::from_le_bytes(raw[i..i + 8].try_into().unwrap());
        assert!(f.is_finite());
    }
    (w, h)
}

#[test]
fn verify_all_hyper_extracted_binary_packets_with_foreplay_core() {
    let archive = hyper_archive_dir();
    let motion_dir = archive.join("motion");
    let extra_dir = motion_dir.join("extra");
    if !extra_dir.join("manifest.json").is_file() {
        eprintln!("SKIP: hyper gap archive absent at {}", archive.display());
        return;
    }

    // 1. All 107 native + 1,806 extra = 1,913 AnimSequences via foreplay_core::MountedMotion
    let native_clips = collect_ext(&motion_dir.join("native"), ".fpclip.fp");
    let extra_clips = collect_ext(&extra_dir, ".fpclip.fp");
    assert_eq!(native_clips.len(), 107);
    assert_eq!(extra_clips.len(), 1806);

    for pkt_path in native_clips.iter().chain(extra_clips.iter()) {
        let pkt_name = pkt_path.file_name().unwrap().to_str().unwrap();
        let idx_name = pkt_name.strip_suffix(".fp").unwrap();
        let idx_bytes = std::fs::read(motion_dir.join(idx_name))
            .unwrap_or_else(|e| panic!("read {}: {e}", idx_name));
        let pkt_bytes = std::fs::read(pkt_path).unwrap();
        let mut clip = MountedMotion::from_cooked(&idx_bytes, &pkt_bytes, true)
            .unwrap_or_else(|e| panic!("MountedMotion::from_cooked({}): {e}", pkt_path.display()));
        let mut world = vec![Mat4::IDENTITY; clip.joint_names.len()];
        clip.sample_world(0.0, false, &mut world).unwrap();
        clip.sample_world(0.5 * clip.duration, false, &mut world)
            .unwrap();
        assert!(world.iter().all(|m| m.is_finite()));
    }

    // 2. All 1,530 curve banks via foreplay_core::MountedCurves
    let extra_curves = collect_ext(&extra_dir, ".fpcurves.fp");
    assert_eq!(extra_curves.len(), 1530);
    for pkt_path in &extra_curves {
        let pkt_name = pkt_path.file_name().unwrap().to_str().unwrap();
        let idx_name = pkt_name.strip_suffix(".fp").unwrap();
        let idx_bytes = std::fs::read(motion_dir.join(idx_name))
            .unwrap_or_else(|e| panic!("read {}: {e}", idx_name));
        let pkt_bytes = std::fs::read(pkt_path).unwrap();
        let curves = MountedCurves::from_cooked(&idx_bytes, &pkt_bytes)
            .unwrap_or_else(|e| panic!("MountedCurves::from_cooked({}): {e}", pkt_path.display()));
        for name in curves.names() {
            assert!(curves.sample(name, 0.25).is_some_and(f32::is_finite));
        }
    }

    // 3. All 58 newly cooked extra .fpa + 9 existing root .fpa files (covering all 62 SkeletalMeshes)
    let root_fpa = collect_ext(&motion_dir, ".fpa");
    let extra_fpa = collect_ext(&extra_dir, ".fpa");
    assert_eq!(root_fpa.len(), 9);
    assert_eq!(extra_fpa.len(), 58);
    for id in ["2855.fpa", "2856.fpa", "2857.fpa", "2858.fpa"] {
        assert!(motion_dir.join(id).is_file(), "missing root {id}");
    }
    for p in root_fpa.iter().chain(extra_fpa.iter()) {
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let allow_attached_bone = matches!(fname, "actor.fpa" | "outfit0.fpa" | "outfit1.fpa");
        verify_fpa(p, allow_attached_bone);
    }

    // 4. All 87 extra .fpm meshes & 122 extra .fpt textures + 3 mainmenu .fpt + MP4
    let meshes_extra = archive.join("scene/meshes_extra");
    let fpm_files = collect_ext(&meshes_extra, ".fpm");
    let extra_fpt_files = collect_ext(&meshes_extra, ".fpt");
    assert_eq!(fpm_files.len(), 87);
    assert_eq!(extra_fpt_files.len(), 122);
    for p in &fpm_files {
        verify_fpm(p);
    }
    for p in &extra_fpt_files {
        verify_fpt(p);
    }

    let mainmenu = archive.join("scene/mainmenu");
    let mm_fpt = collect_ext(&mainmenu, ".fpt");
    assert_eq!(mm_fpt.len(), 3);
    for p in &mm_fpt {
        verify_fpt(p);
    }
    let mp4_len =
        std::fs::metadata(mainmenu.join("main-menu-bg-05-loop-lightbeams-dust-30fps-6s.mp4"))
            .unwrap()
            .len();
    assert_eq!(mp4_len, 10_749_985);

    // 5. All 3 landscape .fpl files & additive scene/world_gaps.json
    let scene_dir = archive.join("scene");
    assert!(scene_dir.join("world_gaps.json").is_file());
    assert!(verify_fpl(&scene_dir.join("terrain.fpl")).0 >= 2);
    assert!(verify_fpl(&scene_dir.join("terrain-8873.fpl")).0 >= 2);
    assert_eq!(verify_fpl(&scene_dir.join("terrain-8875.fpl")), (64, 64));
}
