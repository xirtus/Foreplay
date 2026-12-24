// SPDX-License-Identifier: MPL-2.0
//! End-to-end integration tests for the live `port_mounts/fernbank/` override mount.
//!
//! Verifies that Track F (`AssetProfile::Fernbank`) resolves all four resident
//! bodies (`2855`–`2858`), `fernbank_mannequin.fpa`, `materials/materials.json`,
//! `materials/900001_albedo.png`, and all 15 cooked `.fpclip` + `native/*.fpclip.fp`
//! motion packets cleanly, while Track H (`AssetProfile::Hyper`) completely ignores
//! `port_mounts/fernbank/` and un-overridden bodies (like `"actor"`) fall back to
//! the source archive.

use foreplay_assets::fernbank_cook::{
    DEFAULT_MANNEQUIN_ALBEDO_PNG, DEFAULT_MANNEQUIN_FPA_NAME, FERNBANK_MANNEQUIN_MATERIAL_ID,
    FERNBANK_RESIDENT_BODY_IDS, FernbankBodyDescriptor, FernbankMaterialEntry,
    decode_and_verify_fpmount1, decode_and_verify_fppose01, decode_and_verify_fpskin01, sha256_hex,
};
use foreplay_player::asset_profile::{AssetProfile, AssetResolver, OVERRIDE_MANIFEST_FILE};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn live_fernbank_mount_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank")
}

#[test]
fn fernbank_mount_resolves_all_four_resident_bodies_and_fifteen_clips() {
    let fernbank_dir = live_fernbank_mount_dir();
    if !fernbank_dir.join(OVERRIDE_MANIFEST_FILE).is_file() {
        eprintln!(
            "SKIP: live Fernbank mount not present at {} (missing {})",
            fernbank_dir.display(),
            OVERRIDE_MANIFEST_FILE
        );
        return;
    }

    let resolver =
        AssetResolver::fernbank(Some(fernbank_dir.clone())).expect("load live fernbank overrides");
    assert_eq!(resolver.profile(), AssetProfile::Fernbank);
    let canonical_root = fernbank_dir
        .canonicalize()
        .expect("canonicalize port_mounts/fernbank");
    assert_eq!(resolver.override_root(), Some(canonical_root.as_path()));

    let dummy_archive = PathBuf::from("/nonexistent/hyper-archive");
    let dummy_source = PathBuf::from("/nonexistent/hyper-source");

    let mut verified_fpa = false;
    let mut verified_materials = false;
    let mut verified_clip_count = 0usize;

    for body_id in FERNBANK_RESIDENT_BODY_IDS {
        let resolved = resolver
            .resolve_resident_body(body_id, &dummy_archive, &dummy_source)
            .unwrap_or_else(|e| panic!("failed to resolve Fernbank body {body_id}: {e}"));

        assert!(
            resolved.is_override,
            "body {body_id} should resolve as a Fernbank override"
        );
        assert_eq!(resolved.fpa_name, DEFAULT_MANNEQUIN_FPA_NAME);
        assert_eq!(resolved.json_name, format!("{body_id}.json"));
        assert!(resolved.motion_dir.starts_with(&canonical_root));
        assert!(resolved.source_dir.starts_with(&canonical_root));
        assert!(resolved.materials_dir.starts_with(&canonical_root));

        let fpa_path = resolved.motion_dir.join(&resolved.fpa_name);
        let json_path = resolved.motion_dir.join(&resolved.json_name);
        assert!(
            fpa_path.is_file(),
            "missing cooked .fpa at {}",
            fpa_path.display()
        );
        assert!(
            json_path.is_file(),
            "missing body descriptor at {}",
            json_path.display()
        );

        let desc_bytes = std::fs::read(&json_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", json_path.display()));
        let descriptor: FernbankBodyDescriptor = serde_json::from_slice(&desc_bytes)
            .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", json_path.display()));
        assert_eq!(descriptor.body_id, body_id);
        assert_eq!(descriptor.materials, vec![FERNBANK_MANNEQUIN_MATERIAL_ID]);

        if !verified_fpa {
            let fpa_bytes = std::fs::read(&fpa_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", fpa_path.display()));
            assert_eq!(
                sha256_hex(&fpa_bytes),
                descriptor.fpa_sha256,
                "fpa SHA-256 mismatch with descriptor"
            );
            let fpa_summary = decode_and_verify_fpskin01(&fpa_bytes)
                .expect("fernbank_mannequin.fpa must pass FPSKIN01 verification");
            assert_eq!(fpa_summary.joint_count, descriptor.joints);
            assert_eq!(fpa_summary.vertex_count, descriptor.vertices);
            assert_eq!(fpa_summary.triangle_count, descriptor.triangles);
            assert_eq!(
                fpa_summary.material_ids,
                vec![FERNBANK_MANNEQUIN_MATERIAL_ID]
            );
            verified_fpa = true;
        }

        if !verified_materials {
            let materials_json_path = resolved.materials_dir.join("materials.json");
            let albedo_png_path = resolved.materials_dir.join(DEFAULT_MANNEQUIN_ALBEDO_PNG);
            assert!(
                materials_json_path.is_file(),
                "missing materials.json at {}",
                materials_json_path.display()
            );
            assert!(
                albedo_png_path.is_file(),
                "missing albedo texture at {}",
                albedo_png_path.display()
            );
            let mat_bytes = std::fs::read(&materials_json_path).expect("read materials.json");
            let materials: BTreeMap<String, FernbankMaterialEntry> =
                serde_json::from_slice(&mat_bytes).expect("parse materials.json");
            let mat_key = FERNBANK_MANNEQUIN_MATERIAL_ID.to_string();
            let entry = materials
                .get(&mat_key)
                .unwrap_or_else(|| panic!("materials.json missing material {mat_key}"));
            assert_eq!(
                entry.albedo_png.as_deref(),
                Some(DEFAULT_MANNEQUIN_ALBEDO_PNG)
            );
            verified_materials = true;
        }

        if body_id == "2855" {
            let mut unique_clips = BTreeSet::new();
            for clip in &descriptor.clips {
                unique_clips.insert(clip.index.clone());
            }
            for clip in descriptor.poses.values() {
                unique_clips.insert(clip.index.clone());
            }
            assert_eq!(
                unique_clips.len(),
                15,
                "expected 15 unique clips referenced in 2855.json, found {}",
                unique_clips.len()
            );

            for clip_index in &unique_clips {
                let fpclip_path = resolved.motion_dir.join(clip_index);
                let fppose_path = resolved.source_dir.join(format!("{clip_index}.fp"));
                assert!(
                    fpclip_path.is_file(),
                    "missing .fpclip at {}",
                    fpclip_path.display()
                );
                assert!(
                    fppose_path.is_file(),
                    "missing native .fpclip.fp packet at {}",
                    fppose_path.display()
                );

                let fpclip_bytes = std::fs::read(&fpclip_path)
                    .unwrap_or_else(|e| panic!("failed to read {}: {e}", fpclip_path.display()));
                let fppose_bytes = std::fs::read(&fppose_path)
                    .unwrap_or_else(|e| panic!("failed to read {}: {e}", fppose_path.display()));

                let mount_summary = decode_and_verify_fpmount1(&fpclip_bytes).unwrap_or_else(|e| {
                    panic!("FPMOUNT1 verification failed for {clip_index}: {e}")
                });
                let pose_summary = decode_and_verify_fppose01(&fpclip_bytes, &fppose_bytes)
                    .unwrap_or_else(|e| {
                        panic!("FPPOSE01 verification failed for {clip_index}: {e}")
                    });

                assert_eq!(mount_summary.joint_count, descriptor.joints);
                assert_eq!(pose_summary.joint_count, descriptor.joints);
                assert!(pose_summary.track_count > 0);
                verified_clip_count += 1;
            }
        }
    }

    assert!(verified_fpa);
    assert!(verified_materials);
    assert_eq!(verified_clip_count, 15);
}

#[test]
fn hyper_resolver_completely_ignores_live_fernbank_mount() {
    let resolver = AssetResolver::hyper();
    assert_eq!(resolver.profile(), AssetProfile::Hyper);
    assert!(resolver.override_root().is_none());
    assert!(resolver.manifest().bodies.is_empty());

    let dummy_archive = PathBuf::from("/dummy/hyper-archive");
    let dummy_source = PathBuf::from("/dummy/hyper-source");
    let fernbank_dir = live_fernbank_mount_dir();

    for body_id in FERNBANK_RESIDENT_BODY_IDS {
        let resolved = resolver
            .resolve_resident_body(body_id, &dummy_archive, &dummy_source)
            .unwrap_or_else(|e| panic!("hyper resolver failed for {body_id}: {e}"));

        assert!(
            !resolved.is_override,
            "Track H resolver must never mark {body_id} as an override"
        );
        assert_eq!(resolved.motion_dir, dummy_archive.join("motion"));
        assert_eq!(resolved.source_dir, dummy_source);
        assert_eq!(resolved.fpa_name, format!("{body_id}.fpa"));
        assert_eq!(resolved.json_name, format!("{body_id}.json"));
        assert_eq!(resolved.materials_dir, dummy_archive.join("scene/meshes"));
        assert!(!resolved.motion_dir.starts_with(&fernbank_dir));
        assert!(!resolved.source_dir.starts_with(&fernbank_dir));
        assert!(!resolved.materials_dir.starts_with(&fernbank_dir));
    }
}

#[test]
fn fernbank_fallback_for_non_resident_body() {
    let fernbank_dir = live_fernbank_mount_dir();
    if !fernbank_dir.join(OVERRIDE_MANIFEST_FILE).is_file() {
        eprintln!(
            "SKIP: live Fernbank mount not present at {} (missing {})",
            fernbank_dir.display(),
            OVERRIDE_MANIFEST_FILE
        );
        return;
    }

    let resolver =
        AssetResolver::fernbank(Some(fernbank_dir)).expect("load live fernbank overrides");
    let dummy_archive = PathBuf::from("/dummy/hyper-archive");
    let dummy_source = PathBuf::from("/dummy/hyper-source");

    let resolved = resolver
        .resolve_resident_body("actor", &dummy_archive, &dummy_source)
        .expect("resolve un-overridden player actor body");

    assert!(
        !resolved.is_override,
        "player body 'actor' (F-03) must fall back to source archive"
    );
    assert_eq!(resolved.motion_dir, dummy_archive.join("motion"));
    assert_eq!(resolved.source_dir, dummy_source);
    assert_eq!(resolved.fpa_name, "actor.fpa");
    assert_eq!(resolved.json_name, "actor.json");
    assert_eq!(resolved.materials_dir, dummy_archive.join("scene/meshes"));
}
