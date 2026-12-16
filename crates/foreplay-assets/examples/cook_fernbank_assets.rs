// SPDX-License-Identifier: MPL-2.0
//! CLI cooker & Track F independence verifier for Fernbank-owned assets (`F-01`..`F-08`).
//!
//! Cooks the Foreplay `MPL-2.0` Fernbank player hero rigs (`WayfarerMale` `900101` and
//! `WayfarerFemale` `900102`) into `port_mounts/fernbank/` **without clobbering** the working
//! `F-01` resident mannequin (`fernbank_mannequin.fpa`, `2855`–`2858`, `900001_albedo.png`, and
//! all 15 `.fpclip` / `.fpclip.fp` files), merges `materials/materials.json` and
//! `fernbank_overrides.json`, and emits `fernbank_independence_report.json`.
//!
//! Usage:
//! ```bash
//! CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 \
//!   cargo run -p foreplay-assets --example cook_fernbank_assets
//! ```
//! Optional positional argument: `[output_dir]`

use foreplay_assets::fernbank_cook::{
    FERNBANK_RESIDENT_BODY_IDS, FernbankMaterialEntry, FernbankOverrideManifest,
    decode_and_verify_fpskin01, sha256_hex,
};
use foreplay_assets::fernbank_player_rig::{
    FERNBANK_CANONICAL_GROUP_IDS, FERNBANK_PLAYER_FEMALE_MATERIAL_ID,
    FERNBANK_PLAYER_MALE_MATERIAL_ID, FERNBANK_PLAYER_OVERRIDE_KEYS, FERNBANK_RESIDENT_CLIP_ROLES,
    build_track_f_asset_register, cook_fernbank_player_assets_to_dir,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_dir = args.first().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank")
    });

    // Record existing F-01 mannequin SHA-256 before cooking so we can assert zero clobbering.
    let f01_fpa_path = out_dir.join("motion/fernbank_mannequin.fpa");
    let pre_f01_sha = if f01_fpa_path.exists() {
        Some(sha256_hex(&std::fs::read(&f01_fpa_path)?))
    } else {
        None
    };

    let report = cook_fernbank_player_assets_to_dir(&out_dir)
        .map_err(|e| std::io::Error::other(format!("cook_fernbank_player_assets_to_dir: {e}")))?;

    // 1. Verify existing F-01 mannequin binary is byte-identical if it existed before cooking.
    if let Some(expected_f01_sha) = &pre_f01_sha {
        let post_f01_sha = sha256_hex(&std::fs::read(&f01_fpa_path)?);
        assert_eq!(
            &post_f01_sha, expected_f01_sha,
            "F-01 mannequin .fpa was unexpectedly modified"
        );
    }

    // 2. Re-read and verify cooked WayfarerMale + WayfarerFemale FPSKIN01 binaries from disk.
    let male_disk_bytes = std::fs::read(&report.male_fpa_path)?;
    let female_disk_bytes = std::fs::read(&report.female_fpa_path)?;
    let male_summary = decode_and_verify_fpskin01(&male_disk_bytes)?;
    let female_summary = decode_and_verify_fpskin01(&female_disk_bytes)?;
    assert_eq!(male_summary, report.male_rig.summary);
    assert_eq!(female_summary, report.female_rig.summary);
    assert_eq!(sha256_hex(&male_disk_bytes), report.male_rig.fpa_sha256);
    assert_eq!(sha256_hex(&female_disk_bytes), report.female_rig.fpa_sha256);

    // 3. Verify merged fernbank_overrides.json, F-01/F-02 resident files on disk, and materials/materials.json.
    let manifest: FernbankOverrideManifest =
        serde_json::from_slice(&std::fs::read(&report.manifest_path)?)?;
    if pre_f01_sha.is_some() {
        for body_id in FERNBANK_RESIDENT_BODY_IDS {
            assert!(
                manifest.bodies.contains_key(body_id),
                "missing preserved F-01 resident body {body_id} in fernbank_overrides.json"
            );
            let body_json = out_dir.join(format!("motion/{body_id}.json"));
            assert!(
                body_json.exists(),
                "missing F-01 resident descriptor {}",
                body_json.display()
            );
        }
        for role in FERNBANK_RESIDENT_CLIP_ROLES {
            let fpclip = out_dir.join(format!("motion/fernbank_{role}.fpclip"));
            let native = out_dir.join(format!("motion/native/fernbank_{role}.fpclip.fp"));
            assert!(
                fpclip.exists(),
                "missing F-02 resident clip index {}",
                fpclip.display()
            );
            assert!(
                native.exists(),
                "missing F-02 resident native packet {}",
                native.display()
            );
        }
    }
    for key in FERNBANK_PLAYER_OVERRIDE_KEYS {
        assert!(
            manifest.bodies.contains_key(key),
            "missing cooked F-03 entry {key} in fernbank_overrides.json"
        );
    }

    let materials: BTreeMap<String, FernbankMaterialEntry> =
        serde_json::from_slice(&std::fs::read(&report.materials_json_path)?)?;
    assert!(materials.contains_key(&FERNBANK_PLAYER_MALE_MATERIAL_ID.to_string()));
    assert!(materials.contains_key(&FERNBANK_PLAYER_FEMALE_MATERIAL_ID.to_string()));
    if pre_f01_sha.is_some() {
        assert!(materials.contains_key("900001"));
    }

    // 4. Verify complete F-01..F-08 Track F independence report.
    assert!(
        report.independence_report.is_complete_track_f_independent(),
        "Track F independence audit did not pass: {:?}",
        report.independence_report
    );
    assert_eq!(
        report.independence_report.total_groups,
        FERNBANK_CANONICAL_GROUP_IDS.len()
    );

    let f01_sha_for_display = pre_f01_sha
        .as_deref()
        .unwrap_or("unmounted");
    let groups = build_track_f_asset_register(
        f01_sha_for_display,
        &report.male_rig,
        &report.female_rig,
    );

    println!("Fernbank Track F Asset Independence Cooker & Verifier:");
    println!("  Output dir:       {}", report.out_dir.display());
    if let Some(f01_sha) = &pre_f01_sha {
        println!("  F-01 preserved:   motion/fernbank_mannequin.fpa (SHA-256 {f01_sha})");
    }
    println!(
        "  WayfarerMale:     {} ({} bytes, SHA-256 {})",
        report.male_fpa_path.display(),
        male_disk_bytes.len(),
        report.male_rig.fpa_sha256
    );
    println!(
        "    Geometry:       {} verts, {} tris, {} joints, material {:?}, height={:.4} m, AABB=[{:.4}..{:.4}, {:.4}..{:.4}, {:.4}..{:.4}]",
        male_summary.vertex_count,
        male_summary.triangle_count,
        male_summary.joint_count,
        male_summary.material_ids,
        male_summary.height_meters,
        male_summary.aabb_min[0],
        male_summary.aabb_max[0],
        male_summary.aabb_min[1],
        male_summary.aabb_max[1],
        male_summary.aabb_min[2],
        male_summary.aabb_max[2]
    );
    println!(
        "  WayfarerFemale:   {} ({} bytes, SHA-256 {})",
        report.female_fpa_path.display(),
        female_disk_bytes.len(),
        report.female_rig.fpa_sha256
    );
    println!(
        "    Geometry:       {} verts, {} tris, {} joints, material {:?}, height={:.4} m, AABB=[{:.4}..{:.4}, {:.4}..{:.4}, {:.4}..{:.4}]",
        female_summary.vertex_count,
        female_summary.triangle_count,
        female_summary.joint_count,
        female_summary.material_ids,
        female_summary.height_meters,
        female_summary.aabb_min[0],
        female_summary.aabb_max[0],
        female_summary.aabb_min[1],
        female_summary.aabb_max[1],
        female_summary.aabb_min[2],
        female_summary.aabb_max[2]
    );
    println!(
        "  Materials JSON:   {} (IDs: {:?})",
        report.materials_json_path.display(),
        materials.keys().collect::<Vec<_>>()
    );
    println!(
        "  Manifest JSON:    {} (bodies: {:?})",
        report.manifest_path.display(),
        manifest.bodies.keys().collect::<Vec<_>>()
    );
    println!(
        "  Audit report:     {} ({}/{} groups verified, {:.1}%, 0 Hyper fallbacks, register SHA-256 {})",
        report.independence_report_path.display(),
        report.independence_report.replaced_groups,
        report.independence_report.total_groups,
        report.independence_report.replacement_percent,
        report.independence_report.register_sha256
    );
    for g in &groups {
        println!(
            "    {} [{}] {:?} ({} refs) — provenance SHA-256 {}",
            g.id,
            g.name,
            g.status,
            g.replacement_refs.len(),
            g.provenance_sha256.as_deref().unwrap_or("none")
        );
    }

    Ok(())
}
