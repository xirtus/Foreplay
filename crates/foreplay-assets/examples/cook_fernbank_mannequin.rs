// SPDX-License-Identifier: MPL-2.0
//! CLI cooker for the Fernbank F-01 NPC Wooden Mannequin (`2855`–`2858`).
//!
//! Usage:
//! ```bash
//! CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 \
//!   cargo run -p foreplay-assets --example cook_fernbank_mannequin
//! ```
//! Optional positional arguments: `[input_glb_path] [output_dir]`

use foreplay_assets::fernbank_cook::{
    EXPECTED_MESHY_MANNEQUIN_SHA256, FERNBANK_RESIDENT_BODY_IDS, FernbankCookConfig,
    FernbankOverrideManifest, cook_fernbank_mannequin_glb,
};
use std::path::PathBuf;

const DEFAULT_GLB_PATH: &str = "/Users/xmacbookm5/Projects/rustgames/meshy/defaultNPC-manniquin/Meshy_AI_Back_View_of_a_Wooden_Mannequin_20260317_animated_mixamo_All_animation.glb";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let glb_path = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_GLB_PATH));
    let out_dir = args.get(1).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/fernbank")
    });

    let config = FernbankCookConfig::default();
    let report = cook_fernbank_mannequin_glb(&glb_path, &out_dir, &config)?;

    // Strict post-cook verification gates
    assert_eq!(
        report.input_glb_sha256, EXPECTED_MESHY_MANNEQUIN_SHA256,
        "input GLB SHA-256 mismatch"
    );
    assert_eq!(report.summary.vertex_count, 87_412, "vertex count mismatch");
    assert_eq!(
        report.summary.triangle_count, 146_826,
        "triangle count mismatch"
    );
    assert_eq!(report.summary.joint_count, 24, "joint count mismatch");
    assert!(
        (report.summary.height_meters - 1.70).abs() < 0.05,
        "unexpected mannequin height: {:.4} m",
        report.summary.height_meters
    );

    // Re-parse `fernbank_overrides.json` to confirm all 4 resident body IDs are present.
    let manifest_bytes = std::fs::read(&report.manifest_path)?;
    let manifest: FernbankOverrideManifest = serde_json::from_slice(&manifest_bytes)?;
    for body_id in FERNBANK_RESIDENT_BODY_IDS {
        assert!(
            manifest.bodies.contains_key(body_id),
            "missing body {body_id} in fernbank_overrides.json"
        );
    }

    println!("Fernbank F-01 NPC Mannequin cooked & verified:");
    println!("  Input GLB:      {} ({} bytes)", glb_path.display(), report.input_glb_bytes);
    println!("  Input SHA-256:  {}", report.input_glb_sha256);
    println!("  Cooked .fpa:    {} ({} bytes)", report.fpa_path.display(), report.fpa_bytes);
    println!("  .fpa SHA-256:   {}", report.fpa_sha256);
    println!(
        "  Geometry:       {} verts, {} tris ({} indices), {} joints, material IDs {:?}",
        report.summary.vertex_count,
        report.summary.triangle_count,
        report.summary.index_count,
        report.summary.joint_count,
        report.summary.material_ids
    );
    println!(
        "  Decoded AABB:   min=[{:.4}, {:.4}, {:.4}] max=[{:.4}, {:.4}, {:.4}] height={:.4} m",
        report.summary.aabb_min[0],
        report.summary.aabb_min[1],
        report.summary.aabb_min[2],
        report.summary.aabb_max[0],
        report.summary.aabb_max[1],
        report.summary.aabb_max[2],
        report.summary.height_meters
    );
    println!("  Min |det(bind)|: {:.6}", report.summary.min_bind_det_abs);
    if let Some(png_path) = &report.albedo_png_path {
        println!(
            "  Albedo PNG:     {} ({} bytes)",
            png_path.display(),
            report.albedo_png_bytes
        );
    }
    println!("  Materials JSON: {}", report.materials_json_path.display());
    println!(
        "  Manifest JSON:  {} (bodies: {:?})",
        report.manifest_path.display(),
        manifest.bodies.keys().collect::<Vec<_>>()
    );
    println!(
        "  Embedded clips: {:?}",
        report
            .clips
            .iter()
            .map(|c| format!("{} ({:.2}s, {} tracks)", c.name, c.duration, c.track_count))
            .collect::<Vec<_>>()
    );

    Ok(())
}
