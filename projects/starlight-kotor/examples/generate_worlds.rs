// SPDX-License-Identifier: MPL-2.0
//! CLI runner that cooks, verifies, and exports `/fpdev` pure-Rust procedural planetary `.fscn`
//! scenes and structured JSON telemetry receipts for **The Vibe (Project Starlight — KOTOR 3)**.
//!
//! Exports:
//! - `scenes/ahto_pacific_arcology.fscn`
//! - `scenes/helios_dust_canyons.fscn`
//! - `scenes/sanno_falls_valley.fscn`
//!
//! Also cooks & verifies `waldaria_river_gorge` (multi-drop waterfall + plunge pools + canopy trees).
//!
//! Usage:
//!   cargo run --example generate_worlds
//!   cargo run --example generate_worlds -- --out-dir /path/to/output --telemetry-json receipts.json

use std::fs;
use std::path::PathBuf;

use foreplay_ir::IrScene;
use starlight_kotor::procedural_worlds::{ProceduralWorldReceipt, cook_all_flagship_worlds};

struct CliArgs {
    out_dir: PathBuf,
    telemetry_json: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut telemetry_json = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                let dir = args
                    .next()
                    .ok_or_else(|| "--out-dir requires a directory path".to_string())?;
                out_dir = PathBuf::from(dir);
            }
            "--telemetry-json" => {
                let path = args
                    .next()
                    .ok_or_else(|| "--telemetry-json requires a file path".to_string())?;
                telemetry_json = Some(PathBuf::from(path));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(CliArgs {
        out_dir,
        telemetry_json,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_args()?;
    let scenes_dir = cli.out_dir.join("scenes");
    fs::create_dir_all(&scenes_dir)?;

    let worlds = cook_all_flagship_worlds()?;
    println!(
        "=== Cooking & Verifying {} Flagship /fpdev Procedural Worlds into {} ===",
        worlds.len(),
        cli.out_dir.display()
    );

    let mut receipts: Vec<ProceduralWorldReceipt> = Vec::with_capacity(worlds.len());

    for world in &worlds {
        // 1. Validate FmodAreaPackage + room connectivity BFS.
        world.area_package.validate()?;
        let start_room = &world.area_package.rooms[0].room_id;
        let reachable = world
            .area_package
            .visible_rooms(start_room, world.area_package.rooms.len())?;
        if reachable.len() != world.area_package.rooms.len() {
            return Err(format!(
                "world `{}` has disconnected rooms: BFS reached {}/{}",
                world.world_id,
                reachable.len(),
                world.area_package.rooms.len()
            )
            .into());
        }

        // 2. Verify shared ground clearance invariant.
        let violations = world.count_clearance_violations();
        if violations != 0 {
            return Err(format!(
                "world `{}` failed shared ground clearance check with {} violations",
                world.world_id, violations
            )
            .into());
        }

        // 3. Verify WorldField wet vs dry grip differentiation.
        let wet = world
            .evaluate_surface_at(world.wet_probe_pos)
            .ok_or_else(|| format!("missing wet probe cell in `{}`", world.world_id))?;
        let dry = world
            .evaluate_surface_at(world.dry_probe_pos)
            .ok_or_else(|| format!("missing dry probe cell in `{}`", world.world_id))?;
        if (dry.friction_mu - wet.friction_mu).abs() <= 0.15 {
            return Err(format!(
                "world `{}` wet ({:.3}) vs dry ({:.3}) friction_mu insufficiently differentiated",
                world.world_id, wet.friction_mu, dry.friction_mu
            )
            .into());
        }

        // 4. Verify lossless .fscn round-trip and export the 3 showcase planetary scenes.
        let fscn_text = world.ir_scene.to_fscn_string();
        let reparsed = IrScene::from_fscn_str(&fscn_text)?;
        if reparsed != world.ir_scene {
            return Err(
                format!("lossless .fscn round-trip mismatch for `{}`", world.world_id).into(),
            );
        }

        if let Some(rel_path) = world.scene_rel_path {
            let dst = cli.out_dir.join(rel_path);
            fs::write(&dst, &fscn_text)?;
            println!(
                "  [EXPORTED] {:<24} -> {} ({} bytes, {} nodes)",
                world.world_id,
                rel_path,
                fscn_text.len(),
                world.ir_scene.nodes.len()
            );
        } else {
            println!(
                "  [VERIFIED] {:<24} (in-memory gorge showcase, {} nodes)",
                world.world_id,
                world.ir_scene.nodes.len()
            );
        }

        let receipt = world.receipt();
        println!(
            "             rev={} elev=[{:.1}m..{:.1}m] plunge_pools={} max_drop={:.1}m vents={} rocks={} trees={} wf_cells={} mu(wet={:.3}, dry={:.3}) violations={}",
            receipt.ground_revision,
            receipt.min_elevation_m,
            receipt.max_elevation_m,
            receipt.plunge_pool_count,
            receipt.max_waterfall_drop_m,
            receipt.hydrothermal_vent_count,
            receipt.rock_outcrop_count,
            receipt.botanical_tree_count,
            receipt.world_field_populated_cells,
            receipt.wet_probe_friction_mu,
            receipt.dry_probe_friction_mu,
            receipt.clearance_violations
        );
        receipts.push(receipt);
    }

    let json = serde_json::to_string_pretty(&receipts)?;
    if let Some(path) = &cli.telemetry_json {
        fs::write(path, &json)?;
        println!("Wrote JSON telemetry receipts -> {}", path.display());
    } else {
        println!("\n=== JSON Telemetry Receipts ===\n{json}");
    }

    Ok(())
}
