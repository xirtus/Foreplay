// SPDX-License-Identifier: MPL-2.0
//! CLI runner that cooks, verifies, and exports all **12 remaining KOTOR-3 worlds**
//! so **17/17 star systems** in `data/planets.2da.tsv` have validated `.fscn` scenes.
//!
//! Exports:
//! - `scenes/neon_angeles.fscn`
//! - `scenes/orbital_ring.fscn`
//! - `scenes/obsidian_choir.fscn`
//! - `scenes/shadow_arcade.fscn`
//! - `scenes/gabor_ridge.fscn`
//! - `scenes/citadel_city.fscn`
//! - `scenes/coral_crown.fscn`
//! - `scenes/mutan_foundry.fscn`
//! - `scenes/duel_spire.fscn`
//! - `scenes/oracle_dread.fscn`
//! - `scenes/mainframe.fscn`
//! - `scenes/shattered_echo.fscn`
//!
//! Usage:
//!   cargo run --example generate_all_17_worlds
//!   cargo run --example generate_all_17_worlds -- --out-dir /path/to/output --telemetry-json receipts.json

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use foreplay_ir::IrScene;
use foreplay_rpg::kotor_modules::{DisplayNameMode, RoomLayoutEntry};
use starlight_kotor::galaxy_worlds_tier2::{all_17_galaxy_planet_scenes, cook_all_tier2_worlds};
use starlight_kotor::procedural_worlds::ProceduralWorldReceipt;
use starlight_kotor::universe::GalaxyCatalog;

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

    let catalog = GalaxyCatalog::load_embedded(DisplayNameMode::Codename)?;
    let worlds = cook_all_tier2_worlds()?;
    println!(
        "=== Cooking & Verifying {} Tier-2/3/4 /fpdev Worlds (completing 17/17 KOTOR-3 Galaxy) into {} ===",
        worlds.len(),
        cli.out_dir.display()
    );

    let mut receipts: Vec<ProceduralWorldReceipt> = Vec::with_capacity(worlds.len());

    for world in &worlds {
        let planet = catalog
            .planet(world.world_id)
            .ok_or_else(|| format!("planet `{}` missing from planets.2da.tsv", world.world_id))?;

        // 1. Validate FmodAreaPackage + exact zone count + connected .vis BFS.
        world.area_package.validate()?;
        if world.area_package.rooms.len() != planet.zones as usize {
            return Err(format!(
                "world `{}` room count ({}) != planets.2da.tsv zones ({})",
                world.world_id,
                world.area_package.rooms.len(),
                planet.zones
            )
            .into());
        }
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

        // 2. Verify contiguous walkable walkmesh across every room & every .vis link.
        let by_id: BTreeMap<&str, &RoomLayoutEntry> = world
            .area_package
            .rooms
            .iter()
            .map(|r| (r.room_id.as_str(), r))
            .collect();
        for (src, dsts) in &world.area_package.visibility {
            let a = by_id[src.as_str()].position;
            for dst in dsts {
                let b = by_id[dst.as_str()].position;
                for step in 0..=8 {
                    let t = step as f32 / 8.0;
                    let sx = a[0] + (b[0] - a[0]) * t;
                    let sz = a[2] + (b[2] - a[2]) * t;
                    let hit = world.area_package.query_walkmesh(sx, sz);
                    if !hit.is_some_and(|(surf, _, _)| surf.is_walkable()) {
                        return Err(format!(
                            "world `{}` corridor `{src} -> {dst}` failed contiguous walkmesh check at t={t:.2}",
                            world.world_id
                        )
                        .into());
                    }
                }
            }
        }

        // 3. Verify SharedGroundField clearance & WorldField wet vs dry friction delta.
        let violations = world.count_clearance_violations();
        if violations != 0 {
            return Err(format!(
                "world `{}` failed clearance check with {violations} violations",
                world.world_id
            )
            .into());
        }
        let wet = world
            .evaluate_surface_at(world.wet_probe_pos)
            .ok_or_else(|| format!("missing wet probe cell in `{}`", world.world_id))?;
        let dry = world
            .evaluate_surface_at(world.dry_probe_pos)
            .ok_or_else(|| format!("missing dry probe cell in `{}`", world.world_id))?;
        if (dry.friction_mu - wet.friction_mu) <= 0.15 {
            return Err(format!(
                "world `{}` dry ({:.3}) vs wet ({:.3}) friction_mu insufficiently differentiated",
                world.world_id, dry.friction_mu, wet.friction_mu
            )
            .into());
        }

        // 4. Lossless .fscn round-trip & write to disk.
        let fscn_text = world.ir_scene.to_fscn_string();
        let reparsed = IrScene::from_fscn_str(&fscn_text)?;
        if reparsed != world.ir_scene {
            return Err(format!("lossless .fscn round-trip mismatch for `{}`", world.world_id).into());
        }

        let rel_path = world
            .scene_rel_path
            .ok_or_else(|| format!("world `{}` missing scene_rel_path", world.world_id))?;
        let dst = cli.out_dir.join(rel_path);
        fs::write(&dst, &fscn_text)?;

        let receipt = world.receipt();
        println!(
            "  [EXPORTED] {:<16} ({} zones, {:<18}) -> {:<30} {:>6} B | {:>2} nodes | wf_cells={} | mu(wet={:.3}, dry={:.3}) | violations={}",
            world.world_id,
            world.area_package.rooms.len(),
            planet.kotor_parity,
            rel_path,
            fscn_text.len(),
            world.ir_scene.nodes.len(),
            receipt.world_field_populated_cells,
            receipt.wet_probe_friction_mu,
            receipt.dry_probe_friction_mu,
            receipt.clearance_violations
        );
        receipts.push(receipt);
    }

    // Verify 17/17 planet coverage across the galaxy scene registry.
    let registry = all_17_galaxy_planet_scenes();
    let registry_ids: BTreeSet<&str> = registry.iter().map(|e| e.planet_id).collect();
    let catalog_ids: BTreeSet<&str> = catalog.planets.iter().map(|p| p.id.as_str()).collect();
    if registry_ids != catalog_ids {
        return Err(format!(
            "17/17 galaxy planet coverage mismatch: registry={} catalog={}",
            registry_ids.len(),
            catalog_ids.len()
        )
        .into());
    }

    let mut present_on_disk = 0usize;
    for entry in &registry {
        if cli.out_dir.join(entry.scene_rel_path).exists() {
            present_on_disk += 1;
        }
    }
    println!(
        "=== 17/17 KOTOR-3 Galaxy Coverage Verified: {}/{} planet scenes present in {} ===",
        present_on_disk,
        registry.len(),
        cli.out_dir.join("scenes").display()
    );

    if let Some(path) = &cli.telemetry_json {
        let json = serde_json::to_string_pretty(&receipts)?;
        fs::write(path, &json)?;
        println!("Wrote JSON telemetry receipts -> {}", path.display());
    }

    Ok(())
}
