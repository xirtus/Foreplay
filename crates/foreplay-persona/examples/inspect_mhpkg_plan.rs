// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Print the class-backed asset plan for a reference-character `.mhpkg` or for a saved
//! `inspect_mhpkg --json` inspection file.
//!
//! Usage:
//!   cargo run --locked -p foreplay-persona --example inspect_mhpkg_plan -- \
//!       package.mhpkg [--json]
//!   cargo run --locked -p foreplay-persona --example inspect_mhpkg_plan -- \
//!       port_mounts/persona-mc-tina-inspection.json [--json]

use std::env;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foreplay_persona::mhpkg::{MhpkgInspection, inspect_mhpkg};
use foreplay_persona::mhpkg_plan::{
    MhpkgCharacterPlan, MhpkgDnaAssetPlan, MhpkgGroomBundle, MhpkgOutfitBundle,
};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("inspect_mhpkg_plan: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let Some(input_path) = args.next().map(PathBuf::from) else {
        return Err("usage: inspect_mhpkg_plan <package.mhpkg|inspection.json> [--json]".into());
    };
    let mut json = false;
    for arg in args {
        match arg.to_string_lossy().as_ref() {
            "--json" => json = true,
            other => return Err(format!("unknown argument '{other}'").into()),
        }
    }

    let inspection = load_inspection(&input_path)?;
    let plan = MhpkgCharacterPlan::from_inspection(&inspection);
    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        print_summary(&plan);
    }
    Ok(())
}

fn load_inspection(path: &Path) -> Result<MhpkgInspection, Box<dyn std::error::Error>> {
    let is_json = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if is_json {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    } else {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Ok(inspect_mhpkg(&mut reader)?)
    }
}

fn print_summary(plan: &MhpkgCharacterPlan) {
    println!("package: {}", plan.package_name);
    println!("object path: {}", plan.object_path);
    println!(
        "uassets: {}   classes: {}   root character-class packages: {}",
        plan.uasset_count,
        plan.class_count,
        plan.root_packages.len()
    );
    for root in &plan.root_packages {
        println!("  root: {} ({} bytes)", root.path, root.bytes);
    }
    println!("DNA assets: {}", plan.dna_assets.len());
    for dna in &plan.dna_assets {
        print_dna(dna);
    }
    println!("groom bundles: {}", plan.grooms.len());
    for bundle in &plan.grooms {
        print_groom(bundle);
    }
    println!("outfit bundles: {}", plan.outfits.len());
    for bundle in &plan.outfits {
        print_outfit(bundle);
    }
    println!("top-level Fab groups: {}", plan.fab_groups.len());
    for group in &plan.fab_groups {
        println!(
            "  - {} [{}]: {} assets, {} bytes",
            group.name,
            group.kind.as_str(),
            group.asset_count,
            group.total_bytes
        );
    }
    println!(
        "textures: {} (skin {}, groom {}, outfit {}, placeholder {}, unknown {})",
        plan.texture_role_counts.total,
        plan.texture_role_counts.skin,
        plan.texture_role_counts.groom,
        plan.texture_role_counts.outfit,
        plan.texture_role_counts.placeholder,
        plan.texture_role_counts.unknown
    );
    println!(
        "assets outside Fab groups: {}",
        plan.assets_outside_fab_groups
    );
    println!("warnings: {}", plan.warnings.len());
    for warning in &plan.warnings {
        println!("  - {warning}");
    }
}

fn print_dna(dna: &MhpkgDnaAssetPlan) {
    match &dna.stream {
        Some(stream) => println!(
            "  - {}: {} (offset {}, length {} bytes, version {:?}, {} layers)",
            dna.role.as_str(),
            dna.asset.path,
            stream.offset,
            stream.byte_len,
            stream.version,
            stream.layer_count
        ),
        None => println!(
            "  - {}: {} (no validated DNA stream)",
            dna.role.as_str(),
            dna.asset.path
        ),
    }
}

fn groom_asset_count(bundle: &MhpkgGroomBundle) -> usize {
    bundle.groom_assets.len()
        + bundle.groom_binding_assets.len()
        + bundle.skeletons.len()
        + bundle.skeletal_meshes.len()
        + bundle.physics_assets.len()
        + bundle.materials.len()
        + bundle.material_instances.len()
        + bundle.material_functions.len()
        + bundle.textures.len()
        + bundle.static_meshes.len()
        + bundle.dataflows.len()
        + bundle.other_assets.len()
}

fn print_groom(bundle: &MhpkgGroomBundle) {
    println!(
        "  - {} [{}]: groom {}, binding {}, skeleton {}, skeletal mesh {}, physics {}, materials {}/{}/{}, textures {}, static meshes {}, dataflows {}, other {}",
        bundle.fab_group,
        groom_asset_count(bundle),
        bundle.groom_assets.len(),
        bundle.groom_binding_assets.len(),
        bundle.skeletons.len(),
        bundle.skeletal_meshes.len(),
        bundle.physics_assets.len(),
        bundle.materials.len(),
        bundle.material_instances.len(),
        bundle.material_functions.len(),
        bundle.textures.len(),
        bundle.static_meshes.len(),
        bundle.dataflows.len(),
        bundle.other_assets.len()
    );
    for warning in &bundle.warnings {
        println!("    warning: {warning}");
    }
}

fn outfit_asset_count(bundle: &MhpkgOutfitBundle) -> usize {
    bundle.chaos_outfit_assets.len()
        + bundle.chaos_cloth_assets.len()
        + bundle.dataflows.len()
        + bundle.skeletal_meshes.len()
        + bundle.static_meshes.len()
        + bundle.skeletons.len()
        + bundle.physics_assets.len()
        + bundle.materials.len()
        + bundle.material_instances.len()
        + bundle.material_functions.len()
        + bundle.textures.len()
        + bundle.texture_arrays.len()
        + bundle.other_assets.len()
}

fn print_outfit(bundle: &MhpkgOutfitBundle) {
    println!(
        "  - {} [{}]: outfit {}, cloth {}, dataflow {}, skeletal mesh {}, static mesh {}, skeleton {}, physics {}, materials {}/{}/{}, textures {}, texture arrays {}, other {}",
        bundle.fab_group,
        outfit_asset_count(bundle),
        bundle.chaos_outfit_assets.len(),
        bundle.chaos_cloth_assets.len(),
        bundle.dataflows.len(),
        bundle.skeletal_meshes.len(),
        bundle.static_meshes.len(),
        bundle.skeletons.len(),
        bundle.physics_assets.len(),
        bundle.materials.len(),
        bundle.material_instances.len(),
        bundle.material_functions.len(),
        bundle.textures.len(),
        bundle.texture_arrays.len(),
        bundle.other_assets.len()
    );
    for warning in &bundle.warnings {
        println!("    warning: {warning}");
    }
}
