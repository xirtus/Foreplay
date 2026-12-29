// SPDX-License-Identifier: GPL-3.0-only
//! Fingerprint only inputs of derived caches. Hashes are local to this
//! toolchain, so a change of compiler is free to invalidate old entries.
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::{env, fs};

fn read(path: &str) -> Vec<u8> {
    println!("cargo:rerun-if-changed={path}");
    fs::read(path).unwrap_or_else(|e| panic!("cook input {path}: {e}"))
}

fn sources(id: &mut DefaultHasher, dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap()).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            sources(id, &path);
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "rs") {
            path.hash(id);
            fs::read(&path).unwrap().hash(id);
        }
    }
}

fn main() {
    let mut base = DefaultHasher::new();
    for key in [
        "TARGET",
        "CARGO_CFG_TARGET_FEATURE",
        "PROFILE",
        "DEBUG",
        "OPT_LEVEL",
    ] {
        env::var_os(key).hash(&mut base);
    }
    // Use the engine's lock even when Cargo was invoked in a generated game.
    // Watch individual package stanzas rather than expiring an island for
    // an unrelated editor, networking or audio upgrade.
    let lock = String::from_utf8(read("../../Cargo.lock")).unwrap();
    for pkg in lock.split("[[package]]") {
        let Some(name) = pkg
            .trim_start()
            .strip_prefix("name = \"")
            .and_then(|rest| rest.split('"').next())
        else {
            continue;
        };
        if matches!(
            name,
            "image" | "mapsynth" | "glam" | "bevy_math" | "bytemuck" | "serde_json"
        ) {
            pkg.hash(&mut base);
        }
    }
    for path in ["src/mesh.rs", "src/noise.rs"] {
        read(path).hash(&mut base);
    }
    // The packer and mip filter are shared. A change to one procedural
    // generator or its bundled source images should only rebuild that atlas.
    let mut material = base.clone();
    read("src/material_stream.rs").hash(&mut material);
    read("src/rocktex/mipmaps.rs").hash(&mut material);
    for (atlas, path) in [
        ("ROCK", "src/rocktex.rs"),
        ("GROUND", "src/groundtex.rs"),
        ("WALL", "src/walltex.rs"),
    ] {
        let mut key = material.clone();
        if atlas == "GROUND" {
            read("../foreplay-render/src/pbr_material_atlas.rs").hash(&mut key);
        }
        let source = String::from_utf8(read(path)).unwrap();
        source.hash(&mut key);
        for literal in source.split("tex!(\"").skip(1) {
            let file = literal.split('"').next().unwrap();
            assert!(!file.contains(['/', '\\']) && file.ends_with(".jpg"));
            read(&format!("../../templates/coastal-materials/{file}")).hash(&mut key);
        }
        println!(
            "cargo:rustc-env=FP_{atlas}_MATERIAL_COOK_ID={:016x}",
            key.finish()
        );
    }

    let mut animal = base.clone();
    for path in [
        "../foreplay-fauna/src",
        "../foreplay-eyes/src",
        "../foreplay-motion/src",
        "../foreplay-rive/src",
    ] {
        sources(&mut animal, Path::new(path));
    }
    // The swimming films depend on the animation and fauna sources as
    // well as the reef. A low-detail sample of one fish cannot cover them.
    let mut sea = animal.clone();
    for path in ["../foreplay-reef/src", "../foreplay-quarry/src"] {
        sources(&mut sea, Path::new(path));
    }
    for path in ["src/sea_life.rs", "data/sea_life.json"] {
        read(path).hash(&mut sea);
    }
    println!("cargo:rustc-env=FP_SEA_LIFE_COOK_ID={:016x}", sea.finish());
    read("src/play/beasts.rs").hash(&mut animal);
    println!("cargo:rustc-env=FP_ANIMAL_COOK_ID={:016x}", animal.finish());

    let mut train = base.clone();
    sources(&mut train, Path::new("../foreplay-rail/src"));
    for path in [
        "../foreplay-crumple/src/shape.rs",
        "src/railway.rs",
        "src/play/train/cache.rs",
    ] {
        read(path).hash(&mut train);
    }
    println!("cargo:rustc-env=FP_TRAIN_COOK_ID={:016x}", train.finish());

    let mut city = base;
    for path in [
        "data/riviera.json",
        "data/trees.json",
        "src/town.rs",
        "src/townlife.rs",
        "src/town_plants.rs",
        "src/harbor.rs",
        "src/greek.rs",
        "src/rooftile.rs",
        "src/riviera.rs",
        "src/layout.rs",
        "src/clinic.rs",
        "src/vegetation.rs",
        "src/trees.rs",
        "src/railway.rs",
        "src/play/combat/guns.rs",
        "../foreplay-core/src/pcg_graph.rs",
        "../foreplay-core/src/pcg_biome_assemblies.rs",
    ] {
        read(path).hash(&mut city);
    }
    for path in [
        "../foreplay-riviera/src",
        "../foreplay-bouquet/src",
        "../foreplay-polyamour/src",
        "../foreplay-flora/src",
        "../foreplay-armory/src",
        "../foreplay-quarry/src",
        "../foreplay-rail/src",
    ] {
        sources(&mut city, Path::new(path));
    }
    println!("cargo:rustc-env=FP_CITY_COOK_ID={:016x}", city.finish());
    let mut vegetation = city;
    for path in [
        "src/sea_plants.rs",
        "src/sea_door.rs",
        "src/rocks.rs",
        "src/cliff.rs",
        "data/rocks.json",
        "data/sea_plants.json",
    ] {
        read(path).hash(&mut vegetation);
    }
    sources(&mut vegetation, Path::new("../foreplay-seaflora/src"));
    println!(
        "cargo:rustc-env=FP_VEGETATION_COOK_ID={:016x}",
        vegetation.finish()
    );
}
