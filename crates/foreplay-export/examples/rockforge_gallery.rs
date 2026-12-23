// SPDX-License-Identifier: GPL-3.0-only
//! Bake the RockForge asset and material gallery to an explicitly selected directory.

use std::{env, fs, path::PathBuf, time::Instant};

use foreplay_export::rockforge::{
    RockReferenceStyle, export_rock_glb, export_rock_glb_with_atlas_limit, render_rock_reference,
    render_rock_reference_with_style,
};
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockRecipe, RockSilhouette};
use image::RgbaImage;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let destination = PathBuf::from(args.next().ok_or(
        "usage: cargo run -p foreplay-export --example rockforge_gallery -- OUTPUT_DIRECTORY [--references|--study]",
    )?);
    let references = match args.next() {
        None => false,
        Some(arg) if arg == "--references" => true,
        Some(arg) if arg == "--study" && args.next().is_none() => {
            return geological_study(&destination);
        }
        Some(_) => return Err("choose --references or --study".into()),
    };
    if args.next().is_some() {
        return Err("too many arguments".into());
    }
    fs::create_dir_all(&destination)?;

    use RockFormation::*;
    let formations = [
        ColumnarBasalt,
        SlateSlabs,
        BlockyGranite,
        LayeredSandstone,
        RiverCobble,
        Shale,
        Gneiss,
        Limestone,
        CrushedGravel,
        Jade,
        Ruby,
        Emerald,
        Diamond,
        Ice,
    ];
    let mut manifest = Vec::with_capacity(formations.len());
    for formation in formations {
        let name = formation.key();
        let (size, height, output) = match formation {
            Ruby | Emerald | Diamond | Jade => (0.05, 0.035, RockOutput::CutGem),
            Ice => (0.35, 0.56, RockOutput::RawCrystal),
            CrushedGravel => (0.045, 0.03, RockOutput::SingleStone),
            SlateSlabs | Shale => (1.6, 0.35, RockOutput::SingleStone),
            ColumnarBasalt => (1.0, 2.4, RockOutput::SingleStone),
            _ => (1.45, 1.05, RockOutput::SingleStone),
        };
        let recipe = RockRecipe {
            output,
            ..RockRecipe::preset(formation, size, height, 42)
        };
        let asset_name = format!("{name}.glb");
        let started = Instant::now();
        let glb = export_rock_glb(&recipe)?;
        let bake_ms = started.elapsed().as_secs_f64() * 1000.0;
        fs::write(destination.join(&asset_name), &glb)?;
        let mut captures = Vec::new();
        if references {
            for azimuth in [24.0, 98.0, 212.0] {
                let filename = format!("{name}-{azimuth:03.0}.png");
                let samples = match formation {
                    Jade | Ruby | Emerald | Diamond | Ice => 64,
                    _ => 16,
                };
                let png = render_rock_reference(&recipe, 128, samples, azimuth)?;
                fs::write(destination.join(&filename), png)?;
                captures.push(json!({ "file": filename, "camera_azimuth_deg": azimuth }));
            }
        }
        manifest.push(json!({
            "recipe": recipe, "asset": asset_name, "asset_bytes": glb.len(),
            "export_bake_ms": bake_ms, "native_references": captures,
        }));
        println!("{asset_name}: {} bytes, {bake_ms:.1} ms", glb.len());
    }
    for output in [
        RockOutput::Cave,
        RockOutput::Tunnel,
        RockOutput::Mountain,
        RockOutput::Cliff,
    ] {
        let recipe = RockRecipe {
            output,
            ..RockRecipe::preset(Limestone, 9.0, 5.0, 42)
        };
        let asset_name = format!("limestone-{}.glb", output.key());
        let started = Instant::now();
        let glb = export_rock_glb(&recipe)?;
        let bake_ms = started.elapsed().as_secs_f64() * 1000.0;
        fs::write(destination.join(&asset_name), &glb)?;
        manifest.push(json!({
            "recipe": recipe, "asset": asset_name, "asset_bytes": glb.len(),
            "export_bake_ms": bake_ms,
        }));
        println!("{asset_name}: {} bytes, {bake_ms:.1} ms", glb.len());
    }
    fs::write(
        destination.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

fn geological_study(destination: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    const PANEL: u32 = 176;
    fs::create_dir_all(destination)?;
    let silhouettes: Vec<_> = RockSilhouette::ALL
        .iter()
        .copied()
        .filter(|shape| *shape != RockSilhouette::Natural)
        .collect();
    let mut sheet = RgbaImage::new(PANEL * 3, PANEL * silhouettes.len() as u32);
    let mut manifest = Vec::with_capacity(silhouettes.len() * 2);
    for (row, shape) in silhouettes.into_iter().enumerate() {
        for (variant, (seed, azimuth)) in [(42, 29.0), (91, 129.0)].into_iter().enumerate() {
            let recipe = RockRecipe {
                subdivisions: if shape == RockSilhouette::LayeredArch {
                    16
                } else {
                    20
                },
                ..RockRecipe::silhouette_preset(shape, seed)
            };
            let stem = format!("{}-{seed}", shape.key());
            let asset = format!("{stem}.glb");
            fs::write(
                destination.join(&asset),
                export_rock_glb_with_atlas_limit(&recipe, 1024)?,
            )?;
            let clay = format!("{stem}-clay.png");
            let image = render_rock_reference_with_style(
                &recipe,
                PANEL,
                8,
                azimuth,
                RockReferenceStyle::Clay,
            )?;
            image::imageops::replace(
                &mut sheet,
                &image::load_from_memory(&image)?.into_rgba8(),
                i64::from(PANEL) * if variant == 0 { 0 } else { 2 },
                (row as i64) * i64::from(PANEL),
            );
            fs::write(destination.join(&clay), image)?;
            let mut receipt =
                json!({"asset": asset, "clay": clay, "azimuth_deg": azimuth, "recipe": recipe});
            if variant == 0 {
                let finish = format!("{stem}-material.png");
                let image = render_rock_reference(&recipe, PANEL, 12, azimuth)?;
                image::imageops::replace(
                    &mut sheet,
                    &image::load_from_memory(&image)?.into_rgba8(),
                    i64::from(PANEL),
                    (row as i64) * i64::from(PANEL),
                );
                fs::write(destination.join(&finish), image)?;
                receipt["material"] = json!(finish);
            }
            manifest.push(receipt);
            println!("Wrote {stem}");
        }
    }
    sheet.save(destination.join("geology-study.png"))?;
    fs::write(
        destination.join("study.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}
