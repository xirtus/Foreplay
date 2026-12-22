// SPDX-License-Identifier: MPL-2.0
//! Measure geometry-only workbench cooks at the two RockForge preview resolutions.

use std::{hint::black_box, time::Instant};

use foreplay_core::rock_forge::cook_rock_recipe;
use foreplay_ir::rock_recipe::{RockFormation, RockRecipe, RockWeathering, RockWeatheringKind};

fn main() -> Result<(), String> {
    let formations = [
        RockFormation::LayeredSandstone,
        RockFormation::BlockyGranite,
        RockFormation::ColumnarBasalt,
        RockFormation::SlateSlabs,
        RockFormation::RiverCobble,
    ];
    for subdivisions in [16, 32] {
        let mut durations_ms = Vec::with_capacity(100);
        let mut max_triangles = 0;
        for index in 0..105 {
            let mut recipe = RockRecipe::preset(
                formations[index % formations.len()],
                1.4,
                0.9,
                (index + 1) as u64,
            );
            recipe.subdivisions = subdivisions;
            recipe.weathering.push(RockWeathering {
                kind: RockWeatheringKind::WindAbrasion,
                intensity: 0.45,
                azimuth_deg: (index as f32 * 23.0) % 360.0,
                ..RockWeathering::default()
            });
            let started = Instant::now();
            let mesh = cook_rock_recipe(black_box(&recipe))
                .map_err(|error| format!("cook failed for seed {}: {error:?}", recipe.seed))?;
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            let triangles = mesh.iter().map(|piece| piece.mesh.indices.len() / 3).sum();
            max_triangles = max_triangles.max(black_box(triangles));
            if index >= 5 {
                durations_ms.push(elapsed);
            }
        }
        durations_ms.sort_unstable_by(f64::total_cmp);
        println!(
            "subdivisions {subdivisions} | {max_triangles} triangles | {:.2} ms p50 | {:.2} ms p95 | {:.2} ms max",
            durations_ms[49], durations_ms[94], durations_ms[99],
        );
    }
    Ok(())
}
