// SPDX-License-Identifier: MPL-2.0

//! Feed the reusable weathering recipe the native island's surveyed heightfield.
//! The accepted relief is stored separately from the source and never replaces
//! the south bridge, river, Alpine ford or road support.

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::{
    IrScene, NodeId,
    terrain_recipe::{GroundProfile, TerrainFeature, TerrainRecipe, TerrainRecipeBinding},
};
use foreplay_terrain::terrain_recipe::cook_terrain_recipe;
use std::path::Path;

use super::{
    terrain_benchmark::{overlay, protected_probes, sample_source_tile},
    types::{BUNKER_DOOR_POS, PLUNGE_POOL_POS, WATERFALL_LIP_POS},
    world_gen::IslandWorld,
};

const ORIGIN: Vec2 = Vec2::new(-116.0, -208.0);
const PITCH_M: f32 = 1.5;
const WIDTH: u32 = 171;
const HEIGHT: u32 = 161;

pub(super) fn prepare(base: IslandWorld) -> Result<(IslandWorld, TerrainRecipeBinding), String> {
    let source = sample_source_tile(&base, WIDTH, HEIGHT, ORIGIN, PITCH_M);
    let max = ORIGIN + Vec2::new((WIDTH - 1) as f32, (HEIGHT - 1) as f32) * PITCH_M;
    let mut features = vec![
        TerrainFeature::WeatheredHillside {
            id: "south-coast-weathering".into(),
            channel_depth_m: 0.9,
            channel_area_m2: 58.0,
            terrace_rise_m: 2.75,
            terrace_strength: 0.46,
            rock_relief_m: 0.34,
            drainage_probes_xz_m: vec![],
        },
        TerrainFeature::NaturalizedGround {
            id: "coastal-meadow".into(),
            profile: GroundProfile::Meadow,
            strength: 0.85,
            wind_direction_deg: 0.0,
            drainage_probes_xz_m: vec![],
        },
    ];
    let mut preserve = |id: &str, points: &[Vec3], radius_m: f32| {
        let mut group = Vec::new();
        let mut run = 0;
        for candidate in points.iter().map(|p| Some(p.xz())).chain([None]) {
            if let Some(p) = candidate
                .filter(|&p| (p - radius_m).cmpge(ORIGIN).all() && (p + radius_m).cmple(max).all())
            {
                group.push(p.to_array());
            } else {
                if group.len() >= 2 {
                    features.push(TerrainFeature::ProtectedCorridor {
                        id: format!("{id}-{run}"),
                        points_xz_m: std::mem::take(&mut group),
                        radius_m,
                    });
                    run += 1;
                }
                group.clear();
            }
        }
    };
    preserve("south-river", base.river_spline(), 17.5);
    preserve("coastal-road", base.road_spline(), 11.5);
    preserve("east-switchbacks", base.switchback_spline(), 10.0);
    preserve("northwest-ramp", base.nw_ramp_spline(), 8.0);
    // Protect the entire survey near the waterfall, its pool and the bunker.
    for (id, center, radius_m) in [
        ("plunge-pool", PLUNGE_POOL_POS, 29.0),
        ("waterfall-lip", WATERFALL_LIP_POS, 17.0),
        ("bunker-door", BUNKER_DOOR_POS, 12.0),
    ] {
        let p = center.xz();
        if (p - radius_m).cmpge(ORIGIN).all() && (p + radius_m).cmple(max).all() {
            let grid = (p - ORIGIN) / PITCH_M;
            let [x, z] = grid.floor().as_uvec2().to_array();
            let [u, v] = grid.fract().to_array();
            let get = |x, z| source.heights_m[(z * WIDTH + x) as usize];
            let south = get(x, z) * (1.0 - u) + get(x + 1, z) * u;
            let north = get(x, z + 1) * (1.0 - u) + get(x + 1, z + 1) * u;
            features.push(TerrainFeature::ProtectedPad {
                id: id.into(),
                center_xz_m: p.to_array(),
                radius_m,
                elevation_m: south * (1.0 - v) + north * v,
            });
        }
    }
    let recipe = TerrainRecipe {
        seed: base.seed,
        features,
        footprint_xz_m: vec![
            [-90.0, -165.0],
            [107.0, -162.0],
            [108.0, -18.0],
            [100.0, 4.0],
            [-75.0, -9.0],
            [-88.0, -75.0],
        ],
        max_delta_m: 1.1,
        max_added_grade: 0.48,
        ..TerrainRecipe::default()
    };
    let cook = cook_terrain_recipe(&source, &recipe).map_err(|err| err.to_string())?;
    if cook.changed_sample_count == 0 {
        return Err("Fernbank coastal weathering did not change any ground samples".into());
    }
    let binding = TerrainRecipeBinding {
        recipe,
        source,
        terrain: cook.terrain,
        residual_m: None,
    };
    let weathered = overlay(base.clone(), &binding)?;
    for point in protected_probes(&base) {
        if base.terrain_height(point.x, point.y).to_bits()
            != weathered.terrain_height(point.x, point.y).to_bits()
        {
            return Err(format!(
                "coastal weathering changed a protected road or water sample at {point}"
            ));
        }
    }
    Ok((weathered, binding))
}

pub(super) fn to_fscn(binding: &TerrainRecipeBinding) -> Result<String, String> {
    let mut scene = IrScene::new("Fernbank coastal weathering");
    binding
        .insert_command(
            NodeId::new(1, 1).ok_or("invalid coastal terrain ID")?,
            "Fernbank coastal weathering".into(),
        )?
        .apply(&mut scene)
        .map_err(|err| err.to_string())?;
    Ok(scene.to_fscn_string())
}

pub(super) fn capture_delta(binding: &TerrainRecipeBinding, path: &Path) -> Result<(), String> {
    let width = binding.source.width;
    let height = binding.source.height;
    let neutral = Vec3::new(43.0, 53.0, 56.0);
    let incision = Vec3::new(79.0, 172.0, 229.0);
    let deposition = Vec3::new(245.0, 187.0, 98.0);
    let scale = binding.recipe.max_delta_m;
    let image = image::RgbImage::from_fn(width * 4, height * 4, |x, y| {
        let index = ((height - 1 - y / 4) * width + x / 4) as usize;
        let change = binding.terrain.heights_m[index] - binding.source.heights_m[index];
        let tone = if change < 0.0 { incision } else { deposition };
        let color = neutral.lerp(tone, (change.abs() / scale).clamp(0.0, 1.0).sqrt());
        image::Rgb(color.to_array().map(|channel| channel.round() as u8))
    });
    image
        .save(path)
        .map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::super::types::ISLAND_SEED;
    use super::*;

    #[test]
    fn coastal_recipe_persists_without_changing_critical_support() {
        let base = IslandWorld::new(ISLAND_SEED);
        let (weathered, binding) = prepare(base.clone()).unwrap();
        let scene = IrScene::from_fscn_str(&to_fscn(&binding).unwrap()).unwrap();
        let saved = TerrainRecipeBinding::from_node(scene.nodes.values().next().unwrap()).unwrap();
        assert_eq!(binding, saved);
        let points = protected_probes(&base)
            .into_iter()
            .chain([Vec2::new(-18.0, -200.0)]);
        for p in points {
            assert_eq!(
                base.terrain_height(p.x, p.y).to_bits(),
                weathered.terrain_height(p.x, p.y).to_bits(),
                "{p}"
            );
        }
        let changed = binding
            .terrain
            .heights_m
            .iter()
            .zip(&binding.source.heights_m)
            .filter(|(new, old)| (*new - *old).abs() > 0.001)
            .count();
        assert!(changed > 250, "{changed} material terrain edits");
    }
}
