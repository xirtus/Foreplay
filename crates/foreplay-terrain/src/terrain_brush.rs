// SPDX-License-Identifier: MPL-2.0
//! Local, replayable editing of already accepted terrain.

use bevy_math::Vec2;
use foreplay_ir::{
    road::RoadTerrain,
    terrain_recipe::{TerrainFeature, TerrainRecipe, TerrainRecipeBinding},
};

pub use foreplay_ir::terrain_recipe::TerrainBrushStroke;

use crate::{
    HeightField, Result, TerrainError,
    hydrology::D8_OFFSETS,
    local_edit::{limit_against_baseline_descent, trace_terrain_outlet},
    terrain_recipe::check_outlet,
    vector::{VectorMaskPolygon, signed_distance_to_polygon},
};

#[derive(Clone, Debug)]
pub struct TerrainBrushCook {
    pub binding: TerrainRecipeBinding,
    pub changed_sample_count: usize,
    /// Bounds of changed grid vertices. Interpolation and normal consumers add their own halo.
    pub changed_bounds_xz_m: Option<[[f32; 2]; 2]>,
    pub max_delta_m: f32,
    pub max_added_grade: f32,
}

/// Append a batch of strokes to the immutable survey and accepted recipe. The
/// working field starts at the current accepted heights, so unrelated edits do
/// not recook or rescale. A saved recipe reproduces the same stroke sequence.
pub fn cook_terrain_brush(
    binding: &TerrainRecipeBinding,
    strokes: &[TerrainBrushStroke],
) -> Result<TerrainBrushCook> {
    binding.validate().map_err(TerrainError::InvalidParameter)?;
    if strokes.is_empty() || strokes.len() > foreplay_ir::terrain_recipe::MAX_TERRAIN_BRUSH_STROKES
    {
        return Err(TerrainError::InvalidParameter(
            "terrain brush has an empty or oversized stroke batch".into(),
        ));
    }
    let mut recipe = binding.recipe.clone();
    if let Some(TerrainFeature::GroundSculpt {
        strokes: history, ..
    }) = recipe
        .features
        .iter_mut()
        .find(|feature| matches!(feature, TerrainFeature::GroundSculpt { .. }))
    {
        history.extend_from_slice(strokes);
    } else {
        let id = (0..=recipe.features.len())
            .map(|index| format!("terrainforge-brush-{index}"))
            .find(|id| recipe.features.iter().all(|feature| feature.id() != id))
            .expect("at least one distinct brush ID");
        recipe.features.push(TerrainFeature::GroundSculpt {
            id,
            strokes: strokes.to_vec(),
        });
    }
    recipe
        .validate_on(&binding.source)
        .map_err(TerrainError::InvalidParameter)?;

    let before = to_field(&binding.terrain)?;
    let mut edited = before.clone();
    apply_strokes(&binding.source, &recipe, &mut edited, strokes)?;
    validate_brush_drainage(&before, &edited, &recipe)?;

    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut count = 0;
    let mut max_delta_m = 0.0_f32;
    let mut max_added_grade = 0.0_f32;
    let width = edited.width as usize;
    let height = edited.height as usize;
    for (index, (&a, &b)) in before.data.iter().zip(&edited.data).enumerate() {
        if a.to_bits() == b.to_bits() {
            continue;
        }
        let (x, z) = (index % width, index / width);
        let point = edited.cell_world_pos(x as u32, z as u32);
        min = min.min(point);
        max = max.max(point);
        count += 1;
        max_delta_m = max_delta_m.max((b - a).abs());
        for (dx, dz) in D8_OFFSETS {
            let (Some(nx), Some(nz)) = (x.checked_add_signed(dx), z.checked_add_signed(dz)) else {
                continue;
            };
            if nx < width && nz < height {
                let other = nz * width + nx;
                let differential = b - a - (edited.data[other] - before.data[other]);
                let distance = edited.cell_size
                    * if dx != 0 && dz != 0 {
                        std::f32::consts::SQRT_2
                    } else {
                        1.0
                    };
                max_added_grade = max_added_grade.max(differential.abs() / distance);
            }
        }
    }
    let accepted = if count == 0 {
        binding.clone()
    } else {
        TerrainRecipeBinding {
            recipe,
            source: binding.source.clone(),
            residual_m: binding.residual_m.clone(),
            terrain: RoadTerrain {
                heights_m: edited.data,
                ..binding.terrain.clone()
            },
        }
    };
    Ok(TerrainBrushCook {
        binding: accepted,
        changed_sample_count: count,
        changed_bounds_xz_m: (count > 0).then_some([min.to_array(), max.to_array()]),
        max_delta_m,
        max_added_grade,
    })
}

fn to_field(terrain: &RoadTerrain) -> Result<HeightField> {
    HeightField::from_data(
        terrain.width,
        terrain.height,
        Vec2::from_array(terrain.origin_xz_m),
        terrain.cell_size_m,
        terrain.heights_m.clone(),
    )
}

pub(crate) fn apply_strokes(
    source: &RoadTerrain,
    recipe: &TerrainRecipe,
    field: &mut HeightField,
    strokes: &[TerrainBrushStroke],
) -> Result<()> {
    let footprint = (!recipe.footprint_xz_m.is_empty()).then(|| {
        VectorMaskPolygon::closed_delta(
            recipe
                .footprint_xz_m
                .iter()
                .copied()
                .map(Vec2::from_array)
                .collect(),
            0.0,
            field.cell_size,
        )
    });
    let pins: Vec<_> = recipe
        .features
        .iter()
        .filter(|feature| {
            matches!(
                feature,
                TerrainFeature::ProtectedPad { .. } | TerrainFeature::ProtectedCorridor { .. }
            )
        })
        .collect();
    for stroke in strokes {
        let center = Vec2::from_array(stroke.center_xz_m);
        let radius = Vec2::splat(stroke.radius_m);
        let corner_min = field
            .world_to_grid(center - radius)
            .floor()
            .as_uvec2()
            .saturating_sub(bevy_math::UVec2::ONE);
        let corner_max = (field.world_to_grid(center + radius).ceil().as_uvec2()
            + bevy_math::UVec2::ONE)
            .min(bevy_math::UVec2::new(field.width - 1, field.height - 1));
        let patch_width = (corner_max.x - corner_min.x + 1) as usize;
        let patch_height = (corner_max.y - corner_min.y + 1) as usize;
        if patch_width < 3 || patch_height < 3 {
            continue;
        }
        let width = field.width as usize;
        let global = |x, z| (corner_min.y as usize + z) * width + corner_min.x as usize + x;
        let mut heights = Vec::with_capacity(patch_width * patch_height);
        for z in 0..patch_height {
            let start = global(0, z);
            heights.extend_from_slice(&field.data[start..start + patch_width]);
        }
        let patch = HeightField::from_data(
            patch_width as u32,
            patch_height as u32,
            field.cell_world_pos(corner_min.x, corner_min.y),
            field.cell_size,
            heights,
        )?;
        let mut proposed = vec![0.0; patch.data.len()];
        let cell_diagonal = field.cell_size * std::f32::consts::SQRT_2;
        for z in 1..patch_height - 1 {
            for x in 1..patch_width - 1 {
                let point = field.cell_world_pos(corner_min.x + x as u32, corner_min.y + z as u32);
                let q = (point - center).length_squared() / stroke.radius_m.powi(2);
                if q >= 1.0
                    || pins
                        .iter()
                        .any(|pin| pin.protects_surface(point.to_array(), cell_diagonal))
                {
                    continue;
                }
                let feather = footprint.as_ref().map_or(1.0, |shape| {
                    let inside = -signed_distance_to_polygon(point, shape, field.cell_size);
                    (inside / cell_diagonal).clamp(0.0, 1.0)
                });
                let offset = field.data[global(x, z)] - source.heights_m[global(x, z)];
                let lower = (-recipe.max_delta_m - offset).min(0.0);
                let upper = (recipe.max_delta_m - offset).max(0.0);
                proposed[z * patch_width + x] =
                    (stroke.strength_m * (1.0 - q).powi(3) * feather).clamp(lower, upper);
            }
        }
        // Work on the bounded patch. Its halo supplies receivers for edited grid vertices.
        limit_against_baseline_descent(&patch, &mut proposed);
        let mut scale = 1.0_f32;
        for z in 0..patch_height {
            for x in 0..patch_width {
                let a = z * patch_width + x;
                for (dx, dz) in [(1_isize, 0_isize), (0, 1), (1, 1), (-1, 1)] {
                    let (Some(nx), Some(nz)) = (x.checked_add_signed(dx), z.checked_add_signed(dz))
                    else {
                        continue;
                    };
                    if nx >= patch_width || nz >= patch_height {
                        continue;
                    }
                    let b = nz * patch_width + nx;
                    let change = proposed[b] - proposed[a];
                    if change == 0.0 {
                        continue;
                    }
                    let prior = (patch.data[b] - source.heights_m[global(nx, nz)])
                        - (patch.data[a] - source.heights_m[global(x, z)]);
                    let budget = recipe.max_added_grade
                        * if dx != 0 && dz != 0 {
                            cell_diagonal
                        } else {
                            field.cell_size
                        };
                    let budget = budget.max(prior.abs());
                    scale = scale.min(((budget.copysign(change) - prior) / change).max(0.0));
                }
            }
        }
        for z in 1..patch_height - 1 {
            for x in 1..patch_width - 1 {
                let delta = proposed[z * patch_width + x] * scale;
                if delta != 0.0 {
                    field.data[global(x, z)] += delta;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_brush_drainage(
    before: &HeightField,
    after: &HeightField,
    recipe: &TerrainRecipe,
) -> Result<()> {
    for feature in &recipe.features {
        for &probe in feature.drainage_probes() {
            let position = Vec2::from_array(probe);
            if trace_terrain_outlet(before, position)? != trace_terrain_outlet(after, position)? {
                return Err(TerrainError::InvalidParameter(format!(
                    "brush diverted {} drainage at {position}",
                    feature.id()
                )));
            }
        }
        if let TerrainFeature::Stream {
            id,
            outlet_id,
            points_m,
            half_width_m,
            ..
        } = feature
        {
            check_outlet(after, id, outlet_id, points_m, *half_width_m)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain_recipe::cook_terrain_recipe;
    use foreplay_ir::{IrScene, NodeId};

    #[test]
    fn brush_replays_exactly_without_editing_surveyed_support_or_unaffected_samples() {
        let (width, height) = (65, 65);
        let source = RoadTerrain {
            width,
            height,
            origin_xz_m: [0.0, 0.0],
            cell_size_m: 1.0,
            heights_m: (0..width * height)
                .map(|i| 8.0 - (i / width) as f32 * 0.16)
                .collect(),
        };
        let recipe = TerrainRecipe {
            features: vec![TerrainFeature::ProtectedCorridor {
                id: "surveyed-road".into(),
                points_xz_m: vec![[31.0, 3.0], [31.0, 61.0]],
                radius_m: 2.0,
            }],
            max_added_grade: 0.24,
            max_delta_m: 1.4,
            ..TerrainRecipe::default()
        };
        let original = TerrainRecipeBinding {
            terrain: cook_terrain_recipe(&source, &recipe).unwrap().terrain,
            recipe,
            source,
            residual_m: None,
        };
        let strokes = [
            TerrainBrushStroke {
                center_xz_m: [39.0, 28.0],
                radius_m: 10.0,
                strength_m: -0.68,
            },
            TerrainBrushStroke {
                center_xz_m: [45.0, 29.0],
                radius_m: 7.5,
                strength_m: 0.42,
            },
        ];
        let first = cook_terrain_brush(&original, &strokes[..1]).unwrap();
        let second = cook_terrain_brush(&first.binding, &strokes[1..]).unwrap();
        let batched = cook_terrain_brush(&original, &strokes).unwrap();
        assert_eq!(batched.binding, second.binding);
        assert!(batched.changed_sample_count > 50);
        assert!(batched.max_delta_m > 0.10);
        for z in 0..height as usize {
            for x in 0..width as usize {
                let p = Vec2::new(x as f32, z as f32);
                if (28..=34).contains(&x)
                    || strokes.iter().all(|stroke| {
                        p.distance(Vec2::from_array(stroke.center_xz_m)) >= stroke.radius_m
                    })
                {
                    let i = z * width as usize + x;
                    assert_eq!(
                        original.terrain.heights_m[i].to_bits(),
                        batched.binding.terrain.heights_m[i].to_bits()
                    );
                }
            }
        }
        let mut scene = IrScene::new("Terrain brush fixture");
        let node = NodeId::new(1, 1).unwrap();
        batched
            .binding
            .insert_command(node, "Terrain".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let reopened = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        let accepted = TerrainRecipeBinding::from_node(&reopened.nodes[&node]).unwrap();
        let recook = cook_terrain_recipe(&accepted.source, &accepted.recipe).unwrap();
        assert_eq!(accepted.terrain, recook.terrain);
        assert!(recook.max_added_grade <= 0.24001);
        let masked = cook_terrain_brush(
            &original,
            &[TerrainBrushStroke {
                center_xz_m: [31.0, 30.0],
                radius_m: 1.0,
                strength_m: 0.5,
            }],
        )
        .unwrap();
        assert_eq!(masked.changed_bounds_xz_m, None);
        assert_eq!(masked.binding, original);
    }
}
