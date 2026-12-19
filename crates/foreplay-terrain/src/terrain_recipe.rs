// SPDX-License-Identifier: MPL-2.0
//! Rasterize authored terrain features through the shared bounded local edit kernel.

use bevy_math::Vec2;
use foreplay_ir::{
    road::RoadTerrain,
    terrain_recipe::{TerrainFeature, TerrainRecipe},
};
use serde::Serialize;

use crate::{
    HeightField, MaskField, TerrainError,
    local_edit::{
        LocalTerrainEdit, TerrainFeaturePin, cook_local_terrain_edit, trace_terrain_path,
    },
    vector::VectorMaskPolygon,
};

const MAX_STROKE_SAMPLE_WORK: usize = 12_000_000;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NamedTerrainOutlet {
    pub stream_id: String,
    pub outlet_id: String,
    pub inlet_xz_m: [f32; 2],
    pub receiver_xz_m: [f32; 2],
    pub terminal_xz_m: [f32; 2],
    pub cells_walked: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainRecipeCook {
    pub terrain: RoadTerrain,
    pub influence: MaskField,
    pub changed_sample_count: usize,
    pub max_delta_m: f32,
    pub max_added_grade: f32,
    pub accepted_scale: f32,
    pub outlets: Vec<NamedTerrainOutlet>,
}

pub fn cook_terrain_recipe(
    source: &RoadTerrain,
    recipe: &TerrainRecipe,
) -> Result<TerrainRecipeCook, TerrainError> {
    cook_terrain_recipe_with_residual(source, recipe, None)
}

pub fn cook_terrain_recipe_with_residual(
    source: &RoadTerrain,
    recipe: &TerrainRecipe,
    residual_m: Option<&[f32]>,
) -> Result<TerrainRecipeCook, TerrainError> {
    recipe
        .validate_on(source)
        .map_err(TerrainError::InvalidParameter)?;
    let base = HeightField::from_data(
        source.width,
        source.height,
        Vec2::from_array(source.origin_xz_m),
        source.cell_size_m,
        source.heights_m.clone(),
    )?;
    let mut relief = if let Some(residual) = residual_m {
        if residual.len() != base.data.len() || residual.iter().any(|value| !value.is_finite()) {
            return Err(TerrainError::InvalidParameter(
                "terrain residual must contain one finite metre value per source sample".into(),
            ));
        }
        residual.to_vec()
    } else {
        vec![0.0; base.data.len()]
    };
    let mut pins = Vec::new();
    let mut work = 0usize;
    for feature in &recipe.features {
        match feature {
            TerrainFeature::Ridge {
                points_m,
                half_width_m,
                height_m,
                ..
            } => raster(
                &base,
                &mut relief,
                &mut work,
                points_m,
                *half_width_m,
                |hit, before| {
                    (hit.height_m + height_m - before).max(0.0)
                        * smooth(1.0 - hit.relative_distance)
                },
            )?,
            TerrainFeature::RockBreak {
                points_m,
                half_width_m,
                height_m,
                ..
            } => raster(
                &base,
                &mut relief,
                &mut work,
                points_m,
                *half_width_m,
                |hit, before| {
                    let side = if hit.lateral >= 0.0 { 1.6 } else { 3.0 };
                    let slope = (1.0 - hit.relative_distance).powf(side);
                    (hit.height_m + height_m - before).max(0.0) * slope
                },
            )?,
            TerrainFeature::Stream {
                points_m,
                half_width_m,
                depth_m,
                ..
            } => raster(
                &base,
                &mut relief,
                &mut work,
                points_m,
                *half_width_m,
                |hit, before| {
                    let target = hit.height_m + depth_m * hit.relative_distance.powi(2);
                    (target - before).min(0.0) * smooth(1.0 - hit.relative_distance.powi(3))
                },
            )?,
            TerrainFeature::ProtectedPad {
                id,
                center_xz_m,
                radius_m,
                elevation_m,
            } => {
                let center = Vec2::from_array(*center_xz_m);
                if (base.sample_bilinear(center) - elevation_m).abs() > 0.05 {
                    return Err(TerrainError::InvalidParameter(format!(
                        "protected pad {id} is not within 5 cm of its approved source elevation"
                    )));
                }
                pins.push(TerrainFeaturePin {
                    id: id.clone(),
                    centerline: vec![center],
                    radius_m: *radius_m,
                });
            }
        }
    }
    // Use a zero-offset vector shape for the Houdini-style edit mask. Strokes supply height targets.
    let footprint = if recipe.footprint_xz_m.is_empty() {
        let a = base.bounds_min;
        let c = base.bounds_max();
        vec![a, Vec2::new(c.x, a.y), c, Vec2::new(a.x, c.y)]
    } else {
        recipe
            .footprint_xz_m
            .iter()
            .copied()
            .map(Vec2::from_array)
            .collect()
    };
    let result = cook_local_terrain_edit(
        &base,
        &LocalTerrainEdit {
            footprint: VectorMaskPolygon::closed_delta(footprint, 0.0, base.cell_size * 2.0),
            pins,
            drainage_checks: Vec::new(),
            max_delta_m: recipe.max_delta_m,
            max_added_grade: recipe.max_added_grade,
            seed: recipe.seed,
        },
        Some(&relief),
    )?;
    let outlets = recipe
        .features
        .iter()
        .filter_map(|feature| match feature {
            TerrainFeature::Stream {
                id,
                points_m,
                half_width_m,
                outlet_id,
                ..
            } => Some(check_outlet(
                &result.height,
                id,
                outlet_id,
                points_m,
                *half_width_m,
            )),
            _ => None,
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TerrainRecipeCook {
        terrain: RoadTerrain {
            width: result.height.width,
            height: result.height.height,
            origin_xz_m: result.height.bounds_min.to_array(),
            cell_size_m: result.height.cell_size,
            heights_m: result.height.data,
        },
        influence: result.influence,
        changed_sample_count: result.changed_sample_count,
        max_delta_m: result.max_delta_m,
        max_added_grade: result.max_added_grade,
        accepted_scale: result.accepted_scale,
        outlets,
    })
}

#[derive(Clone, Copy)]
struct StrokeSample {
    height_m: f32,
    relative_distance: f32,
    lateral: f32,
}

fn smooth(x: f32) -> f32 {
    x * x * (3.0 - 2.0 * x)
}

fn raster(
    base: &HeightField,
    relief: &mut [f32],
    work: &mut usize,
    points: &[[f32; 3]],
    width: f32,
    displace: impl Fn(StrokeSample, f32) -> f32,
) -> Result<(), TerrainError> {
    let xz = |p: [f32; 3]| Vec2::new(p[0], p[2]);
    let min = points
        .iter()
        .fold(Vec2::splat(f32::INFINITY), |a, &p| a.min(xz(p)));
    let max = points
        .iter()
        .fold(Vec2::splat(f32::NEG_INFINITY), |a, &p| a.max(xz(p)));
    let low = base
        .world_to_grid(min - Vec2::splat(width))
        .floor()
        .as_uvec2();
    let high = base
        .world_to_grid(max + Vec2::splat(width))
        .ceil()
        .as_uvec2();
    let area = (high.x - low.x + 1) as usize * (high.y - low.y + 1) as usize;
    *work = work.saturating_add(area.saturating_mul(points.len() - 1));
    if *work > MAX_STROKE_SAMPLE_WORK {
        return Err(TerrainError::InvalidParameter(
            "terrain feature raster exceeds its sample budget".into(),
        ));
    }
    for z in low.y..=high.y {
        for x in low.x..=high.x {
            let point = base.cell_world_pos(x, z);
            let mut nearest = width * width;
            let mut candidate = None;
            for pair in points.windows(2) {
                let from = xz(pair[0]);
                let direction = xz(pair[1]) - from;
                let t =
                    ((point - from).dot(direction) / direction.length_squared()).clamp(0.0, 1.0);
                let difference = point - (from + direction * t);
                let squared = difference.length_squared();
                if squared < nearest {
                    nearest = squared;
                    candidate = Some(StrokeSample {
                        height_m: pair[0][1] + (pair[1][1] - pair[0][1]) * t,
                        relative_distance: squared.sqrt() / width,
                        lateral: direction.perp_dot(difference),
                    });
                }
            }
            if let Some(sample) = candidate {
                let i = (z * base.width + x) as usize;
                relief[i] += displace(sample, base.data[i]);
            }
        }
    }
    Ok(())
}

fn check_outlet(
    base: &HeightField,
    id: &str,
    outlet_id: &str,
    points: &[[f32; 3]],
    half_width_m: f32,
) -> Result<NamedTerrainOutlet, TerrainError> {
    let first = Vec2::new(points[0][0], points[0][2]);
    let end = points.last().expect("validated stream points");
    let outlet = Vec2::new(end[0], end[2]);
    let path = trace_terrain_path(base, first)?;
    let position = |[x, z]: [u32; 2]| base.cell_world_pos(x, z);
    let terminal = path.last().copied().map_or(first, position);
    for (count, cell) in path.into_iter().enumerate().skip(1) {
        let p = position(cell);
        if p.distance(outlet) <= half_width_m.max(base.cell_size * 1.5) {
            return Ok(NamedTerrainOutlet {
                stream_id: id.into(),
                outlet_id: outlet_id.into(),
                inlet_xz_m: first.to_array(),
                receiver_xz_m: p.to_array(),
                terminal_xz_m: terminal.to_array(),
                cells_walked: count,
            });
        }
    }
    Err(TerrainError::InvalidParameter(format!(
        "stream {id} does not reach named outlet {outlet_id} within its accepted grade or mask"
    )))
}
