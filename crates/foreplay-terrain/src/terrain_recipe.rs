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
        GroundNaturalization, LocalTerrainEdit, TerrainDrainageReport, TerrainFeaturePin,
        cook_local_terrain_recipe, max_d8_grade, trace_terrain_path,
    },
    terrain_brush::{apply_strokes, validate_brush_drainage},
    vector::VectorMaskPolygon,
};

mod weathering;
use weathering::{HillsideWeathering, add_hillside_relief};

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
    pub drainage: Vec<TerrainDrainageReport>,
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
    let mut drainage_checks = Vec::new();
    let mut hillside = None;
    let mut naturalization = None;
    let mut brush_strokes = &[][..];
    let mut work = 0usize;
    for feature in &recipe.features {
        drainage_checks.extend(
            feature
                .drainage_probes()
                .iter()
                .copied()
                .map(Vec2::from_array),
        );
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
            TerrainFeature::ProtectedCorridor {
                id,
                points_xz_m,
                radius_m,
            } => {
                pins.push(TerrainFeaturePin {
                    id: id.clone(),
                    centerline: points_xz_m.iter().copied().map(Vec2::from_array).collect(),
                    radius_m: *radius_m,
                });
            }
            TerrainFeature::WeatheredHillside {
                channel_depth_m,
                channel_area_m2,
                terrace_rise_m,
                terrace_strength,
                rock_relief_m,
                ..
            } => {
                hillside = Some(HillsideWeathering {
                    channel_depth_m: *channel_depth_m,
                    channel_area_m2: *channel_area_m2,
                    terrace_rise_m: *terrace_rise_m,
                    terrace_strength: *terrace_strength,
                    rock_relief_m: *rock_relief_m,
                });
            }
            TerrainFeature::NaturalizedGround {
                profile,
                strength,
                wind_direction_deg,
                ..
            } => {
                naturalization = Some(GroundNaturalization {
                    profile: *profile,
                    strength: *strength,
                    wind_direction_deg: *wind_direction_deg,
                });
            }
            TerrainFeature::GroundSculpt { strokes, .. } => brush_strokes = strokes,
        }
    }
    // Attenuate crests and cuts that would dam a baseline receiver locally
    // before the grade and drainage checks can scale back the entire tile.
    let preserve_baseline_descent = hillside.is_some() || naturalization.is_some();
    if let Some(hillside) = hillside {
        add_hillside_relief(&base, hillside, recipe.seed, &mut relief);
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
    let mut result = cook_local_terrain_recipe(
        &base,
        &LocalTerrainEdit {
            footprint: VectorMaskPolygon::closed_delta(footprint, 0.0, base.cell_size * 2.0),
            pins,
            drainage_checks,
            max_delta_m: recipe.max_delta_m,
            max_added_grade: recipe.max_added_grade,
            seed: recipe.seed,
        },
        Some(&relief),
        preserve_baseline_descent,
        naturalization,
    )?;
    if !brush_strokes.is_empty() {
        let before = result.height.clone();
        apply_strokes(source, recipe, &mut result.height, brush_strokes)?;
        validate_brush_drainage(&before, &result.height, recipe)?;
        let delta: Vec<_> = result
            .height
            .data
            .iter()
            .zip(&base.data)
            .map(|(new, old)| new - old)
            .collect();
        result.changed_sample_count = delta.iter().filter(|&&value| value != 0.0).count();
        result.max_delta_m = delta
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()));
        result.max_added_grade = max_d8_grade(
            &delta,
            base.width as usize,
            base.height as usize,
            base.cell_size,
        );
    }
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
        drainage: result.drainage,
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

pub(crate) fn check_outlet(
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

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::{
        IrScene, NodeId,
        terrain_recipe::{GroundProfile, TerrainRecipeBinding},
    };

    fn source() -> RoadTerrain {
        RoadTerrain {
            width: 129,
            height: 129,
            origin_xz_m: [0.0, 0.0],
            cell_size_m: 0.25,
            heights_m: (0..129)
                .flat_map(|z| [2.0 - z as f32 * 0.0125; 129])
                .collect(),
        }
    }

    fn feature(profile: GroundProfile, wind_direction_deg: f32) -> TerrainFeature {
        TerrainFeature::NaturalizedGround {
            id: "ground".into(),
            profile,
            strength: 0.85,
            wind_direction_deg,
            drainage_probes_xz_m: vec![],
        }
    }

    #[test]
    fn naturalization_roundtrips_and_preserves_pinned_support_drainage_and_seams() {
        let source = source();
        let mut naturalized = feature(GroundProfile::Forest, 0.0);
        if let TerrainFeature::NaturalizedGround {
            drainage_probes_xz_m,
            ..
        } = &mut naturalized
        {
            drainage_probes_xz_m.push([16.0, 5.0]);
        }
        let recipe = TerrainRecipe {
            seed: 101,
            max_delta_m: 0.65,
            max_added_grade: 0.30,
            features: vec![
                naturalized,
                TerrainFeature::ProtectedCorridor {
                    id: "causeway".into(),
                    points_xz_m: vec![[16.0, 3.0], [16.0, 29.0]],
                    radius_m: 2.0,
                },
            ],
            footprint_xz_m: vec![[3.0, 4.0], [29.0, 4.0], [29.0, 27.0], [3.0, 27.0]],
            ..TerrainRecipe::default()
        };
        let cooked = cook_terrain_recipe(&source, &recipe).unwrap();
        assert_eq!(cooked, cook_terrain_recipe(&source, &recipe).unwrap());
        assert!(cooked.changed_sample_count > 4500);
        assert!(
            (0.06..=0.65).contains(&cooked.max_delta_m),
            "forest peak {} m at scale {} and grade {}",
            cooked.max_delta_m,
            cooked.accepted_scale,
            cooked.max_added_grade,
        );
        assert!(cooked.max_added_grade <= 0.30001);
        assert!(cooked.drainage[0].reaches_boundary);
        assert_eq!(cooked.drainage[0].before, cooked.drainage[0].after);
        for z in 0..129 {
            for x in 0..129 {
                if x <= 8 || x >= 120 || z <= 12 || z >= 112 || (56..=72).contains(&x) {
                    let i = z * 129 + x;
                    assert_eq!(
                        source.heights_m[i].to_bits(),
                        cooked.terrain.heights_m[i].to_bits()
                    );
                }
            }
        }
        let binding = TerrainRecipeBinding {
            recipe,
            source,
            terrain: cooked.terrain,
            residual_m: None,
        };
        let mut scene = IrScene::new("TerrainForge test");
        let id = NodeId::new(1, 1).unwrap();
        binding
            .insert_command(id, "Forest terrain".into())
            .unwrap()
            .apply(&mut scene)
            .unwrap();
        let scene = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        assert_eq!(
            TerrainRecipeBinding::from_node(&scene.nodes[&id]).unwrap(),
            binding
        );
    }

    #[test]
    fn desert_wind_has_direction_and_maintained_grade_keeps_centimetre_relief() {
        let source = source();
        let cook = |profile, direction, max_added_grade| {
            cook_terrain_recipe(
                &source,
                &TerrainRecipe {
                    seed: 101,
                    features: vec![feature(profile, direction)],
                    max_added_grade,
                    ..TerrainRecipe::default()
                },
            )
            .unwrap()
        };
        let east = cook(GroundProfile::Desert, 0.0, 1.25);
        let north = cook(GroundProfile::Desert, 90.0, 1.25);
        assert!(
            east.max_delta_m > 0.10,
            "desert peak {} m at scale {} and grade {}",
            east.max_delta_m,
            east.accepted_scale,
            east.max_added_grade,
        );
        assert!(
            east.terrain
                .heights_m
                .iter()
                .zip(&north.terrain.heights_m)
                .filter(|(a, b)| (*a - *b).abs() > 0.04)
                .count()
                > 4000
        );
        let grade = cook(GroundProfile::MaintainedGrade, 0.0, 0.025);
        assert!((0.005..0.06).contains(&grade.max_delta_m));
        assert!(grade.max_added_grade <= 0.02501);
    }
}
