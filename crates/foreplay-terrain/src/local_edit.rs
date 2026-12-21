// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bounded, repeatable edits of an existing terrain reach.

use std::collections::BTreeSet;
use std::f32::consts::SQRT_2;

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::cliffs::{StrataStack, TriplanarCliffConfig, compute_triplanar_displacement};
use crate::erosion::erode_hydraulic;
use crate::hydrology::{D8_OFFSETS, d8_receiver};
use crate::vector::{VectorMaskPolygon, VectorReshapeConfig, apply_vector_reshape};
use crate::{HeightField, HydraulicErosionConfig, MaskField, Result, TerrainError};

mod naturalization;
pub(crate) use naturalization::GroundNaturalization;
use naturalization::GroundRelief;

/// Preserve the existing support under a point, polyline, or closed loop with the stated radius.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainFeaturePin {
    pub id: String,
    pub centerline: Vec<Vec2>,
    pub radius_m: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalTerrainEdit {
    pub footprint: VectorMaskPolygon,
    pub pins: Vec<TerrainFeaturePin>,
    /// World-space sources whose actual downhill terminal must be unchanged.
    pub drainage_checks: Vec<Vec2>,
    pub max_delta_m: f32,
    /// Maximum change in grade (m/m) between any D8 neighbor vertices.
    pub max_added_grade: f32,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerrainDrainageReport {
    pub source: [u32; 2],
    pub before: [u32; 2],
    pub after: [u32; 2],
    /// Grid-edge receiver. An interior terminal represents an existing depression or flat.
    pub reaches_boundary: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalTerrainCook {
    pub height: HeightField,
    /// Applied footprint, including the protection and seam falloff. Zero on hard pins.
    pub influence: MaskField,
    pub changed_sample_count: usize,
    pub max_delta_m: f32,
    pub max_added_grade: f32,
    /// Overall grade/drainage safety scale applied to the proposal.
    pub accepted_scale: f32,
    pub drainage: Vec<TerrainDrainageReport>,
}

/// Evaluate a strict D8 route on an observed tile. Routing stops at the first tile-edge cell
/// or at an interior sample without a lower neighbor.
pub fn trace_terrain_outlet(field: &HeightField, source: Vec2) -> Result<[u32; 2]> {
    validate_field(field)?;
    let source = source_index(field, source)?;
    Ok(grid_cell(field, drain_terminal(field, source)))
}

/// Trace the source and every receiver in order, including the edge or interior terminal.
pub fn trace_terrain_path(field: &HeightField, source: Vec2) -> Result<Vec<[u32; 2]>> {
    validate_field(field)?;
    let source = source_index(field, source)?;
    Ok(drain_path(field, source)
        .map(|index| grid_cell(field, index))
        .collect())
}

/// Cook a footprint-local edit from the exact baseline. The optional residual is a finite,
/// row-major, meter-valued proposal at the same resolution as `base`. The solver clamps and
/// attenuates it together with deterministic vector reshape, erosion and bedding detail.
pub fn cook_local_terrain_edit(
    base: &HeightField,
    spec: &LocalTerrainEdit,
    residual_m: Option<&[f32]>,
) -> Result<LocalTerrainCook> {
    cook_local_terrain_recipe(base, spec, residual_m, false, None)
}

pub(crate) fn cook_local_terrain_recipe(
    base: &HeightField,
    spec: &LocalTerrainEdit,
    residual_m: Option<&[f32]>,
    preserve_baseline_descent: bool,
    naturalization: Option<GroundNaturalization>,
) -> Result<LocalTerrainCook> {
    validate_field(base)?;
    validate_edit(spec, base)?;
    if let Some(residual) = residual_m {
        if residual.len() != base.data.len() {
            return Err(TerrainError::LengthMismatch {
                context: "local terrain residual",
                expected: base.data.len(),
                got: residual.len(),
            });
        }
        if residual.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                "local terrain residual contains a non-finite height",
            ));
        }
    }

    let sources = spec
        .drainage_checks
        .iter()
        .map(|&point| {
            let source = source_index(base, point)?;
            Ok((source, drain_terminal(base, source)))
        })
        .collect::<Result<Vec<_>>>()?;
    let (patch, patch_origin) = extract_patch(base, &spec.footprint)?;
    let config = VectorReshapeConfig {
        polygons: vec![spec.footprint.clone()],
    };
    let (reshaped, footprint) = apply_vector_reshape(&patch, &config, 18);
    let ground = naturalization
        .map(|profile| GroundRelief::new(&reshaped, profile, spec.seed))
        .transpose()?;
    let max_weathering_m = ground
        .as_ref()
        .map_or(spec.max_delta_m * 0.16, GroundRelief::hydro_limit);
    let weathered = if max_weathering_m > 0.0 {
        Some(
            erode_hydraulic(
                &reshaped,
                &HydraulicErosionConfig {
                    iterations: 4,
                    erode_rate: 0.14,
                    deposit_rate: 0.24,
                    ..Default::default()
                },
                spec.seed,
            )?
            .eroded_height,
        )
    } else {
        None
    };
    let strata = StrataStack {
        seed: spec.seed,
        ..Default::default()
    };
    let cliff = TriplanarCliffConfig {
        displacement_scale_m: spec.max_delta_m.min(1.5) * 0.28,
        seed: spec.seed,
        ..Default::default()
    };

    let mut proposal = vec![0.0_f32; base.data.len()];
    let mut influence = vec![0.0_f32; base.data.len()];
    let width = base.width as usize;
    let height = base.height as usize;
    let cell = base.cell_size;

    for z in 0..patch.height {
        for x in 0..patch.width {
            let patch_index = (z * patch.width + x) as usize;
            let shape_weight = footprint.get_f32(x, z);
            if shape_weight <= 0.0 {
                continue;
            }
            let gx = patch_origin[0] + x;
            let gz = patch_origin[1] + z;
            let point = base.cell_world_pos(gx, gz);
            let distance_to_edge = gx
                .min(gz)
                .min(base.width - 1 - gx)
                .min(base.height - 1 - gz);
            let pin_distance = spec.pins.iter().fold(f32::INFINITY, |distance, pin| {
                distance.min(distance_to_pin(point, pin))
            });
            // Protect all support vertices that can be sampled within a feature radius.
            let protection = smooth_unit((pin_distance - cell * SQRT_2) / (3.0 * cell));
            let seam = smooth_unit(distance_to_edge as f32 / 2.0);
            let boundary_weight = protection * seam;
            if boundary_weight == 0.0 {
                continue;
            }
            let index = gz as usize * width + gx as usize;
            let current = reshaped.data[patch_index];
            let pose = Vec3::new(point.x, current, point.y);
            let hardness = strata.sample_hardness(pose).clamp(0.0, 1.0);
            let weathering = weathered.as_ref().map_or(0.0, |height| {
                (height.data[patch_index] - current).clamp(-max_weathering_m, max_weathering_m)
            }) * (1.0 - hardness * 0.65);
            let surface = match &ground {
                Some(ground) => ground.delta(&reshaped, x, z, point, weathering),
                None => {
                    weathering
                        + compute_triplanar_displacement(
                            pose,
                            reshaped.normal_at_cell(x, z),
                            &strata,
                            &cliff,
                        )
                        .y
                }
            };
            let external = residual_m.map_or(0.0, |values| {
                values[index].clamp(-spec.max_delta_m, spec.max_delta_m)
            });
            let reshape = current - patch.data[patch_index];
            let delta = (reshape + (surface + external) * shape_weight) * boundary_weight;
            if !delta.is_finite() {
                return Err(invalid("local terrain edit produced a non-finite proposal"));
            }
            proposal[index] = delta.clamp(-spec.max_delta_m, spec.max_delta_m);
            influence[index] = shape_weight * boundary_weight;
        }
    }

    if preserve_baseline_descent {
        limit_against_baseline_descent(base, &mut proposal);
    }
    let proposed_grade = max_d8_grade(&proposal, width, height, cell);
    let grade_scale = if proposed_grade > spec.max_added_grade {
        spec.max_added_grade / proposed_grade
    } else {
        1.0
    };
    let mut last_error = None;
    for drainage_scale in [1.0, 0.5, 0.25, 0.125, 0.0625] {
        let scale = grade_scale * drainage_scale;
        let mut cooked = base.clone();
        for (elevation, &delta) in cooked.data.iter_mut().zip(&proposal) {
            if delta != 0.0 {
                *elevation += delta * scale;
            }
        }
        if cooked.data.iter().any(|height| !height.is_finite()) {
            return Err(invalid("local terrain edit overflowed an elevation sample"));
        }
        match check_drainage(base, &cooked, &sources) {
            Ok(drainage) => {
                let delta: Vec<f32> = cooked
                    .data
                    .iter()
                    .zip(&base.data)
                    .map(|(&new, &old)| new - old)
                    .collect();
                let changed_sample_count = delta.iter().filter(|&&value| value != 0.0).count();
                let max_delta_m = delta
                    .iter()
                    .fold(0.0_f32, |max, value| max.max(value.abs()));
                let max_added_grade = max_d8_grade(&delta, width, height, cell);
                return Ok(LocalTerrainCook {
                    height: cooked,
                    influence: MaskField::from_f32(
                        "local_terrain_influence",
                        base.width,
                        base.height,
                        influence,
                    )?,
                    changed_sample_count,
                    max_delta_m,
                    max_added_grade,
                    accepted_scale: scale,
                    drainage,
                });
            }
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.expect("drainage candidate list is nonempty"))
}

/// Reserve part of each baseline D8 drop before the global grade gate. Attenuate
/// deposits downstream first, then cuts upstream. Every update moves a proposed
/// delta toward zero and leaves untouched cells, protected pins and seams fixed.
pub(crate) fn limit_against_baseline_descent(base: &HeightField, proposal: &mut [f32]) {
    let mut downhill: Vec<usize> = (0..base.data.len()).collect();
    downhill.sort_unstable_by(|&a, &b| {
        base.data[b]
            .total_cmp(&base.data[a])
            .then_with(|| a.cmp(&b))
    });
    let allowances: Vec<_> = (0..base.data.len())
        .map(|source| {
            if on_boundary(base, source) {
                return None;
            }
            d8_receiver(base, source).map(|receiver| {
                let drop = (f64::from(base.data[source]) - f64::from(base.data[receiver])) * 0.75;
                (receiver, drop as f32)
            })
        })
        .collect();
    for &source in &downhill {
        if let Some((receiver, allowed_drop)) = allowances[source]
            && proposal[receiver] > 0.0
        {
            proposal[receiver] = proposal[receiver].min(proposal[source].max(0.0) + allowed_drop);
        }
    }
    for &source in downhill.iter().rev() {
        if let Some((receiver, allowed_drop)) = allowances[source]
            && proposal[source] < 0.0
        {
            proposal[source] = proposal[source].max((proposal[receiver] - allowed_drop).min(0.0));
        }
    }
}

fn validate_field(field: &HeightField) -> Result<()> {
    if field.width < 3 || field.height < 3 {
        return Err(TerrainError::InvalidDimensions {
            width: field.width,
            height: field.height,
        });
    }
    if Some(field.data.len()) != (field.width as usize).checked_mul(field.height as usize)
        || !field.bounds_min.is_finite()
        || !field.bounds_max().is_finite()
        || !field.cell_size.is_finite()
        || field.cell_size <= 0.0
        || field.data.iter().any(|height| !height.is_finite())
    {
        return Err(invalid(
            "local terrain requires a finite, rectangular heightfield",
        ));
    }
    Ok(())
}

fn validate_edit(spec: &LocalTerrainEdit, base: &HeightField) -> Result<()> {
    let footprint = &spec.footprint;
    if footprint.points.len() < if footprint.closed { 3 } else { 1 }
        || footprint.points.iter().any(|point| !point.is_finite())
        || !footprint.target_value.is_finite()
        || !footprint.falloff_radius.is_finite()
        || footprint.falloff_radius <= 0.0
        || !(0.0..=1.0).contains(&footprint.detail_preservation)
        || !spec.max_delta_m.is_finite()
        || spec.max_delta_m <= 0.0
        || !spec.max_added_grade.is_finite()
        || spec.max_added_grade <= 0.0
    {
        return Err(invalid(
            "invalid local terrain footprint or displacement bounds",
        ));
    }
    let mut ids = BTreeSet::new();
    for pin in &spec.pins {
        if pin.id.trim().is_empty()
            || !ids.insert(&pin.id)
            || pin.centerline.is_empty()
            || pin.centerline.iter().any(|point| !point.is_finite())
            || !pin.radius_m.is_finite()
            || pin.radius_m < 0.0
        {
            return Err(invalid(format!(
                "invalid or duplicate terrain pin {:?}",
                pin.id
            )));
        }
    }
    let (min, max) = footprint_bounds(footprint);
    let pad = footprint.falloff_radius.max(base.cell_size);
    if !min.is_finite()
        || !max.is_finite()
        || (min - Vec2::splat(pad)).cmpgt(base.bounds_max()).any()
        || (max + Vec2::splat(pad)).cmplt(base.bounds_min).any()
    {
        return Err(invalid("local terrain footprint misses the supplied tile"));
    }
    Ok(())
}

fn extract_patch(
    base: &HeightField,
    footprint: &VectorMaskPolygon,
) -> Result<(HeightField, [u32; 2])> {
    let (min, max) = footprint_bounds(footprint);
    let padding = footprint.falloff_radius.max(base.cell_size) + 4.0 * base.cell_size;
    let floor = ((min - Vec2::splat(padding) - base.bounds_min) / base.cell_size).floor();
    let ceil = ((max + Vec2::splat(padding) - base.bounds_min) / base.cell_size).ceil();
    let x0 = (floor.x as u32).min(base.width - 3);
    let z0 = (floor.y as u32).min(base.height - 3);
    let x1 = (ceil.x as u32).clamp(x0 + 2, base.width - 1);
    let z1 = (ceil.y as u32).clamp(z0 + 2, base.height - 1);
    let width = x1 - x0 + 1;
    let height = z1 - z0 + 1;
    let mut data = Vec::with_capacity(width as usize * height as usize);
    for z in z0..=z1 {
        let row_start = z as usize * base.width as usize;
        data.extend_from_slice(&base.data[row_start + x0 as usize..=row_start + x1 as usize]);
    }
    let patch = HeightField::from_data(
        width,
        height,
        base.cell_world_pos(x0, z0),
        base.cell_size,
        data,
    )?;
    Ok((patch, [x0, z0]))
}

fn footprint_bounds(footprint: &VectorMaskPolygon) -> (Vec2, Vec2) {
    footprint.points.iter().copied().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(min, max), point| (min.min(point), max.max(point)),
    )
}

fn smooth_unit(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn distance_to_pin(point: Vec2, pin: &TerrainFeaturePin) -> f32 {
    let mut best = point.distance_squared(pin.centerline[0]);
    for pair in pin.centerline.windows(2) {
        let offset = pair[1] - pair[0];
        let t = ((point - pair[0]).dot(offset) / offset.length_squared().max(f32::EPSILON))
            .clamp(0.0, 1.0);
        best = best.min(point.distance_squared(pair[0] + offset * t));
    }
    best.sqrt() - pin.radius_m
}

pub(crate) fn max_d8_grade(delta: &[f32], width: usize, height: usize, cell: f32) -> f32 {
    let mut maximum = 0.0_f32;
    for z in 0..height {
        for x in 0..width {
            let index = z * width + x;
            for (dx, dz, distance) in [
                (1, 0, cell),
                (0, 1, cell),
                (1, 1, cell * SQRT_2),
                (-1, 1, cell * SQRT_2),
            ] {
                let (Some(nx), Some(nz)) = (x.checked_add_signed(dx), z.checked_add_signed(dz))
                else {
                    continue;
                };
                if nx < width && nz < height {
                    maximum = maximum.max((delta[index] - delta[nz * width + nx]).abs() / distance);
                }
            }
        }
    }
    maximum
}

fn source_index(field: &HeightField, point: Vec2) -> Result<usize> {
    if !point.is_finite()
        || point.cmplt(field.bounds_min).any()
        || point.cmpgt(field.bounds_max()).any()
    {
        return Err(invalid(format!(
            "drainage source {point:?} is outside the terrain tile"
        )));
    }
    let cell = ((point - field.bounds_min) / field.cell_size).round();
    Ok(
        (cell.y as usize).min(field.height as usize - 1) * field.width as usize
            + (cell.x as usize).min(field.width as usize - 1),
    )
}

fn grid_cell(field: &HeightField, index: usize) -> [u32; 2] {
    [
        (index % field.width as usize) as u32,
        (index / field.width as usize) as u32,
    ]
}

fn on_boundary(field: &HeightField, index: usize) -> bool {
    let [x, z] = grid_cell(field, index);
    x == 0 || z == 0 || x + 1 == field.width || z + 1 == field.height
}

fn drain_path(field: &HeightField, source: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(source), |&index| {
        if on_boundary(field, index) {
            None
        } else {
            d8_receiver(field, index)
        }
    })
}

fn drain_terminal(field: &HeightField, source: usize) -> usize {
    drain_path(field, source).last().unwrap_or(source)
}

fn check_drainage(
    base: &HeightField,
    cooked: &HeightField,
    sources: &[(usize, usize)],
) -> Result<Vec<TerrainDrainageReport>> {
    let mut reports = Vec::with_capacity(sources.len());
    for &(source, before) in sources {
        let after = drain_terminal(cooked, source);
        if before != after {
            return Err(invalid(format!(
                "local terrain diverted drainage source {:?} from {:?} to {:?}",
                grid_cell(base, source),
                grid_cell(base, before),
                grid_cell(base, after),
            )));
        }
        reports.push(TerrainDrainageReport {
            source: grid_cell(base, source),
            before: grid_cell(base, before),
            after: grid_cell(base, after),
            reaches_boundary: on_boundary(base, after),
        });
    }

    let width = base.width as usize;
    let height = base.height as usize;
    for (index, (&prior, &new)) in base.data.iter().zip(&cooked.data).enumerate() {
        if prior.to_bits() == new.to_bits() {
            continue;
        }
        let (x, z) = (index % width, index / width);
        for (dx, dz) in [(0, 0)].into_iter().chain(D8_OFFSETS) {
            let (Some(nx), Some(nz)) = (x.checked_add_signed(dx), z.checked_add_signed(dz)) else {
                continue;
            };
            if nx == 0 || nz == 0 || nx + 1 >= width || nz + 1 >= height {
                continue;
            }
            let neighbor = nz * width + nx;
            if d8_receiver(cooked, neighbor).is_none() && d8_receiver(base, neighbor).is_some() {
                return Err(invalid(format!(
                    "local terrain introduced a sink at grid cell [{nx}, {nz}]"
                )));
            }
        }
    }
    Ok(reports)
}

fn invalid(message: impl Into<String>) -> TerrainError {
    TerrainError::InvalidParameter(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reach(slope: f32) -> HeightField {
        let mut field = HeightField::new(49, 49, Vec2::new(-10.0, -12.0), 0.5).unwrap();
        for z in 0..field.height {
            for x in 0..field.width {
                let valley = (x as f32 - 24.0).abs() * slope * 0.14;
                field.set(x, z, 6.0 + z as f32 * slope + valley);
            }
        }
        field
    }

    fn edit() -> LocalTerrainEdit {
        LocalTerrainEdit {
            footprint: VectorMaskPolygon::closed_delta(
                vec![
                    Vec2::new(-8.0, -9.0),
                    Vec2::new(11.0, -9.0),
                    Vec2::new(11.0, 9.0),
                    Vec2::new(-8.0, 9.0),
                ],
                1.4,
                2.0,
            ),
            pins: vec![
                TerrainFeaturePin {
                    id: "bridge abutment".into(),
                    centerline: vec![Vec2::new(-4.0, -4.0)],
                    radius_m: 0.65,
                },
                TerrainFeaturePin {
                    id: "surveyed ford".into(),
                    centerline: vec![Vec2::new(-1.0, 0.0), Vec2::new(5.0, 0.0)],
                    radius_m: 0.50,
                },
                TerrainFeaturePin {
                    id: "arrival road".into(),
                    centerline: vec![Vec2::new(8.0, -10.0), Vec2::new(8.0, 10.0)],
                    radius_m: 0.80,
                },
            ],
            drainage_checks: vec![Vec2::new(2.0, 4.0)],
            max_delta_m: 0.80,
            max_added_grade: 0.32,
            seed: 8679,
        }
    }

    #[test]
    fn downhill_guard_attenuates_opposing_deltas_on_a_nearly_flat_pin() {
        let base = reach(0.003);
        let mut proposal = vec![0.0; base.data.len()];
        let sample = |x, z| (z * base.width + x) as usize;
        let pin = sample(24, 24);
        let deposit = sample(24, 23);
        let incision = sample(24, 25);
        proposal[deposit] = 0.42;
        proposal[incision] = -0.36;
        let before = base
            .data
            .iter()
            .zip(&proposal)
            .map(|(h, delta)| h + delta)
            .collect();
        let mut edited = base.clone();
        edited.data = before;
        assert!(d8_receiver(&edited, incision).is_none());

        limit_against_baseline_descent(&base, &mut proposal);
        assert_eq!(proposal[pin].to_bits(), 0.0_f32.to_bits());
        assert!((0.0..0.42).contains(&proposal[deposit]));
        assert!((-0.36..0.0).contains(&proposal[incision]));
        for (index, &delta) in proposal.iter().enumerate() {
            edited.data[index] = base.data[index] + delta;
        }
        for source in 0..base.data.len() {
            if !on_boundary(&base, source)
                && let Some(receiver) = d8_receiver(&base, source)
            {
                assert!(edited.data[source] > edited.data[receiver]);
            }
        }
    }

    #[test]
    fn bounded_edit_preserves_crossings_road_outlet_and_grid_seam() {
        let base = reach(0.53);
        let spec = edit();
        let a = cook_local_terrain_edit(&base, &spec, None).unwrap();
        let b = cook_local_terrain_edit(&base, &spec, None).unwrap();
        assert_eq!(a, b);
        assert!(a.changed_sample_count > 250);
        assert!(a.max_delta_m > 0.1 && a.max_delta_m <= spec.max_delta_m + 1e-5);
        assert!(a.max_added_grade <= spec.max_added_grade + 1e-5);
        assert_eq!(a.drainage[0].before, [24, 0]);
        assert_eq!(a.drainage[0].after, [24, 0]);
        assert!(a.drainage[0].reaches_boundary);
        assert_eq!(
            trace_terrain_outlet(&a.height, spec.drainage_checks[0]).unwrap(),
            [24, 0]
        );

        for z in 0..a.height.height {
            for x in 0..a.height.width {
                let point = base.cell_world_pos(x, z);
                if x == 0
                    || z == 0
                    || x == base.width - 1
                    || z == base.height - 1
                    || spec
                        .pins
                        .iter()
                        .any(|pin| distance_to_pin(point, pin) <= base.cell_size * SQRT_2)
                {
                    assert_eq!(
                        a.height.get(x, z).unwrap().to_bits(),
                        base.get(x, z).unwrap().to_bits()
                    );
                    assert_eq!(a.influence.get_f32(x, z), 0.0);
                }
            }
        }
        for point in [
            Vec2::new(-4.11, -4.19),
            Vec2::new(1.19, -0.28),
            Vec2::new(8.39, 1.23),
        ] {
            assert_eq!(
                a.height.sample_bilinear(point).to_bits(),
                base.sample_bilinear(point).to_bits()
            );
        }
    }

    #[test]
    fn residual_is_aligned_and_cannot_change_locked_support() {
        let base = reach(0.53);
        let spec = edit();
        assert!(cook_local_terrain_edit(&base, &spec, Some(&[0.0])).is_err());
        let accepted = cook_local_terrain_edit(&base, &spec, None).unwrap();
        let mut residual = vec![-0.22; base.data.len()];
        let with = cook_local_terrain_edit(&base, &spec, Some(&residual)).unwrap();
        assert_ne!(with.height, accepted.height);
        assert!(with.max_delta_m <= spec.max_delta_m + 1e-5);
        assert!(with.max_added_grade <= spec.max_added_grade + 1e-5);
        assert_eq!(with.drainage, accepted.drainage);
        for value in spec.pins.iter().flat_map(|pin| &pin.centerline) {
            assert_eq!(
                with.height.sample_bilinear(*value),
                base.sample_bilinear(*value)
            );
        }
        residual[9] = f32::NAN;
        assert!(cook_local_terrain_edit(&base, &spec, Some(&residual)).is_err());
    }

    #[test]
    fn deep_external_dip_and_diverted_terminal_are_rejected() {
        let base = reach(0.01);
        let mut spec = edit();
        spec.footprint.target_value = 0.0;
        spec.drainage_checks.clear();
        spec.max_delta_m = 1.0;
        spec.max_added_grade = 5.0;
        let mut residual = vec![0.0; base.data.len()];
        residual[33 * base.width as usize + 30] = -1.0;
        let error = cook_local_terrain_edit(&base, &spec, Some(&residual)).unwrap_err();
        assert!(error.to_string().contains("introduced a sink"), "{error}");

        let source = source_index(&base, Vec2::new(2.0, 4.0)).unwrap();
        let before = drain_terminal(&base, source);
        let mut redirected = base.clone();
        let [x, z] = grid_cell(&base, source);
        redirected.set(x + 1, z, 0.0);
        let error = check_drainage(&base, &redirected, &[(source, before)]).unwrap_err();
        assert!(error.to_string().contains("diverted drainage"), "{error}");
    }
}
