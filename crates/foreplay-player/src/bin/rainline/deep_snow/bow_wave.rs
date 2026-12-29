// SPDX-License-Identifier: MPL-2.0
//! Bumper-driven material transfer from the virgin drift into a moving bank and packed shoulders.

use super::{CELL, COLS, Field, Lane, OFFSET, ROWS, clamped_axis_window, smooth};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};

pub(super) const POWDER_DENSITY: f32 = 135.0;
pub(super) const BERM_DENSITY: f32 = 223.0;
pub(super) const PACKED_DENSITY: f32 = 360.0;
const WAVE_DENSITY: f32 = 165.0;
const CELL_AREA: f32 = CELL * CELL;

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub(super) struct BowReceipt {
    pub removed_kg: f32,
    pub released_left_kg: f32,
    pub released_right_kg: f32,
    pub peak_wave_kg: f32,
    pub peak_plow_drag_n: f32,
    pub plow_work_j: f32,
    pub peak_wave_relief_m: f32,
    pub remaining_wave_kg: f32,
    pub source_mass_delta_kg: f64,
    pub retained_berm_kg: f64,
    pub compacted_ruts_kg: f64,
    pub mass_residual_kg: f64,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct BowWave {
    swept_kg_per_s: f32,
    loaded: Vec<usize>,
}

#[derive(Clone, Copy)]
struct LeadingEdge {
    center: Vec3,
    forward: Vec2,
    across: Vec2,
    half_width: f32,
    cross_grade: f32,
}

impl LeadingEdge {
    fn new(edge: [Vec3; 2], forward: Vec2) -> Self {
        let center = (edge[0] + edge[1]) * 0.5;
        let span = edge[1] - edge[0];
        let across = span.xz().normalize_or(forward.perp());
        Self {
            center,
            forward,
            across,
            half_width: span.xz().length() * 0.5,
            cross_grade: span.y / span.xz().length().max(0.1),
        }
    }

    fn point(self, forward_m: f32, right_m: f32) -> Vec2 {
        self.center.xz() + self.forward * forward_m + self.across * right_m
    }
}

fn grid_point(x: usize, z: usize) -> Vec2 {
    OFFSET + Vec2::new(x as f32, z as f32) * CELL
}

fn neighborhood(lane: Lane, center: Vec2, radius: f32) -> impl Iterator<Item = (usize, Vec2)> {
    let windows = if center.is_finite() && radius.is_finite() && radius >= 0.0 {
        let field_center = (lane.local(center) - OFFSET) / CELL;
        let span = (f64::from(radius) / f64::from(CELL)).ceil();
        clamped_axis_window(field_center.x, span, ROWS)
            .zip(clamped_axis_window(field_center.y, span, COLS))
    } else {
        None
    };
    windows
        .into_iter()
        .flat_map(|(x_range, z_range)| {
            x_range.flat_map(move |x| z_range.clone().map(move |z| (x, z)))
        })
        .map(move |(x, z)| {
            let q = grid_point(x, z);
            (x * COLS + z, lane.point(q.x, q.y))
        })
}

fn weighted_nodes(
    field: &Field,
    center: Vec2,
    forward: Vec2,
    along_m: f32,
    across_m: f32,
) -> (Vec<(usize, f32)>, f32) {
    if !center.is_finite()
        || !forward.is_finite()
        || !along_m.is_finite()
        || !across_m.is_finite()
        || along_m <= 0.0
        || across_m <= 0.0
    {
        return (Vec::new(), 0.0);
    }
    let mut total = 0.0;
    let nodes = neighborhood(field.lane, center, along_m.max(across_m) + CELL)
        .filter_map(|(i, point)| {
            let d = point - center;
            let weight = (1.0 - smooth(0.0, along_m, d.dot(forward).abs()))
                * (1.0 - smooth(0.0, across_m, d.dot(forward.perp()).abs()));
            total += weight;
            (weight > 0.0).then_some((i, weight))
        })
        .collect();
    (nodes, total)
}

impl BowWave {
    pub(super) fn validate_checkpoint(&self) -> Result<(), String> {
        if !self.swept_kg_per_s.is_finite() || self.swept_kg_per_s < 0.0 {
            return Err("Rainline bow wave contains an invalid sweep rate".into());
        }
        if self.loaded.len() > ROWS * COLS {
            return Err("Rainline bow wave owns too many cells".into());
        }
        let mut seen = vec![false; ROWS * COLS];
        for &index in &self.loaded {
            if index >= ROWS * COLS || std::mem::replace(&mut seen[index], true) {
                return Err("Rainline bow wave owns an invalid or duplicate cell".into());
            }
        }
        Ok(())
    }

    pub(super) fn settle(&mut self, field: &mut Field, bumper: [Vec3; 2]) {
        if field.bow_kg <= 0.0 || !bumper[0].is_finite() || !bumper[1].is_finite() {
            return;
        }
        let center = (bumper[0] + bumper[1]) * 0.5;
        let lane = field.lane;
        let q = lane.local(center.xz()).clamp(
            OFFSET + Vec2::splat(0.36),
            OFFSET + Vec2::new((ROWS - 1) as f32, (COLS - 1) as f32) * CELL - Vec2::splat(0.36),
        );
        let kg = field.deposit_validated(
            lane.point(q.x, q.y),
            0.35,
            f64::from(field.bow_kg),
            BERM_DENSITY,
        );
        if kg > 0.0 {
            field.bow_kg = 0.0;
            self.swept_kg_per_s = 0.0;
            for i in self.loaded.drain(..) {
                field.bow_m[i] = 0.0;
            }
        }
    }

    pub(super) fn drag_n(&self, field: &Field, forward_mps: f32) -> f32 {
        let speed = forward_mps.max(0.0);
        // Momentum given to incoming grains and the sliding load of the powder bank.
        // Smooth onset avoids a resisting impulse while pulling away from a stop.
        (self.swept_kg_per_s * speed + field.bow_kg * (9.81 * 0.43)).min(750.0)
            * smooth(0.0, 0.18, speed)
    }

    pub(super) fn advance(
        &mut self,
        field: &mut Field,
        previous: [Vec3; 2],
        current: [Vec3; 2],
        forward: Vec2,
        dt: f32,
        receipt: &mut BowReceipt,
    ) -> [f32; 2] {
        let edge = LeadingEdge::new(current, forward);
        let previous = (previous[0] + previous[1]) * 0.5;
        let advance = (edge.center - previous).xz().dot(forward).max(0.0);
        let mut swept_kg = 0.0;
        let mut swept_m3 = 0.0;
        if advance > 0.002 {
            for (index, point) in neighborhood(field.lane, edge.center.xz(), edge.half_width + 0.45)
            {
                let delta = point - edge.center.xz();
                let along = delta.dot(edge.forward);
                let across = delta.dot(edge.across);
                if along < -(advance + 0.13)
                    || along > 0.11
                    || across.abs() > edge.half_width + CELL
                {
                    continue;
                }
                let cross =
                    1.0 - smooth(edge.half_width - 0.09, edge.half_width + CELL, across.abs());
                let y_clear = edge.center.y + across * edge.cross_grade - 0.10;
                let cell = &mut field.cells[index];
                let loose_m = (field.snow[index] - cell.cut_m).max(0.0);
                let buried_m = (field.bed[index]
                    + cell.packed_m
                    + loose_m
                    + cell.rim_m
                    + cell.placed_m as f32
                    - y_clear)
                    .max(0.0)
                    * cross;
                let from_fill = f64::from(buried_m).min(cell.placed_m);
                let from_fill_kg = if cell.placed_m > 0.0 {
                    cell.placed_kg * from_fill / cell.placed_m
                } else {
                    0.0
                };
                cell.placed_m -= from_fill;
                cell.placed_kg -= from_fill_kg;
                let remaining = (buried_m - from_fill as f32).max(0.0);
                let from_rim = remaining.min(cell.rim_m);
                let from_drift = (remaining - from_rim).min(loose_m);
                cell.rim_m -= from_rim;
                cell.cut_m += from_drift;
                swept_kg += (from_rim * BERM_DENSITY + from_drift * POWDER_DENSITY) * CELL_AREA
                    + from_fill_kg as f32;
                swept_m3 += (from_rim + from_drift + from_fill as f32) * CELL_AREA;
            }
        }
        self.swept_kg_per_s = swept_kg / dt;
        receipt.removed_kg += swept_kg;
        field.removed_m3 += swept_m3;
        field.bow_kg += swept_kg;
        receipt.peak_wave_kg = receipt.peak_wave_kg.max(field.bow_kg);

        // A bow crest is fed continuously while it advances and sheds to both
        // shoulders. A stopped vehicle's remaining bank slumps in place.
        let speed = advance / dt;
        let fraction = 1.0 - (-dt * (2.8 + speed * 0.5)).exp();
        let offered_kg = (field.bow_kg * fraction).max((field.bow_kg - 38.0).max(0.0));
        let trail_m = (speed * 0.15).clamp(0.0, 0.49);
        let balance = (0.5 - edge.cross_grade * 1.3).clamp(0.29, 0.71);
        let mut discharge_kg = [0.0; 2];
        for (slot, (side, fraction)) in [(-1.0, 1.0 - balance), (1.0, balance)]
            .into_iter()
            .enumerate()
        {
            let center = edge.point(0.17 - trail_m, side * (edge.half_width + 0.89));
            let (nodes, total) = weighted_nodes(field, center, forward, 0.79, 0.79);
            if total <= 0.0 || field.bow_kg < 0.00001 {
                continue;
            }
            let kg = (offered_kg * fraction).min(field.bow_kg);
            let m3 = kg / BERM_DENSITY;
            for (i, weight) in nodes {
                field.cells[i].rim_m += m3 * weight / (total * CELL_AREA);
            }
            field.rim_m3 += m3;
            field.bow_kg -= kg;
            discharge_kg[slot] = kg;
        }
        receipt.released_left_kg += discharge_kg[0];
        receipt.released_right_kg += discharge_kg[1];

        // Resplat only the cells occupied by the moving crest. The height
        // kernel is normalized against its exact footprint so it owns the
        // reported carried mass regardless of vehicle heading or grid phase.
        for i in self.loaded.drain(..) {
            field.bow_m[i] = 0.0;
        }
        if field.bow_kg > 0.00001 {
            let center = edge.point(0.50, 0.0);
            let (nodes, total) =
                weighted_nodes(field, center, forward, 0.48, edge.half_width + 0.30);
            if total > 0.0 {
                let scale = field.bow_kg / (WAVE_DENSITY * total * CELL_AREA);
                for (i, weight) in nodes {
                    field.bow_m[i] = weight * scale;
                    receipt.peak_wave_relief_m = receipt.peak_wave_relief_m.max(field.bow_m[i]);
                    self.loaded.push(i);
                }
            }
        }
        receipt.remaining_wave_kg = field.bow_kg;
        if swept_kg > 0.0 || discharge_kg.iter().any(|kg| *kg > 0.0) {
            field.revision += 1;
        }
        discharge_kg
    }
}

pub(super) fn capture_truck(
    path: &std::path::Path,
    render: &mut super::Graphics,
) -> Result<(), Box<dyn std::error::Error>> {
    use super::{DeepTruck, EXIT_M, Model, STEP_S};
    let mut truck = DeepTruck::new()?;
    let lane = truck.field.lane;
    render.set_mud_vehicle(Some(&Model::load()?));
    let mut frames = 0;
    let mut hero_depth = 0.0;
    let mut entry_saved = false;
    let mut most_bow = 0.0f32;
    let mut front_frames = 0;
    for tick in 0..2200 {
        truck.scripted_step();
        if tick % 8 == 0 && truck.receipt.final_station_m > 0.15 {
            let p = truck.rig.position();
            render.update_mud_pose(truck.rig.pose(), [0.0; 4], [0.0; 4], [[0.0; 4]; 4], 0.0);
            render.set_snow_impact(&truck.mesh(None));
            let image = render.capture(lane.view(p), tick as f32 * STEP_S)?;
            let depth = lane.depth(p.xz());
            if !entry_saved && depth > 0.25 {
                render
                    .capture(lane.near_wheel_view(p), tick as f32 * STEP_S)?
                    .save(path.join("deep-snow-k10-entry.png"))?;
                entry_saved = true;
            }
            if depth > hero_depth {
                hero_depth = depth;
                image.save(path.join("deep-snow-k10.png"))?;
            }
            image.save(path.join(format!("truck-{frames:04}.png")))?;
            let wave_kg = truck.receipt.bow.remaining_wave_kg;
            if wave_kg > 2.0
                || front_frames > 0 && depth > 0.45 && !truck.receipt.reached_exit_under_power
            {
                let mut view = lane.near_wheel_view(p);
                view.eye.y += 0.93;
                let ahead = truck.rig.forward() * 0.67;
                view.target += ahead;
                let front = render.capture(view, tick as f32 * STEP_S)?;
                front.save(path.join(format!("bow-front-{front_frames:04}.png")))?;
                if wave_kg > most_bow {
                    front.save(path.join("deep-snow-k10-wave.png"))?;
                    most_bow = wave_kg;
                }
                front_frames += 1;
            }
            frames += 1;
        }
        if truck.receipt.reached_exit_under_power && truck.receipt.final_station_m > EXIT_M + 0.58 {
            break;
        }
    }
    let settled_time = truck.tick as f32 * STEP_S;
    truck.audit_material();
    render.update_mud_pose(truck.rig.pose(), [0.0; 4], [0.0; 4], [[0.0; 4]; 4], 0.0);
    render.set_snow_impact(&truck.mesh(None));
    render
        .capture(lane.near_wheel_view(truck.rig.position()), settled_time)?
        .save(path.join("deep-snow-k10-exit.png"))?;
    render.set_mud_vehicle(None);
    render.set_snow_impact(&truck.field.mesh(None));
    render
        .capture(lane.rut_view(), settled_time)?
        .save(path.join("deep-snow-k10-ruts.png"))?;
    std::fs::write(
        path.join("deep-snow-truck.json"),
        serde_json::to_vec_pretty(&truck.receipt)?,
    )?;
    println!("Deep snow K10: {:?}", truck.receipt);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_lane() -> Lane {
        Lane::new().unwrap()
    }

    #[test]
    fn neighborhood_rejects_non_finite_negative_and_oob_without_overflow() {
        let lane = test_lane();
        let center = lane.point(4.0, 0.0);
        let empty_cases = [
            (Vec2::new(f32::NAN, 0.0), 0.5),
            (Vec2::new(0.0, f32::NAN), 0.5),
            (Vec2::new(f32::INFINITY, 0.0), 0.5),
            (Vec2::new(f32::NEG_INFINITY, 0.0), 0.5),
            (Vec2::new(0.0, f32::INFINITY), 0.5),
            (Vec2::new(0.0, f32::NEG_INFINITY), 0.5),
            (Vec2::new(1.0e20, 0.0), 0.5),
            (Vec2::new(-1.0e20, 0.0), 0.5),
            (Vec2::new(0.0, 1.0e20), 0.5),
            (Vec2::new(0.0, -1.0e20), 0.5),
            (center, f32::NAN),
            (center, f32::INFINITY),
            (center, f32::NEG_INFINITY),
            (center, -0.5),
            (center, -1.0e20),
        ];
        for (p, r) in empty_cases {
            let nodes: Vec<_> = neighborhood(lane, p, r).collect();
            assert!(
                nodes.is_empty(),
                "expected empty neighborhood for p={p:?} r={r}, got {} nodes",
                nodes.len()
            );
        }
        // Huge finite radius clamps to grid bounds without overflow.
        let clamped: Vec<_> = neighborhood(lane, center, 1.0e20).collect();
        assert_eq!(clamped.len(), ROWS * COLS);
    }

    #[test]
    fn weighted_nodes_rejects_bad_inputs_and_matches_full_grid_parity() {
        let lane = test_lane();
        let field = Field::new(lane);
        let center = lane.point(4.0, 0.0);
        let forward = lane.forward;
        for (p, fwd, along, across) in [
            (Vec2::new(f32::NAN, 0.0), forward, 0.5, 0.5),
            (Vec2::new(f32::INFINITY, 0.0), forward, 0.5, 0.5),
            (Vec2::new(1.0e20, 0.0), forward, 0.5, 0.5),
            (Vec2::new(-1.0e20, 0.0), forward, 0.5, 0.5),
            (center, Vec2::new(f32::NAN, 0.0), 0.5, 0.5),
            (center, forward, f32::NAN, 0.5),
            (center, forward, 0.5, f32::INFINITY),
            (center, forward, -0.5, 0.5),
            (center, forward, 0.0, 0.5),
            (center, forward, 0.5, 0.0),
        ] {
            let (nodes, total) = weighted_nodes(&field, p, fwd, along, across);
            assert!(
                nodes.is_empty() && total == 0.0,
                "expected empty for p={p:?} along={along} across={across}"
            );
        }
        let along = 0.48;
        let across = 0.79;
        let (nodes, total) = weighted_nodes(&field, center, forward, along, across);
        let mut expected = Vec::new();
        let mut expected_total = 0.0;
        for x in 0..ROWS {
            for z in 0..COLS {
                let q = OFFSET + Vec2::new(x as f32, z as f32) * CELL;
                let d = lane.point(q.x, q.y) - center;
                let w = (1.0 - smooth(0.0, along, d.dot(forward).abs()))
                    * (1.0 - smooth(0.0, across, d.dot(forward.perp()).abs()));
                if w > 0.0 {
                    expected.push((x * COLS + z, w));
                    expected_total += w;
                }
            }
        }
        assert_eq!(nodes.len(), expected.len());
        assert!((total - expected_total).abs() < 1.0e-5);
        for ((i, w), (ei, ew)) in nodes.iter().zip(expected.iter()) {
            assert_eq!(i, ei);
            assert!((w - ew).abs() < 1.0e-6);
        }
        let (huge, huge_total) = weighted_nodes(&field, center, forward, 1.0e20, 1.0e20);
        assert!(huge.len() <= ROWS * COLS && huge_total.is_finite() && huge_total > 0.0);
    }
}
