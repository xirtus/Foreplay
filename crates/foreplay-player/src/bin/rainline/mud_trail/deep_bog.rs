// SPDX-License-Identifier: MPL-2.0
//! Connected, stage-fed bog with a through-going shelf and separately measured clay.

use std::collections::VecDeque;

use bevy_math::Vec2;
use foreplay_terrain::roads::{GradedRoadPolyline, authored::AuthoredRoadNetwork};
use neptune::ShallowWaterGrid;
use serde::Serialize;

use super::{Mesh, MudWaterSurface, puddles, smooth, xz_at};

const STEP: f32 = 0.125;
const ENTER: f32 = 13.35;
const INNER_ENTER: f32 = 16.15;
const INNER_EXIT: f32 = 24.0;
const EXIT: f32 = 26.65;
const DRY_REJOIN: f32 = 33.2;
const SHELF_OFFSET: f32 = 0.871;
const DEEP_FREE_WATER_M: f32 = 0.55;
const DEEP_TOTAL_M: f32 = 0.87;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct BogReceipt {
    pub standing_water_seed_m3: f64,
    pub standing_water_m3: f64,
    pub stage_m: f32,
    pub wet_cells: usize,
    pub water_max_m: f32,
    pub saturated_substrate_max_m: f32,
    pub total_depth_max_m: f32,
    pub deep_wheel_free_water_peak_m: f32,
    pub shelf_wheel_free_water_peak_m: f32,
    pub deep_wheel_total_peak_m: f32,
    pub continuous_deep_wheel_start_station_m: f32,
    pub continuous_deep_wheel_end_station_m: f32,
    pub continuous_deep_wheel_length_m: f32,
    pub continuous_depth_threshold_m: f32,
    pub continuous_total_threshold_m: f32,
    pub continuous_meter_total_start_station_m: f32,
    pub continuous_meter_total_end_station_m: f32,
    pub continuous_meter_total_length_m: f32,
    pub positive_shelf_max_wet_exit_grade: f32,
    pub inner_bench_max_wet_exit_grade: f32,
}

pub(super) struct Layout {
    stage_m: f32,
    bounds: [Vec2; 2],
}

pub(super) struct Bog {
    layout: Layout,
    pool: puddles::Puddle,
}

impl Layout {
    pub(super) fn carve(road: &mut AuthoredRoadNetwork) -> Self {
        let line = road.centerlines[0].clone();
        let lip_height = |s: f32| {
            [-0.95, 0.0, 0.95]
                .into_iter()
                .map(|d| {
                    let (p, _) = xz_at(&line, s, d).expect("bog lies on trail");
                    road.sample_height(p).expect("road supports bog spill lip")
                })
                .fold(f32::INFINITY, f32::min)
        };
        let stage_m = lip_height(ENTER).min(lip_height(EXIT)) - 0.14;
        let bounds = chart_bounds(&line, 28.50);
        let grade_bounds = chart_bounds(&line, DRY_REJOIN);
        puddles::carve_support(road, |p, existing| {
            // Exclude the rest of the terrace before projecting to the road.
            if !p.cmpge(grade_bounds[0]).all() || !p.cmple(grade_bounds[1]).all() {
                return existing;
            }
            let chart = line.closest_sample(p).expect("bog lies on road");
            let s = chart.arc_length;
            let d = chart.signed_dist;
            let reach = smooth(ENTER, INNER_ENTER, s) * (1.0 - smooth(28.70, DRY_REJOIN, s));
            let outer = 1.0 - smooth(2.21, 2.76, d.abs());
            if reach <= 0.0 || outer <= 0.0 {
                return existing;
            }
            let drift = 0.083 * (s * 0.72).sin() + 0.036 * (s * 1.82 + d).sin();
            let on_shelf_side = if d > 0.0 { smooth(20.8, 24.3, s) } else { 0.0 };
            let bank = smooth(
                1.22 + 0.32 * on_shelf_side,
                1.90 + 0.09 * (s * 1.07).sin() + 0.13 * on_shelf_side,
                (d - drift).abs(),
            );
            let channel = bell(d + 0.88 + drift, 0.48) * (0.230 + 0.024 * (s * 0.74).cos());
            let shelf = bell(
                d - 0.96 - 0.21 * on_shelf_side + drift,
                0.65 + 0.20 * on_shelf_side,
            ) * (0.072 + 0.027 * (s * 0.49).sin());
            let center = bell(d - 0.03 - drift, 0.31) * (0.095 + 0.046 * (s * 0.93).cos());
            let relief = 0.017 * (s * 2.08 + d * 3.9).sin() * (d * 2.13 - s * 1.37).cos();
            let bed = stage_m - (0.438 + channel - shelf - center) + relief;
            let lip = stage_m + (0.105 + 0.032 * (s * 0.99 - d * 2.87).sin());
            // Begin the positive shelf climb before the deep wheel's exit grade.
            let bench = smooth(-0.77, -0.21, d);
            let runnel_rise = ramp_rise(s, 24.32, 0.182);
            let bench_rise = ramp_rise(s, 20.75, 0.082).min(0.21);
            let outlet_grade = runnel_rise + (bench_rise - runnel_rise) * bench;
            let body = bed + (lip - bed) * bank + outlet_grade;
            // Both wheel paths meet the same exit apron before the rejoin.
            // Preserve the submerged runnel upstream and feather the stone
            // approach out into the existing Causeway cross-section.
            let apron = stage_m - 0.610
                + ramp_rise(s, 23.05, 0.141)
                + 0.014 * bell(d - 0.12, 0.52)
                + 0.45 * relief;
            let apron_blend =
                smooth(23.10, 24.95, s) * (1.0 - smooth(1.90, 2.54, (d - 0.12).abs()));
            let designed = body + (apron - body) * apron_blend;
            existing + (designed - existing) * reach * outer
        });
        Self { stage_m, bounds }
    }

    pub(super) fn solve(self, road: &AuthoredRoadNetwork) -> Result<(Bog, BogReceipt), String> {
        let [lo, hi] = self.bounds;
        let size = ((hi - lo) / STEP).ceil();
        let mut grid = ShallowWaterGrid::new(size.x as usize, size.y as usize, STEP, lo, 0.0);
        grid.flux_damping = 1.65;
        puddles::heights(&mut grid, road)?;
        let line = &road.centerlines[0];
        let (center, _) = xz_at(line, (INNER_ENTER + INNER_EXIT) * 0.5, -SHELF_OFFSET)
            .ok_or("missing deep bog inlet")?;
        let address = ((center - lo) / STEP).floor().as_uvec2();
        let seed = address.y as usize * grid.width + address.x as usize;
        self.fill_connected(&mut grid, seed)?;
        let seeded = volume(&grid);
        for _ in 0..80 {
            grid.step(0.045);
        }
        let stored = volume(&grid);
        let mut receipt = BogReceipt {
            standing_water_seed_m3: seeded,
            standing_water_m3: stored,
            stage_m: self.stage_m,
            continuous_depth_threshold_m: DEEP_FREE_WATER_M,
            continuous_total_threshold_m: DEEP_TOTAL_M,
            ..BogReceipt::default()
        };
        for z in 0..grid.height {
            for x in 0..grid.width {
                let depth = grid.water_depth[z * grid.width + x];
                if depth <= puddles::CUT_DEPTH {
                    continue;
                }
                if z == 0 || x == 0 || z + 1 == grid.height || x + 1 == grid.width {
                    return Err("deep bog escaped its surveyed natural spill lip".into());
                }
                let chart = line
                    .closest_sample(grid.cell_world_center(x, z))
                    .expect("terrain line exists");
                let soil = substrate(chart.arc_length, chart.signed_dist, depth);
                receipt.water_max_m = receipt.water_max_m.max(depth);
                receipt.saturated_substrate_max_m = receipt.saturated_substrate_max_m.max(soil);
                receipt.total_depth_max_m = receipt.total_depth_max_m.max(depth + soil);
                receipt.wet_cells += 1;
            }
        }
        let mut pool = puddles::Puddle::new(grid, 0.96);
        pool.wet_bed();
        let bog = Bog { layout: self, pool };
        bog.measure_wheels(line, &mut receipt)?;
        receipt.positive_shelf_max_wet_exit_grade = bog
            .measure_exit_grade(road, 0.871)?
            .max(bog.measure_exit_grade(road, 1.36)?);
        receipt.inner_bench_max_wet_exit_grade = bog.measure_exit_grade(road, -0.38)?;
        Ok((bog, receipt))
    }

    fn fill_connected(&self, grid: &mut ShallowWaterGrid, seed: usize) -> Result<(), String> {
        // Explicit initial wet-season pond inventory. Prior watershed input
        // is separate from the approach/exit storm rainfall ledger.
        let width = grid.width;
        let height = grid.height;
        let mut seen = vec![false; width * height];
        let mut open = VecDeque::from([seed]);
        while let Some(i) = open.pop_front() {
            if std::mem::replace(&mut seen[i], true) || grid.bed_height[i] >= self.stage_m {
                continue;
            }
            let x = i % width;
            let z = i / width;
            if x == 0 || z == 0 || x + 1 == width || z + 1 == height {
                return Err(format!(
                    "deep bog stage {:.3} exceeds surveyed spill lip at {:.2}",
                    self.stage_m,
                    grid.cell_world_center(x, z)
                ));
            }
            let p = grid.cell_world_center(x, z);
            let transient = 0.0035 * (p.x * 0.79 + p.y * 0.51).sin();
            grid.water_depth[i] = (self.stage_m + transient - grid.bed_height[i]).max(0.0);
            open.extend([i - 1, i + 1, i - width, i + width]);
        }
        Ok(())
    }
}

fn chart_bounds(line: &GradedRoadPolyline, end: f32) -> [Vec2; 2] {
    let mut lo = Vec2::splat(f32::INFINITY);
    let mut hi = Vec2::splat(f32::NEG_INFINITY);
    for i in 0..=35 {
        let s = ENTER - 0.4 + (end - ENTER + 0.8) * (i as f32 / 35.0);
        let (p, _) = xz_at(line, s, 0.0).expect("bog lies on trail");
        lo = lo.min(p);
        hi = hi.max(p);
    }
    [lo - Vec2::splat(2.92), hi + Vec2::splat(2.92)]
}

fn ramp_rise(station: f32, start: f32, grade: f32) -> f32 {
    let distance = (station - start).max(0.0);
    let ease = 0.88;
    let t = (distance / ease).min(1.0);
    // Integral of smoothstep, followed by the constant surveyed grade.
    grade * (ease * t.powi(3) * (1.0 - t * 0.5) + (distance - ease).max(0.0))
}

fn volume(grid: &ShallowWaterGrid) -> f64 {
    let area = f64::from(grid.cell_size).powi(2);
    grid.water_depth
        .iter()
        .map(|&depth| f64::from(depth) * area)
        .sum()
}

fn bell(x: f32, radius: f32) -> f32 {
    (-(x / radius).powi(2)).exp()
}

fn longitudinal(s: f32) -> f32 {
    smooth(ENTER, INNER_ENTER, s) * (1.0 - smooth(INNER_EXIT, EXIT, s))
}

fn substrate(s: f32, d: f32, water_depth: f32) -> f32 {
    // Thickness of wet, compliant clay under the visible load-bearing grade.
    // No part of this thickness is added to the Neptune free-water column.
    let channel = bell(d + 0.91, 0.69);
    let thickness =
        0.235 + 0.126 * channel + 0.025 * (s * 0.44).sin() - 0.152 * shelf_firmness(s, d);
    thickness
        * longitudinal(s)
        * (1.0 - smooth(1.22, 1.86, d.abs()))
        * smooth(0.02, 0.22, water_depth)
}

fn shelf_firmness(s: f32, d: f32) -> f32 {
    // The compacted mineral bench beneath the positive wheel lane tapers to
    // thinner wet clay toward the exit without raising the opposite runnel.
    let spread = smooth(20.7, 25.0, s);
    let cross_section = bell(d - SHELF_OFFSET - 0.18 * spread, 0.61 + 0.26 * spread);
    let bench = 0.47 + 0.53 * smooth(21.90, 26.3, s);
    let inner_bench = bell(d - 0.12, 0.66) * 0.63 * smooth(20.20, 23.60, s);
    (cross_section * bench).max(inner_bench)
}

#[derive(Default)]
struct Run {
    trail_start: Option<f32>,
    longest: [f32; 2],
}

impl Run {
    fn observe(&mut self, station: f32, meets_threshold: bool) {
        if meets_threshold {
            let first = *self.trail_start.get_or_insert(station);
            if station - first > self.length() {
                self.longest = [first, station];
            }
        } else {
            self.trail_start = None;
        }
    }

    fn length(&self) -> f32 {
        self.longest[1] - self.longest[0]
    }
}

impl Bog {
    pub(super) fn pool(&self) -> &puddles::Puddle {
        &self.pool
    }

    pub(super) fn depth_at(&self, p: Vec2) -> Option<f32> {
        self.pool.depth_at(p)
    }

    pub(super) fn wetted_bed_at(&self, p: Vec2) -> Option<f32> {
        self.pool.wetted_bed_at(p)
    }

    pub(super) fn water_surface(&self, p: Vec2) -> Option<MudWaterSurface> {
        self.pool.water_surface(p, true)
    }

    pub(super) fn substrate_at(&self, line: &GradedRoadPolyline, p: Vec2, free_water: f32) -> f32 {
        if free_water <= 0.02
            || !p.cmpge(self.layout.bounds[0]).all()
            || !p.cmple(self.layout.bounds[1]).all()
        {
            return 0.0;
        }
        line.closest_sample(p).map_or(0.0, |chart| {
            substrate(chart.arc_length, chart.signed_dist, free_water)
        })
    }

    pub(super) fn firmness_at(&self, line: &GradedRoadPolyline, p: Vec2, free_water: f32) -> f32 {
        if free_water <= 0.012 {
            return 0.0;
        }
        line.closest_sample(p).map_or(0.0, |chart| {
            shelf_firmness(chart.arc_length, chart.signed_dist)
                * smooth(ENTER, INNER_ENTER, chart.arc_length)
        })
    }

    pub(super) fn bearing_fraction(&self, line: &GradedRoadPolyline, p: Vec2) -> f32 {
        line.closest_sample(p).map_or(0.0, |chart| {
            let s = chart.arc_length;
            let d = chart.signed_dist;
            // A submerged gravel skeleton supplies load-bearing tread contact
            // on the upstream toe of the exit. The deep runnel still holds water.
            let lip = (1.0 - smooth(1.52, 2.14, (d - 0.17).abs()))
                * smooth(19.7, 23.0, s)
                * (1.0 - smooth(29.0, 32.5, s));
            (0.42 * shelf_firmness(s, d) * longitudinal(s) + 0.86 * lip).clamp(0.0, 1.0)
        })
    }

    pub(super) fn mesh(&self, mesh: &mut Mesh) {
        self.pool.mesh(mesh);
    }

    fn measure_exit_grade(&self, road: &AuthoredRoadNetwork, offset_m: f32) -> Result<f32, String> {
        let line = &road.centerlines[0];
        let mut peak = 0.0_f32;
        for i in 0..32 {
            let s = 22.75 + i as f32 * 0.25;
            let (a, _) = xz_at(line, s, offset_m).ok_or("missing exit grade station")?;
            let (b, _) = xz_at(line, s + 0.5, offset_m).ok_or("missing exit grade station")?;
            if self.depth_at(a.lerp(b, 0.5)).unwrap_or(0.0) > 0.025 {
                let y0 = road.sample_height(a).ok_or("missing exit grade support")?;
                let y1 = road.sample_height(b).ok_or("missing exit grade support")?;
                peak = peak.max((y1 - y0) / a.distance(b));
            }
        }
        Ok(peak)
    }

    fn measure_wheels(
        &self,
        line: &GradedRoadPolyline,
        receipt: &mut BogReceipt,
    ) -> Result<(), String> {
        let mut deep_run = Run::default();
        let mut meter_run = Run::default();
        for i in 0..=((EXIT - ENTER) / STEP).ceil() as usize {
            let station = ENTER + i as f32 * STEP;
            let (deep, _) =
                xz_at(line, station, -SHELF_OFFSET).ok_or("missing deep bog wheel station")?;
            let (shelf, _) =
                xz_at(line, station, SHELF_OFFSET).ok_or("missing bog shelf wheel station")?;
            let depth = self.depth_at(deep).unwrap_or(0.0);
            let shelf_water = self.depth_at(shelf).unwrap_or(0.0);
            let mixed_depth = depth + self.substrate_at(line, deep, depth);
            receipt.deep_wheel_free_water_peak_m = receipt.deep_wheel_free_water_peak_m.max(depth);
            receipt.shelf_wheel_free_water_peak_m =
                receipt.shelf_wheel_free_water_peak_m.max(shelf_water);
            receipt.deep_wheel_total_peak_m = receipt.deep_wheel_total_peak_m.max(mixed_depth);
            deep_run.observe(
                station,
                depth >= DEEP_FREE_WATER_M && mixed_depth >= DEEP_TOTAL_M,
            );
            meter_run.observe(station, mixed_depth >= 1.0);
        }
        [
            receipt.continuous_deep_wheel_start_station_m,
            receipt.continuous_deep_wheel_end_station_m,
        ] = deep_run.longest;
        receipt.continuous_deep_wheel_length_m = deep_run.length();
        [
            receipt.continuous_meter_total_start_station_m,
            receipt.continuous_meter_total_end_station_m,
        ] = meter_run.longest;
        receipt.continuous_meter_total_length_m = meter_run.length();
        Ok(())
    }
}
