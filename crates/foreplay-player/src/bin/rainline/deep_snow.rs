// SPDX-License-Identifier: MPL-2.0
//! One measured powder crossing shared by the native K10 and walking review.

use super::{
    Mesh, Vertex, View, World,
    contact_trail::drive::DriveSession,
    graphics::Graphics,
    mud_k10::{self, K10, PowderContact, STEP_S},
    mud_k10_model::Model,
    mud_trail, road,
    season_visual::SeasonAtlas,
    seasonal_play::{self, RainlineSeason, Season},
    walk::{WalkEvents, WalkInput, Walking},
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};

mod boot_rig;
mod bow_wave;
mod oxide_player;
mod shared_review;
mod shared_save;

pub(super) use shared_review::capture_shared;
pub(super) use shared_save::{SharedSnowJournal, snapshot_fingerprint};
mod shared_field;

pub(super) use shared_field::{BodySweepReceipt, SnowPlacement, SnowWalkResistance};

use bow_wave::{BERM_DENSITY, BowReceipt, BowWave, PACKED_DENSITY, POWDER_DENSITY};
use foreplay_physics::vehicle::VehicleInput;
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, path::Path};

const CELL: f32 = 0.085;
const ROWS: usize = 145;
const COLS: usize = 77;
const OFFSET: Vec2 = Vec2::new(-1.26, -3.23);
const CREST_M: f32 = 1.0;
const EXIT_M: f32 = 8.7;
const PARTICLE_CAP: usize = 120;
const SNOW: u32 = 73;

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Lane {
    pub start: Vec3,
    pub forward: Vec2,
}

impl Lane {
    pub fn new() -> Result<Self, String> {
        let start = mud_trail::position_at(2.6, 0.12).ok_or("missing deep snow approach")?;
        let end = mud_trail::position_at(11.1, 0.12).ok_or("missing deep snow exit")?;
        let lane = Self {
            start,
            forward: (end - start).xz().normalize(),
        };
        // The entire rectangular field, including its receiving shoulders, must
        // clear the immutable Causeway before it becomes an editable support.
        if !(-2..=12).all(|i| road::clears_causeway(lane.point(i as f32, 0.0), 3.8)) {
            return Err("deep snow fixture overlaps the protected Causeway".into());
        }
        Ok(lane)
    }

    pub(super) fn across(self) -> Vec2 {
        Vec2::new(self.forward.y, -self.forward.x)
    }

    pub fn point(self, along: f32, across: f32) -> Vec2 {
        self.start.xz() + self.forward * along + self.across() * across
    }

    pub(super) fn local(self, point: Vec2) -> Vec2 {
        let d = point - self.start.xz();
        Vec2::new(d.dot(self.forward), d.dot(self.across()))
    }

    pub fn depth(self, p: Vec2) -> f32 {
        let q = self.local(p);
        let ramp = smooth(0.7, 3.15, q.x) * (1.0 - smooth(5.55, EXIT_M, q.x));
        let width = 1.0 - smooth(1.54, 2.95, q.y.abs());
        let relief = 0.978 + 0.022 * ((q.x * 1.71 - q.y * 2.1).cos());
        CREST_M * ramp * width * relief
    }

    fn view(self, p: Vec3) -> View {
        let at = p.xz();
        let q = self.local(at);
        let eye = self.point(q.x - 1.75, 3.65);
        let target = self.point(q.x + 1.30, 0.15);
        View {
            eye: Vec3::new(eye.x, mud_k10::height(eye) + 2.12, eye.y),
            target: Vec3::new(target.x, mud_k10::height(at) + 0.72, target.y),
            fov: 51.0,
        }
    }

    fn near_wheel_view(self, p: Vec3) -> View {
        let q = self.local(p.xz());
        let eye = self.point(q.x + 3.85, -3.35);
        let target = self.point(q.x + 0.75, 0.0);
        View {
            eye: Vec3::new(eye.x, mud_k10::height(eye) + 1.25, eye.y),
            target: Vec3::new(target.x, mud_k10::height(target) + 0.59, target.y),
            fov: 56.0,
        }
    }

    fn rut_view(self) -> View {
        let eye = self.point(7.35, -2.50);
        let target = self.point(3.90, 0.0);
        View {
            eye: Vec3::new(eye.x, mud_k10::height(eye) + 2.50, eye.y),
            target: Vec3::new(target.x, mud_k10::height(target) + 0.45, target.y),
            fov: 53.0,
        }
    }
}

fn smooth(lo: f32, hi: f32, value: f32) -> f32 {
    let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn clamped_axis_window(
    center: f32,
    search_cells: f64,
    len: usize,
) -> Option<std::ops::RangeInclusive<usize>> {
    if len == 0 || !center.is_finite() || !search_cells.is_finite() || search_cells < 0.0 {
        return None;
    }
    let max_idx = (len - 1) as f64;
    let c = f64::from(center);
    let lo = c.floor() - search_cells;
    let hi = c.ceil() + search_cells;
    if !lo.is_finite() || !hi.is_finite() || hi < 0.0 || lo > max_idx {
        return None;
    }
    let min_i = lo.clamp(0.0, max_idx) as usize;
    let max_i = hi.clamp(0.0, max_idx) as usize;
    (min_i <= max_i).then_some(min_i..=max_i)
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
struct Cell {
    cut_m: f32,
    rim_m: f32,
    packed_m: f32,
    placed_m: f64,
    placed_kg: f64,
    /// Relative packing / compaction history, 0 = freshly fallen, 1 = fully
    /// packed. History of construction, not a second mass layer.
    #[serde(default)]
    packing: f32,
    /// Sintered ice cohesion, 0..1. Grows with cold, dry, packed contact time
    /// and is lost to liquid water and above-freezing temperatures.
    #[serde(default)]
    bond: f32,
    /// Liquid water held in the pore space, 0..1. Cold dry snow stays at 0.
    #[serde(default)]
    wetness: f32,
    /// Seconds since this column was last mechanically disturbed (u16 would
    /// overflow for a long simulation tick count).
    #[serde(default)]
    age_s: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Field {
    pub(super) lane: Lane,
    cells: Vec<Cell>,
    bed: Vec<f32>,
    snow: Vec<f32>,
    bow_m: Vec<f32>,
    bow_kg: f32,
    removed_m3: f32,
    rim_m3: f32,
    revision: u64,
    /// Part of `revision` contributed by material-state-only evolution
    /// (sintering, wetting, compaction history). Mesh rebuilds only depend on
    /// geometry, so `geometry_revision()` subtracts this and ambient aging
    /// does not force a rebuild every tick.
    #[serde(default)]
    material_revision: u64,
}

impl Field {
    pub(super) fn new(lane: Lane) -> Self {
        let mut bed = Vec::with_capacity(ROWS * COLS);
        let mut snow = Vec::with_capacity(ROWS * COLS);
        for x in 0..ROWS {
            for z in 0..COLS {
                let q = OFFSET + Vec2::new(x as f32, z as f32) * CELL;
                let p = lane.point(q.x, q.y);
                bed.push(mud_k10::height(p));
                snow.push(lane.depth(p));
            }
        }
        Self {
            lane,
            cells: vec![Cell::default(); ROWS * COLS],
            bed,
            snow,
            bow_m: vec![0.0; ROWS * COLS],
            bow_kg: 0.0,
            removed_m3: 0.0,
            rim_m3: 0.0,
            revision: 0,
            material_revision: 0,
        }
    }

    fn cell(&self, p: Vec2) -> Cell {
        if !p.x.is_finite() || !p.y.is_finite() {
            return Cell::default();
        }
        let q = (self.lane.local(p) - OFFSET) / CELL;
        if !q.is_finite() {
            return Cell::default();
        }
        let low_x = q.x.floor();
        let low_y = q.y.floor();
        if low_x < 0.0 || low_y < 0.0 || low_x >= (ROWS - 1) as f32 || low_y >= (COLS - 1) as f32 {
            return Cell::default();
        }
        let t = Vec2::new(q.x - low_x, q.y - low_y);
        let i = low_x as usize * COLS + low_y as usize;
        let mut out = Cell::default();
        for (idx, weight) in [
            (i, (1.0 - t.x) * (1.0 - t.y)),
            (i + 1, (1.0 - t.x) * t.y),
            (i + COLS, t.x * (1.0 - t.y)),
            (i + COLS + 1, t.x * t.y),
        ] {
            out.cut_m += self.cells[idx].cut_m * weight;
            out.rim_m += self.cells[idx].rim_m * weight;
            out.packed_m += self.cells[idx].packed_m * weight;
            out.placed_m += self.cells[idx].placed_m * f64::from(weight);
            out.placed_kg += self.cells[idx].placed_kg * f64::from(weight);
            out.packing += self.cells[idx].packing * weight;
            out.bond += self.cells[idx].bond * weight;
            out.wetness += self.cells[idx].wetness * weight;
            out.age_s += self.cells[idx].age_s * weight;
        }
        out
    }

    fn powder(&self, p: Vec2) -> PowderContact {
        let original = self.lane.depth(p);
        let cell = self.cell(p);
        let packed = (cell.cut_m / original.max(0.05)).clamp(0.0, 1.0);
        let depth =
            (original - cell.cut_m).max(0.0) + cell.rim_m + cell.packed_m + cell.placed_m as f32;
        PowderContact {
            depth_m: depth,
            density_kg_m3: (POWDER_DENSITY + 220.0 * packed).max(
                (cell.placed_kg / (cell.placed_m * f64::from(CELL * CELL)).max(1.0e-8)) as f32,
            ),
            // The depth between the free surface and this pressure-bearing
            // layer is displaced/compacted. It is not rigid slab terrain.
            support_m: ((original * (0.11 + 0.035 * packed)).max(cell.packed_m)
                + 0.08 * cell.rim_m
                + cell.placed_m as f32 * 0.64)
                .min(depth),
        }
    }

    fn carve(&mut self, p: Vec2, half_width: f32, depth: f32, deposited_fraction: f32) -> f32 {
        if !p.x.is_finite()
            || !p.y.is_finite()
            || !half_width.is_finite()
            || half_width <= 0.0
            || !(half_width * 0.72 < half_width)
            || !depth.is_finite()
            || depth <= 0.0
            || !deposited_fraction.is_finite()
        {
            return 0.0;
        }
        let q = self.lane.local(p);
        let grid = (q - OFFSET) / CELL;
        if !q.is_finite() || !grid.is_finite() {
            return 0.0;
        }
        let span = (f64::from(half_width) / f64::from(CELL)).ceil() + 4.0;
        let (Some(x_range), Some(z_range)) = (
            clamped_axis_window(grid.x, 4.0, ROWS),
            clamped_axis_window(grid.y, span, COLS),
        ) else {
            return 0.0;
        };
        let mut removed = 0.0;
        let mut transfers = Vec::with_capacity(44);
        let mut shoulders = Vec::with_capacity(44);
        let mut weights = 0.0;
        let mut compacted_placement = false;
        for x in x_range {
            for z in z_range.clone() {
                let delta = OFFSET + Vec2::new(x as f32, z as f32) * CELL - q;
                let i = x * COLS + z;
                let along = 1.0 - smooth(0.07, 0.30, delta.x.abs());
                let cross = 1.0 - smooth(half_width * 0.72, half_width, delta.y.abs());
                let wanted = self.snow[i] * depth * along * cross;
                let cut = (wanted - self.cells[i].cut_m).max(0.0);
                if cut > 0.0 {
                    self.cells[i].cut_m += cut;
                    transfers.push((i, cut));
                    removed += cut * CELL * CELL;
                }
                let cell = &mut self.cells[i];
                let packed_volume = cell.placed_kg / f64::from(PACKED_DENSITY * CELL * CELL);
                let compacted =
                    (cell.placed_m - packed_volume).max(0.0) * f64::from(along * cross * 0.35);
                if compacted > 1.0e-6 {
                    cell.placed_m -= compacted;
                    compacted_placement = true;
                }
                let rim =
                    along * (1.0 - smooth(0.0, 0.24, (delta.y.abs() - half_width - 0.13).abs()));
                if rim > 0.001 && cross < 0.25 {
                    shoulders.push((i, rim));
                    weights += rim;
                }
            }
        }
        let outflow = if weights > 0.0 {
            deposited_fraction
        } else {
            0.0
        };
        for (i, cut) in transfers {
            self.cells[i].packed_m += cut * (1.0 - outflow) * POWDER_DENSITY / PACKED_DENSITY;
        }
        self.removed_m3 += removed;
        if removed > 0.0 || compacted_placement {
            self.revision += 1;
        }
        if outflow > 0.0 {
            let pile = removed * outflow * POWDER_DENSITY / BERM_DENSITY;
            self.rim_m3 += pile;
            for (i, weight) in shoulders {
                self.cells[i].rim_m += pile * weight / (weights * CELL * CELL);
            }
        }
        removed
    }

    fn surface_height(&self, q: Vec2, walker: Option<&DriveSession>) -> (f32, f32, f32) {
        if !q.x.is_finite() || !q.y.is_finite() {
            return (0.0, 0.0, 0.0);
        }
        let p = self.lane.point(q.x, q.y);
        let raw = (q - OFFSET) / CELL;
        if !raw.is_finite() {
            return (0.0, 0.0, 0.0);
        }
        let grid = raw.clamp(Vec2::ZERO, Vec2::new((ROWS - 1) as f32, (COLS - 1) as f32));
        let u = (grid.x as usize).min(ROWS - 2);
        let v = (grid.y as usize).min(COLS - 2);
        let s = grid.x - u as f32;
        let t = grid.y - v as f32;
        let start = u * COLS + v;
        let blend = |lookup: &dyn Fn(usize) -> f32| {
            let lower = lookup(start) * (1.0 - t) + lookup(start + 1) * t;
            let upper = lookup(start + COLS) * (1.0 - t) + lookup(start + COLS + 1) * t;
            lower * (1.0 - s) + upper * s
        };
        let cell = Cell {
            cut_m: blend(&|i| self.cells[i].cut_m),
            rim_m: blend(&|i| self.cells[i].rim_m),
            packed_m: blend(&|i| self.cells[i].packed_m),
            ..Cell::default()
        };
        let initial = blend(&|i| self.snow[i]);
        let pack = if let Some(session) = walker.filter(|_| initial > 0.035) {
            let depth = session
                .season
                .as_ref()
                .and_then(|state| state.sample(p))
                .map_or(0.0, |snow| snow.snow_depth_m);
            let mark = session
                .foot_trail()
                .sample(seasonal_play::SUPPORT_ID, p.to_array());
            depth * smooth(0.0, 0.14, initial) + mark.height_delta_m()
        } else {
            initial
        };
        (
            blend(&|i| self.bed[i]),
            (pack - cell.cut_m).max(0.0)
                + cell.rim_m
                + cell.packed_m
                + blend(&|i| self.cells[i].placed_m as f32)
                + blend(&|i| self.bow_m[i]),
            cell.cut_m / initial.max(0.05),
        )
    }

    pub(super) fn mesh(&self, walker: Option<&DriveSession>) -> Mesh {
        let mut mesh = Mesh::default();
        let divisions = if walker.is_some() { 2 } else { 1 };
        let along: Vec<_> = (0..=(ROWS - 1) * divisions)
            .map(|x| OFFSET.x + x as f32 * CELL / divisions as f32)
            .collect();
        let mut across = Vec::with_capacity(COLS + 30);
        for v in 0..COLS {
            let z = OFFSET.y + v as f32 * CELL;
            across.push(z);
            if walker.is_some() && z.abs() < 1.20 {
                across.push(z + CELL * 0.5);
            }
        }
        let rows = along.len();
        let cols = across.len();
        let mut heights = Vec::with_capacity(rows * cols);
        for &x in &along {
            for &z in &across {
                heights.push(self.surface_height(Vec2::new(x, z), walker));
            }
        }
        let y = |i: usize| heights[i].0 + heights[i].1;
        for (i, &(_, _, cut)) in heights.iter().enumerate() {
            let u = i / cols;
            let v = i % cols;
            let p = self.lane.point(along[u], across[v]);
            let left = u.saturating_sub(1);
            let right = (u + 1).min(rows - 1);
            let near = v.saturating_sub(1);
            let far = (v + 1).min(cols - 1);
            let dx = (y(right * cols + v) - y(left * cols + v)) / (along[right] - along[left]);
            let dz = (y(u * cols + far) - y(u * cols + near)) / (across[far] - across[near]);
            let slope = self.lane.forward * dx + self.lane.across() * dz;
            let normal = Vec3::new(-slope.x, 1.0, -slope.y).normalize_or(Vec3::Y);
            mesh.vertices.push(
                Vertex::new(
                    Vec3::new(p.x, y(i), p.y),
                    normal,
                    [0.15 + 0.51 * cut, 0.05, 0.06 * cut],
                    SNOW,
                )
                .with_uv(p.x * 2.8, p.y * 2.8),
            );
            if u + 1 < rows
                && v + 1 < cols
                && heights[i]
                    .1
                    .max(heights[i + 1].1)
                    .max(heights[i + cols].1)
                    .max(heights[i + cols + 1].1)
                    > 0.012
            {
                let (a, b, c, d) = (
                    i as u32,
                    (i + 1) as u32,
                    (i + cols) as u32,
                    (i + cols + 1) as u32,
                );
                mesh.indices.extend([a, c, b, b, c, d]);
            }
        }
        mesh
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Particle {
    p: Vec3,
    velocity: Vec3,
    age: f32,
    radius: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct TruckReceipt {
    peak_undisturbed_depth_m: f32,
    peak_wheel_sink_m: f32,
    peak_residual_wheel_sink_m: f32,
    peak_tread_speed_mps: f32,
    deepest_section_speed_mps: f32,
    peak_slip_mps: f32,
    min_grip_in_drift: f32,
    slip_work_j: f32,
    covered_ticks: u32,
    final_station_m: f32,
    reached_exit_under_power: bool,
    excavated_m3: f32,
    deposited_rim_m3: f32,
    retained_berm_m3: f32,
    bow: BowReceipt,
}

pub(super) struct DeepTruck {
    pub(super) rig: K10,
    pub(super) field: Field,
    powder: Vec<Particle>,
    bow: BowWave,
    previous_bumper: [Vec3; 2],
    receipt: TruckReceipt,
    tick: u32,
}

impl DeepTruck {
    pub fn new() -> Result<Self, String> {
        let lane = Lane::new()?;
        let f = lane.forward;
        let mut rig = K10::spawn(lane.start, Vec3::new(f.x, 0.0, f.y));
        rig.fit_rear_locker();
        let field = Field::new(lane);
        let previous_bumper = rig.bumper_edge();
        Ok(Self {
            rig,
            field,
            powder: Vec::with_capacity(PARTICLE_CAP),
            bow: BowWave::default(),
            previous_bumper,
            receipt: TruckReceipt {
                min_grip_in_drift: 1.0,
                ..TruckReceipt::default()
            },
            tick: 0,
        })
    }

    pub(super) fn position(&self) -> Vec3 {
        self.rig.position()
    }

    pub(super) fn settle_on_dismount(&mut self) {
        self.bow.settle(&mut self.field, self.rig.bumper_edge());
        self.receipt.bow.remaining_wave_kg = self.field.bow_kg;
        self.powder.clear();
    }

    pub(super) fn scripted_step(&mut self) {
        self.step(self.scripted_input());
    }

    pub(super) fn scripted_input(&self) -> VehicleInput {
        let lane = self.field.lane;
        let car = self.rig.position();
        let local = lane.local(car.xz());
        let p = lane.point((local.x + 3.0).max(1.0), 0.0);
        let aim = (p - car.xz()).normalize_or(lane.forward);
        let now = self.rig.forward().xz().normalize_or(lane.forward);
        let angle = (aim.x * now.y - aim.y * now.x).atan2(now.dot(aim));
        VehicleInput {
            throttle: if local.x > EXIT_M + 0.5 { 0.0 } else { 0.88 },
            brake: if local.x > EXIT_M + 0.5 { 0.6 } else { 0.0 },
            steer: (2.5 * angle).clamp(-0.76, 0.76),
            handbrake: false,
        }
    }

    pub(super) fn step(&mut self, input: VehicleInput) {
        let speed = self.rig.speed_mps();
        let plow_drag = self.bow.drag_n(&self.field, speed);
        self.receipt.bow.peak_plow_drag_n = self.receipt.bow.peak_plow_drag_n.max(plow_drag);
        self.receipt.bow.plow_work_j += plow_drag * speed.max(0.0) * STEP_S;
        self.rig
            .step_with_powder(input, &|p| self.field.powder(p), plow_drag);
        let lane = self.field.lane;
        self.tick += 1;
        let position = self.rig.position().xz();
        let station = lane.local(position).x;
        let nominal = lane.depth(position);
        self.receipt.final_station_m = station;
        self.receipt.peak_undisturbed_depth_m = self.receipt.peak_undisturbed_depth_m.max(nominal);
        if nominal > 0.82 {
            self.receipt.covered_ticks += 1;
            self.receipt.deepest_section_speed_mps = self
                .receipt
                .deepest_section_speed_mps
                .max(self.rig.speed_mps());
        }
        if station >= EXIT_M {
            self.receipt.reached_exit_under_power = true;
        }
        let wheel_vel = self.rig.tread_speed_mps();
        for (i, hit) in self.rig.contacts().into_iter().enumerate() {
            let Some(hit) = hit.filter(|hit| hit.load_n > 180.0) else {
                continue;
            };
            let uncut = lane.depth(hit.position.xz());
            if self.field.powder(hit.position.xz()).depth_m < 0.019 {
                continue;
            }
            let uncut_surface = mud_k10::height(hit.position.xz()) + uncut;
            self.receipt.peak_wheel_sink_m = self
                .receipt
                .peak_wheel_sink_m
                .max(uncut_surface - hit.position.y);
            self.receipt.peak_residual_wheel_sink_m =
                self.receipt.peak_residual_wheel_sink_m.max(hit.sink_m);
            self.receipt.peak_slip_mps = self.receipt.peak_slip_mps.max(hit.slip_mps.abs());
            self.receipt.peak_tread_speed_mps =
                self.receipt.peak_tread_speed_mps.max(wheel_vel[i].abs());
            self.receipt.min_grip_in_drift = self.receipt.min_grip_in_drift.min(hit.mu);
            self.receipt.slip_work_j += hit.slip_work_j;
            if self.tick % 4 != 0 {
                continue;
            }
            let cut = self.field.carve(
                hit.position.xz(),
                0.21,
                (0.75 + 0.10 * hit.slip_mps.abs()).min(0.9),
                0.29,
            );
            self.launch(
                hit.position.xz(),
                if i % 2 == 0 { -1.0 } else { 1.0 },
                cut.min(0.085),
                hit.slip_mps.abs(),
            );
        }
        if self.tick % 4 == 0 {
            let forward = self.rig.forward().xz().normalize_or(lane.forward);
            let bumper = self.rig.bumper_edge();
            let discharged = self.bow.advance(
                &mut self.field,
                self.previous_bumper,
                bumper,
                forward,
                4.0 * STEP_S,
                &mut self.receipt.bow,
            );
            self.previous_bumper = bumper;
            for (i, kg) in discharged.into_iter().enumerate() {
                let side = if i == 0 { -1.0 } else { 1.0 };
                let p = bumper[i].xz() + forward.perp() * (side * 0.18) + forward * 0.16;
                self.launch(p, side, kg / POWDER_DENSITY, self.rig.speed_mps().abs());
            }
        }
        self.receipt.excavated_m3 = self.field.removed_m3;
        self.receipt.deposited_rim_m3 = self.field.rim_m3;
        self.powder.retain_mut(|flake| {
            flake.age += STEP_S;
            flake.velocity *= (1.0 - 0.95 * STEP_S).max(0.0);
            flake.velocity.y -= 9.81 * STEP_S;
            flake.p += flake.velocity * STEP_S;
            let floor = mud_k10::height(flake.p.xz()) + self.field.powder(flake.p.xz()).depth_m;
            flake.age < 0.85 && (flake.age < 0.11 || flake.p.y > floor + 0.01)
        });
    }

    fn audit_material(&mut self) {
        let area = f64::from(CELL * CELL);
        let field = &self.field;
        let columns = |depth: fn(&Cell) -> f32| {
            field
                .cells
                .iter()
                .map(|cell| f64::from(depth(cell)))
                .sum::<f64>()
                * area
        };
        let cut_kg = columns(|cell| cell.cut_m) * f64::from(POWDER_DENSITY);
        self.receipt.retained_berm_m3 = columns(|cell| cell.rim_m) as f32;
        let bow = &mut self.receipt.bow;
        bow.source_mass_delta_kg = cut_kg;
        bow.retained_berm_kg = columns(|cell| cell.rim_m) * f64::from(BERM_DENSITY);
        bow.compacted_ruts_kg = columns(|cell| cell.packed_m) * f64::from(PACKED_DENSITY);
        bow.mass_residual_kg = cut_kg
            - bow.retained_berm_kg
            - bow.compacted_ruts_kg
            - f64::from(bow.remaining_wave_kg);
    }

    fn launch(&mut self, p: Vec2, side: f32, yield_m3: f32, speed: f32) {
        if yield_m3 < 0.00014 {
            return;
        }
        let direction = self
            .rig
            .forward()
            .xz()
            .normalize_or(self.field.lane.forward);
        let across = direction.perp();
        let count = (yield_m3 * 420.0).ceil().clamp(1.0, 9.0) as usize;
        for index in 0..count.min(PARTICLE_CAP - self.powder.len()) {
            let seed = (self.tick.wrapping_mul(227))
                .wrapping_add(index as u32 * 743)
                .wrapping_add(p.x.to_bits().rotate_left(9) ^ p.y.to_bits());
            let a = hash(seed);
            let b = hash(seed.wrapping_add(533));
            let forward = (a - 0.38) * (0.8 + 0.25 * speed);
            let lateral = (0.76 + 0.74 * b + 0.26 * speed) * side;
            let v = direction * forward + across * lateral;
            let start = p + across * (0.11 * side) + direction * ((b - 0.5) * 0.46);
            let height = mud_k10::height(start) + self.field.powder(start).depth_m.max(0.26);
            self.powder.push(Particle {
                p: Vec3::new(start.x, height + a * 0.12, start.y),
                velocity: Vec3::new(v.x, 1.22 + 2.3 * a + 0.22 * speed, v.y),
                age: 0.0,
                radius: 0.018 + 0.097 * b.powi(3),
            });
        }
    }

    pub(super) fn mesh(&self, walker: Option<&DriveSession>) -> Mesh {
        let mut mesh = self.field.mesh(walker);
        for (i, p) in self.powder.iter().enumerate() {
            grain(&mut mesh, p, i as u32);
        }
        mesh
    }
}

/// An isolated native play session keeps the review drift out of normal saves.
pub(super) struct DeepPlay {
    truck: DeepTruck,
    session: DriveSession,
    walking: Walking,
    boots: boot_rig::BootRig,
    in_truck: bool,
    fixed_time: f32,
    mesh_age: f32,
    mesh_dirty: bool,
    snowman: super::snowman_play::SnowmanPlay,
    tools: super::snow_tools::SnowTools,
    character: Option<oxide_player::Andreas>,
    locomotion: Option<oxide_player::LocomotionPlayer>,
    third_person: bool,
    tool_effort: f32,
    /// Ambient material driver for the shared snow field. The normal shared
    /// mode uses the documented cold/dry baseline; tests and authoring can
    /// switch to `SnowEnvironment::warm_wet()` or a loaded profile.
    material_environment: shared_field::SnowEnvironment,
    last_material_advance: shared_field::SnowMaterialAdvance,
    /// Last fixed-step walker events, exposed to the native review take.
    /// This is transient telemetry, not part of the saved field.
    last_walk_events: WalkEvents,
}

#[derive(Clone, Copy)]
struct ParkedTruck {
    center: Vec2,
    forward: Vec2,
    right: Vec2,
}

impl ParkedTruck {
    fn new(truck: &DeepTruck) -> Self {
        let forward = truck
            .rig
            .forward()
            .xz()
            .normalize_or(truck.field.lane.forward);
        Self {
            center: truck.position().xz(),
            forward,
            right: Vec2::new(forward.y, -forward.x),
        }
    }

    fn point(self, along: f32, across: f32) -> Vec2 {
        self.center + self.forward * along + self.right * across
    }

    // The bumper lies 1.98 m forward of the CG. The back of the bed
    // extends past the rear axle; these bounds include a boot clearance.
    fn contains(self, point: Vec2) -> bool {
        let offset = point - self.center;
        (-3.02..=2.24).contains(&offset.dot(self.forward)) && offset.dot(self.right).abs() < 1.26
    }

    fn obscures(self, from: Vec2, to: Vec2) -> bool {
        (1..=16).any(|step| self.contains(from.lerp(to, step as f32 / 16.0)))
    }

    fn walk_input(self, at: Vec2, direction: Vec2) -> Vec2 {
        if !self.contains(at + direction * 0.28) {
            return direction;
        }
        let along = self.forward * direction.dot(self.forward);
        let across = self.right * direction.dot(self.right);
        [along, across]
            .into_iter()
            .filter(|&step| !self.contains(at + step * 0.28))
            .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
            .unwrap_or_default()
    }
}

pub(super) fn walking_session(world: &World, lane: Lane) -> Result<DriveSession, String> {
    let mut session = DriveSession::new(DriveSession::fresh_trail()?, None, None)?;
    session.season = Some(RainlineSeason::new(world, None)?);
    session.select_season(Season::Winter);
    if let Some(state) = session.season.as_mut() {
        state.author_deep_walk_fixture(lane);
    }
    Ok(session)
}

impl DeepPlay {
    pub fn new(graphics: &mut Graphics) -> Result<Self, String> {
        let state = Self::simulation(true)?;
        graphics.set_season(
            &SeasonAtlas::sample(|_| [0.09, 0.15, 0.01, 0.8]),
            Season::Winter,
        );
        graphics.set_mud_vehicle(Some(&Model::load()?));
        graphics.set_snow_impact(&state.truck.mesh(None));
        state.pose(graphics);
        Ok(state)
    }

    fn simulation(with_character: bool) -> Result<Self, String> {
        let truck = DeepTruck::new()?;
        // The live shared mode starts with only the truck's local snow grid.
        // The walking session still provides ordinary support outside that grid.
        let session = DriveSession::new(DriveSession::fresh_trail()?, None, None)?;
        let character = if with_character {
            oxide_player::Andreas::load()?
        } else {
            None
        };
        let locomotion = if character.is_some() {
            oxide_player::LocomotionPlayer::load()
        } else {
            None
        };
        if character.is_some() && locomotion.is_none() {
            eprintln!(
                "Rainline: Oxide locomotion clips unavailable; keeping the procedural Andreas fallback"
            );
        }
        let third_person = character.is_some();
        Ok(Self {
            truck,
            session,
            walking: Walking::default(),
            boots: boot_rig::BootRig::default(),
            in_truck: false,
            fixed_time: 0.0,
            mesh_age: 1.0,
            mesh_dirty: false,
            snowman: super::snowman_play::SnowmanPlay::default(),
            tools: super::snow_tools::SnowTools::default(),
            character,
            locomotion,
            third_person,
            tool_effort: 0.0,
            material_environment: shared_field::SnowEnvironment::cold_dry(),
            last_material_advance: shared_field::SnowMaterialAdvance::default(),
            last_walk_events: WalkEvents::default(),
        })
    }

    /// Test / authoring hook: switch the deterministic ambient material driver.
    pub(crate) fn set_material_environment(&mut self, environment: shared_field::SnowEnvironment) {
        self.material_environment = environment;
    }

    pub(crate) fn material_environment(&self) -> shared_field::SnowEnvironment {
        self.material_environment
    }

    pub(crate) fn last_material_advance(&self) -> shared_field::SnowMaterialAdvance {
        self.last_material_advance
    }

    pub(super) fn last_walk_events(&self) -> WalkEvents {
        self.last_walk_events
    }

    pub fn entry_view(&self) -> View {
        let lane = self.truck.field.lane;
        let p = lane.point(1.10, 0.80);
        let eye = Vec3::new(p.x, self.truck.field.support_at(p) + 1.68, p.y);
        View {
            eye,
            target: eye + Vec3::new(lane.forward.x, -0.27, lane.forward.y),
            fov: 60.0,
        }
    }

    pub fn toggle_truck(&mut self) -> View {
        self.in_truck = !self.in_truck;
        let lane = self.truck.field.lane;
        let position = self.truck.rig.position();
        if self.in_truck {
            self.snowman.release();
            lane.view(position)
        } else {
            self.truck.settle_on_dismount();
            self.mesh_dirty = true;
            self.walking = Walking::default();
            self.boots = boot_rig::BootRig::default();
            let p = ParkedTruck::new(&self.truck).point(0.10, 1.58);
            let eye = Vec3::new(p.x, self.truck.field.support_at(p) + 1.68, p.y);
            View {
                eye,
                target: eye + Vec3::new(lane.forward.x, -0.27, lane.forward.y),
                fov: 60.0,
            }
        }
    }

    pub fn in_truck(&self) -> bool {
        self.in_truck
    }

    pub fn snowman_action(&mut self, eye: Vec3, direction: Vec2) {
        if !self.in_truck {
            self.mesh_dirty |=
                self.snowman
                    .action_shared(eye.xz(), direction, &mut self.truck.field);
        }
    }

    pub fn stack_snowball(&mut self, eye: Vec3, heading: Vec2) -> bool {
        if !self.in_truck {
            let fed = self.snowman.feed_packed(
                eye.xz(),
                heading,
                self.tools.packed_kg(),
                &self.truck.field,
            );
            if fed > 0.0 {
                self.tools.consume_packed(fed);
                self.mesh_dirty = true;
            }
            let stacked = self.snowman.stack_shared(eye.xz(), &self.truck.field);
            self.mesh_dirty |= stacked;
            return stacked;
        }
        false
    }

    pub fn snowman_prompt(&self) -> &'static str {
        self.snowman.prompt()
    }

    pub fn tool_status(&self) -> String {
        self.tools.status()
    }

    pub fn snow_action(
        &mut self,
        action: super::snow_tools::SnowAction,
        eye: Vec3,
        look: Vec3,
    ) -> bool {
        let changed = !self.in_truck && self.tools.apply(action, eye, look, &mut self.truck.field);
        if changed {
            self.mesh_dirty = true;
            self.tool_effort = 1.0;
        }
        changed
    }

    pub fn toggle_camera(&mut self) {
        if !self.in_truck && self.character.is_some() {
            self.third_person = !self.third_person;
        }
    }

    pub fn render_camera(&self, first_person: View) -> View {
        if self.in_truck || !self.third_person || self.character.is_none() {
            return first_person;
        }
        let direction = (first_person.target - first_person.eye)
            .xz()
            .normalize_or(self.truck.field.lane.forward);
        self.character_view(first_person.eye, direction)
    }

    fn character_view(&self, eye: Vec3, direction: Vec2) -> View {
        let right = Vec2::new(direction.y, -direction.x);
        let truck = ParkedTruck::new(&self.truck);
        let at = eye.xz() - direction * 2.62 + right * 0.85;
        let target = eye.xz() + direction * 0.48;
        let at = if truck.obscures(target, at) {
            let away = (eye.xz() - truck.center).normalize_or(right);
            eye.xz() + away * 2.36 - direction * 0.72
        } else {
            at
        };
        let y = (eye.y + 0.44).max(self.truck.field.support_at(at) + 1.35);
        View {
            eye: Vec3::new(at.x, y, at.y),
            target: eye - Vec3::Y * 0.72 + Vec3::new(direction.x, 0.0, direction.y) * 0.56,
            fov: 51.0,
        }
    }

    fn pose(&self, graphics: &mut Graphics) {
        graphics.update_mud_pose(
            self.truck.rig.pose(),
            [0.0; 4],
            [0.0; 4],
            [[0.0; 4]; 4],
            0.0,
        );
    }

    fn tick(
        &mut self,
        eye: &mut Vec3,
        mut input: WalkInput,
        drive: VehicleInput,
    ) -> Result<Option<super::walk::SnowPlant>, String> {
        let revision = self.truck.field.geometry_revision();
        let mut walk_events = WalkEvents::default();
        let plant = if self.in_truck {
            let had_powder = !self.truck.powder.is_empty();
            self.truck.step(drive);
            if let Some(locomotion) = &mut self.locomotion {
                locomotion.advance(0.0, STEP_S);
            }
            self.mesh_dirty |= had_powder || !self.truck.powder.is_empty();
            None
        } else {
            let previous = eye.xz();
            input.direction = ParkedTruck::new(&self.truck).walk_input(previous, input.direction);
            let events = self.walking.shared_snow_tick(
                eye,
                input,
                &mut self.session,
                &mut self.truck.field,
            )?;
            walk_events = events;
            if let Some(locomotion) = &mut self.locomotion {
                locomotion.advance(events.speed_mps, STEP_S);
            }
            self.boots.update_shared(
                *eye,
                self.truck.field.lane.forward,
                events.snow_plant,
                &self.truck.field,
            );
            self.mesh_dirty |= self.snowman.step_shared(
                eye.xz(),
                input.direction,
                eye.xz().distance(previous),
                &mut self.truck.field,
            );
            events.snow_plant
        };
        self.tool_effort = (self.tool_effort - STEP_S * 2.2).max(0.0);
        // One fixed-step material tick for the shared field, after all
        // contacts/tools have written this tick. Time comes only from STEP_S,
        // never from a wall clock, so save/reload and replay remain exact.
        self.last_material_advance = self
            .truck
            .field
            .advance_material(STEP_S, &self.material_environment);
        self.mesh_dirty |= self.tools.step(&mut self.truck.field, STEP_S)
            || revision != self.truck.field.geometry_revision();
        self.last_walk_events = walk_events;
        Ok(plant)
    }

    pub(super) fn project(&mut self, graphics: &mut Graphics, force: bool) {
        if force || self.mesh_dirty && self.mesh_age >= 1.0 / 24.0 {
            self.mesh_age = 0.0;
            self.mesh_dirty = false;
            let mut mesh = self.truck.mesh(None);
            self.snowman.append_shared(&mut mesh, &self.truck.field);
            self.tools.append(&mut mesh);
            graphics.set_snow_impact(&mesh);
        }
        if force || self.in_truck {
            self.pose(graphics);
        }
        if self.in_truck {
            graphics.set_walk_body(&Mesh::default());
        } else if self.third_person
            && let Some(character) = &self.character
        {
            let animation = match (&mut self.locomotion, character.motion_rig()) {
                (Some(locomotion), Some(rig)) => locomotion.sample(rig),
                _ => None,
            };
            let mesh = character.mesh(
                self.boots.character_pose(),
                self.tool_effort,
                animation.as_ref(),
            );
            graphics.set_walk_body(&mesh);
        } else {
            graphics.set_walk_body(&self.boots.mesh());
        }
    }

    pub fn frame(
        &mut self,
        graphics: &mut Graphics,
        eye: &mut Vec3,
        input: WalkInput,
        drive: VehicleInput,
        dt: f32,
    ) -> Result<Option<View>, String> {
        self.fixed_time += dt;
        self.mesh_age += dt;
        while self.fixed_time >= STEP_S {
            self.fixed_time -= STEP_S;
            self.tick(eye, input, drive)?;
        }
        self.project(graphics, false);
        Ok(self
            .in_truck
            .then(|| self.truck.field.lane.view(self.truck.rig.position())))
    }
}

fn hash(mut seed: u32) -> f32 {
    seed ^= seed >> 16;
    seed = seed.wrapping_mul(0x7feb_352d);
    seed ^= seed >> 15;
    seed = seed.wrapping_mul(0x846c_a68b);
    seed ^= seed >> 16;
    (seed >> 8) as f32 / 16_777_216.0
}

fn grain(mesh: &mut Mesh, grain: &Particle, seed: u32) {
    const SEGMENTS: usize = 6;
    const RINGS: usize = 5;
    let start = mesh.vertices.len() as u32;
    for j in 0..RINGS {
        let phi = std::f32::consts::PI * (j as f32 + 0.001) / (RINGS - 1) as f32;
        for i in 0..SEGMENTS {
            let azimuth = std::f32::consts::TAU * i as f32 / SEGMENTS as f32 + grain.age * 7.0;
            let n = Vec3::new(
                phi.sin() * azimuth.cos(),
                phi.cos(),
                phi.sin() * azimuth.sin(),
            );
            let jagged = 0.85 + 0.36 * hash(seed + i as u32 * 29 + j as u32 * 109);
            mesh.vertices.push(
                Vertex::new(
                    grain.p + n * grain.radius * jagged,
                    n,
                    [0.14, 0.04, 0.014],
                    SNOW,
                )
                .with_uv(azimuth, phi),
            );
        }
    }
    for j in 0..RINGS - 1 {
        for i in 0..SEGMENTS {
            let a = start + (j * SEGMENTS + i) as u32;
            let b = start + (j * SEGMENTS + (i + 1) % SEGMENTS) as u32;
            let c = a + SEGMENTS as u32;
            let d = b + SEGMENTS as u32;
            mesh.indices.extend([a, b, c, b, d, c]);
        }
    }
}

#[derive(Default, Debug, Serialize)]
struct WalkReceipt {
    deepest_bank_m: f32,
    max_boot_penetration_m: f32,
    residual_cut_m: f32,
    deep_steps: u32,
    total_steps: u32,
    deepest_section_speed_mps: f32,
    final_station_m: f32,
}

impl WalkReceipt {
    fn record(
        &mut self,
        lane: Lane,
        eye: Vec3,
        session: &DriveSession,
        events: super::walk::WalkEvents,
    ) {
        self.final_station_m = lane.local(eye.xz()).x;
        self.total_steps += u32::from(events.steps);
        let depth = session
            .season
            .as_ref()
            .and_then(|pack| pack.sample(eye.xz()))
            .map_or(0.0, |sample| sample.snow_depth_m + sample.crust_depth_m);
        self.deepest_bank_m = self.deepest_bank_m.max(depth);
        if depth > 0.80 {
            self.deepest_section_speed_mps = self.deepest_section_speed_mps.max(events.speed_mps);
            self.deep_steps += u32::from(events.steps);
        }
        if let Some(mark) = events.step_at {
            let pack = session.seasonal_contact(
                mark,
                seasonal_play::SeasonalContactKind::Boot,
                events.speed_mps,
            );
            self.max_boot_penetration_m = self
                .max_boot_penetration_m
                .max(pack.map_or(0.0, |pack| pack.penetration_m));
            let imprinted = session
                .foot_trail()
                .sample(seasonal_play::SUPPORT_ID, mark.to_array());
            self.residual_cut_m = self.residual_cut_m.max(imprinted.depth_m);
        }
    }
}

fn walker_entry(lane: Lane) -> Vec3 {
    let start = lane.point(1.45, 0.33);
    Vec3::new(
        start.x,
        super::contact_trail::drive::base_height(start) + 1.68,
        start.y,
    )
}

fn winter_capture_renderer(world: &World) -> Result<Graphics, String> {
    let mut render = Graphics::offscreen(world, 960, 540)?;
    render.set_season(
        &SeasonAtlas::sample(|_| [0.09, 0.15, 0.01, 0.8]),
        Season::Winter,
    );
    Ok(render)
}

pub(super) fn capture_bow_wave(path: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(path)?;
    let world = World::build()?;
    let mut render = winter_capture_renderer(&world)?;
    bow_wave::capture_truck(path, &mut render)
}

pub(super) fn capture_boots(path: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(path)?;
    let lane = Lane::new()?;
    let world = World::build()?;
    let mut render = winter_capture_renderer(&world)?;
    boot_rig::capture_walk(path, &world, lane, &mut render)
}

pub(super) fn capture(path: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(path)?;
    let lane = Lane::new()?;
    let world = World::build()?;
    let mut render = winter_capture_renderer(&world)?;
    bow_wave::capture_truck(path, &mut render)?;
    boot_rig::capture_walk(path, &world, lane, &mut render)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walk::PLAYER_WEIGHT_N;

    #[test]
    fn parked_truck_keeps_dismount_and_walking_outside_the_body() {
        let truck = ParkedTruck {
            center: Vec2::ZERO,
            forward: Vec2::X,
            right: Vec2::Y,
        };
        let door = truck.point(0.10, 1.58);
        let inside = truck.point(0.10, 0.9);
        assert!(!truck.contains(door));
        assert!(truck.obscures(door, inside));
        let approach = truck.point(0.10, 1.38);
        assert_eq!(truck.walk_input(approach, -Vec2::Y), Vec2::ZERO);
        assert_eq!(truck.walk_input(approach, Vec2::NEG_X), Vec2::NEG_X);
        let behind = truck.point(-3.4, 1.58);
        assert!(!truck.obscures(door, behind));
        assert!(!truck.obscures(behind, truck.point(-3.4, 0.0)));
    }

    #[test]
    fn shared_snow_tracks_survive_dismount_dig_and_wall_placement() {
        let mut truck = DeepTruck::new().unwrap();
        let lane = truck.field.lane;
        let virgin = Field::new(lane);
        let initial_mass = truck.field.mass_kg();
        for _ in 0..2200 {
            truck.scripted_step();
            if truck.receipt.reached_exit_under_power {
                break;
            }
        }
        assert!(truck.receipt.reached_exit_under_power);
        assert!((truck.field.mass_kg() - initial_mass).abs() < 0.04);
        let rut = lane.point(4.5, 0.82);
        assert!(virgin.surface_at(rut) - truck.field.surface_at(rut) > 0.20);
        let world = World::build().unwrap();
        let mut session = walking_session(&world, lane).unwrap();
        let start = lane.point(3.6, 0.82);
        let mut eye = Vec3::new(start.x, truck.field.support_at(start) + 1.68, start.y);
        let mut walk = Walking::default();
        let mut planted = 0;
        for _ in 0..250 {
            let event = walk
                .shared_snow_tick(
                    &mut eye,
                    WalkInput {
                        direction: lane.forward,
                        ..WalkInput::default()
                    },
                    &mut session,
                    &mut truck.field,
                )
                .unwrap();
            planted += u32::from(event.snow_plant.is_some());
        }
        assert!(planted >= 2 && lane.local(eye.xz()).x > 5.0);
        assert!((truck.field.mass_kg() - initial_mass).abs() < 0.04);
        let berm = (22..=58)
            .flat_map(|x| (13..=25).map(move |z| lane.point(x as f32 * 0.10, z as f32 * 0.10)))
            .max_by(|&a, &b| truck.field.berm_at(a).total_cmp(&truck.field.berm_at(b)))
            .unwrap();
        let berm_before = truck.field.berm_kg();
        let field_before = truck.field.mass_kg();
        let scoop = truck.field.dig_snow(berm, 0.42, 20.0);
        assert!(scoop > 12.0 && truck.field.berm_kg() + 8.0 < berm_before);
        assert!((truck.field.mass_kg() + scoop - field_before).abs() < 1.0e-6);
        let build = lane.point(8.5, -1.7);
        let support_before = truck.field.support_at(build);
        assert_eq!(truck.field.deposit_snow(build, 0.17, scoop, 300.0), scoop);
        let rise_m = truck.field.support_at(build) - support_before;
        assert!(rise_m > 0.25);
        assert!((truck.field.mass_kg() - field_before).abs() < 1.0e-6);
        let approach = build - lane.forward * 0.50;
        let mut eye = Vec3::new(
            approach.x,
            truck.field.support_at(approach) + 1.68,
            approach.y,
        );
        let mut walk = Walking::default();
        for _ in 0..180 {
            walk.shared_snow_tick(
                &mut eye,
                WalkInput {
                    direction: lane.forward,
                    ..WalkInput::default()
                },
                &mut session,
                &mut truck.field,
            )
            .unwrap();
        }
        let stop_before_wall = (build - eye.xz()).dot(lane.forward);
        eprintln!(
            "Conserved placement {scoop:.3} kg raised support by {rise_m:.3} m and stopped the walker {stop_before_wall:.3} m before its center"
        );
        assert!(stop_before_wall > 0.12);
        for station in road::route().unwrap() {
            assert!(!truck.field.contains(station.xz()));
        }
    }

    #[test]
    fn deep_powder_k10_uses_traction_and_displaces_a_meter_drift() {
        let mut truck = DeepTruck::new().unwrap();
        for _ in 0..2200 {
            truck.scripted_step();
            if truck.receipt.reached_exit_under_power {
                break;
            }
        }
        truck.audit_material();
        eprintln!("{:?}", truck.receipt);
        assert!(truck.receipt.peak_undisturbed_depth_m > 0.94);
        assert!(truck.receipt.peak_wheel_sink_m >= 0.42);
        assert!(truck.receipt.peak_residual_wheel_sink_m > 0.18);
        assert!(truck.receipt.covered_ticks > 80 && truck.receipt.slip_work_j > 300.0);
        assert!(truck.receipt.reached_exit_under_power);
        assert!(truck.receipt.deposited_rim_m3 > 0.0);
        assert!(truck.receipt.deposited_rim_m3 <= truck.receipt.excavated_m3);
        assert!(truck.receipt.bow.peak_wave_relief_m > 0.08);
        assert!(truck.receipt.bow.peak_plow_drag_n > 45.0);
        assert!(truck.receipt.bow.plow_work_j > 100.0);
        assert!(truck.receipt.bow.released_left_kg > 90.0);
        assert!(truck.receipt.bow.released_right_kg > 90.0);
        assert!(truck.receipt.bow.mass_residual_kg.abs() < 0.02);
        truck.mesh(None).validate().unwrap();
    }

    #[test]
    fn deep_powder_walk_uses_boot_support_and_keeps_deep_prints() {
        let lane = Lane::new().unwrap();
        let world = World::build().unwrap();
        let mut session = walking_session(&world, lane).unwrap();
        let mut eye = walker_entry(lane);
        let mut walk = Walking::default();
        let mut receipt = WalkReceipt::default();
        for _ in 0..1550 {
            let events = walk
                .player_tick(
                    &mut eye,
                    WalkInput {
                        direction: lane.forward,
                        ..WalkInput::default()
                    },
                    &mut session,
                )
                .unwrap();
            receipt.record(lane, eye, &session, events);
            if receipt.final_station_m > EXIT_M + 0.30 {
                break;
            }
        }
        eprintln!("{receipt:?}");
        assert!(receipt.deepest_bank_m >= 0.83);
        assert!(receipt.deep_steps >= 2 && receipt.max_boot_penetration_m >= 0.40);
        assert!(receipt.total_steps >= 7);
        assert!(receipt.residual_cut_m >= 0.24);
        assert!(receipt.deepest_section_speed_mps <= 1.7);
        assert!(receipt.final_station_m >= EXIT_M);
    }

    #[test]
    fn shared_walker_is_measurably_slower_in_deep_loose_than_shallow_or_packed_snow() {
        let lane = Lane::new().unwrap();
        let world = World::build().unwrap();
        let mut session = walking_session(&world, lane).unwrap();

        let mut shallow = Field::new(lane);
        let shallow_start = lane.point(1.8, 0.0);
        let mut eye = Vec3::new(
            shallow_start.x,
            shallow.support_at(shallow_start) + 1.68,
            shallow_start.y,
        );
        let mut walker = Walking::default();
        let mut shallow_speed = 0.0f32;
        for _ in 0..24 {
            let events = walker
                .shared_snow_tick(
                    &mut eye,
                    WalkInput {
                        direction: lane.forward,
                        ..WalkInput::default()
                    },
                    &mut session,
                    &mut shallow,
                )
                .unwrap();
            shallow_speed = shallow_speed.max(events.speed_mps);
        }

        let mut deep = Field::new(lane);
        let deep_start = lane.point(3.6, 0.0);
        let mut eye = Vec3::new(
            deep_start.x,
            deep.support_at(deep_start) + 1.68,
            deep_start.y,
        );
        let mut walker = Walking::default();
        let mut deep_speed = 0.0f32;
        let mut deep_cut = 0.0f64;
        for _ in 0..24 {
            let events = walker
                .shared_snow_tick(
                    &mut eye,
                    WalkInput {
                        direction: lane.forward,
                        ..WalkInput::default()
                    },
                    &mut session,
                    &mut deep,
                )
                .unwrap();
            deep_speed = deep_speed.max(events.speed_mps);
            deep_cut += events.body_sweep.map_or(0.0, |sweep| sweep.removed_kg);
        }

        let mut packed = Field::new(lane);
        for step in 0..12 {
            for _ in 0..12 {
                assert!(packed.pack_boot(
                    lane.point(3.6 + step as f32 * 0.085, 0.0),
                    lane.forward,
                    PLAYER_WEIGHT_N * 0.95,
                    0.07
                ));
            }
        }
        let mut eye = Vec3::new(
            deep_start.x,
            packed.support_at(deep_start) + 1.68,
            deep_start.y,
        );
        let mut walker = Walking::default();
        let mut packed_speed = 0.0f32;
        for _ in 0..24 {
            let events = walker
                .shared_snow_tick(
                    &mut eye,
                    WalkInput {
                        direction: lane.forward,
                        ..WalkInput::default()
                    },
                    &mut session,
                    &mut packed,
                )
                .unwrap();
            packed_speed = packed_speed.max(events.speed_mps);
        }

        eprintln!(
            "shared walker speed: shallow {shallow_speed:.3}, deep-loose {deep_speed:.3}, packed {packed_speed:.3}; deep cut {deep_cut:.2} kg"
        );
        assert!(deep_cut > 0.5, "the deep walker must have swept a trough");
        assert!(
            deep_speed + 0.35 < shallow_speed,
            "deep loose snow must slow more than shallow snow"
        );
        assert!(
            deep_speed + 0.25 < packed_speed,
            "deep loose snow must slow more than packed snow"
        );
    }

    fn test_lane() -> Lane {
        Lane {
            start: Vec3::ZERO,
            forward: Vec2::X,
        }
    }

    #[test]
    fn carve_rejects_non_finite_and_non_positive_inputs() {
        let mut field = Field::new(test_lane());
        let center = field.lane.point(4.0, 0.0);
        let bad_cases = [
            (Vec2::new(f32::NAN, center.y), 0.21, 0.8, 0.29),
            (Vec2::new(center.x, f32::NAN), 0.21, 0.8, 0.29),
            (Vec2::new(f32::INFINITY, center.y), 0.21, 0.8, 0.29),
            (Vec2::new(center.x, f32::NEG_INFINITY), 0.21, 0.8, 0.29),
            (center, f32::NAN, 0.8, 0.29),
            (center, f32::INFINITY, 0.8, 0.29),
            (center, f32::NEG_INFINITY, 0.8, 0.29),
            (center, 0.0, 0.8, 0.29),
            (center, -0.5, 0.8, 0.29),
            (center, f32::from_bits(1), 0.8, 0.29),
            (center, 0.21, f32::NAN, 0.29),
            (center, 0.21, f32::INFINITY, 0.29),
            (center, 0.21, f32::NEG_INFINITY, 0.29),
            (center, 0.21, 0.0, 0.29),
            (center, 0.21, -0.5, 0.29),
            (center, 0.21, 0.8, f32::NAN),
            (center, 0.21, 0.8, f32::INFINITY),
            (center, 0.21, 0.8, f32::NEG_INFINITY),
        ];
        for (p, half_width, depth, deposited) in bad_cases {
            let cut = field.carve(p, half_width, depth, deposited);
            assert_eq!(
                cut, 0.0,
                "expected 0.0 for p={p:?} hw={half_width} d={depth} dep={deposited}"
            );
        }
        assert_eq!(field.revision, 0);
        assert_eq!(field.removed_m3, 0.0);
        assert_eq!(field.rim_m3, 0.0);
        for cell in &field.cells {
            assert!(cell.cut_m == 0.0 && cell.rim_m == 0.0 && cell.packed_m == 0.0);
        }
    }

    #[test]
    fn carve_extreme_coordinates_and_huge_half_width_never_overflow() {
        let mut field = Field::new(test_lane());
        let oob_points = [
            Vec2::new(1.0e20, 0.0),
            Vec2::new(-1.0e20, 0.0),
            Vec2::new(0.0, 1.0e20),
            Vec2::new(0.0, -1.0e20),
            Vec2::new(i32::MAX as f32 * CELL, 0.0),
            Vec2::new(i32::MIN as f32 * CELL, 0.0),
        ];
        for p in oob_points {
            assert_eq!(field.carve(p, 0.21, 0.8, 0.29), 0.0);
        }
        assert_eq!(field.carve(Vec2::new(1.0e20, 0.0), 1.0e20, 0.8, 0.29), 0.0);
        assert_eq!(field.revision, 0);
        assert_eq!(field.removed_m3, 0.0);

        let center = field.lane.point(4.0, 0.0);
        let cut = field.carve(center, 1.0e20, 0.8, 0.29);
        assert!(cut.is_finite() && cut >= 0.0);
        assert!(field.removed_m3.is_finite() && field.rim_m3.is_finite());
        for cell in &field.cells {
            assert!(
                cell.cut_m.is_finite()
                    && cell.rim_m.is_finite()
                    && cell.packed_m.is_finite()
                    && cell.placed_m.is_finite()
            );
        }
    }

    #[test]
    fn carve_normal_parity_and_mass_conservation() {
        let mut field = Field::new(test_lane());
        let center = field.lane.point(4.0, 0.0);
        let removed = field.carve(center, 0.21, 0.8, 0.29);
        assert!(removed > 0.0 && removed.is_finite());
        assert_eq!(field.revision, 1);
        assert!((field.removed_m3 - removed).abs() < 1.0e-6);
        assert!(field.rim_m3 > 0.0 && field.rim_m3 < field.removed_m3);

        let area = f64::from(CELL * CELL);
        let cut_kg = field
            .cells
            .iter()
            .map(|c| f64::from(c.cut_m))
            .sum::<f64>()
            * area
            * f64::from(POWDER_DENSITY);
        let packed_kg = field
            .cells
            .iter()
            .map(|c| f64::from(c.packed_m))
            .sum::<f64>()
            * area
            * f64::from(PACKED_DENSITY);
        let rim_kg = field
            .cells
            .iter()
            .map(|c| f64::from(c.rim_m))
            .sum::<f64>()
            * area
            * f64::from(BERM_DENSITY);
        assert!((cut_kg - (packed_kg + rim_kg)).abs() < 1.0e-4);
    }

    #[test]
    fn cell_and_surface_height_reject_non_finite_and_extreme_coords() {
        let mut field = Field::new(test_lane());
        field.cells[0].cut_m = 0.5;
        field.cells[0].rim_m = 0.2;
        field.cells[0].packed_m = 0.1;

        for p in [
            Vec2::new(f32::NAN, 0.0),
            Vec2::new(0.0, f32::NAN),
            Vec2::new(f32::INFINITY, 0.0),
            Vec2::new(f32::NEG_INFINITY, 0.0),
            Vec2::new(1.0e20, 0.0),
            Vec2::new(-1.0e20, 0.0),
        ] {
            let c = field.cell(p);
            assert_eq!(c.cut_m, 0.0, "expected default cell for {p:?}");
            assert_eq!(c.rim_m, 0.0, "expected default cell for {p:?}");
            assert_eq!(c.packed_m, 0.0, "expected default cell for {p:?}");
        }

        for q in [
            Vec2::new(f32::NAN, 0.0),
            Vec2::new(0.0, f32::NAN),
            Vec2::new(f32::INFINITY, 0.0),
            Vec2::new(f32::NEG_INFINITY, 0.0),
        ] {
            assert_eq!(field.surface_height(q, None), (0.0, 0.0, 0.0));
        }
    }
}
