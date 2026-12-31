// SPDX-License-Identifier: MPL-2.0
//! Bounded voxel connectivity and rigid motion for the Rainline snow ledge.

use crate::rainline::{Mesh, snow_ledge_mesh};
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt::Write;

const PITCH: f32 = 0.045;
const MIN_X: i32 = -16;
const MAX_X: i32 = 16;
const MAX_Y: i32 = 6;
const MIN_Z: i32 = -10;
const MAX_Z: i32 = 10;
const WIDTH: usize = (MAX_X - MIN_X + 1) as usize;
const DEPTH: usize = (MAX_Z - MIN_Z + 1) as usize;
const GRID_COUNT: usize = WIDTH * (MAX_Y + 1) as usize * DEPTH;
const NEIGHBORS: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];
const MAX_PARTS: usize = 20;
const SLAB_VOXELS: usize = 14;
const DT: f32 = 1.0 / 120.0;
const VOXEL_MASS_KG: f64 = 0.045_f64 * 0.045 * 0.045 * 330.0;
const DAMAGE_TO_FRACTURE: f32 = 0.21;
const WORDS: usize = 13;
const BODY_ROW: usize = 8 * WORDS;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum FractureMode {
    Compression,
    Rake,
    EdgePeel,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BreakPattern {
    mode: FractureMode,
    heading: [f32; 2],
    work_share: f32,
}

impl BreakPattern {
    fn valid(self) -> bool {
        let heading = Vec2::from_array(self.heading);
        (0.998..=1.002).contains(&heading.length_squared())
            && (0.0..=1.0).contains(&self.work_share)
    }
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LedgeSave {
    origin: [f32; 3],
    along: [f32; 2],
    tick: u32,
    damage: f32,
    fracture_tick: Option<u32>,
    fracture_point: Option<[f32; 2]>,
    poses: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    weathered: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    shear_damage: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pattern: Option<BreakPattern>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct LedgeReceipt {
    pub initial_voxels: usize,
    pub attached_voxels: usize,
    pub detached_voxels: usize,
    pub slabs: usize,
    pub crumbs: usize,
    pub active: usize,
    pub settled: usize,
    pub peak_active: usize,
    pub first_fracture_tick: Option<u32>,
    pub mode: Option<FractureMode>,
    pub trigger_offset_m: Option<[f32; 2]>,
    pub initial_mass_kg: f64,
    pub attached_mass_kg: f64,
    pub active_mass_kg: f64,
    pub settled_mass_kg: f64,
    pub residual_kg: f64,
    pub topology_rebuilds: u64,
}

#[derive(Clone, Copy, Debug)]
struct Pose {
    position: Vec3,
    velocity: Vec3,
    rotation: Quat,
    spin: Vec2,
    quiet_ticks: u16,
    sleeping: bool,
}

impl Pose {
    fn pack(self, out: &mut String) {
        let fields = self
            .position
            .to_array()
            .into_iter()
            .chain(self.velocity.to_array())
            .chain(self.rotation.to_array())
            .chain(self.spin.to_array());
        for value in fields {
            write!(out, "{:08x}", value.to_bits()).expect("formatting a String cannot fail");
        }
        let flags = u32::from(self.quiet_ticks) | (u32::from(self.sleeping) << 16);
        write!(out, "{flags:08x}").expect("formatting a String cannot fail");
    }

    fn unpack(row: &str, rest: Vec3) -> Option<Self> {
        let mut raw = [0; WORDS];
        for (word, field) in raw.iter_mut().enumerate() {
            *field = u32::from_str_radix(&row[word * 8..(word + 1) * 8], 16).ok()?;
        }
        let numbers = raw.map(f32::from_bits);
        let [x, y, z, vx, vy, vz, qx, qy, qz, qw, sx, sz, _] = numbers;
        let position = Vec3::new(x, y, z);
        let velocity = Vec3::new(vx, vy, vz);
        let rotation = Quat::from_xyzw(qx, qy, qz, qw);
        let spin = Vec2::new(sx, sz);
        let flags = raw[WORDS - 1];
        if !position.is_finite()
            || !velocity.is_finite()
            || !spin.is_finite()
            || !rotation.is_finite()
            || !(0.998..=1.002).contains(&rotation.length_squared())
            || position.xz().length() > 1.71
            || (position.y - rest.y).abs() > 4.0
            || velocity.length() > 12.0
            || spin.length() > 15.0
            || flags & !0x1ffff != 0
        {
            return None;
        }
        Some(Self {
            position,
            velocity,
            rotation,
            spin,
            quiet_ticks: flags as u16,
            sleeping: flags & 0x10000 != 0,
        })
    }
}

#[derive(Debug)]
struct RigidPart {
    cells: usize,
    rest: Vec3,
    half_extent: Vec3,
    pose: Pose,
    mesh: Mesh,
}

impl RigidPart {
    fn new(
        cells: &[[i32; 3]],
        hit: Vec2,
        direction: Vec2,
        id: usize,
        pattern: Option<BreakPattern>,
    ) -> Self {
        let local = |cell: &[i32; 3]| Vec3::from_array(cell.map(|value| value as f32)) * PITCH;
        let (low, high) = cells.iter().map(local).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(low, high), point| (low.min(point), high.max(point)),
        );
        let rest = (low + high) * 0.5;
        let half_extent = (high - low) * 0.5 + PITCH * 0.52;
        let noise = grano(id as i32, cells.len() as i32);
        let offset = if pattern.is_some() {
            (rest.xz() - hit).dot(direction.perp())
        } else {
            rest.z - hit.y
        };
        let cross = if offset.abs() < 0.001 { noise } else { offset }.signum();
        let side = Vec2::new(direction.y, -direction.x) * -cross;
        let tiny = cells.len() < SLAB_VOXELS;
        let kick = if tiny { 1.0 } else { 0.55 };
        let (forward, spread, lift, tumble) = match pattern.map(|p| p.mode) {
            Some(FractureMode::Compression) => (0.28, 0.52, 0.56, 0.72),
            Some(FractureMode::Rake) => (1.02, 0.57, 0.76, 1.30),
            Some(FractureMode::EdgePeel) => (0.56, 1.01, 1.06, 1.12),
            None => (0.42, 0.89, 1.0, 1.0),
        };
        let launch = (direction * (forward + noise * 0.14) + side * (spread + noise * 0.13)) * kick;
        let pose = Pose {
            position: rest + Vec3::new(side.x, 0.2, side.y) * PITCH * 0.32,
            velocity: Vec3::new(
                launch.x,
                lift * if tiny {
                    0.8 + noise * 0.30
                } else {
                    0.40 + noise * 0.20
                },
                launch.y,
            ),
            rotation: Quat::IDENTITY,
            spin: Vec2::new(cross * (1.1 + kick), noise * (0.7 + kick)) * tumble,
            quiet_ticks: 0,
            sleeping: false,
        };
        let mesh = snow_ledge_mesh::surface(cells, PITCH, if tiny { 0.27 } else { 0.12 });
        Self {
            cells: cells.len(),
            rest,
            half_extent,
            pose,
            mesh,
        }
    }
}

#[derive(Debug)]
pub(super) struct SnowLedge {
    origin: Vec3,
    along: Vec2,
    all: Vec<[i32; 3]>,
    attached: Vec<[i32; 3]>,
    columns: [f32; WIDTH * DEPTH],
    intact_mesh: Mesh,
    parts: Vec<RigidPart>,
    damage: f32,
    shear_damage: f32,
    tick: u32,
    fracture_tick: Option<u32>,
    fracture_point: Option<Vec2>,
    pattern: Option<BreakPattern>,
    revision: u64,
    topology_rebuilds: u64,
    weathered: bool,
}

impl SnowLedge {
    pub(super) fn new(origin: Vec3, along: Vec2) -> Self {
        Self::profile(origin, along, true)
    }

    fn profile(origin: Vec3, along: Vec2, weathered: bool) -> Self {
        let all = if weathered {
            weathered_cells()
        } else {
            ledge_cells()
        };
        let mesh = snow_ledge_mesh::surface(&all, PITCH, 0.035);
        Self {
            origin,
            along: along.normalize_or(Vec2::X),
            columns: columns(&all),
            attached: all.clone(),
            all,
            intact_mesh: mesh,
            parts: Vec::new(),
            damage: 0.0,
            shear_damage: 0.0,
            tick: 0,
            fracture_tick: None,
            fracture_point: None,
            pattern: None,
            revision: 1,
            topology_rebuilds: 1,
            weathered,
        }
    }

    pub(super) fn clears_road(&self, clear: impl Fn(Vec2, f32) -> bool) -> bool {
        clear(self.origin.xz(), 2.20)
    }

    pub(super) fn source_frame(&self) -> (Vec3, Vec2) {
        (self.origin, self.along)
    }

    fn side(&self) -> Vec2 {
        self.along.perp()
    }

    fn local_xz(&self, world: Vec2) -> Vec2 {
        let offset = world - self.origin.xz();
        Vec2::new(offset.dot(self.along), offset.dot(self.side()))
    }

    pub(super) fn height_at(&self, point: Vec2) -> Option<f32> {
        let p = self.local_xz(point);
        if p.length_squared() > 2.20f32.powi(2) {
            return None;
        }
        let mut y = 0.0_f32;
        let grid = p / PITCH;
        let cell = grid.floor();
        let fraction = grid - cell;
        for dz in 0..=1 {
            for dx in 0..=1 {
                let weight = if dx == 0 {
                    1.0 - fraction.x
                } else {
                    fraction.x
                } * if dz == 0 {
                    1.0 - fraction.y
                } else {
                    fraction.y
                };
                let x = cell.x as i32 + dx;
                let z = cell.y as i32 + dz;
                if (MIN_X..=MAX_X).contains(&x) && (MIN_Z..=MAX_Z).contains(&z) {
                    y += self.columns[(z - MIN_Z) as usize * WIDTH + (x - MIN_X) as usize] * weight;
                }
            }
        }
        // Loose fines remain in the settled render and mass inventory. The tire
        // rides on the compressed footprint of slabs instead of their raised corners.
        let base = y;
        for part in self
            .parts
            .iter()
            .filter(|part| part.pose.sleeping && part.cells >= SLAB_VOXELS)
        {
            let delta = (p - part.pose.position.xz()).abs();
            if delta.cmple(part.half_extent.xz()).all() {
                let fade =
                    ((part.half_extent.xz() - delta).min_element() / (PITCH * 1.5)).clamp(0.0, 1.0);
                let compressed = part.pose.position.y + part.half_extent.y * 0.22 - PITCH * 0.8;
                y = y.max(base + (compressed - base).clamp(0.0, PITCH * 0.6) * fade);
            }
        }
        (y > 0.003).then_some(self.origin.y + y)
    }

    pub(super) fn contact(&mut self, point: Vec3, direction: Vec2, load_n: f32, slip_work_j: f32) {
        if self.fracture_tick.is_some()
            || load_n < 420.0
            || !point.is_finite()
            || !load_n.is_finite()
            || !slip_work_j.is_finite()
        {
            return;
        }
        let local = self.local_xz(point.xz());
        if local.x.abs() > 0.71
            || local.y.abs() > 0.42
            || point.y < self.origin.y - 0.10
            || self
                .height_at(point.xz())
                .is_none_or(|top| point.y > top + 0.07)
        {
            return;
        }
        let compression = ((load_n - 420.0) / 1400.0).clamp(0.0, 1.5) * DT * 2.7;
        let shear = (slip_work_j.max(0.0) * 0.008).min(0.07);
        self.damage += compression + shear;
        self.shear_damage += shear;
        if self.damage >= DAMAGE_TO_FRACTURE {
            let heading = Vec2::new(direction.dot(self.along), direction.dot(self.side()))
                .normalize_or(Vec2::X);
            let work_share = (self.shear_damage / self.damage).clamp(0.0, 1.0);
            let mode = if local.y.abs() >= 0.24 || local.x.abs() >= 0.54 {
                FractureMode::EdgePeel
            } else if work_share >= 0.59 {
                FractureMode::Rake
            } else {
                FractureMode::Compression
            };
            let hit = local.clamp(Vec2::new(-0.65, -0.37), Vec2::new(0.65, 0.37));
            let pattern = BreakPattern {
                mode,
                heading: heading.to_array(),
                work_share,
            };
            if !self.fracture(hit, Some(pattern)) {
                // A graze against a one-cell crust can transfer load to the
                // bed without opening a crack. Let a later hit try again.
                self.damage = DAMAGE_TO_FRACTURE * 0.9;
                self.shear_damage = self.damage * work_share;
                return;
            }
            self.pattern = Some(pattern);
            self.fracture_point = Some(hit);
            self.fracture_tick = Some(self.tick);
        }
    }

    fn fracture(&mut self, hit: Vec2, pattern: Option<BreakPattern>) -> bool {
        let direction = pattern.map_or(Vec2::X, |load| Vec2::from_array(load.heading));
        let (attached, components) = connected_fragments(&self.all, hit, self.weathered, pattern);
        if components.is_empty() {
            return false;
        }
        self.columns = columns(&attached);
        self.intact_mesh = snow_ledge_mesh::surface(&attached, PITCH, 0.09);
        self.attached = attached;
        self.parts = components
            .iter()
            .enumerate()
            .map(|(id, cells)| RigidPart::new(cells, hit, direction, id, pattern))
            .collect();
        self.topology_rebuilds += 1;
        self.revision += 1;
        true
    }

    pub(super) fn step(&mut self, ground: impl Fn(Vec2) -> f32) {
        self.tick = self.tick.saturating_add(1);
        let along = self.along;
        let side = self.side();
        let origin = self.origin;
        let mut moving = false;
        for part in self.parts.iter_mut().filter(|part| !part.pose.sleeping) {
            moving = true;
            let pose = &mut part.pose;
            pose.velocity.y -= 9.81 * DT;
            pose.position += pose.velocity * DT;
            let xz = pose.position.xz();
            let travel = (2.18 - part.half_extent.length()).min(1.65);
            if xz.length_squared() > travel * travel {
                let stop = xz.normalize() * travel;
                pose.position.x = stop.x;
                pose.position.z = stop.y;
                pose.velocity.x *= 0.22;
                pose.velocity.z *= 0.22;
            }
            pose.rotation = (Quat::from_euler(
                bevy_math::EulerRot::XYZ,
                pose.spin.x * DT,
                0.0,
                pose.spin.y * DT,
            ) * pose.rotation)
                .normalize();
            let mut support = f32::NEG_INFINITY;
            let mut grade = Vec2::ZERO;
            for x in [-part.half_extent.x, part.half_extent.x] {
                for z in [-part.half_extent.z, part.half_extent.z] {
                    for y in [-part.half_extent.y, part.half_extent.y] {
                        let offset = pose.rotation * Vec3::new(x, y, z);
                        let p = pose.position + offset;
                        let world_xz = origin.xz() + along * p.x + side * p.z;
                        let terrain = ground(world_xz) - origin.y;
                        support = support.max(terrain - offset.y);
                        grade += Vec2::new(x.signum(), z.signum()) * terrain;
                    }
                }
            }
            if pose.position.y <= support {
                pose.position.y = support;
                if pose.velocity.y < 0.0 {
                    pose.velocity.y = (-pose.velocity.y * 0.19 - 0.08).max(0.0);
                }
                let incline = (grade / (part.half_extent.xz() * 8.0)).clamp_length_max(0.36);
                let planar = pose.velocity.xz() - incline * (9.81 * DT);
                let speed = planar.length();
                let friction = if part.cells >= SLAB_VOXELS {
                    0.46
                } else {
                    0.64
                };
                let sliding = planar.normalize_or_zero() * (speed - friction * 9.81 * DT).max(0.0);
                pose.velocity.x = sliding.x;
                pose.velocity.z = sliding.y;
                pose.spin *= if part.cells >= SLAB_VOXELS {
                    0.86
                } else {
                    0.80
                };
                if pose.velocity.length_squared() < 0.025f32.powi(2)
                    && pose.spin.length_squared() < 0.08f32.powi(2)
                {
                    pose.quiet_ticks = pose.quiet_ticks.saturating_add(1);
                    if pose.quiet_ticks >= 8 {
                        pose.velocity = Vec3::ZERO;
                        pose.spin = Vec2::ZERO;
                        pose.sleeping = true;
                    }
                } else {
                    pose.quiet_ticks = 0;
                }
            }
        }
        self.revision += u64::from(moving);
    }

    pub(super) fn mesh(&self) -> Mesh {
        let along = self.along;
        let side = self.side();
        let orient = |p: Vec3| {
            Vec3::new(
                along.x * p.x + side.x * p.z,
                p.y,
                along.y * p.x + side.y * p.z,
            )
        };
        let mut mesh = Mesh::default();
        let mut append = |source: &Mesh, rest: Vec3, position: Vec3, rotation: Quat| {
            let base = mesh.vertices.len() as u32;
            mesh.vertices
                .extend(source.vertices.iter().copied().map(|mut vertex| {
                    let local = Vec3::from_array(vertex.position);
                    vertex.position =
                        (self.origin + orient(position + rotation * (local - rest))).to_array();
                    vertex.normal = orient(rotation * Vec3::from_array(vertex.normal)).to_array();
                    vertex
                }));
            // A Vec2 perpendicular rotates counterclockwise in the horizontal
            // chart. This basis retains the handedness of the source mesh.
            mesh.indices
                .extend(source.indices.iter().map(|index| base + index));
        };
        append(&self.intact_mesh, Vec3::ZERO, Vec3::ZERO, Quat::IDENTITY);
        for part in &self.parts {
            append(
                &part.mesh,
                part.rest,
                part.pose.position,
                part.pose.rotation,
            );
        }
        mesh
    }

    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn topology_revision(&self) -> u64 {
        self.topology_rebuilds
    }

    pub(super) fn checkpoint(&self) -> LedgeSave {
        let mut poses = String::with_capacity(self.parts.len() * BODY_ROW);
        for part in &self.parts {
            part.pose.pack(&mut poses);
        }
        LedgeSave {
            origin: self.origin.to_array(),
            along: self.along.to_array(),
            tick: self.tick,
            damage: self.damage,
            fracture_tick: self.fracture_tick,
            fracture_point: self.fracture_point.map(|point| point.to_array()),
            poses,
            weathered: self.weathered,
            shear_damage: self.shear_damage,
            pattern: self.pattern,
        }
    }

    pub(super) fn restore(save: LedgeSave) -> Result<Self, String> {
        let invalid = || "invalid Rainline snow ledge checkpoint".to_owned();
        let origin = Vec3::from_array(save.origin);
        let along = Vec2::from_array(save.along);
        if !origin.is_finite()
            || !along.is_finite()
            || !(0.998..=1.002).contains(&along.length_squared())
            || !(0.0..=0.35).contains(&save.damage)
            || !(0.0..=save.damage + f32::EPSILON * 8.0).contains(&save.shear_damage)
            || save.pattern.is_some_and(|pattern| !pattern.valid())
            || save.fracture_tick.is_some_and(|tick| tick > save.tick)
            || !save.poses.is_ascii()
            || save.poses.len() > BODY_ROW * MAX_PARTS
        {
            return Err(invalid());
        }
        let mut ledge = Self::profile(origin, along, save.weathered);
        // Do not renormalize a validated saved vector and change its low bits.
        ledge.along = along;
        ledge.tick = save.tick;
        ledge.damage = save.damage;
        ledge.shear_damage = save.shear_damage;
        match (save.fracture_tick, save.fracture_point) {
            (None, None)
                if save.poses.is_empty()
                    && save.damage < DAMAGE_TO_FRACTURE
                    && save.pattern.is_none() => {}
            (Some(tick), Some(point)) if save.damage >= DAMAGE_TO_FRACTURE => {
                let point = Vec2::from_array(point);
                let limit = if save.pattern.is_some() {
                    Vec2::new(0.65, 0.37)
                } else {
                    Vec2::new(0.48, 0.29)
                };
                if !point.is_finite() || point.abs().cmpgt(limit).any() {
                    return Err(invalid());
                }
                if !ledge.fracture(point, save.pattern) {
                    return Err(invalid());
                }
                ledge.pattern = save.pattern;
                ledge.fracture_tick = Some(tick);
                ledge.fracture_point = Some(point);
                if save.poses.len() != ledge.parts.len() * BODY_ROW {
                    return Err(invalid());
                }
                for (index, part) in ledge.parts.iter_mut().enumerate() {
                    let offset = index * BODY_ROW;
                    part.pose = Pose::unpack(&save.poses[offset..offset + BODY_ROW], part.rest)
                        .ok_or_else(invalid)?;
                }
            }
            _ => return Err(invalid()),
        }
        Ok(ledge)
    }

    pub(super) fn receipt(&self) -> LedgeReceipt {
        let active = self.parts.iter().filter(|part| !part.pose.sleeping).count();
        let awake_voxels: usize = self
            .parts
            .iter()
            .filter(|part| !part.pose.sleeping)
            .map(|part| part.cells)
            .sum();
        let detached_voxels: usize = self.parts.iter().map(|part| part.cells).sum();
        let slabs = self
            .parts
            .iter()
            .filter(|part| part.cells >= SLAB_VOXELS)
            .count();
        let initial_voxels = self.all.len();
        let attached_voxels = self.attached.len();
        LedgeReceipt {
            initial_voxels,
            attached_voxels,
            detached_voxels,
            slabs,
            crumbs: self.parts.len() - slabs,
            active,
            settled: self.parts.len() - active,
            peak_active: self.parts.len(),
            first_fracture_tick: self.fracture_tick,
            mode: self.pattern.map(|pattern| pattern.mode),
            trigger_offset_m: self.fracture_point.map(|point| point.to_array()),
            initial_mass_kg: initial_voxels as f64 * VOXEL_MASS_KG,
            attached_mass_kg: attached_voxels as f64 * VOXEL_MASS_KG,
            active_mass_kg: awake_voxels as f64 * VOXEL_MASS_KG,
            settled_mass_kg: (detached_voxels - awake_voxels) as f64 * VOXEL_MASS_KG,
            residual_kg: (initial_voxels as i32 - attached_voxels as i32 - detached_voxels as i32)
                as f64
                * VOXEL_MASS_KG,
            topology_rebuilds: self.topology_rebuilds,
        }
    }
}

fn grano(x: i32, z: i32) -> f32 {
    let mixed = ((x as u32).wrapping_mul(0x85eb_ca6b)) ^ ((z as u32).wrapping_mul(0xc2b2_ae35));
    let mixed = (mixed ^ (mixed >> 16)).wrapping_mul(0x7feb_352d);
    (mixed & 1023) as f32 * (2.0 / 1023.0) - 1.0
}

fn ledge_cells() -> Vec<[i32; 3]> {
    let mut cells = Vec::new();
    for z in MIN_Z..=MAX_Z {
        for y in 0..=MAX_Y {
            for x in MIN_X..=MAX_X {
                let longitudinal = x as f32 / 16.0;
                let across = z as f32 / 10.0;
                let width = 1.0 - longitudinal * longitudinal * 0.44 + grano(x, 40) * 0.06;
                if across.abs() > width || (longitudinal.abs() > 0.91 && across.abs() > 0.44) {
                    continue;
                }
                let ramp = ((x + 17) as f32 / 13.0).clamp(0.16, 1.0);
                let lip = ((17 - x) as f32 / 5.0).clamp(0.25, 1.0);
                let shoulder = (across.abs() * 1.50).clamp(0.0, 1.0);
                let top = (3.1 + 2.7 * shoulder + grano(x, z) * 0.42) * ramp * lip;
                let undercut = x >= -1 && across.abs() >= 0.54 && across.abs() < width + 0.01;
                if y as f32 <= top && (!undercut || y >= 2) {
                    cells.push([x, y, z]);
                }
            }
        }
    }
    cells
}

fn weathered_cells() -> Vec<[i32; 3]> {
    let mut cells = Vec::new();
    for z in MIN_Z..=MAX_Z {
        for y in 0..=MAX_Y {
            for x in MIN_X..=MAX_X {
                let u = x as f32 / 16.0;
                let v = z as f32 / 10.0 - (u * 4.5).sin() * 0.14;
                let scallop = (u * 8.5 + v * 2.0).sin() * 0.09;
                let width = 0.99 - 0.46 * u * u + scallop;
                let rim = v.abs() / width;
                if rim > 1.0 {
                    continue;
                }
                let ramp = ((u + 1.03) / 0.65).clamp(0.16, 1.0);
                let feather = ((1.02 - u) / 0.37).clamp(0.29, 1.0);
                let billow = 0.58 * (u * 7.8 + v * 4.0).sin() + 0.26 * (u * 15.4 - v * 3.4).sin();
                let edge = rim.powf(1.7) * (3.4 - rim * 1.0);
                let top = (2.20 + edge + billow) * ramp * feather;
                // Thin, irregular lips project beyond the wind-packed base.
                let foot = if u > -0.37 {
                    ((rim - 0.57) * (6.0 + (u * 8.2).sin())).clamp(0.0, 2.3)
                } else {
                    0.0
                };
                if (y as f32) >= foot && (y as f32) <= top {
                    cells.push([x, y, z]);
                }
            }
        }
    }
    cells
}

fn grid_index([x, y, z]: [i32; 3]) -> Option<usize> {
    if !(MIN_X..=MAX_X).contains(&x) || !(0..=MAX_Y).contains(&y) || !(MIN_Z..=MAX_Z).contains(&z) {
        return None;
    }
    Some(((z - MIN_Z) as usize * (MAX_Y + 1) as usize + y as usize) * WIDTH + (x - MIN_X) as usize)
}

fn columns(cells: &[[i32; 3]]) -> [f32; WIDTH * DEPTH] {
    let mut heights = [0.0_f32; WIDTH * DEPTH];
    for &[x, y, z] in cells {
        let h = &mut heights[(z - MIN_Z) as usize * WIDTH + (x - MIN_X) as usize];
        *h = h.max((y as f32 + 0.48) * PITCH);
    }
    heights
}

fn seam([x, y, z]: [i32; 3], hit: Vec2) -> i32 {
    let along = (x as f32 * PITCH - hit.x).abs();
    let cross = (z as f32 * PITCH - hit.y).abs();
    let tire_band = cross < 0.245;
    let ligament = if tire_band { 0 } else { 2 };
    if y <= ligament || x < -14 || (!tire_band && along > 0.84) {
        return 0;
    }
    // The compressed layer at the moving tire breaks into small polyhedra.
    // Larger outer keys are the thicker, tougher snowplates above it.
    if cross < 0.19 && along < 0.39 && (y < 4 || grano(x, z) > 0.15) {
        100 + (x - MIN_X).div_euclid(4) * 10 + (z - MIN_Z).div_euclid(3)
    } else {
        let jagged = (grano(x / 4, z) * 1.2).round() as i32;
        let div = (x - MIN_X + jagged).div_euclid(8);
        1 + div * 3
            + if z < -2 {
                0
            } else if z > 2 {
                2
            } else {
                1
            }
    }
}

fn fracture_key([x, y, z]: [i32; 3], hit: Vec2) -> i32 {
    let sweep = x as f32 * PITCH - hit.x;
    let across = z as f32 * PITCH - hit.y;
    let curl = (sweep * 11.2 + across * 3.5).sin() * 0.080;
    let ligament = across.abs() > 0.21 + curl * 0.5;
    if (x < -12 || y <= 1 && ligament) && across.abs() >= 0.17 {
        return 0;
    }
    let arc = (sweep * 5.9).sin() * 0.055;
    if (across - curl).abs() < 0.19 && sweep.abs() < 0.43 && y <= 3 {
        let fingers = ((sweep + 0.041 * (across * 31.0).sin()) * 9.0).floor() as i32;
        return 100 + (fingers + 10) * 8 + ((across + 0.26) * 17.0).floor() as i32;
    }
    let layer = ((across - curl + 0.55) * 4.8).floor() as i32;
    let plate = ((sweep + 1.3 + arc * layer as f32 + across * 0.19) * 3.3).floor() as i32;
    1 + (plate + 4) * 8 + (layer + 3)
}

fn loaded_fracture_key([x, y, z]: [i32; 3], hit: Vec2, load: BreakPattern) -> i32 {
    let position = Vec2::new(x as f32, z as f32) * PITCH;
    let offset = position - hit;
    let heading = Vec2::from_array(load.heading);
    let along = offset.dot(heading);
    let cross = offset.dot(heading.perp());
    let grain = grano(x / 3 + y, z / 3);
    let lift = 0.035 * (along * 12.0 + cross * 9.0).sin();

    // The layer below the crust remains engaged outside the stressed footprint.
    // Different loads cut across the same authored voxel field.
    let (front, back, width, bonded) = match load.mode {
        FractureMode::Compression => (0.68, 0.51, 0.395, 1),
        FractureMode::Rake => (0.78, 0.24, 0.15 + 0.08 * load.work_share, 1),
        FractureMode::EdgePeel => (0.40, 0.31, 0.26, 2),
    };
    let reach = if along >= 0.0 { front } else { back };
    let footprint = Vec2::new(along / reach, (cross + lift) / width).length();
    let undercut_lip = load.mode == FractureMode::EdgePeel
        && footprint < 0.67
        && (position.x.abs() > 0.48 || position.y.abs() > 0.30);
    if footprint > 1.0 + grain * 0.115 || y <= bonded && !undercut_lip {
        return 0;
    }

    let weak = ((cross + 0.58 + lift) * 6.9).floor() as i32;
    match load.mode {
        FractureMode::Compression => {
            // Dense crust forms broad plates, with a small crush zone below.
            if y <= 3 && footprint < 0.56 && grain > -0.32 {
                300 + ((along + 0.78) * 26.0).floor() as i32 * 10
                    + ((cross + 0.48) * 26.0).floor() as i32
            } else {
                1 + ((along + 0.83 + weak as f32 * lift) * 4.3).floor() as i32 * 16 + weak
            }
        }
        FractureMode::Rake => {
            // The loaded tread cuts short pieces in its core, with long
            // strips on the shoulders parallel to its slip direction.
            if cross.abs() < 0.115 && (y <= 4 || grain > -0.12) {
                100 + ((along + 0.48 + lift) * 16.0).floor() as i32 * 8
                    + ((cross + 0.18) * 27.0).floor() as i32
            } else {
                1 + weak * 8 + ((along + 0.46) * 3.0).floor() as i32
            }
        }
        FractureMode::EdgePeel => {
            let outer = position.dot(hit.normalize_or(heading));
            if y == 3 && grain > 0.25 {
                100 + ((along + 0.48 + lift) * 18.0).floor() as i32 * 8 + weak
            } else {
                // The cut curls across the lip while the shoulder stays rooted.
                1 + ((along + 0.53 + lift) * 5.5).floor() as i32
                    + ((outer + 1.0 + lift) * 3.0).floor() as i32 * 12
            }
        }
    }
}

fn connected_fragments(
    cells: &[[i32; 3]],
    hit: Vec2,
    weathered: bool,
    pattern: Option<BreakPattern>,
) -> (Vec<[i32; 3]>, Vec<Vec<[i32; 3]>>) {
    let mut lookups = [u16::MAX; GRID_COUNT];
    let mut keys = Vec::with_capacity(cells.len());
    for (index, &cell) in cells.iter().enumerate() {
        lookups[grid_index(cell).expect("authored cell must stay in the ledge")] = index as u16;
        keys.push(if let Some(pattern) = pattern {
            loaded_fracture_key(cell, hit, pattern)
        } else if weathered {
            fracture_key(cell, hit)
        } else {
            seam(cell, hit)
        });
    }
    let mut visited = vec![false; cells.len()];
    let mut attached = Vec::new();
    let mut fragments = Vec::new();
    let mut queue = VecDeque::new();
    for (start, &cell) in cells.iter().enumerate() {
        let key = keys[start];
        if key == 0 {
            attached.push(cell);
            continue;
        }
        if visited[start] {
            continue;
        }
        let mut component = Vec::new();
        visited[start] = true;
        queue.push_back(start);
        while let Some(index) = queue.pop_front() {
            let p = cells[index];
            component.push(p);
            for delta in NEIGHBORS {
                let n = [p[0] + delta[0], p[1] + delta[1], p[2] + delta[2]];
                let Some(grid) = grid_index(n) else {
                    continue;
                };
                let next = lookups[grid] as usize;
                if next < cells.len() && !visited[next] && keys[next] == key {
                    visited[next] = true;
                    queue.push_back(next);
                }
            }
        }
        fragments.push(component);
    }
    // The first, largest components remain full slabs. Keep a few small
    // fractured components within the independent rigid-body budget.
    fragments.sort_by_key(|part| (std::cmp::Reverse(part.len()), part[0]));
    if fragments.len() > MAX_PARTS {
        let crumbs = fragments.len().min(5);
        let first = MAX_PARTS - crumbs;
        let last = fragments.len() - crumbs;
        let overflow: Vec<_> = fragments.drain(first..last).collect();
        let mut plate_owner = [u8::MAX; GRID_COUNT];
        for (id, plate) in fragments[..first].iter().enumerate() {
            for &p in plate {
                plate_owner[grid_index(p).expect("plate is inside the voxel grid")] = id as u8;
            }
        }
        for component in overflow {
            // Preserve the loose mass at the cap by combining directly
            // adjacent offcuts with a retained plate before the first launch.
            let neighbor = component
                .iter()
                .flat_map(|p| NEIGHBORS.map(|d| [p[0] + d[0], p[1] + d[1], p[2] + d[2]]))
                .filter_map(grid_index)
                .map(|index| plate_owner[index])
                .filter(|&id| id != u8::MAX)
                .min();
            if let Some(id) = neighbor {
                for &p in &component {
                    plate_owner[grid_index(p).expect("offcut is inside the voxel grid")] = id;
                }
                fragments[id as usize].extend(component);
            } else {
                attached.extend(component);
            }
        }
    }
    (attached, fragments)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crack(ledge: &mut SnowLedge, center: Vec2) {
        let y = ledge.height_at(center).expect("authored contact patch");
        for _ in 0..15 {
            ledge.contact(
                Vec3::new(center.x, y - 0.025, center.y),
                Vec2::X,
                1550.0,
                1.4,
            );
            ledge.step(|_| 0.0);
            if ledge.receipt().first_fracture_tick.is_some() {
                return;
            }
        }
        panic!("normal tyre load failed to fracture the voxel shelf");
    }

    #[test]
    fn snow_ledge_fractures_into_slabs_and_crumbs_and_reopens_exact() {
        let mut ledge = SnowLedge::new(Vec3::ZERO, Vec2::new(0.62, 0.78));
        let intact = ledge.receipt();
        assert_eq!(intact.initial_voxels, intact.attached_voxels);
        assert!(ledge.height_at(Vec2::ZERO).unwrap() > 0.09);
        ledge.mesh().validate().unwrap();
        let miss = Vec3::new(2.9, 0.13, 0.0);
        ledge.contact(miss, Vec2::X, 3200.0, 90.0);
        assert_eq!(intact, ledge.receipt());
        crack(&mut ledge, Vec2::ZERO);
        let broken = ledge.receipt();
        assert!(broken.slabs >= 2 && broken.crumbs >= 2);
        assert!(broken.active > 0 && broken.active <= MAX_PARTS);
        assert_eq!(broken.residual_kg, 0.0);
        assert!(broken.attached_mass_kg > 0.0 && broken.active_mass_kg > 0.0);
        assert_eq!(ledge.topology_revision(), 2);
        assert!(ledge.height_at(Vec2::ZERO).unwrap_or_default() < 0.12);
        let save = ledge.checkpoint();
        let bytes = serde_json::to_vec(&save).unwrap();
        assert!(bytes.len() < 3 * 1024);
        let mut reopened = SnowLedge::restore(serde_json::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(save, reopened.checkpoint());
        let intact_mesh = ledge.mesh();
        let reopened_mesh = reopened.mesh();
        assert_eq!(intact_mesh.indices, reopened_mesh.indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&intact_mesh.vertices),
            bytemuck::cast_slice::<_, u8>(&reopened_mesh.vertices)
        );
        assert_eq!(broken, reopened.receipt());
        for _ in 0..450 {
            ledge.step(|_| 0.0);
            reopened.step(|_| 0.0);
        }
        assert_eq!(ledge.checkpoint(), reopened.checkpoint());
        assert_eq!(ledge.topology_revision(), 2);
        let settled = ledge.receipt();
        assert_eq!(settled.active, 0);
        assert_eq!(settled.settled, settled.slabs + settled.crumbs);
        assert_eq!(settled.residual_kg, 0.0);
    }

    #[test]
    fn snow_ledge_road_clearance_reserves_the_full_travel_radius() {
        let origin = Vec3::new(1.0, 0.0, 3.0);
        let ledge = SnowLedge::new(origin, Vec2::X);
        assert!(ledge.clears_road(|p, radius| p == origin.xz() && radius == 2.20));
        assert!(!ledge.clears_road(|_, radius| radius < 1.0));
    }

    #[test]
    fn loads_select_distinct_local_failures_and_preserve_old_saves() {
        let mut releases = Vec::new();
        for (mode, p, direction, load, work) in [
            (FractureMode::Compression, Vec2::ZERO, Vec2::X, 2300.0, 0.05),
            (
                FractureMode::Rake,
                Vec2::ZERO,
                Vec2::new(0.58, 0.81),
                950.0,
                9.0,
            ),
            (
                FractureMode::EdgePeel,
                Vec2::new(0.04, 0.252),
                Vec2::Y,
                1850.0,
                1.5,
            ),
        ] {
            let mut ledge = SnowLedge::new(Vec3::ZERO, Vec2::X);
            let y = ledge.height_at(p).unwrap() - 0.012;
            for _ in 0..24 {
                ledge.contact(Vec3::new(p.x, y, p.y), direction, load, work);
                ledge.step(|_| 0.0);
            }
            let receipt = ledge.receipt();
            assert_eq!(receipt.mode, Some(mode));
            assert!(receipt.detached_voxels != 0 && receipt.attached_voxels > 600);
            assert_eq!(receipt.residual_kg, 0.0);
            releases.push((receipt.detached_voxels, receipt.slabs, receipt.crumbs));
            let roundtrip = SnowLedge::restore(
                serde_json::from_value(serde_json::to_value(ledge.checkpoint()).unwrap()).unwrap(),
            )
            .unwrap();
            assert_eq!(roundtrip.checkpoint(), ledge.checkpoint());
            assert_eq!(roundtrip.mesh().indices, ledge.mesh().indices);
        }
        assert!(
            releases[0].0 > releases[1].0 && releases[1].0 > releases[2].0,
            "{releases:?}"
        );
        let mut previous = SnowLedge::new(Vec3::ZERO, Vec2::X);
        previous.damage = DAMAGE_TO_FRACTURE;
        previous.fracture(Vec2::ZERO, None);
        previous.fracture_point = Some(Vec2::ZERO);
        previous.fracture_tick = Some(previous.tick);
        let legacy = serde_json::to_value(previous.checkpoint()).unwrap();
        assert!(legacy.get("pattern").is_none() && legacy.get("shear_damage").is_none());
        let reopened = SnowLedge::restore(serde_json::from_value(legacy).unwrap()).unwrap();
        assert_eq!(reopened.checkpoint(), previous.checkpoint());
        assert_eq!(reopened.mesh().indices, previous.mesh().indices);
    }
}
