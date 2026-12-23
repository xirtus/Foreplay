// SPDX-License-Identifier: MPL-2.0
//! Vehicle-local mud accumulated from swept airborne impacts.

use super::{Mesh, Vertex, View, ground, mud_k10::K10Contact, mud_spray::MudHit, mud_trail};
use bevy_math::{Mat4, Vec3, Vec3Swizzles};
use serde::Serialize;

pub(super) const SIZE: [u32; 3] = [48, 36, 96];
const MIN: Vec3 = Vec3::new(-1.36, 0.15, -1.28);
const SPAN: Vec3 = Vec3::new(2.72, 2.42, 5.92);

pub(super) struct MudCoat {
    voxels: Vec<u8>,
    stats: CoatStats,
    film: [f32; 4],
    drains: Vec<Drain>,
    drips: Vec<Drip>,
    previous_body: Option<Mat4>,
    time_s: f32,
}

struct Drain {
    anchor: Vec3,
    bend: Vec3,
    edge: Vec3,
    outward: Vec3,
    amount: f32,
    travel_m: f32,
    charge: f32,
    pooled: bool,
}

struct Drip {
    point: Vec3,
    velocity: Vec3,
    width: f32,
    age_s: f32,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(super) struct CoatStats {
    pub impacts: u64,
    pub visible_voxels: u32,
    pub thick_voxels: u32,
    pub runoff_sources: usize,
    pub hanging_runoff_sources: usize,
    pub drips_airborne: usize,
    pub drips_released: u64,
    pub drips_landed: u64,
    pub crawl_hood_hits: u64,
    pub crawl_arch_hits: u64,
    pub crawl_door_hits: u64,
    pub crawl_roof_hits: u64,
    pub crawl_bed_hits: u64,
    pub crawl_tailgate_hits: u64,
    pub heavy_drips_released: u64,
}

impl Default for MudCoat {
    fn default() -> Self {
        Self {
            voxels: vec![0; SIZE.into_iter().product::<u32>() as usize],
            stats: CoatStats::default(),
            film: [0.0; 4],
            drains: Vec::with_capacity(80),
            drips: Vec::with_capacity(120),
            previous_body: None,
            time_s: 0.0,
        }
    }
}

impl MudCoat {
    pub fn pixels(&self) -> &[u8] {
        &self.voxels
    }

    pub fn stats(&self) -> CoatStats {
        CoatStats {
            runoff_sources: self.drains.len(),
            hanging_runoff_sources: self.drains.iter().filter(|drain| drain.at_edge()).count(),
            drips_airborne: self.drips.len(),
            ..self.stats
        }
    }

    pub fn film(&self) -> [f32; 4] {
        self.film
    }

    pub fn advance(&mut self, dt: f32, body: Mat4) {
        if !dt.is_finite() || !(0.0..=0.05).contains(&dt) || dt == 0.0 || !body.is_finite() {
            return;
        }
        self.time_s += dt;
        let previous = self.previous_body.replace(body).unwrap_or(body);
        self.drips.retain_mut(|drip| {
            drip.age_s += dt;
            drip.velocity.y -= 9.81 * dt;
            drip.point += drip.velocity * dt;
            if drip.velocity.y < 0.0 && drip.point.y <= exterior_stage(drip.point) + 0.012 {
                self.stats.drips_landed += 1;
                return false;
            }
            drip.age_s < 1.2
        });
        for drain in &mut self.drains {
            let drain_rate = if drain.pooled { 0.042 } else { 0.068 };
            drain.amount *= (-drain_rate * dt).exp();
            drain.travel_m += dt * (0.13 + 0.61 * drain.amount.sqrt());
            if !drain.at_edge() {
                continue;
            }
            drain.charge += dt * (0.48 + 1.72 * drain.amount.sqrt());
            if drain.charge >= 1.0 {
                drain.charge -= 1.0;
                let lip = body.transform_point3(drain.edge);
                let outward = body.transform_vector3(drain.outward).normalize_or(Vec3::X);
                if self.drips.len() < 120 && lip.y - 0.04 > exterior_stage(lip) {
                    let velocity =
                        ((lip - previous.transform_point3(drain.edge)) / dt).clamp_length_max(12.0);
                    let width = if drain.pooled {
                        0.010 + 0.024 * drain.amount.sqrt()
                    } else {
                        0.006 + 0.014 * drain.amount.sqrt()
                    };
                    self.drips.push(Drip {
                        point: lip + outward * 0.012 - Vec3::Y * 0.024,
                        velocity: velocity + outward * 0.045 - Vec3::Y * 0.11,
                        width,
                        age_s: 0.0,
                    });
                    self.stats.drips_released += 1;
                    self.stats.heavy_drips_released += u64::from(drain.pooled);
                }
            }
        }
        self.drains.retain(|drain| drain.amount > 0.026);
    }

    /// The ballistic pass resolves larger drops. Accumulate finer slurry on
    /// the windshield from the same two spinning front tires. The film is
    /// stored on the glass plane so the blade can remove and re-wet it.
    pub fn mist_windshield(&mut self, side: usize, intensity: f32) {
        if intensity <= 0.0 {
            return;
        }
        let voxel = SPAN / Vec3::from_array(SIZE.map(|n| n as f32));
        let direction = if side == 0 { -1.0 } else { 1.0 };
        let drift = (self.time_s * 6.0 + side as f32 * 2.1).sin() * 0.085;
        for z in 29..39 {
            for y in 20..29 {
                for x in 7..41 {
                    let p = MIN + voxel * (Vec3::new(x as f32, y as f32, z as f32) + 0.5);
                    let height = (p.y - 1.525) / 0.502;
                    let plane_z = 0.614 + 0.334 * height;
                    if !(0.02..=0.97).contains(&height)
                        || (p.z - plane_z).abs() > 0.068
                        || p.x.abs() > 0.916 - 0.077 * height
                    {
                        continue;
                    }
                    let dx = p.x - direction * (0.32 + 0.21 * height) - drift;
                    let cross = dx / 0.31;
                    let vertical = (height - 0.28 - 0.18 * direction * dx) / 0.33;
                    let envelope = (-0.5 * (cross * cross + vertical * vertical)).exp();
                    let grain =
                        (p.x * 44.0 + height * 14.0).sin() * (p.x * 20.0 - height * 39.0).cos();
                    let dropout = (0.54 + 0.55 * grain).clamp(0.04, 1.0);
                    let addition = (52.0 * intensity * envelope * dropout).round() as u8;
                    if addition != 0 {
                        let index = ((z * SIZE[1] + y) * SIZE[0] + x) as usize;
                        let before = self.voxels[index];
                        let after = before.saturating_add(addition).min(before.max(196));
                        self.voxels[index] = after;
                        self.stats.visible_voxels += u32::from(before < 18 && after >= 18);
                        self.stats.thick_voxels += u32::from(before < 155 && after >= 155);
                    }
                }
            }
        }
    }

    /// Submerged rolling carries a slurry sheet around the wheel opening.
    /// The two front shoulders also deflect the bow wave over the hood.
    pub fn retain_crawl_slurry(&mut self, wheels: [Option<K10Contact>; 4]) {
        let submerged = wheels
            .iter()
            .flatten()
            .filter(|wheel| wheel.water_depth_m > 0.23 && wheel.load_n > 400.0)
            .count();
        if submerged < 3 {
            return;
        }

        for (index, wheel) in wheels.into_iter().enumerate() {
            let Some(wheel) = wheel else { continue };
            let speed = wheel.velocity.xz().length();
            let depth = ((wheel.water_depth_m - 0.15) / 0.37).clamp(0.0, 1.0);
            let rolling = ((speed + 0.16 * wheel.slip_mps.abs() - 0.42) / 1.6).clamp(0.0, 1.0);
            let load = (wheel.load_n / 2700.0).clamp(0.0, 1.0);
            let dose = depth * rolling * load * wheel.mud;
            if dose < 0.045 {
                continue;
            }
            let phase = self.time_s.mul_add(2.317, index as f32 * 0.271).fract();
            let side = if index % 2 == 0 { -1.0 } else { 1.0 };
            let axle = if index < 2 { 0.0 } else { 2.9845 };
            let (sine, cosine) = ((phase - 0.5) * 2.66).sin_cos();
            let lip = Vec3::new(side * 0.957, 0.799 + 0.346 * cosine, axle + 0.51 * sine);
            let around_arch = Vec3::new(0.0, -sine, cosine);
            self.deposit(
                MudHit {
                    local: lip,
                    radius_m: 0.145,
                    amount: dose * 1.45,
                    normal: Vec3::X * side,
                    tangent: around_arch,
                    glance: 0.76,
                },
                true,
            );
            self.stats.crawl_arch_hits += 1;

            if index < 2 {
                let across = self.time_s.mul_add(1.619, index as f32 * 0.431).fract();
                self.deposit(
                    MudHit {
                        local: Vec3::new(side * (0.14 + 0.60 * across), 1.54, -0.71 + 0.99 * phase),
                        radius_m: 0.21 + 0.051 * across,
                        amount: dose * 1.66,
                        normal: Vec3::Y,
                        tangent: Vec3::new(-0.23 * side, 0.0, 0.97),
                        glance: 0.67,
                    },
                    true,
                );
                self.stats.crawl_hood_hits += 1;
                // Front wheel wash wraps back from the fender across the door.
                self.deposit(
                    MudHit {
                        local: Vec3::new(side * 0.951, 0.84 + 0.63 * across, 0.66 + 1.24 * phase),
                        radius_m: 0.225,
                        amount: dose * 1.70,
                        normal: Vec3::X * side,
                        tangent: Vec3::new(0.0, -0.43, 1.0),
                        glance: 0.67,
                    },
                    true,
                );
                self.stats.crawl_door_hits += 1;
                // The top of the bow sheet breaks into finer spray. Repeated
                // exposure gradually joins those hits across the cab roof.
                self.deposit(
                    MudHit {
                        local: Vec3::new(side * (0.13 + 0.64 * across), 2.06, 0.98 + 0.89 * phase),
                        radius_m: 0.207,
                        amount: dose * 0.97,
                        normal: Vec3::Y,
                        tangent: Vec3::new(-0.31 * side, 0.0, 1.0),
                        glance: 0.42,
                    },
                    true,
                );
                self.stats.crawl_roof_hits += 1;
            } else {
                let height = self.time_s.mul_add(1.367, index as f32 * 0.385).fract();
                self.deposit(
                    MudHit {
                        local: Vec3::new(side * 0.956, 0.92 + 0.59 * height, 2.02 + 1.92 * phase),
                        radius_m: 0.245,
                        amount: dose * 1.62,
                        normal: Vec3::X * side,
                        tangent: Vec3::new(0.0, -0.56, 1.0),
                        glance: 0.69,
                    },
                    true,
                );
                self.stats.crawl_bed_hits += 1;
                // Slurry carried past the bed and drawn into the rear wake
                // sticks to the tailgate and drains over its lower lip.
                self.deposit(
                    MudHit {
                        local: Vec3::new(side * (0.05 + 0.77 * phase), 1.12 + 0.37 * height, 4.017),
                        radius_m: 0.214,
                        amount: dose * 1.34,
                        normal: Vec3::Z,
                        tangent: Vec3::NEG_Y,
                        glance: 0.57,
                    },
                    true,
                );
                self.stats.crawl_tailgate_hits += 1;
            }
        }
    }

    pub fn stick(&mut self, hit: MudHit) {
        self.deposit(hit, false);
    }

    fn deposit(&mut self, hit: MudHit, pooled: bool) {
        let radius = hit.radius_m.clamp(0.035, 0.30);
        let amount = hit.amount.clamp(0.01, 3.0);
        if !hit.local.is_finite()
            || !hit.radius_m.is_finite()
            || !hit.amount.is_finite()
            || !hit.normal.is_finite()
            || !hit.tangent.is_finite()
            || !hit.glance.is_finite()
        {
            return;
        }
        let normal = hit.normal.normalize_or(Vec3::X);
        let tangent = (hit.tangent - normal * hit.tangent.dot(normal))
            .normalize_or(normal.any_orthonormal_vector());
        let across = normal.cross(tangent);
        let glance = hit.glance.clamp(0.0, 1.0);
        let down = (Vec3::NEG_Y + normal * normal.y).normalize_or_zero();
        let scale = Vec3::from_array(SIZE.map(|n| n as f32)) / SPAN;
        let smear = tangent * (0.29 * glance * radius);
        let tail_offset = tangent * (1.02 * glance * radius) + down * (0.81 * radius);
        let center = (hit.local + smear - MIN) * scale - Vec3::splat(0.5);
        let along_sigma = radius * (0.93 + 1.04 * glance);
        let across_sigma = radius * (0.87 - 0.19 * glance);
        let normal_sigma = (radius * 0.68).clamp(0.031, 0.085);
        let reach = ((tangent * along_sigma).abs()
            + (across * across_sigma).abs()
            + (normal * normal_sigma).abs())
            * scale
            * 2.55;
        let tail = tail_offset * scale;
        let cmin = (center + tail.min(Vec3::ZERO)) - reach;
        let cmax = (center + tail.max(Vec3::ZERO)) + reach;
        if cmax.min_element() < 0.0 || cmin.cmpge(Vec3::from_array(SIZE.map(|n| n as f32))).any() {
            return;
        }
        let last = Vec3::from_array(SIZE.map(|n| (n - 1) as f32));
        let lo = cmin.floor().clamp(Vec3::ZERO, last).as_uvec3();
        let hi = cmax.ceil().clamp(Vec3::ZERO, last).as_uvec3();
        self.stats.impacts += 1;
        // Sub-voxel droplets merge into a thin film around repeated impacts.
        // Its strength comes from the same deposition, alongside thick spots.
        let wetting = (0.022 + 0.19 * radius) * amount;
        let side = usize::from(hit.local.x >= 0.0);
        self.film[side] = (self.film[side] + wetting).min(3.5);
        if hit.local.y > 1.18 {
            self.film[2] = (self.film[2] + wetting * 0.6).min(3.5);
        }
        self.film[3] = (self.film[3] + wetting * 0.52).min(3.5);
        self.feed_drain(hit.local, normal, tangent, amount, radius, pooled);
        let pitch = scale.recip();
        let local_axes = |delta: Vec3| {
            Vec3::new(
                delta.dot(tangent) / along_sigma,
                delta.dot(across) / across_sigma,
                delta.dot(normal) / normal_sigma,
            )
        };
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let delta = (Vec3::new(x as f32, y as f32, z as f32) - center) * pitch;
                    let axes = local_axes(delta);
                    let primary = (-0.50 * axes.length_squared()).exp();
                    let streak = local_axes(delta - tail_offset) * Vec3::new(1.15, 1.83, 1.0);
                    let tail = (-0.5 * streak.length_squared()).exp();
                    let scallop =
                        0.83 + 0.17 * (2.9 * axes.x - 4.7 * axes.y + hit.local.z * 9.7).cos();
                    let increment =
                        (amount * (262.0 * primary * scallop + 86.0 * tail)).round() as u8;
                    let index = ((z * SIZE[1] + y) * SIZE[0] + x) as usize;
                    let before = self.voxels[index];
                    let after = before.saturating_add(increment);
                    self.voxels[index] = after;
                    self.stats.visible_voxels += u32::from(before < 18 && after >= 18);
                    self.stats.thick_voxels += u32::from(before < 155 && after >= 155);
                }
            }
        }
    }

    /// Remove deposits where the rubber crosses the glass. The blade's fringe
    /// leaves a thin film. Future splats can settle onto the cleared volume.
    pub fn wipe_windshield(&mut self, blades: [[Vec3; 2]; 2]) -> u64 {
        let voxel = SPAN / Vec3::from_array(SIZE.map(|n| n as f32));
        let mut removed = 0;
        for z in 29..39 {
            for y in 20..29 {
                for x in 7..41 {
                    let index = ((z * SIZE[1] + y) * SIZE[0] + x) as usize;
                    let before = self.voxels[index];
                    if before == 0 {
                        continue;
                    }
                    let p = MIN + voxel * (Vec3::new(x as f32, y as f32, z as f32) + 0.5);
                    let plane_z = 0.614 + (p.y - 1.525) * 0.665;
                    if (p.z - plane_z).abs() > 0.085 {
                        continue;
                    }
                    let distance = blades.iter().fold(f32::INFINITY, |old, &[a, b]| {
                        let axis = b - a;
                        let t =
                            ((p - a).dot(axis) / axis.length_squared().max(1.0e-7)).clamp(0.0, 1.0);
                        old.min(p.distance(a + axis * t))
                    });
                    if distance >= 0.090 {
                        continue;
                    }
                    let retain = (0.13 + 13.0 * (distance - 0.032).max(0.0)).min(0.87);
                    let after = (f32::from(before) * retain).round() as u8;
                    self.voxels[index] = after;
                    removed += u64::from(before - after);
                    self.stats.visible_voxels -= u32::from(before >= 18 && after < 18);
                    self.stats.thick_voxels -= u32::from(before >= 155 && after < 155);
                }
            }
        }
        removed
    }

    fn feed_drain(
        &mut self,
        hit: Vec3,
        normal: Vec3,
        tangent: Vec3,
        amount: f32,
        radius: f32,
        pooled: bool,
    ) {
        if amount < 0.13 || hit.y < 0.70 {
            return;
        }
        let gain = (amount * radius * 1.9).min(0.45);
        let (bend, edge, outward) = runoff_path(hit, normal, tangent);
        if let Some(drain) = self
            .drains
            .iter_mut()
            .find(|drain| drain.edge.distance_squared(edge) < 0.085_f32.powi(2))
        {
            drain.pooled |= pooled;
            let capacity = if drain.pooled { 1.4 } else { 1.0 };
            drain.amount = (drain.amount + gain).min(capacity);
        } else if self.drains.len() < 80 {
            self.drains.push(Drain {
                anchor: hit,
                bend,
                edge,
                outward,
                amount: gain,
                travel_m: 0.0,
                charge: (hit.z * 7.13 + hit.x * 3.81 + hit.y * 2.17).rem_euclid(0.8),
                pooled,
            });
        }
    }

    pub fn drip_mesh(&self, view: View, body: Mat4) -> Mesh {
        let mut mesh = Mesh::default();
        for drain in &self.drains {
            let body_offset = drain.outward * 0.014;
            let point = |local: Vec3| body.transform_point3(local + body_offset);
            let width = if drain.pooled {
                0.006 + 0.020 * drain.amount.sqrt()
            } else {
                0.004 + 0.013 * drain.amount.sqrt()
            };
            let mud = [0.118, 0.058, 0.026];
            let length = drain.length();
            let wetted = drain.travel_m.min(length);
            let mut previous = point(drain.anchor);
            for interval in 1..=5 {
                let distance = wetted * interval as f32 / 5.0;
                let next = point(drain.sample(distance));
                if previous.distance_squared(next) > 0.000_012 {
                    let wobble = 0.82 + 0.18 * (distance * 21.0 + drain.edge.z * 7.1).sin();
                    ribbon(
                        &mut mesh,
                        view,
                        previous,
                        next,
                        width * wobble,
                        drain.amount * 0.92,
                        mud,
                        false,
                    );
                }
                previous = next;
            }
            if drain.at_edge() && previous.y > exterior_stage(previous) + 0.04 {
                let stretch = 0.024 + 0.078 * drain.charge.powi(2) * drain.amount.sqrt();
                ribbon(
                    &mut mesh,
                    view,
                    previous,
                    previous - Vec3::Y * stretch,
                    width,
                    drain.amount,
                    mud,
                    false,
                );
                let bead = previous - Vec3::Y * stretch;
                ribbon(
                    &mut mesh,
                    view,
                    bead + Vec3::Y * 0.012,
                    bead - Vec3::Y * 0.017,
                    width * 1.48,
                    drain.amount,
                    mud,
                    true,
                );
            }
        }
        for drip in &self.drips {
            let axis = drip.velocity.normalize_or(Vec3::NEG_Y);
            let length = (0.022 + drip.velocity.length() * 0.008).clamp(0.023, 0.077);
            ribbon(
                &mut mesh,
                view,
                drip.point - axis * length,
                drip.point + axis * length * 0.62,
                drip.width,
                0.78,
                [0.106, 0.050, 0.023],
                true,
            );
        }
        mesh
    }
}

fn exterior_stage(point: Vec3) -> f32 {
    let bed = mud_trail::support_height(point.xz())
        .unwrap_or_else(|| ground::terrain_height(point.x, point.z));
    mud_trail::water_surface(point.xz()).map_or(bed, |sample| sample.height_m.max(bed))
}

fn runoff_path(hit: Vec3, normal: Vec3, tangent: Vec3) -> (Vec3, Vec3, Vec3) {
    let side = if hit.x.abs() > 0.24 {
        hit.x.signum()
    } else {
        tangent.x.signum()
    };
    let sideward = Vec3::X * side;
    if normal.z > 0.8 && hit.z > 3.9 {
        return (
            Vec3::new(hit.x, hit.y.min(1.24), 4.035),
            Vec3::new(hit.x, hit.y.min(1.04), 4.04),
            Vec3::Z,
        );
    }
    if normal.y > 0.8 && hit.y > 1.99 {
        let rail = hit.z.clamp(0.95, 1.91);
        return (
            Vec3::new(0.84 * side, 2.052, rail),
            Vec3::new(0.87 * side, 2.023, rail),
            sideward,
        );
    }
    if hit.z < 0.60 && hit.x.abs() < 0.75 {
        let x = (hit.x + tangent.x * 0.037).clamp(-0.81, 0.81);
        let y = 1.48_f32.min(hit.y);
        return (
            Vec3::new(x, y, -0.81),
            Vec3::new(x, (y - 0.03).min(0.93), -0.85),
            Vec3::NEG_Z,
        );
    }
    let arch_offset = hit.z.abs().min((hit.z - 2.9845).abs());
    let arch_height = 0.779 + 0.346 * (1.0 - (arch_offset / 0.533).powi(2)).max(0.0).sqrt();
    let lip = arch_height.min(hit.y);
    let z = hit.z + 0.076 * tangent.z;
    let x = side
        * if normal.y > 0.55 || hit.y > 1.55 {
            0.977
        } else {
            hit.x.abs().clamp(0.96, 1.012)
        };
    (
        Vec3::new(x, hit.y.min((hit.y + lip) * 0.55), z - 0.022 * side),
        Vec3::new(x, lip, z),
        sideward,
    )
}

impl Drain {
    fn length(&self) -> f32 {
        self.anchor.distance(self.bend) + self.bend.distance(self.edge)
    }

    fn at_edge(&self) -> bool {
        self.travel_m >= self.length()
    }

    fn sample(&self, distance: f32) -> Vec3 {
        let first = self.anchor.distance(self.bend);
        if distance < first {
            self.anchor.lerp(self.bend, distance / first)
        } else {
            let second = self.bend.distance(self.edge);
            self.bend.lerp(
                self.edge,
                ((distance - first) / second.max(0.0001)).min(1.0),
            )
        }
    }
}

fn ribbon(
    mesh: &mut Mesh,
    view: View,
    top: Vec3,
    bottom: Vec3,
    width: f32,
    amount: f32,
    color: [f32; 3],
    bead: bool,
) {
    let axis = (top - bottom).normalize_or(Vec3::Y);
    let facing = (view.eye - (top + bottom) * 0.5).normalize_or(Vec3::Z);
    let side = axis.cross(facing).normalize_or(Vec3::X) * width;
    let first = mesh.vertices.len() as u32;
    for (point, across, along) in [
        (top - side, -1.0, 0.0),
        (top + side, 1.0, 0.0),
        (bottom - side * 0.65, -1.0, 1.0),
        (bottom + side * 0.65, 1.0, 1.0),
    ] {
        let mut vertex = Vertex::new(point, facing, color, 67).with_uv(across, along);
        vertex.hinge[0] = amount;
        vertex.hinge[1] = if bead { 1.0 } else { 0.0 };
        mesh.vertices.push(vertex);
    }
    mesh.indices
        .extend_from_slice(&[first, first + 2, first + 1, first + 1, first + 2, first + 3]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn side_impact(local: Vec3, tangent: Vec3) -> MudHit {
        MudHit {
            local,
            radius_m: 0.115,
            amount: 0.65,
            normal: Vec3::X,
            tangent,
            glance: 0.72,
        }
    }

    #[test]
    fn mud_body_coating_accumulates_and_stays_on_the_site_of_the_impact() {
        let mut coat = MudCoat::default();
        let hit = side_impact(Vec3::new(0.91, 1.01, 1.37), Vec3::Z);
        coat.stick(hit);
        let first = coat.stats();
        let before = coat.pixels().to_vec();
        coat.stick(hit);
        assert_eq!(coat.stats().impacts, 2);
        assert!(coat.stats().thick_voxels > first.thick_voxels);
        assert!(coat.stats().visible_voxels < coat.pixels().len() as u32 / 10);
        assert!(before.iter().zip(coat.pixels()).all(|(a, b)| a <= b));
    }

    #[test]
    fn glancing_coat_points_in_the_impact_direction_and_wipes_locally() {
        let mut fore = MudCoat::default();
        let mut aft = MudCoat::default();
        let where_hit = Vec3::new(0.98, 1.1, 1.27);
        fore.stick(side_impact(where_hit, Vec3::NEG_Z));
        aft.stick(side_impact(where_hit, Vec3::Z));
        let z_moment = |coat: &MudCoat| {
            let plane = (SIZE[0] * SIZE[1]) as usize;
            let mass = coat.voxels.iter().map(|&v| f32::from(v)).sum::<f32>();
            coat.voxels
                .iter()
                .enumerate()
                .map(|(i, &v)| f32::from(v) * (i / plane) as f32)
                .sum::<f32>()
                / mass
        };
        assert!(z_moment(&aft) - z_moment(&fore) > 0.8);

        let mist = Vec3::new(0.16, 1.8, 0.797);
        let mut glass = side_impact(mist, Vec3::X);
        glass.normal = Vec3::new(0.0, 0.554, -0.833).normalize();
        aft.stick(glass);
        let before = aft.pixels().to_vec();
        let blades = [
            [mist - Vec3::X * 0.4, mist + Vec3::X * 0.4],
            [Vec3::ZERO; 2],
        ];
        assert!(aft.wipe_windshield(blades) > 40);
        assert!(
            before
                .iter()
                .zip(aft.pixels())
                .all(|(&older, &newer)| newer <= older)
        );
    }

    #[test]
    fn accumulated_runoff_reaches_a_lip_then_detaches_in_world_space() {
        let mut coat = MudCoat::default();
        let hit = side_impact(Vec3::new(0.991, 1.36, 1.48), Vec3::Z);
        for _ in 0..6 {
            coat.stick(hit);
        }
        let y = exterior_stage(Vec3::new(1.0, 0.0, 1.48)) + 1.3;
        let body = Mat4::from_translation(Vec3::new(0.0, y, 0.0));
        assert_eq!(coat.stats().hanging_runoff_sources, 0);
        let dt = 1.0 / 120.0;
        for _ in 0..200 {
            coat.advance(dt, body);
            if coat.stats().drips_released > 0 {
                break;
            }
        }
        assert_eq!(coat.stats().hanging_runoff_sources, 1);
        assert_eq!(coat.stats().drips_airborne, 1);
        let previous = coat.drips[0].point;
        coat.advance(dt, Mat4::from_translation(Vec3::new(3.0, y, 0.0)));
        assert!(coat.drips[0].point.y < previous.y);
        assert!(coat.drips[0].point.x < previous.x + 0.01);
        for _ in 0..160 {
            coat.advance(dt, body);
        }
        assert!(coat.stats().drips_landed > 0);
    }
}
