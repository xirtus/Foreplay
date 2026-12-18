//! Combat effects drawn as island meshes: muzzle flashes, tracers, sparks,
//! dirt / wood / water chips, bullet-hole decals and ejected shell casings.
//!
//! Everything small is batched into one world-space mesh per frame so the
//! renderer pays one draw for all of it.

use super::meshes;
use super::raycast::{WorldHit, WorldHitKind};
use super::weapons::DT;
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_fps::heroic_combat::SplitMix64;
use foreplay_gameplay::{Surface, WorldQuery};

#[derive(Clone, Copy, Debug)]
struct Chip {
    pos: Vec3,
    vel: Vec3,
    life: f32,
    max: f32,
    size: f32,
    hot: bool,
    rgb: [f32; 3],
    spin: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Casing {
    pos: Vec3,
    vel: Vec3,
    rot: Quat,
    spin: Vec3,
    life: f32,
    shell: bool,
    rest: bool,
}

#[derive(Clone, Copy, Debug)]
struct Decal {
    xf: Mat4,
    soil: bool,
}

#[derive(Clone, Copy, Debug)]
struct Flash {
    xf: Mat4,
    life: f32,
    seed: u32,
}

/// Impact effect chosen from what was hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpactStyle {
    Sparks,
    Dust,
    Splinters,
    Splash,
    Blood,
    Metal,
}

pub fn impact_style(kind: WorldHitKind) -> ImpactStyle {
    match kind {
        WorldHitKind::Water => ImpactStyle::Splash,
        WorldHitKind::Solid => ImpactStyle::Sparks,
        WorldHitKind::Terrain(Surface::Rock | Surface::Asphalt | Surface::Cobble) => ImpactStyle::Sparks,
        WorldHitKind::Terrain(Surface::Shallows) => ImpactStyle::Splash,
        WorldHitKind::Terrain(_) => ImpactStyle::Dust,
    }
}

#[derive(Debug)]
pub struct Fx {
    chips: Vec<Chip>,
    casings: Vec<Casing>,
    decals: Vec<Decal>,
    flashes: Vec<Flash>,
    /// (tail, head) tracer segments for this frame.
    pub tracers: Vec<(Vec3, Vec3)>,
    rng: SplitMix64,
    chip_hot: Mesh,
    chip_cold: Mesh,
    casing: Mesh,
    shell: Mesh,
    decal_hard: Mesh,
    decal_soil: Mesh,
    tracer: Mesh,
    flash_meshes: Vec<Mesh>,
}

const MAX_CHIPS: usize = 400;
const MAX_CASINGS: usize = 80;
const MAX_DECALS: usize = 160;

impl Default for Fx {
    fn default() -> Self {
        Self {
            chips: Vec::new(),
            casings: Vec::new(),
            decals: Vec::new(),
            flashes: Vec::new(),
            tracers: Vec::new(),
            rng: SplitMix64::new(0x5eed_f00d),
            chip_hot: meshes::chip(true, [1.0, 1.0, 1.0]),
            chip_cold: meshes::chip(false, [1.0, 1.0, 1.0]),
            casing: meshes::casing(false),
            shell: meshes::casing(true),
            decal_hard: meshes::decal(false),
            decal_soil: meshes::decal(true),
            tracer: meshes::tracer(),
            flash_meshes: (0..4).map(meshes::muzzle_flash).collect(),
        }
    }
}

fn rand_unit(rng: &mut SplitMix64) -> Vec3 {
    let z = rng.next_range_f32(-1.0, 1.0);
    let a = rng.next_f32_unit() * std::f32::consts::TAU;
    let r = (1.0 - z * z).max(0.0).sqrt();
    Vec3::new(r * a.cos(), z, r * a.sin())
}

impl Fx {
    pub fn muzzle_flash(&mut self, muzzle_xf: Mat4, scale: f32) {
        let seed = (self.rng.next_u64() & 3) as u32;
        let roll = Quat::from_rotation_z(self.rng.next_f32_unit() * std::f32::consts::TAU);
        self.flashes.push(Flash { xf: muzzle_xf * Mat4::from_rotation_translation(roll, Vec3::ZERO) * Mat4::from_scale(Vec3::splat(scale)), life: 0.05, seed });
    }

    /// Eject a spent case from `port` (world), to the right of `right`.
    pub fn eject(&mut self, port: Vec3, right: Vec3, up: Vec3, carry_vel: Vec3, shell: bool) {
        if self.casings.len() >= MAX_CASINGS {
            self.casings.remove(0);
        }
        let v = right * self.rng.next_range_f32(2.2, 3.2) + up * self.rng.next_range_f32(1.0, 2.0) + carry_vel;
        let rot = Quat::from_rotation_arc(Vec3::Z, right);
        let spin = Vec3::new(self.rng.next_range_f32(-30.0, 30.0), self.rng.next_range_f32(10.0, 40.0), 0.0);
        self.casings.push(Casing { pos: port, vel: v, rot, spin, life: 0.0, shell, rest: false });
    }

    /// Impact at a world hit: chips + decal by surface.
    pub fn impact(&mut self, hit: &WorldHit, dir: Vec3, strength: f32) {
        let style = impact_style(hit.kind);
        let n = hit.normal;
        let refl = (dir - 2.0 * dir.dot(n) * n).normalize_or(n);
        let (count, speed, hot, rgb, size, life): (usize, f32, bool, [f32; 3], f32, f32) = match style {
            ImpactStyle::Sparks => (10, 14.0, true, [40.0, 20.0, 6.0], 0.012, 0.35),
            ImpactStyle::Metal => (14, 16.0, true, [60.0, 35.0, 12.0], 0.01, 0.3),
            ImpactStyle::Dust => (9, 4.5, false, [0.24, 0.18, 0.12], 0.03, 0.9),
            ImpactStyle::Splinters => (8, 6.0, false, [0.45, 0.32, 0.2], 0.025, 0.8),
            ImpactStyle::Splash => (12, 5.0, false, [0.75, 0.82, 0.86], 0.035, 0.7),
            ImpactStyle::Blood => (6, 3.0, false, [0.25, 0.02, 0.01], 0.02, 0.5),
        };
        let count = ((count as f32) * strength.clamp(0.5, 3.0)) as usize;
        for _ in 0..count {
            if self.chips.len() >= MAX_CHIPS {
                self.chips.remove(0);
            }
            let jitter = rand_unit(&mut self.rng);
            let base = match style {
                ImpactStyle::Splash => Vec3::Y * 1.6 + n * 0.3,
                ImpactStyle::Sparks | ImpactStyle::Metal => refl * 0.8 + n * 0.5,
                _ => n * 1.0 + refl * 0.3,
            };
            let v = (base + jitter * 0.55).normalize_or(n) * speed * self.rng.next_range_f32(0.4, 1.0);
            let max = life * self.rng.next_range_f32(0.6, 1.3);
            self.chips.push(Chip { pos: hit.point + n * 0.02, vel: v, life: 0.0, max, size: size * self.rng.next_range_f32(0.6, 1.4), hot, rgb, spin: rand_unit(&mut self.rng) * 20.0 });
        }
        if !matches!(style, ImpactStyle::Splash) {
            if self.decals.len() >= MAX_DECALS {
                self.decals.remove(0);
            }
            let rot = Quat::from_rotation_arc(Vec3::Z, n) * Quat::from_rotation_z(self.rng.next_f32_unit() * std::f32::consts::TAU);
            let s = if matches!(style, ImpactStyle::Dust) { 0.05 } else { 0.03 };
            self.decals.push(Decal { xf: Mat4::from_scale_rotation_translation(Vec3::splat(s), rot, hit.point + n * 0.012), soil: matches!(style, ImpactStyle::Dust) });
        }
    }

    /// Flesh / armour hit on an enemy (sparks for drones, dark spray for raiders).
    pub fn body_hit(&mut self, point: Vec3, dir: Vec3, metal: bool) {
        let hit = WorldHit { t: 0.0, point, normal: -dir, kind: WorldHitKind::Solid };
        if metal {
            self.impact(&hit, dir, 1.0);
        } else {
            for _ in 0..7 {
                let v = (dir * 0.7 + rand_unit(&mut self.rng) * 0.6).normalize_or(dir) * self.rng.next_range_f32(1.5, 4.0);
                self.chips.push(Chip { pos: point, vel: v, life: 0.0, max: 0.5, size: 0.02, hot: false, rgb: [0.22, 0.02, 0.015], spin: Vec3::ONE * 9.0 });
            }
        }
    }

    /// Debris burst (drone crash, explosion).
    pub fn burst(&mut self, at: Vec3, n: usize, speed: f32) {
        for i in 0..n {
            let v = (rand_unit(&mut self.rng) + Vec3::Y * 0.8).normalize() * speed * self.rng.next_range_f32(0.3, 1.0);
            let hot = i % 3 == 0;
            let rgb = if hot { [50.0, 22.0, 5.0] } else { [0.06, 0.06, 0.065] };
            self.chips.push(Chip { pos: at, vel: v, life: 0.0, max: self.rng.next_range_f32(0.6, 1.8), size: if hot { 0.02 } else { 0.06 }, hot, rgb, spin: rand_unit(&mut self.rng) * 12.0 });
        }
    }

    pub fn step(&mut self, world: &dyn WorldQuery) {
        for c in &mut self.chips {
            c.life += DT;
            let drag = if c.hot { 0.6 } else { 2.2 };
            c.vel.y -= 9.81 * DT;
            c.vel *= 1.0 - drag * DT;
            c.pos += c.vel * DT;
            let g = world.height(c.pos.x, c.pos.z);
            if c.pos.y < g {
                c.pos.y = g;
                c.vel = Vec3::new(c.vel.x * 0.4, -c.vel.y * 0.25, c.vel.z * 0.4);
            }
        }
        self.chips.retain(|c| c.life < c.max);
        for f in &mut self.flashes {
            f.life -= DT;
        }
        self.flashes.retain(|f| f.life > 0.0);
        for k in &mut self.casings {
            k.life += DT;
            if k.rest {
                continue;
            }
            k.vel.y -= 9.81 * DT;
            k.pos += k.vel * DT;
            k.rot = (Quat::from_scaled_axis(k.spin * DT) * k.rot).normalize();
            let g = world.height(k.pos.x, k.pos.z);
            if k.pos.y < g + 0.005 {
                k.pos.y = g + 0.005;
                if k.vel.y.abs() < 0.6 {
                    k.rest = true;
                    // lie flat on the ground
                    let fwd = k.rot * Vec3::Z;
                    let flat = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(Vec3::X);
                    k.rot = Quat::from_rotation_arc(Vec3::Z, flat);
                } else {
                    k.vel = Vec3::new(k.vel.x * 0.5, -k.vel.y * 0.35, k.vel.z * 0.5);
                    k.spin *= 0.6;
                }
            }
        }
        self.casings.retain(|k| k.life < 12.0);
    }

    pub fn live_counts(&self) -> (usize, usize, usize) {
        (self.chips.len(), self.casings.len(), self.decals.len())
    }

    /// One world-space mesh with every effect, facing `eye` where it matters.
    pub fn batch(&self, eye: Vec3) -> Mesh {
        let mut m = Mesh::new();
        for c in &self.chips {
            let k = 1.0 - c.life / c.max;
            let mut mesh = if c.hot { self.chip_hot.clone() } else { self.chip_cold.clone() };
            for v in &mut mesh.vertices {
                let fade = if c.hot { k * k } else { 1.0 };
                v.color = [c.rgb[0] * fade, c.rgb[1] * fade, c.rgb[2] * fade, 1.0];
            }
            // hot sparks stretch along their velocity
            let (rot, scale) = if c.hot && c.vel.length() > 0.5 {
                (Quat::from_rotation_arc(Vec3::Z, c.vel.normalize()), Vec3::new(c.size, c.size, c.size + c.vel.length() * 0.012))
            } else {
                (Quat::from_scaled_axis(c.spin * c.life), Vec3::splat(c.size * if c.hot { 1.0 } else { 0.6 + 0.4 * k }))
            };
            m.append(&mesh, Mat4::from_scale_rotation_translation(scale, rot, c.pos));
        }
        for d in &self.decals {
            m.append(if d.soil { &self.decal_soil } else { &self.decal_hard }, d.xf);
        }
        for k in &self.casings {
            m.append(if k.shell { &self.shell } else { &self.casing }, Mat4::from_rotation_translation(k.rot, k.pos));
        }
        for f in &self.flashes {
            m.append(&self.flash_meshes[f.seed as usize % self.flash_meshes.len()], f.xf);
        }
        for &(a, b) in &self.tracers {
            let d = b - a;
            let len = d.length();
            if len < 1e-3 {
                continue;
            }
            let w = 0.012 * (a.distance(eye) / 12.0).clamp(1.0, 12.0);
            let rot = Quat::from_rotation_arc(Vec3::Z, d / len);
            m.append(&self.tracer, Mat4::from_scale_rotation_translation(Vec3::new(w, w, len), rot, a));
        }
        m
    }
}
