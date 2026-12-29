//! Combat effects drawn as island meshes: muzzle flashes, tracers, sparks,
//! dirt / wood / water chips, bullet-hole decals and ejected shell casings.
//!
//! Impacts read what was hit: sparks and a bright scuff on metal, chips and
//! a dust puff on stone and plaster, splinters on wood, a splash on water,
//! a sand puff on the beach. Holes stay for [`DECAL_LIFE`] seconds, then
//! shrink away. Each muzzle flash is also a short point light ([`Fx::lights`]).
//!
//! Everything small is batched into one world-space mesh per frame so the
//! renderer pays one draw for all of it.

use super::meshes;
use super::raycast::{WorldHit, WorldHitKind};
use super::weapons::DT;
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_fps::heroic_combat::SplitMix64;
use crate::play::world::SolidMat;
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
    /// Long thin sliver (wood splinters) instead of a chunk.
    sliver: bool,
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
    pos: Vec3,
    rot: Quat,
    size: f32,
    kind: DecalKind,
    life: f32,
}

/// Bullet-hole look by surface (index into `Fx::decal_meshes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecalKind {
    Stone = 0,
    Plaster = 1,
    Wood = 2,
    Soil = 3,
    Sand = 4,
    Metal = 5,
}

/// Seconds a bullet hole stays (the last [`DECAL_FADE`] of them shrinking).
pub const DECAL_LIFE: f32 = 18.0;
const DECAL_FADE: f32 = 3.0;

#[derive(Clone, Copy, Debug)]
struct Flash {
    xf: Mat4,
    life: f32,
    seed: u32,
}

/// Impact effect chosen from what was hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpactStyle {
    /// Metal: hot sparks off the reflection, a bright scuff.
    Sparks,
    /// Stone, rock, asphalt: grey chips, a few sparks, a dust puff.
    Stone,
    /// Rendered walls: white chips and a chalky puff.
    Plaster,
    /// Soil, grass, dirt: clods and a brown puff.
    Dust,
    /// Beach sand: a fan of grains and a pale puff.
    Sand,
    Splinters,
    Splash,
    Blood,
    /// Armoured drones.
    Metal,
}

/// Impact in a standalone world without island material data.
pub fn impact_style(hit: &WorldHit) -> ImpactStyle {
    impact_on(hit, None)
}

/// Island solids use the material of the building, rock, trunk or pole.
pub(super) fn impact_on(hit: &WorldHit, cache: Option<&crate::play::world::Collision>) -> ImpactStyle {
    match hit.kind {
        WorldHitKind::Water => ImpactStyle::Splash,
        WorldHitKind::Solid => match cache.and_then(|c| crate::play::world::solid_material(c, hit.point - hit.normal * 0.05, 0.2)) {
            Some(SolidMat::Metal) => ImpactStyle::Sparks,
            Some(SolidMat::Wood) => ImpactStyle::Splinters,
            Some(SolidMat::Plaster) => ImpactStyle::Plaster,
            Some(SolidMat::Stone) | None => ImpactStyle::Stone,
        },
        WorldHitKind::Terrain(Surface::Rock | Surface::Asphalt | Surface::Cobble) => ImpactStyle::Stone,
        WorldHitKind::Terrain(Surface::Shallows) => ImpactStyle::Splash,
        WorldHitKind::Terrain(Surface::Sand) => ImpactStyle::Sand,
        WorldHitKind::Terrain(_) => ImpactStyle::Dust,
    }
}

impl ImpactStyle {
    /// Strength of the Gaussian dust / spray puff (causal fields) per round.
    pub fn puff(self) -> f32 {
        match self {
            ImpactStyle::Sand => 1.7,
            ImpactStyle::Plaster => 1.4,
            ImpactStyle::Dust => 1.2,
            ImpactStyle::Stone => 1.0,
            ImpactStyle::Splash => 1.3,
            ImpactStyle::Splinters => 0.5,
            ImpactStyle::Sparks | ImpactStyle::Metal => 0.25,
            ImpactStyle::Blood => 0.0,
        }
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
    decal_meshes: Vec<Mesh>,
    tracer: Mesh,
    flash_meshes: Vec<Mesh>,
}

const MAX_CHIPS: usize = 400;
const MAX_CASINGS: usize = 80;
const MAX_DECALS: usize = 160;
const FLASH_LIFE: f32 = 0.05;
/// Muzzle-flash light at scale 1 (same units as the street lamps' `w`:
/// a lamp is ~1, so a rifle flash out-lights it ~4x for a frame or two).
const FLASH_LIGHT: f32 = 4.0;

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
            // rim, core per DecalKind: stone, plaster, wood, soil, sand, metal
            decal_meshes: vec![
                meshes::decal_rgb([0.24, 0.23, 0.21], [0.015, 0.015, 0.015], 1.0),
                meshes::decal_rgb([0.86, 0.84, 0.78], [0.05, 0.05, 0.048], 1.25),
                meshes::decal_rgb([0.62, 0.47, 0.30], [0.05, 0.03, 0.02], 0.9),
                meshes::decal_rgb([0.09, 0.07, 0.05], [0.03, 0.025, 0.02], 1.0),
                meshes::decal_rgb([0.50, 0.43, 0.32], [0.36, 0.30, 0.22], 1.3),
                meshes::decal_rgb([0.72, 0.72, 0.74], [0.04, 0.04, 0.045], 0.7),
            ],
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
        self.flashes.push(Flash { xf: muzzle_xf * Mat4::from_rotation_translation(roll, Vec3::ZERO) * Mat4::from_scale(Vec3::splat(scale)), life: FLASH_LIFE, seed });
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
        self.impact_styled(hit, dir, strength, impact_style(hit));
    }

    fn chip(&mut self, c: Chip) {
        if self.chips.len() >= MAX_CHIPS {
            self.chips.remove(0);
        }
        self.chips.push(c);
    }

    pub(super) fn impact_styled(&mut self, hit: &WorldHit, dir: Vec3, strength: f32, style: ImpactStyle) {
        let n = hit.normal;
        let refl = (dir - 2.0 * dir.dot(n) * n).normalize_or(n);
        // (chunks, speed, hot, rgb, size, life, slivers)
        let (count, speed, hot, rgb, size, life): (usize, f32, bool, [f32; 3], f32, f32) = match style {
            ImpactStyle::Sparks => (12, 15.0, true, [40.0, 20.0, 6.0], 0.011, 0.35),
            ImpactStyle::Metal => (14, 16.0, true, [60.0, 35.0, 12.0], 0.01, 0.3),
            ImpactStyle::Stone => (9, 6.5, false, [0.33, 0.32, 0.30], 0.02, 0.9),
            ImpactStyle::Plaster => (11, 5.0, false, [0.82, 0.80, 0.74], 0.016, 0.8),
            ImpactStyle::Dust => (9, 4.5, false, [0.24, 0.18, 0.12], 0.03, 0.9),
            ImpactStyle::Sand => (16, 4.0, false, [0.72, 0.63, 0.47], 0.012, 1.1),
            ImpactStyle::Splinters => (8, 6.0, false, [0.58, 0.44, 0.28], 0.02, 1.0),
            ImpactStyle::Splash => (12, 5.0, false, [0.75, 0.82, 0.86], 0.035, 0.7),
            ImpactStyle::Blood => (6, 3.0, false, [0.25, 0.02, 0.01], 0.02, 0.5),
        };
        let count = ((count as f32) * strength.clamp(0.5, 3.0)) as usize;
        for _ in 0..count {
            let jitter = rand_unit(&mut self.rng);
            let base = match style {
                ImpactStyle::Splash => Vec3::Y * 1.6 + n * 0.3,
                ImpactStyle::Sparks | ImpactStyle::Metal => refl * 0.8 + n * 0.5,
                // sand fans up and back toward the shooter
                ImpactStyle::Sand => n * 1.0 + Vec3::Y * 0.8 - dir * 0.4,
                _ => n * 1.0 + refl * 0.3,
            };
            let v = (base + jitter * 0.55).normalize_or(n) * speed * self.rng.next_range_f32(0.4, 1.0);
            let max = life * self.rng.next_range_f32(0.6, 1.3);
            let size = size * self.rng.next_range_f32(0.6, 1.4);
            let spin = rand_unit(&mut self.rng) * if style == ImpactStyle::Splinters { 8.0 } else { 20.0 };
            self.chip(Chip { pos: hit.point + n * 0.02, vel: v, life: 0.0, max, size, hot, rgb, spin, sliver: style == ImpactStyle::Splinters });
        }
        // stone and asphalt strike a few sparks along the ricochet too
        if style == ImpactStyle::Stone {
            for _ in 0..3 {
                let v = (refl * 0.9 + n * 0.4 + rand_unit(&mut self.rng) * 0.4).normalize_or(n) * self.rng.next_range_f32(8.0, 14.0);
                let max = self.rng.next_range_f32(0.12, 0.25);
                self.chip(Chip { pos: hit.point + n * 0.02, vel: v, life: 0.0, max, size: 0.008, hot: true, rgb: [30.0, 15.0, 4.0], spin: Vec3::ZERO, sliver: false });
            }
        }
        let decal = match style {
            ImpactStyle::Stone => Some((DecalKind::Stone, 0.03)),
            ImpactStyle::Plaster => Some((DecalKind::Plaster, 0.035)),
            ImpactStyle::Splinters => Some((DecalKind::Wood, 0.028)),
            ImpactStyle::Dust => Some((DecalKind::Soil, 0.05)),
            ImpactStyle::Sand => Some((DecalKind::Sand, 0.06)),
            ImpactStyle::Sparks => Some((DecalKind::Metal, 0.022)),
            ImpactStyle::Splash | ImpactStyle::Blood | ImpactStyle::Metal => None,
        };
        if let Some((kind, s)) = decal {
            if self.decals.len() >= MAX_DECALS {
                self.decals.remove(0);
            }
            let rot = Quat::from_rotation_arc(Vec3::Z, n) * Quat::from_rotation_z(self.rng.next_f32_unit() * std::f32::consts::TAU);
            let size = s * self.rng.next_range_f32(0.8, 1.2);
            self.decals.push(Decal { pos: hit.point + n * 0.012, rot, size, kind, life: 0.0 });
        }
    }

    /// Flesh / armour hit on an enemy (sparks for drones, dark spray for raiders).
    pub fn body_hit(&mut self, point: Vec3, dir: Vec3, metal: bool) {
        let hit = WorldHit { t: 0.0, point, normal: -dir, kind: WorldHitKind::Solid };
        if metal {
            self.impact_styled(&hit, dir, 1.0, ImpactStyle::Metal);
        } else {
            for _ in 0..7 {
                let v = (dir * 0.7 + rand_unit(&mut self.rng) * 0.6).normalize_or(dir) * self.rng.next_range_f32(1.5, 4.0);
                self.chips.push(Chip { pos: point, vel: v, life: 0.0, max: 0.5, size: 0.02, hot: false, rgb: [0.22, 0.02, 0.015], spin: Vec3::ONE * 9.0, sliver: false });
            }
        }
    }

    /// Debris burst (drone crash, explosion).
    pub fn burst(&mut self, at: Vec3, n: usize, speed: f32) {
        for i in 0..n {
            let v = (rand_unit(&mut self.rng) + Vec3::Y * 0.8).normalize() * speed * self.rng.next_range_f32(0.3, 1.0);
            let hot = i % 3 == 0;
            let rgb = if hot { [50.0, 22.0, 5.0] } else { [0.06, 0.06, 0.065] };
            let c = Chip { pos: at, vel: v, life: 0.0, max: self.rng.next_range_f32(0.6, 1.8), size: if hot { 0.02 } else { 0.06 }, hot, rgb, spin: rand_unit(&mut self.rng) * 12.0, sliver: false };
            self.chip(c);
        }
    }

    pub fn step(&mut self, world: &dyn WorldQuery) {
        for c in &mut self.chips {
            c.life += DT;
            let drag = if c.hot { 0.6 } else if c.size < 0.015 { 3.5 } else { 2.2 };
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
        for d in &mut self.decals {
            d.life += DT;
        }
        self.decals.retain(|d| d.life < DECAL_LIFE);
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

    /// Point lights of the live muzzle flashes: `[x, y, z, intensity]`,
    /// strongest first (at most two).
    pub fn lights(&self) -> Vec<[f32; 4]> {
        let mut v: Vec<[f32; 4]> = self
            .flashes
            .iter()
            .map(|f| {
                let p = f.xf.w_axis.truncate();
                let scale = f.xf.x_axis.truncate().length();
                // bright for the first frame, falling off over the 50 ms flash
                let k = (f.life / FLASH_LIFE).clamp(0.0, 1.0);
                [p.x, p.y, p.z, FLASH_LIGHT * scale * k * k.sqrt()]
            })
            .collect();
        v.sort_by(|a, b| b[3].total_cmp(&a[3]));
        v.truncate(2);
        v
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
            } else if c.sliver {
                (Quat::from_scaled_axis(c.spin * c.life), Vec3::new(c.size * 0.25, c.size * 0.3, c.size * 3.0))
            } else {
                (Quat::from_scaled_axis(c.spin * c.life), Vec3::splat(c.size * if c.hot { 1.0 } else { 0.6 + 0.4 * k }))
            };
            m.append(&mesh, Mat4::from_scale_rotation_translation(scale, rot, c.pos));
        }
        for d in &self.decals {
            // holes stay, then shrink away over the last seconds
            let k = ((DECAL_LIFE - d.life) / DECAL_FADE).clamp(0.0, 1.0);
            let k = k * k * (3.0 - 2.0 * k);
            if k > 0.02 {
                m.append(&self.decal_meshes[d.kind as usize], Mat4::from_scale_rotation_translation(Vec3::splat(d.size * k), d.rot, d.pos));
            }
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
