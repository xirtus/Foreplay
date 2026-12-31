// SPDX-License-Identifier: MPL-2.0
//! What grows and lies on the ground around the eye: moss, wood sorrel, grass, ferns, fallen leaves,
//! twigs and mushrooms, drawn by Tessera's scatter renderer in Flora's own picture.
//!
//! Every place in the world always has the same plants. They are made up tile by tile as the eye
//! comes near, from the canopy above, the ground below and the trunks and rocks around. Small
//! things are only there close by and thin out with distance.

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::sync::Arc;

use bevy_math::Mat4;
use foreplay_tessera_scatter::undergrowth::{self as ug, Rng, UNDERGROWTH_WGSL, place};
use foreplay_tessera_scatter::{
    ScatterCamera, ScatterError, ScatterInstance, ScatterLight, ScatterOptions, ScatterOutput,
    ScatterPrototype, ScatterRenderer, Sway, Wind,
};

use crate::env::Light;
use crate::rocks::Rock;
use crate::species;
use crate::stones::{Perch, stand};
use crate::world::{Forest, Life};

/// Flora draws no ferns of its own nearer than this (m): these are Tessera's.
pub const FERN_NEAR: f32 = 46.0;
/// Side of one tile (m); a whole number of terrain cells of the detail mesh.
const TILE: f32 = 4.0;
/// Steps of the detail mesh across one tile (`DETAIL_N`, `DETAIL_HALF` in draw.wgsl).
const STEPS: usize = 12;
/// Half the side of the detail mesh (m).
const DETAIL_HALF: f32 = 32.0;
/// The floor is made anew when the eye has moved this far (m).
const STRIDE: f32 = 1.5;

/// Prototypes, in the order of [`prototypes`].
mod kind {
    pub const MOSS: u32 = 0;
    pub const LEAF: u32 = 1;
    pub const OAK_LEAF: u32 = 2;
    /// Three ferns: 3, 4, 5.
    pub const FERN: u32 = 3;
    pub const SORREL: u32 = 6;
    pub const GRASS: u32 = 7;
    pub const MUSHROOMS: u32 = 8;
    pub const TWIG: u32 = 9;
    pub const COUNT: usize = 10;
}

/// Sets per-LOD projected-diameter thresholds (`min_px`) on a prototype while preserving its
/// meshes and material metadata.
fn with_min_px(mut proto: ScatterPrototype, thresholds: &[f32]) -> ScatterPrototype {
    debug_assert_eq!(proto.lods.len(), thresholds.len());
    for (lod, &min_px) in proto.lods.iter_mut().zip(thresholds) {
        lod.min_px = min_px;
    }
    proto
}

fn prototypes() -> Vec<ScatterPrototype> {
    // Tighten LOD transitions so micro-triangle meshes step down before blades shrink below ~2 px
    // (eliminating 2x2 quad overshading at 4x MSAA), while keeping coarsest `min_px` high enough
    // on flat ground clutter to drop completely under `SHADOW_LOD_BIAS` in the near sun cascade
    // and low enough on ferns to keep tall fronds casting dappled LOD3 shadows.
    const FERN_PX: &[f32] = &[880.0, 360.0, 130.0, 3.0];
    vec![
        with_min_px(ug::moss_tuft(), &[220.0, 90.0, 30.0, 9.5]),
        with_min_px(ug::leaf(), &[180.0, 48.0, 5.5]),
        with_min_px(ug::oak_leaf(), &[225.0, 62.0, 7.0]),
        with_min_px(ug::fern(1), FERN_PX),
        with_min_px(ug::fern(2), FERN_PX),
        with_min_px(ug::fern(3), FERN_PX),
        with_min_px(ug::sorrel(), &[175.0, 18.0]),
        with_min_px(ug::grass(), &[250.0, 75.0, 12.0]),
        with_min_px(ug::mushrooms(), &[260.0, 75.0, 12.0]),
        with_min_px(ug::twig(), &[220.0, 75.0, 15.0]),
    ]
}

fn sways() -> [Sway; kind::COUNT] {
    // the plants are larger here than their models, so they bend less for each metre
    let mut s = [Sway::default(); kind::COUNT];
    for (k, bend) in [
        (kind::FERN, 0.8),
        (kind::FERN + 1, 0.8),
        (kind::FERN + 2, 0.8),
        (kind::SORREL, 5.0),
        (kind::GRASS, 2.6),
    ] {
        s[k as usize].bend = bend;
    }
    s
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---- the noise of common.wgsl, step for step ----

fn fract(x: f32) -> f32 {
    x - x.floor()
}

fn hash21(x: f32, y: f32) -> f32 {
    let (mut a, mut b) = (fract(x * 123.34), fract(y * 456.21));
    let d = a * (a + 45.32) + b * (b + 45.32);
    a += d;
    b += d;
    fract(a * b)
}

fn vnoise(x: f32, y: f32) -> f32 {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = hash21(ix, iy) * (1.0 - ux) + hash21(ix + 1.0, iy) * ux;
    let b = hash21(ix, iy + 1.0) * (1.0 - ux) + hash21(ix + 1.0, iy + 1.0) * ux;
    a * (1.0 - uy) + b * uy
}

fn fbm2(x: f32, y: f32, octaves: u32) -> f32 {
    let (mut s, mut a, mut p, mut q) = (0.0, 0.5, x, y);
    for _ in 0..octaves {
        s += a * vnoise(p, q);
        (p, q) = (p * 1.6 - q * 1.2 + 7.1, p * 1.2 + q * 1.6 + 7.1);
        a *= 0.5;
    }
    s / (1.0 - a * 2.0 + 1e-4) * 0.5
}

/// Banks, roots and clods above the coarse ground: `relief` in draw.wgsl, before it fades out.
#[must_use]
pub fn relief(x: f32, z: f32) -> f32 {
    let big = fbm2(x * 0.16 + 3.7, z * 0.16 + 3.7, 3) * 1.75;
    let banks = smooth(0.4, 0.9, big) * 0.6;
    let mid = vnoise(x * 0.75 + 11.0, z * 0.75 + 11.0);
    let rx = x * 0.45 + vnoise(x * 0.3, z * 0.3) * 2.0;
    let rz = z * 0.45 + vnoise(x * 0.3 + 9.0, z * 0.3 + 9.0) * 2.0;
    let ridge = (1.0 - (vnoise(rx, rz) * 2.0 - 1.0).abs()).powi(8) * 0.14;
    banks + mid * mid * 0.22 + ridge + vnoise(x * 2.6 + 5.0, z * 2.6 + 5.0) * 0.04
}

/// How much of the relief is left at a point: it fades out towards the edge of the detail mesh.
fn relief_left(middle: [f32; 2], x: f32, z: f32) -> f32 {
    let edge = (x - middle[0]).abs().max((z - middle[1]).abs());
    1.0 - smooth(DETAIL_HALF * 0.7, DETAIL_HALF - 0.5, edge)
}

/// How mossy the ground is under `canopy`, 0..1: `floor_moss` in draw.wgsl.
fn moss(x: f32, z: f32, canopy: f32) -> f32 {
    let n = fbm2(x * 0.55 + 4.7, z * 0.55 + 4.7, 3) * 2.0;
    smooth(0.47, 0.60, n + 0.10 * canopy) * smooth(0.08, 0.40, canopy)
}

/// Something that stands or lies in one place for good.
#[derive(Clone, Copy, Debug)]
struct Thing {
    kind: u32,
    /// Its foot on the coarse ground, and how much relief lies on top of that there (m).
    foot: [f32; 3],
    relief: f32,
    up: [f32; 3],
    yaw: f32,
    scale: f32,
    tone: f32,
    sat: f32,
    seed: u32,
    /// How far from the eye it is still drawn (m).
    reach: f32,
    /// 0..1: its place in the order in which its kind disappears with the season.
    rank: f32,
}

/// The ground around the eye as Flora draws it, kept on the CPU.
#[derive(Clone, Debug)]
struct Land {
    h: Vec<f32>,
    n: usize,
    size: f32,
    canopy: Vec<f32>,
    canopy_n: usize,
    /// Trunks and rocks by tile: x, z and the radius nothing grows in.
    solid: HashMap<(i32, i32), Vec<[f32; 3]>>,
    /// Rocks by the tile their middle is in.
    rocks: HashMap<(i32, i32), Vec<Rock>>,
    /// Places on each rock shape where moss roots.
    perches: Arc<[Vec<Perch>]>,
    /// Every plant by tile: its number and where it stands on the coarse ground.
    plants: HashMap<(i32, i32), Vec<(u32, [f32; 3])>>,
    /// Flora's own ferns by tile: x, z, turn and height (m).
    ferns: HashMap<(i32, i32), Vec<[f32; 4]>>,
}

fn tile_of(x: f32, z: f32) -> (i32, i32) {
    ((x / TILE).floor() as i32, (z / TILE).floor() as i32)
}

impl Land {
    fn empty(perches: Arc<[Vec<Perch>]>) -> Self {
        Self {
            h: vec![0.0; 4],
            n: 2,
            size: 1.0,
            canopy: vec![0.0; 4],
            canopy_n: 2,
            solid: HashMap::new(),
            rocks: HashMap::new(),
            perches,
            plants: HashMap::new(),
            ferns: HashMap::new(),
        }
    }

    fn of(forest: &Forest, canopy: &[f32], canopy_n: usize, perches: Arc<[Vec<Perch>]>) -> Self {
        let mut land = Self {
            h: forest.terrain.h.clone(),
            n: forest.terrain.n,
            size: forest.terrain.size,
            canopy: canopy.to_vec(),
            canopy_n,
            ..Self::empty(perches)
        };
        for (id, p) in forest.plants.iter().enumerate() {
            if matches!(p.life, Life::Gone) {
                continue;
            }
            let (x, z, scale) = (p.pos.x, p.pos.z, forest.scale_of(p));
            land.plants.entry(tile_of(x, z)).or_default().push((id as u32, p.pos.to_array()));
            if p.species as usize == species::FIRST_UNDERSTORY {
                if matches!(p.life, Life::Growing) {
                    let height = forest.archs[p.arch as usize].height * scale;
                    land.ferns.entry(tile_of(x, z)).or_default().push([x, z, p.yaw, height]);
                }
            } else if (p.species as usize) < species::FIRST_UNDERSTORY {
                let r = forest.archs[p.arch as usize].trunk_radius * scale;
                land.solid(x, z, r * 1.25 + 0.02);
            }
        }
        for r in &forest.rocks {
            land.solid(r.pos.x, r.pos.z, r.radius * 0.88);
            land.rocks.entry(tile_of(r.pos.x, r.pos.z)).or_default().push(*r);
        }
        land
    }

    fn solid(&mut self, x: f32, z: f32, r: f32) {
        let (lo, hi) = (tile_of(x - r, z - r), tile_of(x + r, z + r));
        for tz in lo.1..=hi.1 {
            for tx in lo.0..=hi.0 {
                self.solid.entry((tx, tz)).or_default().push([x, z, r]);
            }
        }
    }

    /// The coarse mesh at a point, with its own triangle split: `base_height` in draw.wgsl.
    fn base(&self, x: f32, z: f32) -> f32 {
        let cell = self.size / (self.n - 1) as f32;
        let (gx, gz) = ((x + self.size * 0.5) / cell, (z + self.size * 0.5) / cell);
        let at = |dx: i32, dz: i32| {
            let i = |g: f32, d: i32| (g.floor() as i32 + d).clamp(0, self.n as i32 - 1) as usize;
            self.h[i(gz, dz) * self.n + i(gx, dx)]
        };
        let (fx, fz) = (fract(gx), fract(gz));
        if fx + fz <= 1.0 {
            at(0, 0) + fx * (at(1, 0) - at(0, 0)) + fz * (at(0, 1) - at(0, 0))
        } else {
            at(1, 1) + (1.0 - fx) * (at(0, 1) - at(1, 1)) + (1.0 - fz) * (at(1, 0) - at(1, 1))
        }
    }

    /// Middle of the detail mesh for an eye there: `detail_center` in draw.wgsl.
    fn middle(&self, eye: [f32; 2]) -> [f32; 2] {
        let cell = self.size / (self.n - 1) as f32;
        eye.map(|v| (v / cell + 0.5).floor() * cell)
    }

    /// Canopy cover, 0..1, read as the texture is.
    fn canopy(&self, x: f32, z: f32) -> f32 {
        let n = self.canopy_n;
        let g = |v: f32| ((v / self.size + 0.5) * n as f32 - 0.5).clamp(0.0, n as f32 - 1.001);
        let (gx, gz) = (g(x), g(z));
        let (ix, iz) = (gx as usize, gz as usize);
        let at = |i: usize, j: usize| self.canopy[j * n + i];
        let a = at(ix, iz) + (at(ix + 1, iz) - at(ix, iz)) * fract(gx);
        let b = at(ix, iz + 1) + (at(ix + 1, iz + 1) - at(ix, iz + 1)) * fract(gx);
        a + (b - a) * fract(gz)
    }
}

/// The ground of one tile, on the corners of the detail mesh.
struct Patch<'a> {
    land: &'a Land,
    corner: [f32; 2],
    relief: Vec<f32>,
    solid: &'a [[f32; 3]],
}

impl<'a> Patch<'a> {
    fn new(land: &'a Land, tile: (i32, i32)) -> Self {
        let corner = [tile.0 as f32 * TILE, tile.1 as f32 * TILE];
        let step = TILE / STEPS as f32;
        let relief = (0..=STEPS)
            .flat_map(|j| (0..=STEPS).map(move |i| (i, j)))
            .map(|(i, j)| relief(corner[0] + i as f32 * step, corner[1] + j as f32 * step))
            .collect();
        Self { land, corner, relief, solid: land.solid.get(&tile).map_or(&[], Vec::as_slice) }
    }

    /// Relief at a point of the tile, and its slope.
    fn relief(&self, x: f32, z: f32) -> (f32, [f32; 2]) {
        let step = TILE / STEPS as f32;
        let g = |v: f32, c: f32| ((v - c) / step).clamp(0.0, STEPS as f32 - 1e-3);
        let (gx, gz) = (g(x, self.corner[0]), g(z, self.corner[1]));
        let (i, j) = (gx as usize, gz as usize);
        let at = |i: usize, j: usize| self.relief[j * (STEPS + 1) + i];
        let (fx, fz) = (fract(gx), fract(gz));
        let (h00, h10, h01, h11) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
        if fx + fz <= 1.0 {
            let (dx, dz) = (h10 - h00, h01 - h00);
            (h00 + fx * dx + fz * dz, [dx / step, dz / step])
        } else {
            let (dx, dz) = (h11 - h01, h11 - h10);
            (h11 - (1.0 - fx) * dx - (1.0 - fz) * dz, [dx / step, dz / step])
        }
    }

    /// How far it is to the nearest trunk or rock (m).
    fn clear(&self, x: f32, z: f32) -> f32 {
        self.solid.iter().map(|s| (x - s[0]).hypot(z - s[1]) - s[2]).fold(1e3, f32::min)
    }

    /// Puts a thing on the ground, `lean` of its slope followed.
    fn thing(&self, r: &mut Rng, kind: u32, x: f32, z: f32, scale: f32, lean: f32, reach: f32) -> Thing {
        let (relief, slope) = self.relief(x, z);
        let base = self.land.base(x, z);
        let e = 0.05;
        let sx = slope[0] + (self.land.base(x + e, z) - base) / e;
        let sz = slope[1] + (self.land.base(x, z + e) - base) / e;
        let k = 1.0 / (1.0 + lean * lean * (sx * sx + sz * sz)).sqrt();
        Thing {
            kind,
            foot: [x, base, z],
            relief,
            up: [-lean * sx * k, k, -lean * sz * k],
            yaw: r.range(0.0, TAU),
            scale,
            tone: r.f(),
            sat: 0.05,
            seed: r.next_u32(),
            reach,
            rank: r.f(),
        }
    }
}

fn tile_rng(tile: (i32, i32), salt: u64) -> Rng {
    let k = (tile.0 as u32 as u64) << 32 | u64::from(tile.1 as u32);
    let mut r = Rng::new(k.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ salt);
    r.next_u32();
    r
}

/// Reach of a thing whose kind stands in full to `near` and is gone at `far` (m).
fn reach(r: &mut Rng, near: f32, far: f32) -> f32 {
    near + (far - near) * r.f().powi(2)
}

/// The small things of one tile: a carpet that is only there close by.
const SMALL_REACH: f32 = 13.0;
/// Upper bound on moss perches sampled per boulder so large rocks never spawn thousands of tufts.
const MAX_ROCK_MOSS_PERCHES: usize = 650;
/// Shadow-cascade LOD bias (`2^-3.5 ≈ 0.0884`): forces ferns to LOD 3 (308 tris) while culling
/// flat sub-texel ground clutter (moss, fallen leaves, sorrel, mushrooms, twigs) from the
/// 4.4 cm/texel near sun map.
const SHADOW_LOD_BIAS: f32 = 3.5;

/// Moss on the shoulders of a rock: thick in the shade, none on steep sides or in the open.
fn rock_moss(land: &Land, rock: &Rock, r: &mut Rng, out: &mut Vec<Thing>) {
    let canopy = land.canopy(rock.pos.x, rock.pos.z);
    let damp = smooth(0.10, 0.55, canopy);
    let m = stand(rock, 0.0);
    let Some(perches) = land.perches.get(usize::from(rock.arch)) else { return };
    // about as many to the square metre as on the ground, capped for large boulders
    let n = (rock.radius * rock.radius * 7.0 * 240.0 * damp) as usize;
    let lift = relief_floor([rock.pos.x, rock.pos.z], rock.radius * 0.7, |_, _| 1.0);
    for p in &perches[..n.min(MAX_ROCK_MOSS_PERCHES).min(perches.len())] {
        let turn = |v: [f32; 3]| [0, 1, 2].map(|k| m[k][0] * v[0] + m[k][1] * v[1] + m[k][2] * v[2]);
        let at = turn(p.at);
        // normals of a stretched shape go the other way
        let (wide, tall) = (2.0 * rock.radius, m[1][1]);
        let q = turn([p.normal[0] / (wide * wide), p.normal[1] / (tall * tall), p.normal[2] / (wide * wide)]);
        let l = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt().max(1e-9);
        let q = q.map(|v| v * l);
        let (x, z) = (rock.pos.x + at[0], rock.pos.z + at[2]);
        let patch = fbm2(x * 1.3 + 9.0, z * 1.3 + at[1] * 0.9, 3) * 2.0;
        let want = smooth(0.30, 0.75, q[1]) * smooth(0.40, 0.54, patch + 0.16 * damp + 0.08 * q[1]);
        if want <= 0.3 || r.f() > want {
            continue;
        }
        let k = 1.0 / (q[0] * q[0] + (q[1] + 0.3).powi(2) + q[2] * q[2]).sqrt();
        out.push(Thing {
            kind: kind::MOSS,
            foot: [x, rock.pos.y + at[1] - 0.003, z],
            relief: lift,
            up: [q[0] * k, (q[1] + 0.3) * k, q[2] * k],
            yaw: r.range(0.0, TAU),
            scale: r.range(1.6, 3.2) * 1.25 * (0.5 + 0.5 * want),
            tone: want,
            sat: 0.1,
            seed: r.next_u32(),
            reach: reach(r, 5.0, 12.0),
            rank: r.f(),
        });
    }
}

/// The least the ground is raised within `radius` of a place, `left` of it being left there.
fn relief_floor(at: [f32; 2], radius: f32, left: impl Fn(f32, f32) -> f32) -> f32 {
    [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        .map(|d| [at[0] + d[0] * radius, at[1] + d[1] * radius])
        .iter()
        .map(|p| relief(p[0], p[1]) * left(p[0], p[1]))
        .fold(f32::MAX, f32::min)
}

fn small(land: &Land, tile: (i32, i32)) -> Vec<Thing> {
    let g = Patch::new(land, tile);
    let mut r = tile_rng(tile, 1);
    let mut out = Vec::new();
    let area = TILE * TILE;
    let spot = |r: &mut Rng| (g.corner[0] + TILE * r.f(), g.corner[1] + TILE * r.f());
    for _ in 0..(area * 190.0) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        let clear = g.clear(x, z);
        // it climbs onto the feet of trunks and rocks
        let want = moss(x, z, canopy).max(smooth(0.35, 0.0, clear) * smooth(0.05, 0.3, canopy) * 0.8);
        // a mat with an edge, not single tufts
        if want > 0.30 && r.f() < want + 0.2 && clear > -0.05 {
            let s = r.range(2.2, 4.2) * 1.22 * (0.55 + 0.45 * want);
            let far = reach(&mut r, 4.0, 11.0);
            let mut t = g.thing(&mut r, kind::MOSS, x, z, s, 1.0, far);
            t.tone = want;
            t.sat = 0.10;
            out.push(t);
        }
    }
    for rock in land.rocks.get(&tile).map_or(&[][..], Vec::as_slice) {
        rock_moss(land, rock, &mut r, &mut out);
    }
    for _ in 0..(area * 95.0) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        let want = smooth(0.10, 0.55, canopy) * (1.0 - 0.75 * moss(x, z, canopy));
        if r.f() < want && g.clear(x, z) > 0.03 {
            let kind = if r.f() < 0.35 { kind::OAK_LEAF } else { kind::LEAF };
            let s = r.range(0.9, 1.7) * 1.15;
            let far = reach(&mut r, 6.0, SMALL_REACH);
            let mut t = g.thing(&mut r, kind, x, z, s, 1.0, far);
            let k = 0.45;
            let tilt = [t.up[0] + r.range(-k, k), t.up[1], t.up[2] + r.range(-k, k)];
            let l = 1.0 / (tilt[0] * tilt[0] + tilt[1] * tilt[1] + tilt[2] * tilt[2]).sqrt();
            t.up = tilt.map(|v| v * l);
            t.foot[1] += r.range(0.004, 0.022);
            out.push(t);
        }
    }
    for _ in 0..(area * 30.0) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        let bed = smooth(0.52, 0.64, fbm2(x * 0.8 + 31.0, z * 0.8, 2) * 2.0) * smooth(0.12, 0.4, canopy);
        if r.f() < bed && g.clear(x, z) > 0.05 {
            let s = r.range(1.3, 2.3);
            let far = reach(&mut r, 6.0, SMALL_REACH);
            out.push(g.thing(&mut r, kind::SORREL, x, z, s, 0.8, far));
        }
    }
    for _ in 0..(area * 0.5) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        if r.f() < 0.35 * canopy && g.clear(x, z) > 0.08 && moss(x, z, canopy) > 0.3 {
            let s = r.range(1.2, 2.4);
            out.push(g.thing(&mut r, kind::MUSHROOMS, x, z, s, 0.0, SMALL_REACH));
        }
    }
    out
}

/// The larger things of one tile: grass, ferns and dead twigs.
const LARGE_REACH: f32 = 50.0;

fn large(land: &Land, tile: (i32, i32)) -> Vec<Thing> {
    let g = Patch::new(land, tile);
    let mut r = tile_rng(tile, 2);
    let mut out = Vec::new();
    let area = TILE * TILE;
    let spot = |r: &mut Rng| (g.corner[0] + TILE * r.f(), g.corner[1] + TILE * r.f());
    for _ in 0..(area * 26.0) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        // meadows where the sky is open, a few tussocks in the shade
        let tuft = fbm2(x * 0.5 + 12.0, z * 0.5 + 3.0, 2) * 2.0;
        let want = (1.0 - smooth(0.15, 0.60, canopy)) * smooth(0.10, 0.42, tuft) + 0.05 * smooth(0.45, 0.6, tuft);
        if r.f() < want && g.clear(x, z) > 0.10 {
            let s = r.range(1.5, 3.4) * (0.75 + 0.5 * tuft);
            let far = reach(&mut r, 12.0, 44.0);
            out.push(g.thing(&mut r, kind::GRASS, x, z, s, 0.3, far));
        }
    }
    for _ in 0..(area * 2.5) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        if r.f() < 0.2 + 0.8 * canopy && g.clear(x, z) > 0.10 {
            let s = r.range(1.0, 3.2);
            let far = reach(&mut r, 12.0, 26.0);
            let mut t = g.thing(&mut r, kind::TWIG, x, z, s, 1.0, far);
            t.foot[1] += 0.006 * s;
            out.push(t);
        }
    }
    // young ferns between the grown ones
    for _ in 0..(area * 1.2) as usize {
        let (x, z) = spot(&mut r);
        let canopy = land.canopy(x, z);
        let bed = smooth(0.50, 0.66, fbm2(x * 0.13 + 2.0, z * 0.13 + 2.0, 3) * 2.0) * smooth(0.15, 0.5, canopy);
        if r.f() < bed && g.clear(x, z) > 0.25 {
            let which = kind::FERN + r.next_u32() % 3;
            let s = r.range(0.7, 1.5);
            let far = reach(&mut r, 18.0, FERN_NEAR);
            out.push(g.thing(&mut r, which, x, z, s, 0.4, far));
        }
    }
    for &[x, z, yaw, height] in land.ferns.get(&tile).map_or(&[][..], Vec::as_slice) {
        if g.clear(x, z) > 0.10 {
            let which = kind::FERN + r.next_u32() % 3;
            let mut t = g.thing(&mut r, which, x, z, (height / FERN_HEIGHT).clamp(0.8, 2.3), 0.3, FERN_NEAR);
            t.yaw = yaw;
            out.push(t);
        }
    }
    out
}

/// Height of one of Flora's ferns that a model at scale 1 stands for (m).
const FERN_HEIGHT: f32 = 0.45;

/// How much of a kind is left at this time of year.
fn share(kind: u32, light: &Light) -> f32 {
    let snow = light.season[3];
    match kind {
        kind::MOSS => 1.0 - 0.98 * snow,
        kind::LEAF | kind::OAK_LEAF => (0.55 + 0.45 * light.litter) * (1.0 - 0.97 * snow),
        kind::SORREL => (1.0 - snow) * (1.0 - 0.7 * light.season[2]),
        kind::GRASS => 1.0 - 0.86 * snow,
        kind::MUSHROOMS => (1.0 - snow) * (0.25 + 0.75 * light.season[2]),
        kind::TWIG => 1.0 - 0.7 * snow,
        _ => 1.0 - 0.97 * snow,
    }
}

type Tiles = HashMap<(i32, i32), Vec<Thing>>;

pub struct Floor {
    scatter: ScatterRenderer,
    perches: Arc<[Vec<Perch>]>,
    land: Land,
    small: Tiles,
    large: Tiles,
    /// Eye and season the present things were chosen for.
    made_for: Option<([f32; 2], [f32; 3])>,
    /// Middle of the detail mesh the plants were last raised for, and which plants those are.
    raised_for: Option<[f32; 2]>,
    raised: Vec<(u32, f32)>,
    count: usize,
}

impl std::fmt::Debug for Floor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Floor").field("things", &self.count).finish_non_exhaustive()
    }
}

/// What the floor's light is read from.
#[derive(Debug)]
pub struct LightViews<'a> {
    pub frame: &'a wgpu::Buffer,
    pub frame_size: u64,
    pub canopy: &'a wgpu::TextureView,
    pub canopy_sampler: &'a wgpu::Sampler,
    pub shadow: &'a wgpu::TextureView,
    pub shadow_sampler: &'a wgpu::Sampler,
}

/// The material the scatter renderer is given: Flora's light with its own frame block renamed.
#[must_use]
pub fn material_wgsl() -> String {
    let flora = |src: &str| src.replace("struct Frame {", "struct FloraFrame {").replace("frame.", "flora.");
    format!(
        "{UNDERGROWTH_WGSL}\n{}\n{}\n{}\n{}",
        foreplay_quarry::ROCK_LOOK_WGSL,
        flora(include_str!("shaders/common.wgsl")),
        flora(include_str!("shaders/light.wgsl")),
        include_str!("shaders/floor.wgsl"),
    )
}

/// Flora's light and sun maps, for the scatter renderers that draw into its picture.
#[derive(Debug)]
pub struct SharedLight {
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    targets: Vec<wgpu::TextureFormat>,
    samples: u32,
}

impl SharedLight {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        targets: &[wgpu::TextureFormat],
        samples: u32,
        views: &LightViews<'_>,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vf, ty, count: None };
        let tex = |sample_type, view_dimension| wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flora floor light"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(views.frame_size),
                }),
                entry(1, tex(wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2)),
                entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(3, tex(wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array)),
                entry(4, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            ],
        });
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flora floor light"),
            layout: &layout,
            entries: &[
                bind(0, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: views.frame,
                    offset: 0,
                    size: wgpu::BufferSize::new(views.frame_size),
                })),
                bind(1, wgpu::BindingResource::TextureView(views.canopy)),
                bind(2, wgpu::BindingResource::Sampler(views.canopy_sampler)),
                bind(3, wgpu::BindingResource::TextureView(views.shadow)),
                bind(4, wgpu::BindingResource::Sampler(views.shadow_sampler)),
            ],
        });
        Self { layout, group, targets: targets.to_vec(), samples }
    }

    /// A renderer for `protos` in Flora's main pass, with `depth_views` sun maps.
    pub fn renderer(
        &self,
        device: &wgpu::Device,
        protos: &[ScatterPrototype],
        depth_views: u32,
    ) -> Result<ScatterRenderer, ScatterError> {
        ScatterRenderer::with_options(device, protos, &material_wgsl(), &ScatterOptions {
            output: ScatterOutput::SharedPass {
                targets: &self.targets,
                samples: self.samples,
                reversed_depth: true,
            },
            depth_format: wgpu::TextureFormat::Depth32Float,
            depth_view_format: wgpu::TextureFormat::Depth32Float,
            depth_views,
            extra_layout: Some(&self.layout),
        })
    }

    pub fn bind(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(3, &self.group, &[]);
    }
}

impl Floor {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        light: &SharedLight,
        perches: Vec<Vec<Perch>>,
    ) -> Result<Self, ScatterError> {
        let mut scatter = light.renderer(device, &prototypes(), 1)?;
        let perches: Arc<[Vec<Perch>]> = perches.into();
        scatter.set_instances(device, &[])?;
        scatter.set_sway(queue, &sways())?;
        Ok(Self {
            scatter,
            land: Land::empty(perches.clone()),
            perches,
            small: Tiles::new(),
            large: Tiles::new(),
            made_for: None,
            raised_for: None,
            raised: Vec::new(),
            count: 0,
        })
    }

    /// The forest has changed: trees grew or fell, the canopy opened or closed.
    pub fn set_forest(&mut self, forest: &Forest, canopy: &[f32], canopy_n: usize) {
        self.land = Land::of(forest, canopy, canopy_n, self.perches.clone());
        self.small.clear();
        self.large.clear();
        self.made_for = None;
        self.raised_for = None;
        self.raised.clear();
    }

    /// Stands Flora's trees and shrubs near the eye on the banks and hummocks that are drawn
    /// there. Returns the plants to move, each with its new height; empty when none need to.
    pub fn raise(&mut self, eye: [f32; 3]) -> Vec<(u32, f32)> {
        let middle = self.land.middle([eye[0], eye[2]]);
        if self.raised_for == Some(middle) {
            return Vec::new();
        }
        self.raised_for = Some(middle);
        let mut moves: HashMap<u32, f32> = self.raised.drain(..).collect();
        let (lo, hi) = (
            tile_of(middle[0] - DETAIL_HALF, middle[1] - DETAIL_HALF),
            tile_of(middle[0] + DETAIL_HALF, middle[1] + DETAIL_HALF),
        );
        for t in (lo.1..=hi.1).flat_map(|z| (lo.0..=hi.0).map(move |x| (x, z))) {
            for &(id, [x, y, z]) in self.land.plants.get(&t).map_or(&[][..], Vec::as_slice) {
                let left = relief_left(middle, x, z);
                if left > 0.0 {
                    moves.insert(id, y + relief(x, z) * left);
                    self.raised.push((id, y));
                }
            }
        }
        moves.into_iter().collect()
    }

    /// Height of the drawn ground above the coarse one around `at`: the least within `radius` (m).
    #[must_use]
    pub fn relief_under(&self, eye: [f32; 3], at: [f32; 2], radius: f32) -> f32 {
        let middle = self.land.middle([eye[0], eye[2]]);
        relief_floor(at, radius, |x, z| relief_left(middle, x, z))
    }

    /// Chooses what is near `eye` in this season, when that has changed.
    pub fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, eye: [f32; 3], light: &Light) {
        self.scatter.set_wind(Wind {
            velocity: [light.wind[0] * light.wind[2] * 3.0, light.wind[1] * light.wind[2] * 3.0],
            gusts: light.gusts[2],
            time: light.time,
            drift: [light.gusts[0], light.gusts[1]],
        });
        let season = [light.season[2], light.season[3], light.litter];
        if let Some((at, then)) = self.made_for {
            let moved = (at[0] - eye[0]).hypot(at[1] - eye[2]) > STRIDE;
            let turned = season.iter().zip(&then).any(|(a, b)| (a - b).abs() > 0.04);
            if !moved && !turned {
                return;
            }
        }
        let list = self.things([eye[0], eye[2]], light);
        self.count = list.len();
        self.scatter.set_instances(device, &list).expect("every kind has a prototype");
        self.scatter.set_sway(queue, &sways()).expect("one sway for each prototype");
        self.made_for = Some(([eye[0], eye[2]], season));
    }

    fn things(&mut self, eye: [f32; 2], light: &Light) -> Vec<ScatterInstance> {
        let mut out = Vec::new();
        let middle = self.land.middle(eye);
        let half = self.land.size * 0.5;
        let shares: [f32; kind::COUNT] = std::array::from_fn(|k| share(k as u32, light));
        for (tiles, far, make) in [
            (&mut self.small, SMALL_REACH, small as fn(&Land, (i32, i32)) -> Vec<Thing>),
            (&mut self.large, LARGE_REACH, large),
        ] {
            let near = |t: &(i32, i32), far: f32| {
                let d = |k: i32, e: f32| ((k as f32 + 0.5) * TILE - e).abs() - TILE * 0.5;
                d(t.0, eye[0]).max(0.0).hypot(d(t.1, eye[1]).max(0.0)) < far
            };
            tiles.retain(|t, _| near(t, far * 1.5));
            let (lo, hi) = (tile_of(eye[0] - far, eye[1] - far), tile_of(eye[0] + far, eye[1] + far));
            let inside = |t: &(i32, i32)| {
                let c = |k: i32| k as f32 * TILE >= -half && (k + 1) as f32 * TILE <= half;
                c(t.0) && c(t.1)
            };
            let seen: Vec<(i32, i32)> = (lo.1..=hi.1)
                .flat_map(|z| (lo.0..=hi.0).map(move |x| (x, z)))
                .filter(|t| near(t, far) && inside(t))
                .collect();
            let missing: Vec<(i32, i32)> = seen.iter().filter(|t| !tiles.contains_key(t)).copied().collect();
            if !missing.is_empty() {
                let land = &self.land;
                let workers = std::thread::available_parallelism().map_or(2, usize::from).min(8);
                let made: Vec<_> = std::thread::scope(|s| {
                    let jobs: Vec<_> = missing
                        .chunks(missing.len().div_ceil(workers))
                        .map(|part| s.spawn(move || part.iter().map(|&t| (t, make(land, t))).collect::<Vec<_>>()))
                        .collect();
                    jobs.into_iter().flat_map(|j| j.join().expect("a tile of the floor")).collect()
                });
                tiles.extend(made);
            }
            for t in seen.iter().flat_map(|t| &tiles[t]) {
                let d = (t.foot[0] - eye[0]).hypot(t.foot[2] - eye[1]);
                if d > t.reach || t.rank > shares[t.kind as usize] {
                    continue;
                }
                let y = t.foot[1] + t.relief * relief_left(middle, t.foot[0], t.foot[2]);
                // it shrinks away instead of vanishing
                let size = t.scale * smooth(0.0, 1.0, (t.reach - d) / (0.12 * t.reach)).max(0.25);
                out.push(ScatterInstance {
                    m: place(t.up, t.yaw, size, [t.foot[0], y, t.foot[2]]),
                    proto: t.kind,
                    seed: t.seed,
                    a: t.tone,
                    sat: t.sat,
                });
            }
        }
        out
    }

    /// Picks what the camera and the near sun map see.
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera: &ScatterCamera,
        sun: Mat4,
    ) {
        self.scatter.encode_cull(queue, enc, camera, &ScatterLight::default());
        let shade = ScatterCamera { view_proj: sun.to_cols_array_2d(), ..*camera };
        self.scatter.encode_cull_view(queue, enc, 1, &shade, SHADOW_LOD_BIAS);
    }

    /// Draws into the main pass. Every bind group must be set again after it.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, light: &SharedLight) {
        light.bind(pass);
        self.scatter.draw(pass);
    }

    /// Draws into the near sun map. Every bind group must be set again after it.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.scatter.draw_depth(pass, 1);
    }

    /// How many things are on the floor now.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Env;
    use bevy_math::Vec3;

    /// A square kilometre of rolling ground with a closed canopy in the west and a meadow in
    /// the east, one thick trunk and one rock.
    fn land() -> Land {
        let n = 257;
        let mut land = Land::empty(Vec::new().into());
        land.size = 1024.0;
        land.n = n;
        land.h = (0..n * n).map(|i| ((i % n) as f32 * 0.7).sin() * 2.0 + ((i / n) as f32 * 0.4).cos() * 3.0).collect();
        land.canopy_n = 256;
        land.canopy = (0..256 * 256).map(|i| if i % 256 < 128 { 0.8 } else { 0.0 }).collect();
        land.solid(-12.0, 3.0, 0.6);
        let rock = Rock { pos: Vec3::new(-20.0, 0.0, -6.0), yaw: 1.0, radius: 2.0, height: 1.5, arch: 0 };
        land.solid(rock.pos.x, rock.pos.z, rock.radius * 0.88);
        land.plants.insert(tile_of(-12.0, 3.0), vec![(7, [-12.0, 1.0, 3.0])]);
        land
    }

    fn all_near(land: &Land, x: i32) -> Vec<Thing> {
        (-8..8)
            .flat_map(|z| (x..x + 8).map(move |x| (x, z)))
            .flat_map(|t| small(land, t).into_iter().chain(large(land, t)))
            .collect()
    }

    #[test]
    fn nothing_grows_in_trunks_and_rocks() {
        let things = all_near(&land(), -8);
        assert!(things.len() > 10_000, "only {} things", things.len());
        for t in &things {
            for (x, z, r) in [(-12.0, 3.0, 0.6), (-20.0, -6.0, 1.76)] {
                let d = (t.foot[0] - x).hypot(t.foot[2] - z);
                assert!(d > r - 0.051, "kind {} stands {d} m from the middle of a solid of {r} m", t.kind);
            }
        }
    }

    #[test]
    fn shade_has_moss_and_leaves_and_the_meadow_has_grass() {
        let land = land();
        let count = |x, k| all_near(&land, x).iter().filter(|t| t.kind == k).count();
        assert!(count(-9, kind::MOSS) > 20 * count(1, kind::MOSS).max(1));
        assert!(count(-9, kind::LEAF) > 20 * count(1, kind::LEAF).max(1));
        assert!(count(1, kind::GRASS) > 5 * count(-9, kind::GRASS));
    }

    #[test]
    fn a_place_always_has_the_same_things() {
        let land = land();
        let look = |t| small(&land, t).iter().map(|t| (t.foot, t.seed)).collect::<Vec<_>>();
        assert_eq!(look((-3, 2)), look((-3, 2)));
        assert_ne!(look((-3, 2)), look((-3, 3)));
    }

    #[test]
    fn things_stand_on_the_detail_mesh() {
        // on a corner of the mesh the patch has the height of the shader's own formula
        let land = land();
        let g = Patch::new(&land, (-2, 1));
        let step = TILE / STEPS as f32;
        for k in 0..STEPS {
            let (x, z) = (-8.0 + k as f32 * step, 4.0 + 2.0 * step);
            assert!((g.relief(x, z).0 - relief(x, z)).abs() < 2e-3);
        }
        // and the coarse mesh passes through its own samples
        let i = |v: i32| (v + 128) as usize;
        assert!((land.base(-8.0, 12.0) - land.h[i(3) * land.n + i(-2)]).abs() < 1e-4);
    }

    #[test]
    fn snow_buries_the_carpet_and_autumn_brings_leaves() {
        let at = |season, snow| Env { season, snow_weather: snow, ..Env::default() }.light();
        let (summer, autumn) = (at(0.35, false), at(0.66, false));
        assert!(share(kind::LEAF, &autumn) > share(kind::LEAF, &summer));
        let mut white = summer;
        white.season[3] = 1.0;
        assert!(share(kind::MOSS, &white) < 0.2 && share(kind::SORREL, &white) == 0.0);
    }

    #[test]
    fn prototypes_and_shadow_cull_drop_subtexel_clutter_while_keeping_ferns() {
        let protos = prototypes();
        foreplay_tessera_scatter::validate_prototypes(&protos).expect("strictly falling floor min_px");
        // Wide orthographic box covering [-100, 100]^2 x [-50, 50] so only `min_px` selects LODs.
        let wide_vp = [
            [0.01, 0.0, 0.0, 0.0],
            [0.0, 0.01, 0.0, 0.0],
            [0.0, 0.0, 0.01, 0.0],
            [0.0, 0.0, 0.5, 1.0],
        ];
        let at = |proto, scale, dist| ScatterInstance {
            m: place([0.0, 1.0, 0.0], 0.0, scale, [0.0, 0.0, dist]),
            proto,
            seed: 1,
            a: 0.5,
            sat: 0.05,
        };
        let instances = [
            at(kind::MOSS, 3.5, 4.0),
            at(kind::LEAF, 1.5, 4.0),
            at(kind::OAK_LEAF, 1.5, 4.0),
            at(kind::FERN, 1.5, 4.0),
            at(kind::FERN, 1.5, 15.0),
            at(kind::SORREL, 1.8, 4.0),
            at(kind::GRASS, 2.4, 4.0),
            at(kind::MUSHROOMS, 1.8, 4.0),
            at(kind::TWIG, 2.0, 4.0),
        ];
        let main_cam = ScatterCamera { view_proj: wide_vp, position: [0.0; 3], proj_scale: 750.0 };
        let main_lods = foreplay_tessera_scatter::select_cpu(&protos, &instances, &main_cam);
        for (idx, &lod) in main_lods.iter().enumerate() {
            assert!(lod.is_some_and(|l| l > 0), "instance {idx} expected non-LOD0 main pick, got {lod:?}");
        }
        let shadow_cam = ScatterCamera {
            proj_scale: main_cam.proj_scale * (-SHADOW_LOD_BIAS).exp2(),
            ..main_cam
        };
        let sh_lods = foreplay_tessera_scatter::select_cpu(&protos, &instances, &shadow_cam);
        // Flat sub-texel ground clutter drops completely in sh0; ferns cast coarsest LOD 3 shadows.
        for idx in [0, 1, 2, 5, 6, 7, 8] {
            assert_eq!(sh_lods[idx], None, "sub-texel clutter instance {idx} leaked into sh0");
        }
        assert_eq!(sh_lods[3], Some(3), "near fern must stay alive on LOD 3 in sh0");
        assert_eq!(sh_lods[4], Some(3), "mid-range fern must stay alive on LOD 3 in sh0");
    }

    #[test]
    fn rock_moss_is_capped_on_large_boulders() {
        let mut land = land();
        let perches: Vec<Perch> = (0..9000)
            .map(|k| {
                let a = k as f32 * 2.4;
                let rad = 0.45 * (k as f32 / 9000.0).sqrt();
                Perch { at: [a.cos() * rad, 0.5, a.sin() * rad], normal: [0.0, 1.0, 0.0] }
            })
            .collect();
        land.perches = vec![perches].into();
        let boulder = Rock { pos: Vec3::new(-20.0, 0.0, -6.0), yaw: 0.3, radius: 2.5, height: 2.0, arch: 0 };
        let mut r = Rng::new(42);
        let mut out = Vec::new();
        rock_moss(&land, &boulder, &mut r, &mut out);
        assert!(!out.is_empty(), "large shaded boulder must keep mossy cap");
        assert!(out.len() <= MAX_ROCK_MOSS_PERCHES, "boulder spawned {} tufts (> {MAX_ROCK_MOSS_PERCHES})", out.len());
    }

    /// Relief and moss on the graphics card, by the shader's own code, against the twins here.
    #[test]
    fn the_shader_raises_the_ground_as_far() {
        let Ok((device, queue)) = crate::render::FloraRenderer::headless() else {
            eprintln!("no graphics adapter: skipped");
            return;
        };
        let draw = include_str!("shaders/draw.wgsl");
        let from = draw.find("fn relief(").expect("relief");
        let to = draw.find("fn detail_vertex(").expect("detail_vertex");
        let source = format!(
            "{}\n{}\n@group(0) @binding(0) var<uniform> frame: Frame;\n\
             @group(0) @binding(1) var<storage, read_write> out: array<vec2<f32>>;\n\
             const DETAIL_HALF: f32 = 1e6;\nfn detail_center() -> vec2<f32> {{ return vec2<f32>(0.0); }}\n{}\n\
             @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
             let p = vec2<f32>(f32(g.x % 64u) * 7.31 - 230.0, f32(g.x / 64u) * 5.17 - 160.0);\n\
             out[g.x] = vec2<f32>(relief(p), floor_moss(p, 0.7)); }}",
            foreplay_ground::WIND_WGSL,
            include_str!("shaders/common.wgsl"),
            &draw[from..to],
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let n = 4096usize;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
        };
        let out = buffer(n as u64 * 8, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let back = buffer(n as u64 * 8, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(n as u32 / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &back, 0, n as u64 * 8);
        queue.submit([enc.finish()]);
        back.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let view = back.slice(..).get_mapped_range().expect("mapped");
        let got: &[[f32; 2]] = bytemuck::cast_slice(&view);
        let off = (0..n)
            .filter(|&i| {
                let (x, z) = ((i % 64) as f32 * 7.31 - 230.0, (i / 64) as f32 * 5.17 - 160.0);
                (got[i][0] - relief(x, z)).abs() > 0.005 || (got[i][1] - moss(x, z, 0.7)).abs() > 0.05
            })
            .count();
        // a hash may fall on the other side of a whole number once in a while
        assert!(off * 200 < n, "{off} of {n} places differ");
    }
}
