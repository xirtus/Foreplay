//! Port of `src/scene/groves.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! indexed plant templates in metres (palms, fan thickets, sea grape, marram,
//! river ferns and bracken) and the seeded placement of every coastal and
//! river-bank plant. Vertex colours are linear and include the occlusion at
//! leaf bases and inside the crowns.
//!
//! All arithmetic is `f64` in the upstream order; arrays that are
//! `Float32Array`s upstream are stored as `f32`.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::approx_constant, clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop, clippy::manual_range_contains)]
use super::js_math::{atan2, cos, hypot2, hypot3, pow, sin, Lcg};
use super::noise::value_noise;
use super::terrain::headwaters::{channel, UPPER_REACH};
use super::terrain::rock_clearance::rock_clearance;
use std::f64::consts::PI;

/// `heightAt(x, z)` of the rendered terrain.
pub type HeightAt<'a> = &'a dyn Fn(f64, f64) -> f64;

#[inline]
fn sq(x: f64) -> f64 {
    x * x
}

/// One placed plant instance (`{ x, y, z, yaw, size, height, bracken? }`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plant {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    pub size: f64,
    pub height: f64,
    /// Scrub only: `true` draws the second foliage template (`bracken`/sea grape).
    /// `None` is the JS `undefined`.
    pub bracken: Option<bool>,
    /// uw5-canopy (live build): `p.forest` (cloud-forest tree), `p.upland`
    /// (upland brush), `p.canopy` (coastal tree). Always false for src.
    pub forest: bool,
    pub upland: bool,
    pub canopy: bool,
}

/// `plant().mesh()`: an indexed template.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlantMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<f32>,
    pub indices: Vec<u32>,
    /// uw5-canopy (live): `leafUV` as pushed by `point` (vertex, t, side, seed).
    pub leaf_uv: Vec<f64>,
    /// uw5-canopy (live): the palm stem's `barkUV` (u, v per stem vertex).
    pub bark_uv: Vec<f32>,
    /// uw5-canopy (live): `closeLeaves`, the near cut drawn inside 13 m (22 m for the forest).
    pub close_leaves: Option<Box<PlantMesh>>,
    /// uw5-canopy (live): `ribs` / `roots` of a close cut (`fitLeaves`).
    pub ribs: Vec<u32>,
    pub roots: Vec<u32>,
}

/// Result of [`build_groves`] / [`build_river_groves`] (and input of
/// [`settle_groves`] / [`grove_contact`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Groves {
    pub palms: Vec<Plant>,
    pub scrub: Vec<Plant>,
    pub grass: Vec<Plant>,
    pub close: PlantMesh,
    pub distant: PlantMesh,
    pub thicket: PlantMesh,
    pub low_thicket: PlantMesh,
    pub marram: PlantMesh,
    pub bracken: PlantMesh,
    pub low_bracken: PlantMesh,
    /// uw5-canopy: the live build's cloud forest, upland brush and coastal trees.
    pub canopy: Option<super::groves_live::CanopyTemplates>,
    /// uw5-canopy: `groves.fallen`, the leaf-litter contact list `uploadScenery` stores.
    pub fallen: Option<Vec<f64>>,
}

const DUNE: [f64; 4] = [-50.8, 112.0, 25.4, 16.0];
const BANK: [f64; 4] = [-19.0, 4.0, 38.0, 19.0];

/// `GROVE_AO_WGSL`: exact upstream text (`shaders/grove_ao.wgsl`).
pub const GROVE_AO_WGSL: &str = include_str!("../../shaders/grove_ao.wgsl");

/// `groveContact({ palms, scrub, grass }, inland)`: the 256x128 RGBA contact
/// shade strips sampled by `groveAO` (four strips, one per channel).
pub fn grove_contact(groves: &Groves, inland: bool) -> Vec<f32> {
    grove_contact_for(groves, inland, crate::build::Build::Src)
}

/// uw5-canopy: `groveContact` of either build (live: 19 m dune strip, wider
/// scrub and darker grass contacts).
pub fn grove_contact_for(groves: &Groves, inland: bool, build: crate::build::Build) -> Vec<f32> {
    let live = build.is_live();
    let mut mask = vec![0.0f32; 256 * 128 * 4];
    let dune = if live { [DUNE[0], DUNE[1], DUNE[2], 19.0] } else { DUNE };
    let [west, north, w, h] = if inland { BANK } else { dune };
    let width = if inland { w } else { 4.0 * w };
    let depth = if inland { 4.0 * h } else { h };
    let dx = w / 254.0;
    let dz = h / 126.0;
    let mut shade = |x: f64, z: f64, radius: f64, strength: f64| {
        let u = x - west;
        let v = z - north;
        if u < -radius || v < -radius || u > width + radius || v > depth + radius {
            return;
        }
        for c in 0..4usize {
            let x0 = if inland { 0.0 } else { w * c as f64 };
            let z0 = if inland { h * c as f64 } else { 0.0 };
            let left = 0f64.max(((u - x0 - radius) / dx).floor());
            let right = 255f64.min(((u - x0 + radius) / dx + 0.5).ceil());
            let bottom = 0f64.max(((v - z0 - radius) / dz).floor());
            let top = 127f64.min(((v - z0 + radius) / dz + 0.5).ceil());
            let mut j = bottom;
            while j <= top {
                let b = z0 + (j - 0.5) * dz;
                let row = 1.0 - pow((b - v) / radius, 2.0);
                let mut i = left;
                while i <= right {
                    let a = x0 + (i - 0.5) * dx;
                    let t = row - pow((a - u) / radius, 2.0);
                    if t > 0.0 {
                        let fade = 0f64.max(1f64.min(a - dx).min(width - a - dx).min(b - dz).min(depth - b - dz));
                        let k = 4 * (j as usize * 256 + i as usize) + c;
                        let s = strength * t * t * t * fade;
                        let m = mask[k] as f64;
                        mask[k] = 0.72f64.min(m + (1.0 - m) * s) as f32;
                    }
                    i += 1.0;
                }
                j += 1.0;
            }
        }
    };
    for p in &groves.palms {
        let offset = 0.16 * p.size;
        shade(p.x + offset * cos(p.yaw), p.z - offset * sin(p.yaw), 1.18 * p.size, 0.74);
    }
    for p in &groves.scrub {
        if inland && p.y > 5.0 {
            continue;
        }
        let (r, k) = if live { (1.24, 0.36) } else { (1.4, 0.27) }; // uw5-canopy
        shade(p.x, p.z, (if inland { 0.99 } else { r }) * p.size, if inland { 0.55 } else { k });
        if !inland {
            for i in 0..3 {
                let angle = 2.4 * i as f64 - p.yaw;
                shade(p.x + 0.37 * p.size * cos(angle), p.z + 0.37 * p.size * sin(angle), 0.55 * p.size, 0.48);
            }
        }
    }
    for p in &groves.grass {
        if live {
            shade(p.x, p.z, 0.18 + 0.22 * p.size, 0.82);
        } else {
            shade(p.x, p.z, 0.18 + 0.25 * p.size, 0.54);
        }
    }
    mask
}

/// `palmSoil(heightAt, x, z, size, height, yaw)`: the whole root flare is on
/// soil and the leaning trunk clears the next terrace.
fn palm_soil(height_at: HeightAt, x: f64, z: f64, size: f64, height: f64, yaw: f64) -> bool {
    let y = height_at(x, z);
    let radius = 0.53 * size;
    for i in 0..8 {
        let a = i as f64 * PI / 4.0;
        let ground = height_at(x + radius * cos(a), z + radius * sin(a));
        if ground <= 0.0 || (y - ground).abs() > (0.43 * height).min(0.79 * radius) {
            return false;
        }
    }
    let dx = size * cos(yaw);
    let dz = -size * sin(yaw);
    height_at(x + 0.8 * dx, z + 0.8 * dz) < y + 1.1 * height
        && height_at(x + 1.66 * dx, z + 1.66 * dz) < y + 4.0 * height
        && height_at(x + 2.15 * dx, z + 2.15 * dz) < y + 8.0 * height
}

/// `riverPalmBench(heightAt, x, y, z, size)`: a level alluvial bench.
fn river_palm_bench(height_at: HeightAt, x: f64, y: f64, z: f64, size: f64) -> bool {
    if y <= 0.72 || y > 5.0 {
        return false;
    }
    let radius = 1f64.max(1.25 * size);
    for j in 0..12 {
        let a = j as f64 * PI / 6.0;
        let outer = height_at(x + radius * cos(a), z + radius * sin(a));
        if outer <= 0.0 || (outer - y).abs() > radius {
            return false;
        }
    }
    true
}

/// `settleGroves(groves, heightAt, positions, models, inland = false, meshes)`:
/// run once all rock transforms are known. Moves blocked palms to nearby
/// pockets, drops blocked scrub and grass, and (coast) sorts by cell.
pub fn settle_groves(
    groves: &mut Groves,
    height_at: HeightAt,
    positions: &[f32],
    models: &[f32],
    inland: bool,
    meshes: Option<&[&[f32]]>,
) {
    settle_groves_for(groves, height_at, positions, models, inland, meshes, crate::build::Build::Src)
}

/// uw5-canopy: `settleGrovesSteps` of either build. `Live` keeps moved palms
/// out of the river (`riverRoom`), runs `fitLeaves` and bins by 12 m cells.
pub fn settle_groves_for(
    groves: &mut Groves,
    height_at: HeightAt,
    positions: &[f32],
    models: &[f32],
    inland: bool,
    meshes: Option<&[&[f32]]>,
    build: crate::build::Build,
) {
    let live = build.is_live();
    let clear = rock_clearance(positions, models, meshes);
    let fits = |p: &Plant| {
        let dx = 2.15 * p.size * cos(p.yaw);
        let dz = -2.15 * p.size * sin(p.yaw);
        clear.clear(p.x, p.y, p.z, 0.5 * p.size + 0.2, 11.3 * p.height, dx, dz)
    };
    let palms = &mut groves.palms;
    let mut sheltered = Vec::new();
    let mut count = 0;
    for k in 0..palms.len() {
        let p = palms[k];
        if fits(&p) && (!inland || river_palm_bench(height_at, p.x, p.y, p.z, p.size)) {
            palms[count] = p;
            count += 1;
        } else {
            sheltered.push(p);
        }
    }
    palms.truncate(count);
    for p in sheltered {
        for i in 1..=24 {
            let a = p.yaw + i as f64 * 2.39996;
            let d = (i as f64).sqrt() * 1.25;
            let x = p.x + cos(a) * d;
            let z = p.z + sin(a) * d;
            let y = height_at(x, z);
            if (y - p.y).abs() > 2.4 || y < (if inland { 0.72 } else { 1.55 }) {
                continue;
            }
            if inland && !river_palm_bench(height_at, x, y, z, p.size) {
                continue;
            }
            if !inland && z > 114.0 && z < 132.0 && (x - 12.0).abs() < 3.0 {
                continue;
            }
            let moved = Plant { x, y, z, ..p };
            if live && !inland && !super::groves_live::river_room(&moved, false) {
                continue; // uw5-canopy
            }
            if !fits(&moved) || !palm_soil(height_at, x, z, p.size, p.height, p.yaw) {
                continue;
            }
            if palms.iter().any(|q| sq(q.x - x) + sq(q.z - z) < 12.0) {
                continue;
            }
            palms.push(moved);
            break;
        }
    }
    groves.scrub.retain(|p| clear.clear(p.x, p.y, p.z, (if inland { 0.25 } else { 0.53 }) * p.size + 0.07, p.height, 0.0, 0.0));
    if inland {
        for p in &mut groves.scrub {
            if p.bracken.is_none() {
                p.bracken = Some(fern_species(p.x, p.y, p.z));
            }
        }
    }
    groves.grass.retain(|p| clear.clear(p.x, p.y, p.z, 0.27 * p.size + 0.04, 0.55 * p.height, 0.0, 0.0));
    if !inland {
        let by_cell = |span: f64| {
            move |a: &Plant, b: &Plant| {
                let dz = (a.z / span).floor() - (b.z / span).floor();
                let d = if dz != 0.0 { dz } else { (a.x / span).floor() - (b.x / span).floor() };
                d.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
            }
        };
        if live {
            super::groves_live::fit_leaves(groves, height_at); // uw5-canopy
        }
        groves.palms.sort_by(by_cell(32.0));
        groves.scrub.sort_by(by_cell(if live { 12.0 } else { 64.0 }));
        groves.grass.sort_by(by_cell(if live { 12.0 } else { 16.0 }));
    }
}

/// `plant()`: the shared template builder.
#[derive(Default)]
pub(crate) struct Geo {
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
    indices: Vec<u32>,
    leaf_uv: Vec<f64>, // uw5-canopy
}

impl Geo {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn point(&mut self, x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, color: [f64; 3], light: f64) -> u32 {
        let i = (self.positions.len() / 3) as u32;
        self.positions.extend([x as f32, y as f32, z as f32]);
        let length = hypot3(nx, ny, nz);
        self.normals.extend([(nx / length) as f32, (ny / length) as f32, (nz / length) as f32]);
        self.colors.extend([(color[0] * light) as f32, (color[1] * light) as f32, (color[2] * light) as f32]);
        i
    }
    /// uw5-canopy: live `point(..., t, side, seed)`, which also records `leafUV`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn leaf(&mut self, x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, color: [f64; 3], light: f64, t: f64, side: f64, seed: f64) -> u32 {
        let i = self.point(x, y, z, nx, ny, nz, color, light);
        self.leaf_uv.extend([i as f64, t, side, seed]);
        i
    }
    pub(crate) fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend([a, b, c, c, d, a]);
    }
    pub(crate) fn cap(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c]);
    }
    pub(crate) fn mesh(self) -> PlantMesh {
        PlantMesh { positions: self.positions, normals: self.normals, colors: self.colors, indices: self.indices, leaf_uv: self.leaf_uv, ..Default::default() }
    }
}

/// `bend(t)` of the palm trunk.
fn palm_bend(t: f64) -> f64 {
    3.45 * t - 1.34 * t * t + 0.31 * sin(t * PI)
}

/// `palm(detailed)`: the leaning trunk with scars and root collar, and the
/// 18-frond crown.
fn palm(detailed: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(130);
    let mut blade = Lcg::new(239);
    let mut scar = Lcg::new(591);
    let sides: u32 = if detailed { 8 } else { 5 };
    let levels: u32 = if detailed { 36 } else { 5 };
    let bark = [0.221, 0.164, 0.117];
    for j in 0..=levels {
        let lower = detailed && (3..=20).contains(&j);
        let pair = if lower { (j / 3) as f64 } else { (j as f64 / 2.0).ceil() };
        let groove = if lower { j % 3 == 1 } else { detailed && j % 2 == 1 };
        let lip = lower && j % 3 == 2;
        let mut t = (j as f64 + if groove { 0.74 } else { 0.0 }) / levels as f64;
        if detailed && (j == 1 || j == 2) {
            t = if groove { 0.072 } else { 0.079 };
        } else if lower {
            let centre = 0.10 + 0.055 * (pair - 1.0) + 0.006 * sin(4.7 * pair);
            t = centre + if groove { 0.0 } else if lip { 0.004 } else { -0.006 };
        } else if detailed && j > 20 {
            t = 0.375 + 0.625 * (pair - 10.0) / 8.0 + (if pair < 18.0 { 0.009 * sin(4.7 * pair) } else { 0.0 })
                - if groove { 0.006 } else { 0.0 };
        }
        let y = 11.5 * t - 0.5;
        let r = 0.25 - 0.13 * t + 0.204 * pow(1.0 - t, 10.0) + 0.24 * pow(t, 12.0);
        let k = 0.54 + 0.53 * t - 0.86 * pow(t, 5.0);
        let slope = (0.85 * cos(t * PI) + 3.45 - 2.68 * t) / 11.5;
        for i in 0..sides {
            let a = i as f64 * PI * 2.0 / sides as f64;
            let x = cos(a);
            let z = sin(a);
            let wear = 0.62 + 0.24 * sin(2.0 * a + pair * 1.77) + 0.12 * cos(a - pair * 2.4);
            let ridge = if groove { -wear } else if lip { wear } else { 0.0 };
            let grain = 0.11 * cos(3.0 * a + t * 3.6) + 0.08 * sin(a + t * 13.7);
            let height = y + 0.052 * cos(a - pair * 2.4) + 0.018 * scar.next() - if j != 0 { 0.0 } else { 0.11 };
            let radius = r * (0.974 + 0.04 * scar.next() + 0.039 * ridge + 0.062 * grain);
            let stain = 1.0 + ridge * (if groove { if lower { 0.54 } else { 0.24 } } else { 0.16 });
            let light = k * (0.91 + grain + 0.17 * scar.next()) * stain * if j != 0 { 1.0 } else { 0.26 };
            let p = geo.point(palm_bend(t) + x * radius, height, z * radius, x, 0.039 + 0.31 * ridge - x * slope, z, bark, light);
            if j == 0 {
                continue;
            }
            let q = (i + 1) % sides + j * sides;
            if !detailed || j > 1 {
                geo.quad(p - sides, p, q, q - sides);
            }
        }
    }
    if detailed {
        let mut root = Lcg::new(23);
        for i in 0..sides {
            let next = (i + 1) % sides;
            let a = (i as f64 + 0.35 + root.next() * 0.3) * PI * 2.0 / sides as f64;
            let x = cos(a);
            let z = sin(a);
            let reach = 0.46 + 0.055 * root.next();
            let toe = geo.point(x * reach, -0.65, z * reach, x, 0.12, z, bark, 0.14);
            let rise = 0.015 + 0.13 * root.next();
            let r = 0.395 + 0.024 * root.next() - 0.18 * rise;
            let light = 0.29 + root.next() * 0.18;
            let knee = geo.point(palm_bend((rise + 0.5) / 11.5) + x * r, rise, z * r, x, 0.21, z, bark, light);
            geo.quad(i, i + sides, knee, toe);
            geo.cap(i + sides, next + sides, knee);
            geo.quad(toe, knee, next + sides, next);
        }
    }

    let fronds = 18;
    let steps: u32 = if detailed { 14 } else { 8 };
    for j in 0..fronds {
        let age = j as f64 / (fronds - 1) as f64;
        let a = j as f64 * 2.39996 + random.next() * 0.39;
        let dx = cos(a);
        let dz = sin(a);
        let size = 1.48 + 3.43 * sin(age * 2.72) + random.next() * 0.39;
        let lift = 5.4 - 4.95 * age + random.next() * 0.58;
        let curl = 1.65 + 2.78 * age + random.next() * 0.48;
        let twist = (random.next() - 0.5) * 0.83;
        let sweep = (random.next() - 0.5) * 0.94;
        let folded = 0f64.max(1.0 - age * 4.4);
        let width = (0.6 + random.next() * 0.26) * (1.0 - 0.41 * folded);
        let taper = (if detailed { 0.62 } else { 0.58 }) + 0.42 * folded;
        let green = if age > 0.95 {
            [0.135, 0.10, 0.048]
        } else {
            [
                0.037 + 0.038 * pow(1.0 - age, 2.0),
                0.079 + 0.064 * (1.0 - age) + 0.041 * random.next(),
                0.038 + 0.009 * age,
            ]
        };
        let leaf = |geo: &mut Geo, t: f64, side: f64, light: f64, sag: f64| {
            let r = size * t;
            let fold = folded * (1.0 - 0.52 * t);
            let y = 11.14 - age * 0.43 + lift * t - curl * t * t - side.abs() * (0.53 - 0.87 * fold) + side * twist * t
                - sag * (1.0 - fold);
            let slope = (2.0 * curl * t - lift) / size;
            let z = side + sweep * t * t;
            let roll = (0.87 - 1.62 * fold) * side - twist * t;
            let color = if side.abs() < 0.08 { [green[0] * 1.35, green[1] * 1.05, green[2] * 0.82] } else { green };
            geo.point(
                palm_bend(1.0) + r * dx - z * dz,
                y,
                r * dz + z * dx,
                slope * dx - roll * dz,
                1.0,
                slope * dz + roll * dx,
                color,
                light * (0.24 + 0.87 * t.sqrt()),
            )
        };
        let (mut left, mut right) = (0u32, 0u32);
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            if !detailed {
                if i != 0 {
                    let mid = leaf(&mut geo, 0f64.max((i as f64 - 1.49) / steps as f64), 0.0, 0.91, 0.0);
                    let spine = leaf(&mut geo, t, 0.0, 1.13, 0.0);
                    let w = width * pow(sin((i as f64 - 0.5) * PI / steps as f64), taper);
                    let side = -w * (0.67 + blade.next() * 0.44);
                    let sag = 0.12 * blade.next();
                    let l = leaf(&mut geo, t + w * 0.082, side, 0.67, sag);
                    let side = w * (0.68 + blade.next() * 0.47);
                    let sag = 0.16 * blade.next();
                    let r = leaf(&mut geo, t + w * 0.096, side, 0.88, sag);
                    geo.cap(mid, l, spine);
                    geo.cap(mid, spine, r);
                }
                continue;
            }
            let rib = 0.016 + 0.052 * (1.0 - t);
            let l = leaf(&mut geo, t, -rib, 1.28, 0.0);
            let r = leaf(&mut geo, t, rib, 1.05, 0.0);
            if i != 0 {
                geo.quad(left, l, r, right);
                for s in [-1.0f64, 1.0] {
                    let fan = sin((i as f64 - 0.5) * PI / steps as f64);
                    let spread = width * (0.64 + blade.next() * 0.51) * pow(fan, taper);
                    let forward = spread * (0.066 + 0.12 * t + blade.next() * 0.068);
                    let sag = spread * (0.07 + blade.next() * 0.44);
                    let light = 0.76 + blade.next() * 0.41;
                    let tip = leaf(&mut geo, t + forward, spread * s, light, sag);
                    let along = t + forward - (0.31 + blade.next() * 0.38) / steps as f64;
                    let light = 0.61 + blade.next() * 0.4;
                    let base = leaf(&mut geo, along, spread * s * 0.76, light, sag * 0.53);
                    geo.quad(if s < 0.0 { left } else { right }, if s < 0.0 { l } else { r }, tip, base);
                }
            }
            left = l;
            right = r;
        }
    }
    geo.mesh()
}

/// `leafTint(color, t, across, age)`: warm midrib, cooler flanks, dry margin.
fn leaf_tint(color: [f64; 3], t: f64, across: f64, age: f64) -> [f64; 3] {
    let edge = 1f64.min(across.abs());
    let rib = pow(1.0 - edge, 3.0) * (1.0 - t * t);
    let wear = age * pow(t, 4.0);
    [
        color[0] * (1.0 + 0.51 * rib) + 0.046 * wear,
        color[1] * (1.0 - 0.14 * edge - 0.22 * wear),
        color[2] * (1.0 - 0.19 * rib - 0.26 * wear),
    ]
}

/// `thicket(detailed)`: three staggered fans of four blades.
fn thicket(detailed: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(33);
    let mut blade = Lcg::new(649);
    let palette = [[0.073, 0.131, 0.044], [0.038, 0.110, 0.055], [0.051, 0.115, 0.042], [0.041, 0.101, 0.051]];
    for j in 0..3usize {
        let jf = j as f64;
        let dx = cos(2.4 * jf) * 0.37;
        let dz = sin(2.4 * jf) * 0.37;
        let root = geo.point(dx, -0.27, dz, dx, 0.41, dz, palette[3], 0.085);
        for i in 0..4usize {
            let fi = i as f64;
            let a = fi * PI / 2.0 + jf * 2.53 + random.next() * 0.68;
            let x = cos(a);
            let z = sin(a);
            let length = 1.3 + random.next() * 0.73 + 0.12 * jf;
            let tip_y = 1.46 + 0.91 * random.next() - jf * 0.41 - fi * 0.19;
            let arch = 0.39 + random.next() * 0.65;
            let light = (0.84 + random.next() * 0.45) * (1.0 - jf * 0.13);
            let width = 0.208 + random.next() * 0.219;
            let twist = random.next() - 0.5;
            let curve = random.next() * 0.98 - 0.49;
            let color = palette[(i + j * 3) % palette.len()];
            let leaf = |geo: &mut Geo, t: f64, side: f64, k: f64| {
                let r = t * length;
                let w = width * side;
                let cross = w + curve * t * t;
                let sag = w.abs() * (0.28 + 0.21 * t) - twist * w * 1.32 * t;
                let y = -0.27 + (tip_y + 0.27) * t + 4.0 * t * (1.0 - t) * arch - sag;
                let roll = side * (0.46 + 0.32 * t) - twist * 1.32 * t;
                let slope = (4.0 * arch * (2.0 * t - 1.0) - tip_y - 0.27 + 0.21 * w.abs() - 1.32 * twist * w
                    - 2.0 * t * curve * roll)
                    / length;
                let tint = leaf_tint(color, t, side, (jf + 0.52 * fi) / 3.56);
                geo.point(
                    dx + x * r + z * cross,
                    y,
                    dz + z * r - x * cross,
                    slope * x + z * roll,
                    1.0,
                    slope * z - x * roll,
                    tint,
                    light * k,
                )
            };
            let point = leaf(&mut geo, 1.0, 0.18 * twist, 0.93);
            let turn = if twist < 0.0 { -1.0 } else { 1.0 };
            if !detailed {
                let t = 0.77 + blade.next() * 0.1;
                let side = turn * (0.36 + blade.next() * 0.24);
                let lip = leaf(&mut geo, t, side, 0.85);
                let l = leaf(&mut geo, 0.48, turn, 0.64);
                let r = leaf(&mut geo, 0.58, -turn, 0.83);
                geo.cap(root, l, r);
                geo.quad(l, lip, point, r);
                continue;
            }
            let mid = leaf(&mut geo, 0.59 + blade.next() * 0.06, 0.0, 1.13);
            let neck = if j < 2 { leaf(&mut geo, 0.29, turn * 0.32, 0.46) } else { root };
            let other = if j == 0 { leaf(&mut geo, 0.29, -turn * 0.32, 0.46) } else { root };
            if j == 0 {
                geo.cap(root, neck, other);
            }
            if j < 2 {
                geo.cap(neck, mid, other);
            }
            for side in [turn, -turn] {
                let t = 0.50 + blade.next() * 0.08;
                let s = side * (0.68 + blade.next() * 0.14);
                let wide = leaf(&mut geo, t, s, 0.78);
                let t = 0.76 + blade.next() * 0.06;
                let s = side * (0.43 + blade.next() * 0.11);
                let lip = leaf(&mut geo, t, s, 0.88);
                geo.cap(if side == turn { neck } else { other }, wide, mid);
                geo.quad(mid, wide, lip, point);
            }
        }
    }
    geo.mesh()
}

/// `marram()`: 16 folded dune-grass blades from one buried point.
fn marram() -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(773);
    for i in 0..16 {
        let age = i as f64 / 15.0;
        let a = i as f64 * 2.39996 + random.next() * 0.43;
        let dx = cos(a);
        let dz = sin(a);
        let h = 0.52 + random.next() * 0.29 - 0.22 * age;
        let r = 0.067 * age + 0.042 * random.next();
        let bend = 0.062 + 0.21 * age + 0.093 * random.next();
        let fall = 0.88 * age * age;
        let color = if random.next() > age * 0.65 { [0.145, 0.207, 0.062] } else { [0.32, 0.248, 0.082] };
        let width = 0.012 + 0.012 * random.next();
        let twist = 1.56 * (random.next() - 0.5);
        let sun = 0.81 + 0.33 * random.next();
        for j in 0..=3 {
            let t = j as f64 / 3.0;
            let d = r + bend * t * t;
            let w = width * (1.0 - t * t);
            let x = dx * d + 0.096 * t * t;
            let z = dz * d;
            let y = h * (t + fall * t * (0.58 - t)) - 0.093;
            let nx = cos(a + twist * t);
            let nz = sin(a + twist * t);
            let k = sun * (0.061 + 1.07 * t);
            let l = geo.point(x + nz * w, y, z - nx * w, nx, t, nz, color, k);
            if j == 3 {
                geo.cap(l - 2, l - 1, l);
                break;
            }
            geo.point(x - nz * w, y, z + nx * w, nx, t, nz, color, 1.16 * k);
            if j != 0 {
                geo.quad(l - 2, l - 1, l + 1, l);
            }
        }
    }
    geo.mesh()
}

/// `rootGrass(grass, mesh, heightAt)`: sink each tuft so every buried blade
/// root stays below the ground after yaw and scale.
fn root_grass(grass: &mut [Plant], mesh: &PlantMesh, height_at: HeightAt) {
    let p = &mesh.positions;
    let roots: Vec<usize> = (0..p.len()).step_by(3).filter(|&i| p[i + 1] < 0.0).collect();
    for g in grass {
        let c = g.size * cos(g.yaw);
        let s = g.size * sin(g.yaw);
        for &j in &roots {
            let (px, py, pz) = (p[j] as f64, p[j + 1] as f64, p[j + 2] as f64);
            let x = g.x + c * px + s * pz;
            let z = g.z - s * px + c * pz;
            g.y = g.y.min(height_at(x, z) - py * g.height - 0.012);
        }
    }
}

/// `seaGrape(detailed)`: broad wind-pruned shrubs (coastal second slot).
fn sea_grape(detailed: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut random = Lcg::new(2481);
    let mut tips = Lcg::new(72);
    let tints = [[0.062, 0.139, 0.041], [0.031, 0.088, 0.047], [0.096, 0.141, 0.033]];
    for i in 0..3usize {
        let fi = i as f64;
        let x = cos(fi * 2.4);
        let z = sin(fi * 2.4);
        let tint = tints[i];
        let h = 1.63 - 0.23 * fi;
        let root = geo.point(0.37 * x, -0.27, 0.37 * z, x, 0.17, z, tint, 0.089);
        for j in 0..4usize {
            let a = j as f64 * PI * 0.5 + fi * 1.78 + random.next() * 0.77;
            let u = cos(a);
            let v = sin(a);
            let span = 1.15 + random.next() * 0.84 + fi * 0.16;
            let reach = h * (0.64 + 0.55 * random.next());
            let width = 0.21 + random.next() * 0.24;
            let sag = 0.29 + random.next() * 0.57;
            let light = 0.79 + random.next() * 0.39;
            let tip_y = 0.18f64.max(reach - sag);
            let arch = reach + 0.08 - 0.5 * (tip_y - 0.27);
            let leaf = |geo: &mut Geo, t: f64, across: f64, k: f64| {
                let r = span * t;
                let w = width * across;
                let y = -0.27 * (1.0 - t) + tip_y * t + 4.0 * t * (1.0 - t) * arch - 0.37 * w.abs();
                let slope = (4.0 * arch * (2.0 * t - 1.0) - tip_y - 0.27) / span;
                geo.point(
                    0.37 * x + u * r - v * w,
                    y,
                    0.37 * z + v * r + u * w,
                    slope * u - v * w,
                    1.0,
                    slope * v + u * w,
                    leaf_tint(tint, t, across, fi * 0.35),
                    light * k,
                )
            };
            let l = leaf(&mut geo, 0.46 + 0.17 * random.next(), -1.0, 0.73);
            let r = leaf(&mut geo, 0.51 + 0.15 * random.next(), 1.0, 0.8);
            let tip = leaf(&mut geo, 1.0, 0.0, 0.87);
            if !detailed {
                geo.cap(root, l, tip);
                geo.cap(root, tip, r);
                continue;
            }
            let mid = leaf(&mut geo, 0.65, 0.05, 1.09);
            let t = 0.77 + 0.07 * tips.next();
            let across = (if j % 2 == 1 { 1.0 } else { -1.0 }) * (0.53 + 0.15 * tips.next());
            let lip = leaf(&mut geo, t, across, 0.88);
            geo.cap(root, l, mid);
            geo.cap(root, mid, r);
            geo.quad(mid, if j % 2 == 1 { r } else { l }, lip, tip);
            geo.cap(mid, tip, if j % 2 == 1 { l } else { r });
        }
    }
    geo.mesh()
}

/// `windwardGroves(heightAt, palms, scrub, grass)`: thin the high outer
/// ridges, then plant the east-facing mainland contour, strand palms and the
/// shelter apron on the spit.
fn windward_groves(height_at: HeightAt, palms: &mut Vec<Plant>, scrub: &mut Vec<Plant>, grass: &mut Vec<Plant>) {
    let mut random = Lcg::new(39615);
    let mut n = 0;
    for k in 0..scrub.len() {
        let p = scrub[k];
        if p.y > 7.0 && (p.z < 70.0 || p.x < -110.0 || p.x > 240.0) {
            let crowded = scrub[..n].iter().any(|q| sq(q.x - p.x) + sq(q.z - p.z) < pow(0.84 * (p.size + q.size), 2.0));
            if crowded {
                continue;
            }
        }
        scrub[n] = p;
        n += 1;
    }
    scrub.truncate(n);

    macro_rules! range {
        ($lo:expr, $hi:expr) => {{
            let (lo, hi): (f64, f64) = ($lo, $hi);
            lo + random.next() * (hi - lo)
        }};
    }
    // `shrub(x, z, size, height, bracken)`: arguments are evaluated by the caller first.
    let shrub = |random: &mut Lcg, scrub: &mut Vec<Plant>, x: f64, z: f64, size: f64, height: f64, bracken: bool| {
        let y = height_at(x, z);
        if y < 1.65 || y > 38.0 {
            return;
        }
        let yaw = random.next() * 6.28;
        scrub.push(Plant { x, z, y: y - 0.18 * height, yaw, size, height, bracken: Some(bracken), forest: false, upland: false, canopy: false });
    };
    let mut z = -115.0;
    while z < 157.0 {
        let shelter = value_noise(z * 0.058, 8.0, 263);
        let level = 2.97 - 0.62 * shelter + range!(-0.39, 0.32);
        let mut x = 325.0;
        while x > 243.0 && height_at(x, z) < level {
            x -= 1.0;
        }
        if x > 243.0 {
            let fan = range!(0.72, 1.43);
            if shelter > -0.58 {
                let sx = x + range!(-1.0, 3.4);
                let h = fan * range!(0.52, 0.86);
                shrub(&mut random, scrub, sx, z, fan, h, shelter > -0.13);
            }
            let width = range!(1.04, 2.11);
            let sx = x - range!(1.6, 5.64);
            let sz = z + range!(-1.25, 1.25);
            let h = width * range!(0.69, 1.14);
            shrub(&mut random, scrub, sx, sz, width, h, true);
            let tall = range!(1.67, 2.83);
            let sx = x - range!(5.0, 12.72);
            let sz = z + range!(-2.0, 2.0);
            let h = tall * range!(0.76, 1.26);
            shrub(&mut random, scrub, sx, sz, tall, h, true);
            if shelter > 0.12 {
                let sx = x - range!(16.0, 34.0);
                let sz = z + range!(-5.0, 5.0);
                let size = range!(1.67, 3.15);
                let h = range!(2.11, 4.62);
                shrub(&mut random, scrub, sx, sz, size, h, true);
            }
            if z < -26.0 && z > -83.0 && shelter > -0.39 {
                for _ in 0..3 {
                    let u = x + range!(2.0, 7.0);
                    let v = z + range!(-1.42, 1.42);
                    let y = height_at(u, v);
                    if y > 1.4 {
                        let yaw = range!(0.0, 6.28);
                        let size = range!(0.91, 1.68);
                        let height = range!(0.61, 1.53);
                        grass.push(Plant { x: u, y, z: v, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
                    }
                }
            }
        }
        z += range!(2.8, 5.52);
    }
    for [u, v] in [[289.0, -57.0], [299.0, -45.0], [299.0, 27.0], [291.0, 62.0], [302.0, 81.0], [307.0, 105.0], [307.0, 131.0], [338.0, 152.0]] {
        for _ in 0..2 {
            let x = u + range!(-8.0, 5.0);
            let z = v + range!(-6.4, 6.4);
            let y = height_at(x, z);
            if y < 2.0 || y > (if z < -30.0 { 4.26 } else { 12.0 }) || palms.iter().any(|p| sq(p.x - x) + sq(p.z - z) < 22.0) {
                continue;
            }
            let size = range!(0.55, 1.02);
            let height = size * range!(0.86, 1.27);
            let yaw = range!(-1.19, 1.28);
            palms.push(Plant { x, y, z, size, height, yaw, bracken: None, forest: false, upland: false, canopy: false });
        }
    }
    for p in palms.iter() {
        if p.x < 292.0 || p.z < 116.0 || p.z > 165.0 {
            continue;
        }
        for j in 0..4 {
            let a = 2.4 * j as f64;
            let d = range!(0.7, 2.7);
            let size = range!(0.79, 1.52);
            let h = range!(0.61, 1.19);
            shrub(&mut random, scrub, p.x + cos(a) * d, p.z + sin(a) * d, size, h, j % 2 == 0);
        }
    }
}

/// `buildGroves(heightAt, rocks)`: the coastal palms, scrub and dune grass,
/// plus all templates. `rocks` are circular `{x, z, r}` keep-outs
/// (`covePiles.concat(coveRocks)` upstream).
pub fn build_groves(height_at: HeightAt, rocks: &[[f64; 3]]) -> Groves {
    build_groves_for(height_at, rocks, crate::build::Build::Src)
}

/// uw5-canopy: `buildGroves` of either build. `Live` inserts `coastalLayers`
/// and `coloniseRim` after `windwardGroves`, `riverRoom` and `growForest`
/// after the scrub sink, and returns the live templates.
pub fn build_groves_for(height_at: HeightAt, rocks: &[[f64; 3]], build: crate::build::Build) -> Groves {
    let live = build.is_live();
    let mut random = Lcg::new(867);
    let mut palms: Vec<Plant> = Vec::new();
    let mut scrub: Vec<Plant> = Vec::new();
    let mut grass: Vec<Plant> = Vec::new();
    let clear = |x: f64, z: f64| {
        !(z > 114.0 && z < 132.0 && (x - 12.0).abs() < 3.0) && !rocks.iter().any(|r| sq(r[0] - x) + sq(r[1] - z) < sq(r[2] + 1.2))
    };
    let sprout = |random: &mut Lcg, palms: &mut Vec<Plant>, scrub: &mut Vec<Plant>, x: f64, z: f64, scale: f64| {
        let y = height_at(x, z);
        if y < 1.55 || y > 16.0 || !clear(x, z) {
            return;
        }
        if palms.iter().any(|p| sq(p.x - x) + sq(p.z - z) < 12.0) {
            return;
        }
        let yaw = -atan2(height_at(x, z - 4.0) - height_at(x, z + 4.0), height_at(x - 4.0, z) - height_at(x + 4.0, z))
            + (random.next() - 0.5) * 2.4;
        let height = scale * (0.77 + random.next() * 0.48);
        palms.push(Plant { x, y, z, yaw, size: scale, height, bracken: None, forest: false, upland: false, canopy: false });
        for _ in 0..3 {
            let u = x + random.next() * 6.0 - 3.0;
            let v = z + random.next() * 6.0 - 3.0;
            let h = height_at(u, v);
            if h > 1.4 && clear(u, v) {
                let yaw = random.next() * 6.28;
                let size = 0.44 + random.next() * 0.77;
                let height = 0.38 + random.next() * 0.66;
                scrub.push(Plant { x: u, y: h, z: v, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
            }
        }
    };
    for x in [-72.0, -42.0, -20.0, -11.0, 12.0, 23.0, 50.0, 76.0] {
        for _ in 0..6 {
            let sx = x + random.next() * 12.0 - 6.0;
            let sz = 106.0 + random.next() * 19.0;
            let scale = 0.65 + random.next() * 0.68;
            sprout(&mut random, &mut palms, &mut scrub, sx, sz, scale);
        }
    }
    let mut i = 0;
    while i < 1200 && palms.len() < 144 {
        i += 1;
        let x = random.next() * 760.0 - 380.0;
        let z = random.next() * 710.0 - 355.0;
        let y = height_at(x, z);
        if y < 2.0 || y > 10.0 {
            continue;
        }
        for _ in 0..5 {
            let sx = x + random.next() * 24.0 - 12.0;
            let sz = z + random.next() * 24.0 - 12.0;
            let scale = 0.55 + random.next() * 0.67;
            sprout(&mut random, &mut palms, &mut scrub, sx, sz, scale);
        }
    }
    let mut seedling = Lcg::new(2397);
    let colony = |seedling: &mut Lcg, scrub: &mut Vec<Plant>, cx: f64, cz: f64, span: f64| {
        let elevation = height_at(cx, cz);
        if !(3.0..=94.0).contains(&elevation) {
            return;
        }
        let centre = seedling.next() * 6.28;
        let members = 5 + (seedling.next() * 5.0).floor() as i32;
        for j in 0..members {
            let jf = j as f64;
            let angle = centre + jf * 2.39996;
            let r = jf.sqrt() * span;
            let x = cx + r * cos(angle);
            let z = cz + r * sin(angle);
            let h = height_at(x, z);
            if h < 2.32 || !clear(x, z) {
                continue;
            }
            let size = span * (0.7 + 0.53 * seedling.next()) * (1.0 - jf * 0.038);
            let height = size * (0.67 + seedling.next() * 0.51);
            let yaw = seedling.next() * 6.28;
            scrub.push(Plant { x, z, y: h - height * 0.19, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
        }
    };
    for _ in 0..250 {
        let x = seedling.next() * 700.0 - 350.0;
        let z = seedling.next() * 630.0 - 330.0;
        if value_noise(x * 0.026, z * 0.026, 79) > -0.22 {
            let span = 1.25 + seedling.next() * 1.58;
            colony(&mut seedling, &mut scrub, x, z, span);
        }
    }
    for _ in 0..80 {
        let z = 83.0 + seedling.next() * 210.0;
        let x = 139.0 + (z - 155.0) * 0.17 + seedling.next() * 90.0;
        if value_noise(x * 0.041, z * 0.03, 72) > -0.3 {
            let span = 1.5 + seedling.next() * 1.3;
            colony(&mut seedling, &mut scrub, x, z, span);
        }
    }
    for _ in 0..185 {
        let x = random.next() * 171.0 - 82.0;
        let z = 88.0 + random.next() * 26.0;
        let y = height_at(x, z);
        let size = 0.82 + random.next() * 1.41;
        if y < 3.0 || !clear(x, z) {
            continue;
        }
        let yaw = random.next() * 6.28;
        let height = size * (0.8 + random.next() * 0.72);
        scrub.push(Plant { x, y: y - 0.5, z, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
    }
    for _ in 0..56 {
        let cx = random.next() * 116.0 - 58.0;
        let cz = random.next() * 10.0 + 117.0;
        for _ in 0..7 {
            let x = cx + random.next() * 2.9;
            let z = cz + random.next() * 1.4;
            let y = height_at(x, z);
            if y < 1.1 || y > 3.1 || !clear(x, z) {
                continue;
            }
            let yaw = random.next() * 6.28;
            let size = 0.78 + random.next();
            let height = 0.5 + random.next();
            grass.push(Plant { x, y, z, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
        }
    }
    let shoulders = [
        [-27.0, 121.0], [30.0, 119.0], [38.0, 109.0], [43.0, 121.0], [64.0, 106.0], [95.0, 117.0],
        [102.0, 136.0], [110.0, 140.0], [121.0, 135.0], [127.0, 153.0], [136.0, 168.0], [139.0, 174.0],
    ];
    for [cx, cz] in shoulders {
        for _ in 0..6 {
            let x = cx + (random.next() - 0.5) * 15.0;
            let z = cz + (random.next() - 0.5) * 12.0;
            let scale = 0.61 + random.next() * 0.42 + 0f64.max(118.0 - z) * 0.023;
            sprout(&mut random, &mut palms, &mut scrub, x, z, scale);
        }
        for _ in 0..11 {
            let x = cx + (random.next() - 0.5) * 19.0;
            let z = cz + (random.next() - 0.5) * 15.0;
            let y = height_at(x, z);
            let size = 1.0 + random.next() * 1.24;
            if y > 2.3 && y < 17.0 && clear(x, z) {
                let yaw = random.next() * 6.28;
                let height = size * (0.68 + random.next() * 0.72);
                scrub.push(Plant { x, y: y - 0.38, z, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
            }
        }
    }
    windward_groves(height_at, &mut palms, &mut scrub, &mut grass);
    if live {
        super::groves_live::after_windward(height_at, &clear, &mut palms, &mut scrub, &mut grass); // uw5-canopy
    }
    let mut kept = 0;
    for k in 0..scrub.len() {
        let mut s = scrub[k];
        let mut ground = height_at(s.x, s.z);
        for j in 0..3 {
            let angle = 2.4 * j as f64 - s.yaw;
            ground = ground.min(height_at(s.x + 0.37 * s.size * cos(angle), s.z + 0.37 * s.size * sin(angle)));
        }
        if s.y - ground > 0.56 * s.height {
            continue;
        }
        s.y = s.y.min(ground + s.height * 0.095);
        if s.y > 38.0 && s.height > 3.0 {
            let mut rim = s.y;
            for i in 0..8 {
                let a = i as f64 * PI / 4.0;
                rim = rim.min(height_at(s.x + s.size * cos(a), s.z + s.size * sin(a)));
            }
            if s.y - rim > s.size {
                continue;
            }
        }
        scrub[kept] = s;
        kept += 1;
    }
    scrub.truncate(kept);
    if live {
        // uw5-canopy: live templates and placement.
        super::groves_live::after_sink(height_at, &mut palms, &mut scrub, &mut grass);
        use super::groves_live as gl;
        let dune = gl::marram();
        root_grass(&mut grass, &dune, height_at);
        let palms = palms.into_iter().filter(|p| palm_soil(height_at, p.x, p.z, p.size, p.height, p.yaw)).collect();
        let mut close = gl::palm(true, false);
        close.close_leaves = Some(Box::new(gl::palm(true, true)));
        return Groves {
            palms,
            scrub,
            grass,
            close,
            distant: gl::palm(false, false),
            thicket: gl::thicket(true),
            low_thicket: gl::thicket(false),
            marram: dune,
            bracken: gl::sea_grape(true),
            low_bracken: gl::sea_grape(false),
            canopy: Some(gl::CanopyTemplates::build()),
            fallen: None,
        };
    }
    let dune = marram();
    root_grass(&mut grass, &dune, height_at);
    let palms = palms.into_iter().filter(|p| palm_soil(height_at, p.x, p.z, p.size, p.height, p.yaw)).collect();
    Groves {
        palms,
        scrub,
        grass,
        close: palm(true),
        distant: palm(false),
        thicket: thicket(true),
        low_thicket: thicket(false),
        marram: dune,
        bracken: sea_grape(true),
        low_bracken: sea_grape(false),
        canopy: None,
        fallen: None,
    }
}

/// `fernSpecies(x, y, z)`: true for bracken, false for the river fern.
fn fern_species(x: f64, y: f64, z: f64) -> bool {
    let habitat = value_noise(x * 0.33, (z + y) * 0.29, 937);
    let local = value_noise(x * 3.17 + y * 1.35, z * 3.13, 476);
    0.4 * habitat + 0.6 * local > (if z < 7.0 && z > -4.0 && y > 2.0 { -0.17 } else { -0.055 })
}

/// `bracken(detailed)`: slender arched fronds with divided leaflets.
fn bracken(detailed: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut rand = Lcg::new(1302);
    let mut edge = Lcg::new(1008);
    let palette = [[0.069, 0.126, 0.042], [0.039, 0.108, 0.047], [0.029, 0.081, 0.042]];
    let root = geo.point(0.0, -0.13, 0.0, 0.0, 1.0, 0.0, palette[2], 0.095);
    for i in 0..6 {
        let age = i as f64 / 5.0;
        let a = 2.4 * i as f64 + rand.next() * 0.68;
        let x = cos(a);
        let z = sin(a);
        let length = 0.87 + 0.91 * sin(age * 2.36) + rand.next() * 0.28;
        let reach = 1.22 - 1.65 * age + rand.next() * 0.21;
        let arch = 0.49 + 0.33 * rand.next();
        let sweep = (rand.next() - 0.5) * 0.84;
        let spread = 0.2 + rand.next() * 0.14;
        let color = palette[(age * 2.95).floor() as usize];
        let blade = |geo: &mut Geo, t: f64, w: f64, light: f64| {
            let d = t * length;
            let side = w + sweep * t * t;
            let h = -0.13 + t * reach + 4.0 * arch * t * (1.0 - t) - 0.38 * w.abs();
            let slope = ((8.0 * t - 4.0) * arch - reach) / length;
            geo.point(x * d - z * side, h, z * d + x * side, x * slope - z * w * 2.0, 1.0, z * slope + x * w * 2.0, color, light)
        };
        let (mut l, mut r) = (root, root);
        for j in 1..=4 {
            let t = j as f64 / 4.0;
            let mid = t - 0.125;
            let w = spread * sin(t * PI) * (if detailed { 0.26 } else { 0.82 });
            let next_l = blade(&mut geo, t, -w, 0.3 + 0.66 * t);
            let next_r = if j == 4 { next_l } else { blade(&mut geo, t, w, 0.49 + 0.76 * t) };
            if j == 1 {
                geo.cap(root, next_l, next_r);
            } else if j == 4 {
                geo.cap(l, next_l, r);
            } else {
                geo.quad(l, next_l, next_r, r);
            }
            if detailed {
                for sign in [-1.0, 1.0] {
                    let width = spread * (0.84 + 0.41 * edge.next()) * pow(sin(mid * PI), 0.71);
                    let along = (0.94 + 0.05 * edge.next()).min(t + width * (0.21 + 0.38 * edge.next()));
                    let light = 0.44 + edge.next() * 0.34;
                    let end = blade(&mut geo, along, sign * width, light);
                    if sign < 0.0 {
                        geo.cap(l, end, next_l);
                    } else {
                        geo.cap(r, next_r, end);
                    }
                }
            }
            l = next_l;
            r = next_r;
        }
    }
    if detailed {
        for side in [-1.0f64, 1.0] {
            let (mut a, mut b) = (root, root);
            for i in 0..3 {
                let x = side * (0.17 + edge.next() * 0.21);
                let z = 0.47 + i as f64 * 0.13;
                let y = 0.14 - i as f64 * (if side > 0.0 { 0.53 } else { 0.37 });
                let l = geo.point(x, y, z, 0.0, 0.3, 1.0, palette[1], 0.51);
                let r = geo.point(x + 0.036, y, z, 0.0, 0.6, 1.0, palette[1], 0.81);
                if i == 0 {
                    geo.cap(root, l, r);
                } else {
                    geo.quad(a, b, r, l);
                    let end = geo.point(x + if i == 1 { 0.23 } else { -0.18 }, y + 0.16, z + 0.14, side, 1.0, 1.0, palette[0], 0.73);
                    geo.cap(a, l, end);
                }
                a = l;
                b = r;
            }
        }
    }
    geo.mesh()
}

/// `riverFern(detailed)`: a rosette of eight folded fronds plus two vines.
fn river_fern(detailed: bool) -> PlantMesh {
    let mut geo = Geo::default();
    let mut rand = Lcg::new(707);
    let mut edge = Lcg::new(207);
    let colors = [[0.064, 0.125, 0.038], [0.037, 0.104, 0.044], [0.028, 0.084, 0.038], [0.052, 0.107, 0.035]];
    let root = geo.point(0.0, -0.13, 0.0, 0.0, 1.0, 0.0, colors[2], 0.09);
    for i in 0..8usize {
        let age = i as f64 / 7.0;
        let a = i as f64 * 2.4 + 0.78 * rand.next();
        let dx = cos(a);
        let dz = sin(a);
        let span = 0.73 + 1.12 * sin(age * 2.07) + 0.39 * rand.next();
        let lift = 1.39 - age * 2.02 + 0.44 * rand.next();
        let bow = 0.41 + 0.42 * rand.next();
        let swing = rand.next() - 0.5;
        let color = colors[i % 4];
        let roll = 1.31 * (rand.next() - 0.5);
        let width = 0.112 + 0.133 * rand.next();
        let blade = |geo: &mut Geo, t: f64, w: f64, k: f64| {
            let r = t * span;
            let u = w + swing * t * t;
            let h = -0.13 + t * lift + 4.0 * bow * t * (1.0 - t) - 0.42 * w.abs() + roll * w * t;
            let tilt = 0.55 * w / width - roll * t;
            let slope = ((8.0 * t - 4.0) * bow - lift - roll * w - 2.0 * t * swing * tilt) / span;
            geo.point(dx * r - dz * u, h, dz * r + dx * u, dx * slope - dz * tilt, 1.0, dz * slope + dx * tilt, leaf_tint(color, t, w / width, age), k)
        };
        let low = blade(&mut geo, if detailed { 0.29 } else { 0.49 }, 0.0, 0.69);
        let high = if detailed { blade(&mut geo, 0.63, 0.0, 1.13) } else { low };
        let tip = blade(&mut geo, 1.0, 0.0, 0.93);
        for sign in [-1.0, 1.0] {
            let t = (if detailed { 0.25 } else { 0.46 }) + edge.next() * 0.1;
            let w = sign * width * (if detailed { 0.36 } else { 0.88 });
            let k = 0.31 + edge.next() * 0.22;
            let l = blade(&mut geo, t, w, k);
            geo.cap(root, l, low);
            if !detailed {
                geo.cap(low, l, tip);
                continue;
            }
            let t = 0.5 + edge.next() * 0.14;
            let w = sign * width * (0.72 + 0.35 * edge.next());
            let k = 0.61 + edge.next() * 0.21;
            let h = blade(&mut geo, t, w, k);
            let t = 0.77 + 0.11 * edge.next();
            let w = sign * width * (0.32 + 0.27 * edge.next());
            let k = 0.68 + edge.next() * 0.22;
            let curl = blade(&mut geo, t, w, k);
            geo.quad(low, l, h, high);
            geo.quad(high, h, curl, tip);
        }
    }
    if detailed {
        for side in [-1.0f64, 1.0] {
            let color = if side < 0.0 { colors[1] } else { colors[3] };
            let (mut l, mut r) = (root, root);
            for j in 0..4 {
                let jf = j as f64;
                let x = side * (0.22 + 0.11 * edge.next());
                let y = 0.21 - jf * (if side < 0.0 { 0.39 } else { 0.31 });
                let z = 0.39 + 0.053 * jf + 0.09 * edge.next();
                let left = geo.point(x - 0.021, y, z, 0.0, 0.43, 1.0, color, 0.57);
                let right = geo.point(x + 0.021, y, z, 0.0, 0.43, 1.0, color, 0.72);
                if j != 0 {
                    geo.quad(l, r, right, left);
                } else {
                    geo.cap(root, right, left);
                }
                if j != 0 {
                    let end = geo.point(x + if j % 2 == 1 { 0.19 } else { -0.15 }, y - 0.03, z + 0.08, side, 1.0, 1.0, color, 0.86);
                    geo.cap(l, end, left);
                }
                l = left;
                r = right;
            }
        }
    }
    geo.mesh()
}

/// `buildRiverGroves(heightAt, riverCenter, riverHalfWidth)`: reeds, ferns
/// and palms along both banks of the valley river and its upper course.
pub fn build_river_groves(height_at: HeightAt, river_center: &dyn Fn(f64) -> f64, river_half_width: &dyn Fn(f64) -> f64) -> Groves {
    let mut random = Lcg::new(39255);
    let mut palms: Vec<Plant> = Vec::new();
    let mut scrub: Vec<Plant> = Vec::new();
    let mut grass: Vec<Plant> = Vec::new();
    macro_rules! range {
        ($a:expr, $b:expr) => {{
            let (a, b): (f64, f64) = ($a, $b);
            a + (b - a) * random.next()
        }};
    }
    // `fern(x, z, size, height, cliff = false)`; the yaw draw happens inside.
    let fern = |random: &mut Lcg, scrub: &mut Vec<Plant>, x: f64, z: f64, size: f64, height: f64, cliff: bool| {
        let y = height_at(x, z);
        if !(y > 0.08) || (z < 4.0 && x.abs() < 6.5) {
            return;
        }
        let sx = height_at(x - 0.24, z) - height_at(x + 0.24, z);
        let sz = height_at(x, z - 0.24) - height_at(x, z + 0.24);
        let yaw = atan2(sx, sz) + (-1.18 + (1.18 - -1.18) * random.next());
        let narrow = cliff || hypot2(sx, sz) > 0.84;
        let bracken = fern_species(x, y, z);
        let soil = if narrow { 0.71 + 0.24 * value_noise(x * 1.92, z - y, 721) } else { 1.0 };
        let width = 1.32f64.min(size) * soil;
        let rise = 1.38f64.min(height) * soil * if narrow { 0.81 } else { 1.0 };
        scrub.push(Plant { x, y, z, yaw, size: width, height: rise, bracken: Some(bracken), forest: false, upland: false, canopy: false });
    };
    // `canopy(x, z, size, yaw)`; the height draw happens inside.
    let canopy = |random: &mut Lcg, palms: &mut Vec<Plant>, x: f64, z: f64, size: f64, yaw: f64| {
        let y = height_at(x, z);
        if !(y > 0.72) || palms.iter().any(|p| sq(p.x - x) + sq(p.z - z) < 12.0) {
            return;
        }
        let height = size * (0.86 + (1.29 - 0.86) * random.next());
        if !palm_soil(height_at, x, z, size, height, yaw) {
            return;
        }
        palms.push(Plant { x, y, z, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
    };
    let cliff_at = |x: f64, target: f64| -> Option<f64> {
        let (mut back, mut front) = (-2.0f64, 10.0f64);
        if height_at(x, back) < target || height_at(x, front) > target {
            return None;
        }
        for _ in 0..11 {
            let z = (back + front) * 0.5;
            if height_at(x, z) > target {
                back = z;
            } else {
                front = z;
            }
        }
        Some(back)
    };

    for side in [-1.0f64, 1.0] {
        let mut z = 3.8;
        while z < 131.0 {
            let centre = river_center(z);
            let width = river_half_width(z);
            let mut d = 3f64.max(width * 0.64);
            while d < width + 15.0 && height_at(centre + side * d, z) < 0.08 {
                d += 0.4;
            }
            let bank = centre + side * d;
            let lush = value_noise(z * 0.087, side, 93);
            if lush > -0.37 {
                for _ in 0..5 {
                    let x = bank + side * range!(0.02, 1.02);
                    let v = z + range!(-0.64, 0.64);
                    let y = height_at(x, v);
                    if y > 0.026 && y < 1.45 {
                        let size = range!(0.51, 1.32);
                        let height = range!(0.65, 1.61);
                        let r = 0.19 * size;
                        let floor = y.min(height_at(x - r, v)).min(height_at(x + r, v)).min(height_at(x, v - r)).min(height_at(x, v + r));
                        if floor > 0.0 {
                            let yaw = range!(0.0, 6.28);
                            grass.push(Plant { x, y: floor, z: v, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
                        }
                    }
                }
            }
            for layer in 0..3 {
                let lf = layer as f64;
                let size = range!(0.36, 0.76) * (1.0 + lf * 1.05);
                let x = bank + side * (lf * lf * 2.7 + range!(0.58, 2.12));
                for j in 0..(if lush > 0.18 { 3 } else { 2 }) {
                    let span = j as f64 * size;
                    let fx = x + range!(-span, span);
                    let fz = z + range!(-span, span);
                    let fs = size * range!(0.72, 1.3);
                    let fh = size * range!(0.71, 1.32);
                    fern(&mut random, &mut scrub, fx, fz, fs, fh, false);
                }
            }
            if random.next() < 0.52 {
                let x = bank + side * range!(3.0, 7.0);
                let size = range!(0.57, 0.94);
                let yaw = atan2(range!(-0.86, 0.86), -side);
                canopy(&mut random, &mut palms, x, z, size, yaw);
            }
            if random.next() < 0.58 {
                let x = bank + side * range!(10.0, 22.0);
                let size = range!(0.95, 1.49);
                let yaw = range!(0.0, 6.28);
                canopy(&mut random, &mut palms, x, z, size, yaw);
            }
            z += range!(1.3, 2.5);
        }
        for _ in 0..29 {
            let x = side * range!(6.7, 32.0);
            let z = range!(-3.0, 5.0);
            let size = range!(0.29, 1.33);
            for _ in 0..3 {
                let fx = x + range!(-1.0, 1.0);
                let fz = z + range!(-0.74, 0.74);
                let fs = size * range!(0.53, 1.12);
                let fh = size * range!(0.91, 1.42);
                fern(&mut random, &mut scrub, fx, fz, fs, fh, false);
            }
        }
        for _ in 0..23 {
            let centre = side * range!(7.1, 17.7);
            let lip = range!(3.2, 21.0);
            let drift = range!(-0.4, 0.4);
            for j in 0..6 {
                let jf = j as f64;
                let x = centre + range!(-0.85, 0.85) + jf * drift;
                let target = lip - 0.65 * jf + range!(-0.24, 0.24);
                if target < 0.73 || x.abs() < 6.6 {
                    continue;
                }
                let Some(z) = cliff_at(x, target) else { continue };
                let size = (1.0 - 0.09 * jf) * range!(0.7, 1.38);
                let h = size * range!(0.85, 1.61);
                fern(&mut random, &mut scrub, x, z, size, h, true);
            }
        }
        for _ in 0..35 {
            let z = range!(5.0, 21.0);
            let x = side * (river_half_width(z) + range!(0.94, 6.5));
            if height_at(x, z) > 5.0 {
                continue;
            }
            let size = range!(0.58, 1.15);
            let yaw = atan2(range!(-0.76, 0.35), -side);
            canopy(&mut random, &mut palms, x, z, size, yaw);
        }
    }
    for side in [-1.0f64, 1.0] {
        let mut remaining = 46 - palms.iter().filter(|p| (p.x - river_center(p.z)) * side > 0.0).count() as i64;
        let mut i = 0;
        while i < 760 && remaining > 0 {
            let ridge = i < 380;
            i += 1;
            let z = range!(6.0, 131.0);
            let x = river_center(z) + side * (river_half_width(z) + if ridge { range!(11.0, 30.0) } else { range!(2.7, 8.4) });
            if z < 22.0 && height_at(x, z) > 5.0 {
                continue;
            }
            let before = palms.len();
            let size = if ridge { range!(0.96, 1.5) } else { range!(0.61, 1.19) };
            let yaw = atan2(range!(-1.0, 1.0), -side);
            canopy(&mut random, &mut palms, x, z, size, yaw);
            remaining -= (palms.len() - before) as i64;
        }
    }
    for side in [-1.0f64, 1.0] {
        let mut s = 3.9;
        while s < UPPER_REACH - 2.0 {
            let wet = value_noise(s * 0.137, side, 681);
            if wet >= -0.38 {
                let c = channel(s);
                let z = -s;
                let bank = c.center + side * c.width;
                let candidates = if s < 30.0 { 3 } else if wet > 0.22 { 2 } else { 1 };
                for j in 0..candidates {
                    let x = bank + side * (range!(1.44, 3.1) + j as f64 * 1.67);
                    let y = height_at(x, z);
                    if y < c.level + 0.21 || y > c.level + 11.4 {
                        continue;
                    }
                    let dx = height_at(x - 0.23, z) - height_at(x + 0.23, z);
                    let dz = height_at(x, z - 0.23) - height_at(x, z + 0.23);
                    let slope = hypot2(dx, dz) / 0.46;
                    if slope > 3.2 {
                        continue;
                    }
                    let size = range!(0.34, 0.98) * if slope > 1.4 { 0.68 } else { 1.0 };
                    let yaw = atan2(dx, dz) + range!(-0.92, 0.92);
                    let height = size * range!(0.65, 1.31);
                    scrub.push(Plant { x, y, z, size, yaw, height, bracken: Some(fern_species(x, y, z)), forest: false, upland: false, canopy: false });
                }
                if !(c.grade > 0.35 || wet < -0.08 || s > 94.0) {
                    for _ in 0..2 {
                        let x = bank + side * range!(0.93, 1.95);
                        let y = height_at(x, z);
                        if y < c.level + 0.16 || y > c.level + 1.28 {
                            continue;
                        }
                        let yaw = range!(0.0, 6.28);
                        let size = range!(0.48, 0.87);
                        let height = range!(0.54, 1.16);
                        grass.push(Plant { x, y, z, yaw, size, height, bracken: None, forest: false, upland: false, canopy: false });
                    }
                }
            }
            s += if s < 26.0 { range!(0.39, 0.83) } else { range!(1.05, 2.55) };
        }
    }
    let mut displaced = Vec::new();
    let mut kept = 0;
    for k in 0..palms.len() {
        let p = palms[k];
        if river_palm_bench(height_at, p.x, p.y, p.z, p.size) {
            palms[kept] = p;
            kept += 1;
        } else {
            displaced.push(p);
        }
    }
    palms.truncate(kept);
    for p in displaced {
        let side = super::js_math::sign(p.x - river_center(p.z));
        for i in 0..320 {
            let a = p.yaw + 2.39996 * i as f64;
            let z = p.z + 0.42 * i as f64 * sin(a);
            if z <= 5.0 || z > 131.0 {
                continue;
            }
            let x = river_center(z) + side * (river_half_width(z) + 4.68 + 2.61 * cos(a));
            if palms.iter().any(|q| sq(q.x - x) + sq(q.z - z) < pow(2.75f64.max(1.63 * (p.size + q.size)), 2.0)) {
                continue;
            }
            let y = height_at(x, z);
            if !river_palm_bench(height_at, x, y, z, p.size) {
                continue;
            }
            if !palm_soil(height_at, x, z, p.size, p.height, p.yaw) {
                continue;
            }
            palms.push(Plant { x, y, z, ..p });
            break;
        }
    }
    let mut sedge = marram();
    root_grass(&mut grass, &sedge, height_at);
    for c in sedge.colors.chunks_exact_mut(3) {
        c[0] = (c[0] as f64 * 0.44) as f32;
        c[1] = (c[1] as f64 * 0.65) as f32;
        c[2] = (c[2] as f64 * 0.83) as f32;
    }
    Groves {
        palms,
        scrub,
        grass,
        close: palm(true),
        distant: palm(false),
        thicket: river_fern(true),
        low_thicket: river_fern(false),
        bracken: bracken(true),
        low_bracken: bracken(false),
        marram: sedge,
        canopy: None,
        fallen: None,
    }
}
