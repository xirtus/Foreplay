// SPDX-License-Identifier: MPL-2.0
//! The demo forest: every mesh and every placement comes from the code below, no asset files.
//! Used by the demo program and the tests.
//!
//! Plants never grow through rocks: [`Footprint`] keeps the signed distance to the nearest place
//! where a boulder breaks the ground, and each plant asks for its own clearance.

use std::f32::consts::TAU;

use foreplay_quarry::{Lithology, StoneSpec, quarry};

use crate::undergrowth::{Mesh, V3, add, cross, dot, mul, norm, place, proto, sub};
pub use crate::undergrowth::{Rng, fern, foliage, grass, leaf, moss_tuft, mushrooms, noise, oak_leaf, sorrel, twig};
use crate::{GroundMap, GroundResponse, Sway, ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn fbm(p: V3, octaves: u32) -> f32 {
    let (mut s, mut a, mut q) = (0.0, 0.5, p);
    for _ in 0..octaves {
        s += a * noise(q);
        a *= 0.5;
        q = add(mul(q, 2.03), [17.1, 9.2, 5.7]);
    }
    s
}

fn apply(m: &[[f32; 4]; 3], p: V3) -> V3 {
    [0, 1, 2].map(|k| m[k][0] * p[0] + m[k][1] * p[1] + m[k][2] * p[2] + m[k][3])
}

/// Height of the forest floor in metres.
#[must_use]
pub fn terrain(x: f32, z: f32) -> f32 {
    let far = smooth(2.5, 11.0, (x * x + z * z).sqrt());
    0.22 * (fbm([x * 0.55, 3.0, z * 0.55], 3) - 0.45)
        + 0.03 * (noise([x * 4.0, 7.0, z * 4.0]) - 0.5)
        + 0.008 * (noise([x * 19.0, 1.0, z * 19.0]) - 0.5)
        + far * (0.9 * fbm([x * 0.18, 11.0, z * 0.18], 2) + 0.25)
}

fn terrain_normal(x: f32, z: f32) -> V3 {
    let e = 0.02;
    norm([terrain(x - e, z) - terrain(x + e, z), 2.0 * e, terrain(x, z - e) - terrain(x, z + e)])
}

/// How mossy the floor is here, 0..1.
#[must_use]
pub fn moss_cover(x: f32, z: f32) -> f32 {
    smooth(0.36, 0.52, fbm([x * 1.1 + 4.0, 21.0, z * 1.1], 4) + 0.04)
}

/// The forest floor: `half` metres each way, finer towards the middle. `aux` is the moss cover.
#[must_use]
pub fn ground(half: f32, n: u32) -> ScatterPrototype {
    let mut m = Mesh::default();
    let at = |i: u32| {
        let t = i as f32 / n as f32 * 2.0 - 1.0;
        half * t * (0.18 + 0.82 * t * t)
    };
    for j in 0..=n {
        for i in 0..=n {
            let (x, z) = (at(i), at(j));
            m.vert([x, terrain(x, z), z], [0.0, 1.0, 0.0], [x, z], moss_cover(x, z));
        }
    }
    m.sheet(0, n, n, false);
    m.smooth_normals(0);
    proto(vec![m.lod(0.0)], 0, false)
}

// ---- rocks ----

/// A RockForge rock as a prototype. A level is left when the next would show triangles larger
/// than a few pixels.
fn stone(spec: &StoneSpec, material: u32) -> ScatterPrototype {
    let rock = quarry(spec).expect("the demo's rock specs are in range");
    let next = rock.lods.iter().skip(1).map(|l| l.indices.len() as f32 / 3.0).map(|t| 2.6 * t.sqrt()).chain([3.0]);
    let lods = rock.lods.iter().zip(next).map(|(l, min_px)| ScatterLod {
        vertices: l.vertices.iter().map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.aux }).collect(),
        indices: l.indices.clone(),
        min_px,
    });
    proto(lods.collect(), material, false)
}

/// Boulder number `k`, a metre long, split from its bed and weathered. Its origin is on the ground.
#[must_use]
pub fn boulder(k: u64) -> ScatterPrototype {
    let size = [[1.0, 0.72, 0.80], [0.86, 0.95, 0.74], [1.0, 0.52, 0.76]][k as usize % 3];
    let spec = StoneSpec { cells: 176, wear: 0.34, ..StoneSpec::new(Lithology::Granite, size.into(), 11 + k) };
    stone(&spec, 3)
}

/// A pebble about 3 cm across.
#[must_use]
pub fn pebble() -> ScatterPrototype {
    let spec = StoneSpec { cells: 48, wear: 0.95, buried: 0.25, ..StoneSpec::new(Lithology::Granite, [0.034, 0.020, 0.027].into(), 31) };
    stone(&spec, 4)
}

/// A tree trunk 9 m tall with spreading roots and furrowed bark.
#[must_use]
pub fn trunk() -> ScatterPrototype {
    let lod = |sides: u32, segs: u32, min_px: f32| {
        let mut m = Mesh::default();
        for j in 0..=segs {
            let t = (j as f32 / segs as f32).powf(2.2);
            let y = -0.35 + 9.35 * t;
            for i in 0..=sides {
                let a = TAU * (i % sides) as f32 / sides as f32;
                let up = y.max(0.0);
                let flare = 1.1 * (-up / 0.22).exp() * (0.55 + 0.45 * (a * 5.0 + 0.6 * (a * 2.0).sin()).cos());
                let q = [a.cos() * 5.0, y * 1.1, a.sin() * 5.0];
                let furrow = (noise(q) - 0.5).abs() * 2.0;
                let bark = 0.10 * smooth(0.0, 0.35, furrow) + 0.05 * noise(mul(q, 3.1));
                let r = 0.17 * (1.0 + flare + bark - 0.035 * up);
                m.vert([r * a.cos(), y, r * a.sin()], [a.cos(), 0.0, a.sin()], [i as f32 / sides as f32, y], 0.45 + 0.55 * smooth(0.0, 0.35, furrow));
            }
        }
        m.sheet(0, sides, segs, false);
        m.smooth_normals(0);
        m.lod(min_px)
    };
    proto(vec![lod(160, 220, 1500.0), lod(64, 80, 300.0), lod(24, 24, 10.0)], 10, false)
}

/// Prototype ids, in list order.
pub mod id {
    pub const GROUND: u32 = 0;
    pub const MOSS: u32 = 1;
    pub const LEAF: u32 = 2;
    pub const OAK_LEAF: u32 = 3;
    /// Three boulders: 4, 5, 6.
    pub const BOULDER: u32 = 4;
    pub const PEBBLE: u32 = 7;
    /// Two ferns: 8, 9.
    pub const FERN: u32 = 8;
    pub const SORREL: u32 = 10;
    pub const GRASS: u32 = 11;
    pub const MUSHROOMS: u32 = 12;
    pub const TWIG: u32 = 13;
    pub const TRUNK: u32 = 14;
    pub const FOLIAGE: u32 = 15;
}

/// All prototypes, in [`id`] order.
#[must_use]
pub fn prototypes() -> Vec<ScatterPrototype> {
    // the rocks take seconds each, so they are cooked side by side
    let [b0, b1, b2] = std::thread::scope(|s| [0, 1, 2].map(|k| s.spawn(move || boulder(k))).map(|h| h.join().expect("a rock")));
    vec![
        ground(15.0, 340),
        moss_tuft(),
        leaf(),
        oak_leaf(),
        b0,
        b1,
        b2,
        pebble(),
        fern(3),
        fern(8),
        sorrel(),
        grass(),
        mushrooms(),
        twig(),
        trunk(),
        foliage(),
    ]
}

/// How each of [`prototypes`] answers the ground map.
#[must_use]
pub fn responses() -> Vec<GroundResponse> {
    use GroundResponse::{Ignore, Litter, Living, Rigid, Surface};
    let mut r = vec![Ignore; id::FOLIAGE as usize + 1];
    r[id::GROUND as usize] = Surface;
    for p in [id::MOSS, id::FERN, id::FERN + 1, id::SORREL, id::GRASS, id::MUSHROOMS] {
        r[p as usize] = Living;
    }
    for p in [id::LEAF, id::OAK_LEAF] {
        r[p as usize] = Litter;
    }
    for p in [id::PEBBLE, id::TWIG] {
        r[p as usize] = Rigid;
    }
    r
}

/// How each of [`prototypes`] moves in the wind.
#[must_use]
pub fn sways() -> Vec<Sway> {
    let mut s = vec![Sway::default(); id::FOLIAGE as usize + 1];
    for (p, bend) in [(id::MOSS, 5.0), (id::FERN, 1.1), (id::FERN + 1, 1.1), (id::SORREL, 9.0), (id::GRASS, 7.0), (id::MUSHROOMS, 0.6)] {
        s[p as usize].bend = bend;
    }
    s[id::FOLIAGE as usize].shake = 0.030;
    s
}

// ---- placement ----

/// Signed distance on the ground plane to where boulders and trunks break the surface:
/// negative inside, in metres, on a square grid around the origin.
#[derive(Clone, Debug)]
pub struct Footprint {
    half: f32,
    cell: f32,
    n: usize,
    distance: Vec<f32>,
}

impl Footprint {
    fn build(half: f32, cell: f32, protos: &[ScatterPrototype], solids: &[ScatterInstance]) -> Self {
        let n = (2.0 * half / cell) as usize + 1;
        let mut inside = vec![false; n * n];
        for s in solids {
            let Some(p) = protos.get(s.proto as usize) else { continue };
            // the finest mesh the picture can show is the one that must stay clear
            let lod = &p.lods[0];
            let w: Vec<V3> = lod.vertices.iter().map(|v| apply(&s.m, v.pos)).collect();
            for t in lod.indices.chunks_exact(3) {
                let [a, b, c] = [w[t[0] as usize], w[t[1] as usize], w[t[2] as usize]];
                let lo = |k: usize| a[k].min(b[k]).min(c[k]);
                let hi = |k: usize| a[k].max(b[k]).max(c[k]);
                if hi(1) < terrain(a[0], a[2]) - 0.01 {
                    continue; // buried
                }
                let cellof = |x: f32| (((x + half) / cell).round().max(0.0) as usize).min(n - 1);
                for j in cellof(lo(2))..=cellof(hi(2)) {
                    for i in cellof(lo(0))..=cellof(hi(0)) {
                        inside[j * n + i] = true;
                    }
                }
            }
        }
        // Two sweeps of a chamfer distance, once outwards and once inwards.
        let far = 1e3f32;
        let sweep = |want: bool| {
            let mut d: Vec<f32> = inside.iter().map(|&s| if s == want { 0.0 } else { far }).collect();
            let (e, g) = (cell, cell * std::f32::consts::SQRT_2);
            for pass in 0..2 {
                for jj in 0..n {
                    for ii in 0..n {
                        let (i, j, s) = if pass == 0 { (ii, jj, -1i64) } else { (n - 1 - ii, n - 1 - jj, 1) };
                        let mut best = d[j * n + i];
                        for (di, dj, c) in [(s, 0, e), (0, s, e), (s, s, g), (-s, s, g)] {
                            let (a, b) = (i as i64 + di, j as i64 + dj);
                            if a >= 0 && b >= 0 && a < n as i64 && b < n as i64 {
                                best = best.min(d[b as usize * n + a as usize] + c);
                            }
                        }
                        d[j * n + i] = best;
                    }
                }
            }
            d
        };
        let (out, inn) = (sweep(true), sweep(false));
        let distance = out.iter().zip(&inn).map(|(o, i)| if *o > 0.0 { *o } else { -*i }).collect();
        Self { half, cell, n, distance }
    }

    /// Distance from (x, z) to the nearest rock or trunk edge; large outside the grid.
    #[must_use]
    pub fn at(&self, x: f32, z: f32) -> f32 {
        let i = ((x + self.half) / self.cell).round();
        let j = ((z + self.half) / self.cell).round();
        if i < 0.0 || j < 0.0 || i >= self.n as f32 || j >= self.n as f32 {
            return 1e3;
        }
        self.distance[j as usize * self.n + i as usize]
    }
}

/// The placed forest.
#[derive(Clone, Debug)]
pub struct Forest {
    pub instances: Vec<ScatterInstance>,
    pub footprint: Footprint,
}

/// Rocks set by hand for the picture: prototype offset, x, z, scale, yaw.
const ROCKS: [(u32, f32, f32, f32, f32); 9] = [
    (0, -0.62, -0.75, 0.95, 0.4),
    (1, 0.55, -1.25, 0.85, 2.0),
    (2, 0.30, -0.12, 0.34, 1.1),
    (1, -0.28, 0.06, 0.17, 4.2),
    (2, -1.75, -0.2, 0.55, 5.2),
    (0, 1.65, -0.45, 0.60, 3.3),
    (0, 2.6, -2.9, 1.5, 0.9),
    (2, -2.8, -3.0, 1.7, 2.6),
    (1, 0.2, -4.6, 1.6, 5.5),
];

const TREES: [(f32, f32, f32); 13] = [
    (-1.75, -2.35, 1.25), (1.75, -3.6, 1.05), (-0.45, -5.6, 1.2), (3.6, -5.2, 1.35), (-4.1, -4.9, 1.4), (0.95, -7.6, 1.1),
    (-2.4, -8.0, 1.3), (5.6, -8.2, 1.4), (-6.4, -7.6, 1.2), (2.7, -10.0, 1.3), (-0.6, -11.0, 1.4), (-4.7, -11.0, 1.2), (7.4, -4.0, 1.2),
];

/// Grows the forest with about `n` instances. The same `n` and `seed` always give the same one.
#[must_use]
pub fn forest(protos: &[ScatterPrototype], n: usize, seed: u64) -> Forest {
    let mut r = Rng::new(seed);
    let inst = |out: &mut Vec<ScatterInstance>, r: &mut Rng, proto: u32, m: [[f32; 4]; 3], a: f32, sat: f32| {
        out.push(ScatterInstance { m, proto, seed: r.next_u32(), a, sat });
    };
    let mut solids = Vec::new();
    for (k, x, z, s, yaw) in ROCKS {
        inst(&mut solids, &mut r, id::BOULDER + k, place([0.0, 1.0, 0.0], yaw, s, [x, terrain(x, z), z]), 0.0, 0.0);
    }
    for (x, z, s) in TREES {
        let up = norm([r.range(-0.05, 0.05), 1.0, r.range(-0.05, 0.05)]);
        let yaw = r.range(0.0, TAU);
        inst(&mut solids, &mut r, id::TRUNK, place(up, yaw, s, [x, terrain(x, z), z]), 0.0, 0.0);
    }
    let footprint = Footprint::build(6.0, 0.01, protos, &solids);
    let mut out = vec![ScatterInstance { m: place([0.0, 1.0, 0.0], 0.0, 1.0, [0.0; 3]), proto: id::GROUND, seed: 1, a: 0.0, sat: 0.0 }];
    out.extend_from_slice(&solids);

    // Canopy (only its dappled shade and glow reach the picture) and bushes in the distance.
    for _ in 0..900 {
        let (x, z) = (r.range(-13.0, 13.0), r.range(-15.0, 9.0));
        if fbm([x * 0.45, 40.0, z * 0.45], 2) < 0.37 {
            continue;
        }
        let y = r.range(5.0, 8.0);
        let (yaw, s) = (r.range(0.0, TAU), r.range(1.0, 1.9));
        let (a, up) = (r.f(), norm([r.range(-0.3, 0.3), 1.0, r.range(-0.3, 0.3)]));
        inst(&mut out, &mut r, id::FOLIAGE, place(up, yaw, s, [x, y, z]), a, 0.0);
    }
    for _ in 0..650 {
        let (x, z) = (r.range(-11.0, 11.0), r.range(-14.0, -5.5));
        let bush = noise([x * 0.5, 50.0, z * 0.5]);
        if bush < 0.45 {
            continue;
        }
        let y = terrain(x, z) + r.range(0.1, 2.6) * bush;
        let (yaw, s, a) = (r.range(0.0, TAU), r.range(0.8, 1.5), r.f());
        inst(&mut out, &mut r, id::FOLIAGE, place([0.0, 1.0, 0.0], yaw, s, [x, y, z]), a, 0.0);
    }

    // Moss on the rocks: points spread evenly over the surface, kept where it faces up.
    let boulders: Vec<ScatterInstance> = solids[..ROCKS.len()].to_vec();
    for (b, rock) in boulders.iter().enumerate() {
        let lod = &protos[rock.proto as usize].lods[1];
        for t in lod.indices.chunks_exact(3) {
            let [a, c, d] = [t[0], t[1], t[2]].map(|i| apply(&rock.m, lod.vertices[i as usize].pos));
            let nn = cross(sub(c, a), sub(d, a));
            let area = 0.5 * dot(nn, nn).sqrt();
            let nrm = norm(nn);
            let mid = mul(add(add(a, c), d), 1.0 / 3.0);
            let patch = fbm(add(mul(mid, 3.2), [b as f32 * 7.0, 0.0, 0.0]), 3);
            // the slope of the whole shoulder decides, not of every little pit
            let heart = apply(&rock.m, [0.0, 0.25, 0.0]);
            let broad = norm(add(nrm, mul(norm(sub(mid, heart)), 1.6)))[1];
            let want = smooth(0.25, 0.70, broad) * smooth(0.36, 0.46, patch + 0.12 * broad) * smooth(-0.1, 0.2, nrm[1]);
            // moss grows as a mat with an edge, not as single tufts
            if want <= 0.30 || mid[1] < terrain(mid[0], mid[2]) - 0.005 {
                continue;
            }
            let mut expect = area * 6500.0 * want * if b < 6 { 1.0 } else { 0.35 };
            while r.f() < expect {
                expect -= 1.0;
                let (mut u, mut v) = (r.f(), r.f());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let p = add(a, add(mul(sub(c, a), u), mul(sub(d, a), v)));
                let (yaw, s) = (r.range(0.0, TAU), r.range(0.55, 0.95) * (0.6 + 0.4 * want));
                let up = norm(add(nrm, [0.0, 0.35, 0.0]));
                inst(&mut out, &mut r, id::MOSS, place(up, yaw, s, p), patch, 0.10);
            }
        }
    }

    // The family of mushrooms the flight starts at, with two more behind it.
    for (x, z, s) in [(0.03, 0.02, 1.45), (-0.10, -0.10, 1.0), (0.105, -0.16, 0.8)] {
        inst(&mut out, &mut r, id::MUSHROOMS, place([0.0, 1.0, 0.0], 1.0 + x * 30.0, s, [x, terrain(x, z), z]), 0.5, 0.35);
    }

    // The floor, densest where the camera is.
    let limit = n + 1;
    let mut tries = 0usize;
    while out.len() < limit && tries < n * 6 {
        tries += 1;
        let (a, rad) = (r.range(0.0, TAU), 9.0 * r.f());
        let (x, z) = (rad * a.cos(), rad * a.sin() - 0.8);
        let y = terrain(x, z);
        let clear = footprint.at(x, z);
        let moss = moss_cover(x, z);
        let up = terrain_normal(x, z);
        let (yaw, pick, tone) = (r.range(0.0, TAU), r.f(), r.f());
        let grove = noise([x * 0.8, 60.0, z * 0.8]);
        let lean = |r: &mut Rng, k: f32| norm(add(up, [r.range(-k, k), 0.0, r.range(-k, k)]));
        if pick < 0.0012 {
            let s = r.range(0.55, 1.05);
            let room = if z > -0.7 { x.abs() - (0.55 + 0.16 * z.max(0.0)) } else { 1.0 };
            if clear > 0.10 && room > 0.0 && grove > 0.50 && r.f() < 0.45 {
                let up = lean(&mut r, 0.15);
                let which = r.next_u32() & 1;
                inst(&mut out, &mut r, id::FERN + which, place(up, yaw, s, [x, y - 0.01, z]), tone, 0.05);
            }
        } else if pick < 0.0022 {
            if clear > 0.035 && moss > 0.4 && (z < 0.0 || (x - 0.06).abs() > 0.2) {
                let s = r.range(0.8, 1.5);
                inst(&mut out, &mut r, id::MUSHROOMS, place([0.0, 1.0, 0.0], yaw, s, [x, y, z]), tone, 0.35);
            }
        } else if pick < 0.030 {
            if clear > 0.045 && (z < 0.1 || (x - 0.06).abs() > 0.10) && noise([x * 2.2, 70.0, z * 2.2]) > 0.55 {
                let s = r.range(0.8, 1.35);
                inst(&mut out, &mut r, id::SORREL, place(up, yaw, s, [x, y, z]), tone, 0.12);
            }
        } else if pick < 0.050 {
            // blades lean out by up to their own height, so ask for room to lean
            let s = r.range(0.6, 1.1);
            if clear > 0.10 * s && noise([x * 1.3, 80.0, z * 1.3]) > 0.56 && (z < 0.05 || (x - 0.06).abs() > 0.14) {
                inst(&mut out, &mut r, id::GRASS, place(up, yaw, s, [x, y, z]), tone, 0.08);
            }
        } else if pick < 0.056 {
            if clear > 0.075 {
                let up = lean(&mut r, 0.2);
                let s = r.range(0.6, 1.5);
                inst(&mut out, &mut r, id::TWIG, place(up, yaw, s, [x, y + 0.004, z]), tone, 0.05);
            }
        } else if pick < 0.075 {
            if clear > 0.02 && moss < 0.7 {
                let s = r.f().powi(3) * 1.6 + 0.35;
                inst(&mut out, &mut r, id::PEBBLE, place(up, yaw, s, [x, y + 0.002, z]), tone, 0.10);
            }
        } else if pick < 0.24 {
            let oak = r.f() < 0.35;
            let s = r.range(0.7, 1.25);
            let need = if oak { 0.045 } else { 0.03 } * s;
            let path = z > 0.06 && z < 0.6 && (x - 0.06).abs() < 0.12;
            if clear > need && (moss < 0.5 || r.f() < 0.10) && !path {
                let up = lean(&mut r, 0.45);
                let lift = r.range(0.002, 0.014) + 0.010 * moss;
                inst(&mut out, &mut r, if oak { id::OAK_LEAF } else { id::LEAF }, place(up, yaw, s, [x, y + lift, z]), tone, 0.12);
            }
        } else if clear > 0.004 && r.f() < moss {
            let s = r.range(0.8, 1.35);
            let up = lean(&mut r, 0.15);
            inst(&mut out, &mut r, id::MOSS, place(up, yaw, s, [x, y, z]), moss, 0.10);
        }
    }
    Forest { instances: out, footprint }
}

// ---- a visitor ----

/// Boot prints up to a dug hole and its heap: x, z, and the heading in radians (0 looks at -z).
const STEPS: [(f32, f32, f32); 7] = [
    (-0.72, 1.66, -0.22), (-0.90, 1.42, -0.16), (-0.80, 1.17, -0.08), (-1.00, 0.95, -0.05),
    (-0.86, 0.72, 0.0), (-1.05, 0.56, 0.05), (-0.87, 0.52, 0.02),
];
/// Where the hole is dug: x, z and radius.
pub const HOLE: (f32, f32, f32) = (-0.95, 0.18, 0.17);
/// Where its soil goes: x, z and radius.
pub const HEAP: (f32, f32, f32) = (-1.38, 0.34, 0.24);

/// An untouched map over the clearing, one centimetre per cell.
#[must_use]
pub fn clearing_map() -> GroundMap {
    GroundMap::new([448, 448], 0.01, [-2.24, -1.9])
}

/// Writes the first `steps` boot prints into the map, and the hole and its heap, each
/// 0..1 done.
pub fn visit(map: &mut GroundMap, steps: usize, dug: f32, heaped: f32) {
    let ([nx, _], [x0, z0, cell]) = (map.size(), map.frame());
    map.update(|k, c| {
        let (x, z) = (x0 + ((k % nx) as f32 + 0.5) * cell, z0 + ((k / nx) as f32 + 0.5) * cell);
        let rough = fbm([x * 45.0, 90.0, z * 45.0], 3) - 0.45;
        *c = crate::GroundCell::default();
        // The trail: trodden by many feet, so its edge is ragged and the clover thin.
        let trail = STEPS[..steps.min(STEPS.len())]
            .windows(2)
            .map(|w| {
                // the middle between the left and the right foot
                let mid = |s: (f32, f32, f32), side: f32| (s.0 + side * 0.09, s.1);
                let side = if w[0].0 > w[1].0 { -1.0 } else { 1.0 };
                let (a, b) = (mid(w[0], side), mid(w[1], -side));
                let (dx, dz) = (b.0 - a.0, b.1 - a.1);
                let t = (((x - a.0) * dx + (z - a.1) * dz) / (dx * dx + dz * dz)).clamp(0.0, 1.0);
                (x - a.0 - t * dx).hypot(z - a.1 - t * dz)
            })
            .fold(f32::MAX, f32::min);
        let trodden = smooth(0.19, 0.11, trail + 0.10 * rough);
        c.height -= 0.010 * trodden;
        c.wear = 0.80 * trodden;
        c.growth = -0.60 * trodden;
        for (n, &(px, pz, turn)) in STEPS.iter().enumerate().take(steps) {
            let (dx, dz, (s, co)) = (x - px, z - pz, turn.sin_cos());
            // along the boot and across it, toes at -v
            let (u, v) = (dx * co + dz * s, dz * co - dx * s);
            let side = if n % 2 == 0 { 0.008 } else { -0.008 };
            let oval = |cv: f32, half: f32, wide: f32, off: f32| 1.0 - ((v - cv) / half).hypot((u - off) / wide);
            let sole = oval(-0.045, 0.100, 0.054, side).max(oval(0.095, 0.050, 0.041, 0.0));
            let inside = smooth(-0.14, 0.18, sole);
            let lug = 0.5 + 0.5 * smooth(-0.3, 0.3, (v * TAU / 0.034).sin());
            let rim = smooth(-0.45, -0.08, sole) * (1.0 - inside);
            c.height += inside * (-0.015 - 0.005 * lug) + rim * (0.002 + 0.006 * rough.max(0.0));
            c.wear = c.wear.max(inside);
            c.growth = c.growth.min(-0.75 * inside);
        }
        let (hx, hz, hr) = HOLE;
        let r = (x - hx).hypot(z - hz) / hr + 0.35 * rough;
        let hole = smooth(1.0, 0.72, r) * dug;
        c.height -= hole * (0.15 + 0.03 * rough);
        let (mx, mz, mr) = HEAP;
        let q = ((x - mx) / mr).hypot((z - mz) / (mr * 1.25)) + 0.45 * rough;
        let heap = (1.0 - q).clamp(0.0, 0.75) * heaped;
        let clods = fbm([x * 105.0, 40.0, z * 105.0], 2) - 0.5;
        c.height += heap * 0.14 + (0.030 * rough + 0.020 * clods) * smooth(0.0, 0.2, heap);
        c.loose += heap * 150.0;
        c.wear = c.wear.max(hole);
        c.growth = c.growth.min(-hole).min(-smooth(0.02, 0.12, heap));
    });
}
