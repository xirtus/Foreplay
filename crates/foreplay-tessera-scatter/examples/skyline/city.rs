// SPDX-License-Identifier: MPL-2.0
//! Streets of a gridded city round a landmark: cambered asphalt with lane lines, raised sidewalks
//! with granite kerbs, street lamps, and blocks of towers made by the tower kit. The ground rolls
//! a little everywhere; nothing is flat.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{lathe, tube};
use foreplay_polyamour::skyline_kit::{Kit, Mesher, StreetTower, street_tower};

use crate::house::Scene;

pub mod mat {
    pub const GLASS: u32 = 6;
    pub const IRON: u32 = 7;
    pub const BRASS: u32 = 9;
    pub const DARK: u32 = 13;
    pub const LEAF: u32 = 17;
    pub const LIMESTONE: u32 = 24;
    pub const BARK: u32 = 26;
    pub const BRICK: u32 = 30;
    pub const STEEL: u32 = 31;
    pub const GRANITE: u32 = 32;
    pub const ALUMINIUM: u32 = 33;
    pub const CONCRETE: u32 = 34;
    pub const ASPHALT: u32 = 35;
    pub const SIDEWALK: u32 = 36;
    pub const MARBLE: u32 = 37;
    pub const PARK: u32 = 39;
}

pub fn material(s: Stuff) -> u32 {
    match s {
        Stuff::Brick | Stuff::Terracotta | Stuff::GlazedTile => mat::BRICK,
        Stuff::Stainless | Stuff::Steel => mat::STEEL,
        Stuff::PaintedSteel | Stuff::CastIron | Stuff::WroughtIron => mat::IRON,
        Stuff::Aluminium | Stuff::Titanium | Stuff::Zinc => mat::ALUMINIUM,
        Stuff::Granite => mat::GRANITE,
        Stuff::Marble => mat::MARBLE,
        Stuff::Limestone | Stuff::Travertine | Stuff::Sandstone => mat::LIMESTONE,
        Stuff::Concrete | Stuff::Stucco | Stuff::Plaster | Stuff::Mortar => mat::CONCRETE,
        Stuff::Glass | Stuff::StainedGlass => mat::GLASS,
        Stuff::Bronze | Stuff::Gilt => mat::BRASS,
        Stuff::Paving => mat::SIDEWALK,
        Stuff::Water => 22,
        Stuff::Earth => mat::PARK,
        Stuff::Timber => mat::BARK,
        _ => mat::DARK,
    }
}

/// Gentle rise and fall of the city ground, zero at the origin.
pub fn ground(x: f64, z: f64) -> f64 {
    let g = |x: f64, z: f64| 0.9 * (x / 210.0).sin() + 0.6 * (z / 150.0 + 0.7).sin() + 0.25 * ((x + z) / 70.0).sin();
    g(x, z) - g(0.0, 0.0)
}

/// A street running along x (`along_x`) or z, with its middle at `mid` and roadway half width
/// `half`, between `from` and `to` along its length.
#[derive(Clone, Copy, Debug)]
pub struct Road {
    pub along_x: bool,
    pub mid: f64,
    pub half: f64,
}

pub struct Grid {
    pub avenues: Vec<Road>,
    pub streets: Vec<Road>,
    pub extent: f64,
    /// No streets or blocks west of this (a park).
    pub west: f64,
}

impl Grid {
    /// Curb-to-curb blocks: (x0, x1, z0, z1) of the sidewalk slab of each block.
    pub fn blocks(&self) -> Vec<[f64; 4]> {
        let mut xs: Vec<(f64, f64)> = self.avenues.iter().map(|r| (r.mid - r.half, r.mid + r.half)).collect();
        let mut zs: Vec<(f64, f64)> = self.streets.iter().map(|r| (r.mid - r.half, r.mid + r.half)).collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        zs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let e = self.extent;
        let cuts = |v: &[(f64, f64)]| {
            let mut out = Vec::new();
            let mut at = -e;
            for &(a, b) in v {
                if a > at {
                    out.push((at, a));
                }
                at = b;
            }
            if e > at {
                out.push((at, e));
            }
            out
        };
        let (bx, bz) = (cuts(&xs), cuts(&zs));
        let bx: Vec<(f64, f64)> = bx.into_iter().filter(|b| b.0 >= self.west - 1.0).collect();
        bx.iter().flat_map(|&(x0, x1)| bz.iter().map(move |&(z0, z1)| [x0, x1, z0, z1])).collect()
    }
}

fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// A rolling surface over a rectangle; `lift(x, z)` is added to the city ground. `uv` gets
/// (across from the middle, along) for roads.
fn surface(x0: f64, x1: f64, z0: f64, z1: f64, step: f64, lift: &dyn Fn(f64, f64) -> f64, road: Option<(bool, f64, f64)>) -> PieceMesh {
    let mut mm = Mesher::default();
    let nx = (((x1 - x0) / step).ceil() as usize).max(1);
    let nz = (((z1 - z0) / step).ceil() as usize).max(1);
    let h = |x: f64, z: f64| ground(x, z) + lift(x, z);
    let mut ids = vec![0u32; (nx + 1) * (nz + 1)];
    for j in 0..=nz {
        for i in 0..=nx {
            let x = x0 + (x1 - x0) * i as f64 / nx as f64;
            let z = z0 + (z1 - z0) * j as f64 / nz as f64;
            let e = 0.05;
            let n = DVec3::new(h(x - e, z) - h(x + e, z), 2.0 * e, h(x, z - e) - h(x, z + e)).normalize();
            let (uv, lanes) = match road {
                Some((true, mid, half)) => (DVec2::new(z - mid, x), half / 20.0),
                Some((false, mid, half)) => (DVec2::new(x - mid, z), half / 20.0),
                None => (DVec2::new(x, z), 0.0),
            };
            ids[j * (nx + 1) + i] = mm.v(v3(x, h(x, z), z), n, uv, lanes);
        }
    }
    for j in 0..nz {
        for i in 0..nx {
            let k = j * (nx + 1) + i;
            mm.quad([ids[k], ids[k + nx + 1], ids[k + nx + 2], ids[k + 1]]);
        }
    }
    mm.done()
}

/// Lays the streets, sidewalks, kerbs and lamps of a grid. `near` is where the eye looks; lamps
/// and fine steps are laid only within `reach` of it.
/// `open`: lots [x0, x1, z0, z1] left unpaved, where a building lays its own plaza.
pub fn streets(s: &mut Scene, g: &Grid, near: DVec2, reach: f64, open: &[[f64; 4]]) {
    let e = g.extent;
    for r in &g.avenues {
        let crown = |x: f64, z: f64, r: &Road| {
            let d = if r.along_x { z - r.mid } else { x - r.mid };
            0.14 * (1.0 - (d / r.half).powi(2)) - 0.16
        };
        let rr = *r;
        let m = if r.along_x {
            surface(-e, e, r.mid - r.half, r.mid + r.half, 4.0, &|x, z| crown(x, z, &rr), Some((true, r.mid, r.half)))
        } else {
            surface(r.mid - r.half, r.mid + r.half, -e, e, 4.0, &|x, z| crown(x, z, &rr), Some((false, r.mid, r.half)))
        };
        s.once(&m, mat::ASPHALT, DVec3::ZERO, 0.0);
    }
    // cross streets stop at the avenues' roadway
    let mut av: Vec<(f64, f64)> = g.avenues.iter().map(|r| (r.mid - r.half, r.mid + r.half)).collect();
    av.sort_by(|a, b| a.0.total_cmp(&b.0));
    for r in &g.streets {
        let mut at = g.west.max(-e);
        let mut runs = Vec::new();
        for &(a, b) in &av {
            if b <= at {
                continue;
            }
            runs.push((at, a));
            at = b;
        }
        runs.push((at, e));
        for (a, b) in runs {
            if b - a < 1.0 {
                continue;
            }
            let rr = *r;
            let crown = move |_x: f64, z: f64| 0.12 * (1.0 - ((z - rr.mid) / rr.half).powi(2)) - 0.16;
            let m = surface(a, b, r.mid - r.half, r.mid + r.half, 4.0, &crown, Some((true, r.mid, r.half)));
            s.once(&m, mat::ASPHALT, DVec3::ZERO, 0.0);
        }
    }
    // intersections: a patch under both
    for a in &g.avenues {
        for st in &g.streets {
            if a.mid < g.west {
                continue;
            }
            let m = surface(a.mid - a.half, a.mid + a.half, st.mid - st.half, st.mid + st.half, 4.0, &|_, _| -0.03 - 0.16 + 0.10, Some((true, st.mid, 0.0)));
            s.once(&m, mat::ASPHALT, DVec3::ZERO, 0.0);
        }
    }
    // blocks: sidewalk slabs that fall a little towards the kerb, granite kerbs round them
    let lamp = lamp_mesh();
    let lamp_p = s.proto(&lamp, mat::IRON);
    for b in g.blocks() {
        let [x0, x1, z0, z1] = b;
        let fall = move |x: f64, z: f64| {
            let d = (x - x0).min(x1 - x).min(z - z0).min(z1 - z);
            0.02 + 0.06 * (d / 4.0).min(1.0)
        };
        let step = if DVec2::new((x0 + x1) * 0.5, (z0 + z1) * 0.5).distance(near) < reach { 2.0 } else { 6.0 };
        // pave the block, leaving out any open lot inside it
        let mut parts = vec![[x0, x1, z0, z1]];
        for o in open {
            let mut next = Vec::new();
            for p in parts {
                let [a0, a1, b0, b1] = p;
                let (c0, c1, d0, d1) = (o[0].max(a0), o[1].min(a1), o[2].max(b0), o[3].min(b1));
                if c0 >= c1 || d0 >= d1 {
                    next.push(p);
                    continue;
                }
                for q in [[a0, c0, b0, b1], [c1, a1, b0, b1], [c0, c1, b0, d0], [c0, c1, d1, b1]] {
                    if q[1] - q[0] > 0.05 && q[3] - q[2] > 0.05 {
                        next.push(q);
                    }
                }
            }
            parts = next;
        }
        for [a0, a1, b0, b1] in parts {
            s.once(&surface(a0, a1, b0, b1, step, &fall, None), mat::SIDEWALK, DVec3::ZERO, 0.0);
        }
        // kerbs in lengths of 3 m
        let close = |x: f64, z: f64| DVec2::new(x, z).distance(near) < reach;
        for (a, b2) in [((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0))] {
            let (pa, pb) = (DVec2::new(a.0, a.1), DVec2::new(b2.0, b2.1));
            let len = pa.distance(pb);
            let n = (len / 3.0).ceil() as usize;
            let dir = (pb - pa) / len;
            let out = DVec2::new(dir.y, -dir.x);
            for i in 0..n {
                let (u0, u1) = (len * i as f64 / n as f64, len * (i + 1) as f64 / n as f64 - 0.006);
                let c = pa + dir * (u0 + u1) * 0.5;
                if !close(c.x, c.y) {
                    continue;
                }
                let y = ground(c.x, c.y);
                let lo = (pa + dir * u0 - out * 0.15).min(pa + dir * u1 + out * 0.02);
                let hi = (pa + dir * u0 - out * 0.15).max(pa + dir * u1 + out * 0.02);
                s.block(v3(lo.x, y - 0.32, lo.y), v3(hi.x, y + 0.03, hi.y), 0.012, mat::GRANITE, 0.0);
                if i % 9 == 4 {
                    let p = c - out * 0.6;
                    let yaw = (-out.y).atan2(-out.x);
                    s.put(lamp_p, v3(p.x, ground(p.x, p.y) + 0.06, p.y), -yaw, DVec3::ONE, 1.0);
                }
            }
        }
    }
}

/// A lamp standard: fluted base, a tall pole and an arm reaching over the road along +x.
fn lamp_mesh() -> PieceMesh {
    let mut m = lathe(
        &[
            DVec2::new(0.22, 0.0),
            DVec2::new(0.22, 0.5),
            DVec2::new(0.16, 0.7),
            DVec2::new(0.10, 1.2),
            DVec2::new(0.085, 8.4),
            DVec2::new(0.06, 8.6),
            DVec2::new(0.0, 8.7),
        ],
        DVec3::ZERO,
        12,
    );
    let arm: Vec<DVec3> = (0..=10)
        .map(|i| {
            let t = f64::from(i) / 10.0;
            v3(-2.6 * t, 8.1 + 0.8 * (t * std::f64::consts::PI * 0.8).sin(), 0.0)
        })
        .collect();
    foreplay_polyamour::building_trim::join(&mut m, &tube(&arm, 0.05, 8));
    let head = foreplay_polyamour::building_trim::soft_box(v3(-3.05, 8.45, -0.22), v3(-2.35, 8.62, 0.22), 0.04);
    foreplay_polyamour::building_trim::join(&mut m, &head);
    m
}

/// Fills the blocks with towers, leaving out lots that hold the landmark. Towers nearer than
/// `detail` to `near` get every window as a piece; the rest are slabs with painted windows.
pub fn towers(g: &Grid, keep_out: &[[f64; 4]], near: DVec2, detail: f64, tallest: usize, seed: u32, limit: &dyn Fn(f64, f64) -> f64) -> BuildingModel {
    let mut city = BuildingModel::default();
    let mut kit_far = Kit::default();
    let mut far = BuildingModel::default();
    let mut n = seed;
    let mut rnd = || {
        n = n.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let h = ((n >> ((n >> 28) + 4)) ^ n).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    };
    for b in g.blocks() {
        let [x0, x1, z0, z1] = b;
        let walk = 4.6;
        let (lx0, lx1, lz0, lz1) = (x0 + walk, x1 - walk, z0 + walk, z1 - walk);
        if lx1 - lx0 < 8.0 || lz1 - lz0 < 8.0 {
            continue;
        }
        // two rows of lots along the long side
        let long_x = lx1 - lx0 >= lz1 - lz0;
        let (len, depth) = if long_x { (lx1 - lx0, lz1 - lz0) } else { (lz1 - lz0, lx1 - lx0) };
        let rows = if depth > 44.0 { 2 } else { 1 };
        for row in 0..rows {
            let mut at = 0.0;
            while at < len - 6.0 {
                let w = (14.0 + rnd() * 30.0).min(len - at);
                let w = if len - at - w < 10.0 { len - at } else { w };
                let d0 = depth * row as f64 / rows as f64;
                let d1 = depth * (row + 1) as f64 / rows as f64;
                let (cx, cz, hx, hz) = if long_x {
                    (lx0 + at + w * 0.5, lz0 + (d0 + d1) * 0.5, w * 0.5 - 0.15, (d1 - d0) * 0.5 - 0.15)
                } else {
                    (lx0 + (d0 + d1) * 0.5, lz0 + at + w * 0.5, (d1 - d0) * 0.5 - 0.15, w * 0.5 - 0.15)
                };
                at += w;
                if keep_out.iter().any(|k| cx + hx > k[0] && cx - hx < k[1] && cz + hz > k[2] && cz - hz < k[3]) {
                    continue;
                }
                let dist = DVec2::new(cx, cz).distance(near);
                let tall = rnd();
                let lim = limit(cx, cz).min(limit(cx - hx, cz - hz)).min(limit(cx + hx, cz + hz)).min(limit(cx - hx, cz + hz)).min(limit(cx + hx, cz - hz));
                let floors = ((6.0 + tall * tall * tallest as f64).round() as usize).min(((lim - 6.0) / 3.7).max(2.0) as usize);
                let t = StreetTower {
                    centre: DVec2::ZERO,
                    half: DVec2::new(hx, hz),
                    floors: floors.max(4),
                    seed: (rnd() * 1e6) as u32,
                    far: dist > detail,
                };
                let mut one = BuildingModel::default();
                if t.far {
                    street_tower(&mut far, &mut kit_far, &StreetTower { centre: DVec2::new(cx, cz), ..t });
                    let _ = &mut one;
                    continue;
                }
                let mut kit = Kit::default();
                street_tower(&mut one, &mut kit, &t);
                city.append(&one, v3(cx, ground(cx, cz) + 0.08, cz), 0.0);
            }
        }
    }
    // far towers stand on the ground where they are; move each slab by the ground at its middle
    for p in &mut far.pieces {
        let (x, z) = (f64::from(p.m[0][3]), f64::from(p.m[2][3]));
        p.m[1][3] += (ground(x, z) + 0.08) as f32;
    }
    city.append(&far, DVec3::ZERO, 0.0);
    city
}

/// Grass and earth of a park over a rectangle, rolling with the ground, and a low stone wall
/// along `wall_x` on its street side.
pub fn park(s: &mut Scene, x0: f64, x1: f64, z0: f64, z1: f64, wall_x: f64) {
    let lift = |x: f64, z: f64| 0.35 + 0.5 * ((x * 0.11).sin() * (z * 0.07).cos()).max(-0.2) * ((x - x1).abs() / 20.0).min(1.0);
    s.once(&surface(x0, x1, z0, z1, 3.0, &lift, None), mat::PARK, DVec3::ZERO, 0.0);
    // the sidewalk on the park side of the avenue
    s.once(&surface(wall_x, wall_x + 4.6, z0, z1, 2.0, &|x, _| 0.02 + 0.06 * ((x - wall_x) / 4.6), None), mat::SIDEWALK, DVec3::ZERO, 0.0);
    for i in 0..((z1 - z0) / 3.0) as usize {
        let z = z0 + 3.0 * i as f64;
        let y = ground(wall_x + 4.6, z);
        s.block(v3(wall_x + 4.6, y - 0.32, z), v3(wall_x + 4.75, y + 0.03, z + 2.994), 0.012, mat::GRANITE, 0.0);
    }
    let n = ((z1 - z0) / 1.8) as usize;
    for i in 0..n {
        let (za, zb) = (z0 + (z1 - z0) * i as f64 / n as f64, z0 + (z1 - z0) * (i + 1) as f64 / n as f64 - 0.01);
        let y = ground(wall_x, (za + zb) * 0.5);
        s.block(v3(wall_x - 0.55, y - 0.2, za), v3(wall_x, y + 0.95, zb), 0.03, mat::LIMESTONE, 1.0);
        s.block(v3(wall_x - 0.62, y + 0.95, za), v3(wall_x + 0.07, y + 1.12, zb), 0.03, mat::LIMESTONE, 1.0);
    }
}

/// Grown hornbeams from Flora at the given places (x, z, scale).
pub fn trees(s: &mut Scene, at: &[(f64, f64, f64)]) -> Result<(), Box<dyn std::error::Error>> {
    use bevy_math::Vec3;
    use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
    use foreplay_ir::flora_recipe::FloraRecipe;
    use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};
    let own = |i: u32| {
        let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
        ((h >> 22) ^ h) as f32 / u32::MAX as f32
    };
    let mut kinds = Vec::new();
    for seed in [1337u64, 77, 4242] {
        let tree = grow_hornbeam(&FloraRecipe { height_m: 14.0, crown_radius_m: 5.5, wind: [0.2, 0.0, 0.1], ..FloraRecipe::hornbeam(seed) })?;
        let wood = tree.mesh(HornbeamLod::Far);
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        let mut map = std::collections::HashMap::new();
        for t in wood.indices.chunks_exact(3) {
            if t.iter().any(|&i| wood.vertices[i as usize].surface == HornbeamSurface::Lamina) {
                continue;
            }
            for &i in t {
                ix.push(*map.entry(i).or_insert_with(|| {
                    let v = &wood.vertices[i as usize];
                    vs.push(ScatterVertex { pos: v.position, normal: v.normal, uv: v.uv, aux: 0.0 });
                    vs.len() as u32 - 1
                }));
            }
        }
        s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices: vs, indices: ix, min_px: 0.0 }], material: mat::BARK, two_sided: false });
        let bark = s.protos.len() as u32 - 1;
        let leaves = |every: usize, grow: f32| {
            let (mut vs, mut ix) = (Vec::new(), Vec::new());
            for (i, l) in tree.leaves.iter().enumerate().filter(|(i, _)| own(*i as u32 * 7 + 1) * every as f32 <= 1.0) {
                let across = l.axis.cross(l.normal).normalize_or(Vec3::X);
                let (len, w) = (l.length_m * grow, l.width_m * grow * 0.5);
                let n = vs.len() as u32;
                let round = (l.base - Vec3::Y * 7.0).normalize_or(Vec3::Y);
                let up = if l.normal.dot(round) < 0.0 { -l.normal } else { l.normal };
                let nrm = (up * 0.7 + round * 0.6 + Vec3::Y * 0.15).normalize();
                let aux = 0.7 + 0.3 * own(i as u32 + 9);
                let v = |p: Vec3, uv: [f32; 2]| ScatterVertex { pos: p.to_array(), normal: nrm.to_array(), uv, aux };
                vs.push(v(l.base, [0.5, 0.0]));
                vs.push(v(l.base + l.axis * len * 0.42 + across * w + up * len * 0.05, [1.0, 0.4]));
                vs.push(v(l.base + l.axis * len, [0.5, 1.0]));
                vs.push(v(l.base + l.axis * len * 0.42 - across * w + up * len * 0.05, [0.0, 0.4]));
                ix.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
            }
            (vs, ix)
        };
        let sets = [(2usize, 2.0f32, 430.0f32), (4, 2.7, 150.0), (10, 4.0, 0.0)].map(|(every, grow, min_px)| {
            let (vertices, indices) = leaves(every, grow);
            ScatterLod { vertices, indices, min_px }
        });
        s.protos.push(ScatterPrototype { lods: sets.to_vec(), material: mat::LEAF, two_sided: true });
        kinds.push([bark, s.protos.len() as u32 - 1]);
    }
    for (i, &(x, z, k)) in at.iter().enumerate() {
        for id in kinds[i % kinds.len()] {
            s.put(id, v3(x, ground(x, z) + 0.3, z), i as f64 * 1.9, DVec3::splat(k), 0.0);
        }
    }
    Ok(())
}
