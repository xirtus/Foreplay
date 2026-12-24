// SPDX-License-Identifier: MPL-2.0
//! Streets of a gridded city round a landmark: cambered asphalt with lane lines, raised sidewalks
//! with granite kerbs, street lamps, and blocks of towers made by the tower kit. The ground rolls
//! a little everywhere; nothing is flat.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{lathe, tube};
use foreplay_polyamour::skyline_kit::{Kit, Mesher};
use foreplay_polyamour::skyline_street::{Detail, StreetTower, TowerKind, street_tower};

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
    pub const COPPER: u32 = 40;
    pub const CLOTH: u32 = 42;
    pub const STAVES: u32 = 44;
    pub const SLATE: u32 = 2;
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
        Stuff::Timber => mat::STAVES,
        Stuff::Verdigris => mat::COPPER,
        Stuff::Slate => mat::SLATE,
        Stuff::Cloth => mat::CLOTH,
        _ => mat::DARK,
    }
}

type Land = Box<dyn Fn(f64, f64) -> f64 + Send + Sync>;

/// Land of another map to build on. Set it before anything is laid.
#[allow(dead_code)]
pub static LAND: std::sync::OnceLock<Land> = std::sync::OnceLock::new();

/// Gentle rise and fall of the city ground, zero at the origin, or the height of [`LAND`].
pub fn ground(x: f64, z: f64) -> f64 {
    if let Some(land) = LAND.get() {
        return land(x, z);
    }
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
    /// The city's edges: x0, x1, z0, z1.
    pub area: [f64; 4],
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
        let [x0, x1, z0, z1] = self.area;
        let cuts = |v: &[(f64, f64)], lo: f64, e: f64| {
            let mut out = Vec::new();
            let mut at = lo;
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
        let (bx, bz) = (cuts(&xs, x0, x1), cuts(&zs, z0, z1));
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
    let [x0, x1, z0, z1] = g.area;
    for r in &g.avenues {
        let crown = |x: f64, z: f64, r: &Road| {
            let d = if r.along_x { z - r.mid } else { x - r.mid };
            0.14 * (1.0 - (d / r.half).powi(2)) - 0.16
        };
        let rr = *r;
        let m = if r.along_x {
            surface(x0, x1, r.mid - r.half, r.mid + r.half, 4.0, &|x, z| crown(x, z, &rr), Some((true, r.mid, r.half)))
        } else {
            surface(r.mid - r.half, r.mid + r.half, z0, z1, 4.0, &|x, z| crown(x, z, &rr), Some((false, r.mid, r.half)))
        };
        s.once(&m, mat::ASPHALT, DVec3::ZERO, 0.0);
    }
    // cross streets stop at the avenues' roadway
    let mut av: Vec<(f64, f64)> = g.avenues.iter().map(|r| (r.mid - r.half, r.mid + r.half)).collect();
    av.sort_by(|a, b| a.0.total_cmp(&b.0));
    for r in &g.streets {
        let mut at = g.west.max(x0);
        let mut runs = Vec::new();
        for &(a, b) in &av {
            if b <= at {
                continue;
            }
            runs.push((at, a));
            at = b;
        }
        runs.push((at, x1));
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

/// What fills the blocks of a [`Grid`].
pub struct Town<'a> {
    /// Lots that hold the landmark or an open square.
    pub keep_out: &'a [[f64; 4]],
    /// Buildings this near are made whole, with structure inside; the rest have modelled walls.
    pub whole: (DVec2, f64),
    /// Where the pictures are taken from: buildings far from all of these leave out the finest detail.
    pub eyes: &'a [DVec2],
    pub tallest: usize,
    pub seed: u32,
    /// Greatest height at a place, to keep a line of sight open.
    pub limit: &'a dyn Fn(f64, f64) -> f64,
}

/// A building that [`towers`] put up.
#[allow(dead_code)]
pub struct Stands {
    pub centre: DVec2,
    pub half: DVec2,
    pub floors: usize,
    pub kind: TowerKind,
}

/// Fills the blocks the way a city grew: tall buildings on the avenues, rows of brownstones,
/// tenements and lofts in the side streets, here and there a whole block end cleared for a tower
/// on a plaza.
pub fn towers(g: &Grid, town: &Town) -> (BuildingModel, Vec<Stands>) {
    let mut list = Vec::new();
    let mut city = BuildingModel::default();
    let mut kits = [Kit::default(), Kit::default()];
    kits[1].tiles.coarse = true;
    let mut far = BuildingModel::default();
    let mut n = town.seed;
    let mut rnd = || {
        n = n.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let h = ((n >> ((n >> 28) + 4)) ^ n).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    };
    // along the block, across it, half sizes, floors, seed and kind
    let mut lots: Vec<(DVec2, DVec2, usize, u32, Option<TowerKind>, u8)> = Vec::new();
    for [x0, x1, z0, z1] in g.blocks() {
        let walk = 4.6;
        let (lo, hi) = (DVec2::new(x0 + walk, z0 + walk), DVec2::new(x1 - walk, z1 - walk));
        if (hi - lo).min_element() < 8.0 {
            continue;
        }
        let long_x = hi.x - lo.x >= hi.y - lo.y;
        let (len, depth) = if long_x { (hi.x - lo.x, hi.y - lo.y) } else { (hi.y - lo.y, hi.x - lo.x) };
        let mut lot = |a: [f64; 2], d: [f64; 2], floors: usize, seed: u32, kind: Option<TowerKind>| {
            let (c, h) = (DVec2::new(a[0] + a[1], d[0] + d[1]) * 0.5, DVec2::new(a[1] - a[0], d[1] - d[0]) * 0.5 - DVec2::splat(0.12));
            let (c, h) = if long_x { (lo + c, h) } else { (lo + DVec2::new(c.y, c.x), DVec2::new(h.y, h.x)) };
            // neighbours along the block stand wall to wall
            let near = u8::from(a[1] < len - 0.5) | u8::from(a[0] > 0.5) << 1;
            let party = if d[1] - d[0] > depth * 0.97 && depth > 34.0 { 0 } else if long_x { (near & 1) << 1 | (near >> 1) << 3 } else { (near & 1) << 2 | near >> 1 };
            lots.push((c, h, floors, seed, kind, party));
        };
        let tall = town.tallest as f64;
        let mut at = 0.0;
        while at < len - 5.0 {
            let left = len - at;
            let avenue = at < 1.0 || left < 48.0;
            let seed = (rnd() * 1e6) as u32;
            if avenue && left > 30.0 && rnd() < 0.4 {
                // a tower on its own plot, the full depth of the block
                let w = (30.0 + rnd() * 26.0).min(left);
                let w = if left - w < 14.0 { left } else { w };
                let floors = (18.0 + rnd().powf(1.3) * tall * 1.25) as usize;
                let back = if rnd() < 0.5 { 4.0 + rnd() * 6.0 } else { 0.0 };
                lot([at + back * 0.6, at + w - back * 0.4], [back.min(depth * 0.15), depth - back.min(depth * 0.15)], floors, seed, None);
                at += w;
                continue;
            }
            // otherwise the two sides of the block are built on their own
            let w = if avenue { 22.0 + rnd() * 14.0 } else { 30.0 + rnd() * 34.0 }.min(left);
            let w = if left - w < 12.0 { left } else { w };
            let rows = if depth > 34.0 { 2 } else { 1 };
            for row in 0..rows {
                let mid = depth * (0.5 + 0.08 * (rnd() - 0.5));
                let side = |deep: f64| match (rows, row) {
                    (1, _) => [0.0, depth],
                    (_, 0) => [0.0, mid * deep],
                    _ => [depth - (depth - mid) * deep, depth],
                };
                let what = rnd();
                let mut u = at;
                let end = at + w;
                if avenue || what < 0.24 {
                    // one or two larger buildings
                    let parts = if w > 26.0 && rnd() < 0.55 { 2 } else { 1 };
                    for k in 0..parts {
                        let v = if k + 1 == parts { end } else { u + w * (0.36 + 0.28 * rnd()) };
                        let floors = (7.0 + rnd().powf(if avenue { 1.7 } else { 2.6 }) * tall) as usize;
                        lot([u, v], side(0.94), floors, seed.wrapping_add(17 * k), None);
                        u = v;
                    }
                } else if what < 0.52 {
                    // a row of brownstones built together, now and then one painted otherwise
                    let k = (w / 6.6).round().max(1.0);
                    let floors = 4 + usize::from(rnd() < 0.3);
                    for i in 0..k as u32 {
                        let own = if rnd() < 0.3 { seed.wrapping_add(i) } else { seed };
                        lot([u, u + w / k], side(0.60 + 0.06 * rnd()), floors, own, Some(TowerKind::Brownstone));
                        u += w / k;
                    }
                } else {
                    // whatever each owner wanted
                    while u < end - 1.0 {
                        let v = u + 7.6 + rnd() * 11.0;
                        let v = if end - v < 6.0 { end } else { v };
                        let floors = 4 + (rnd().powf(1.6) * 13.0) as usize;
                        lot([u, v], side(0.74 + 0.22 * rnd()), floors, (rnd() * 1e6) as u32, None);
                        u = v;
                    }
                }
            }
            at += w;
        }
    }
    for (c, h, floors, seed, kind, party) in lots {
        if h.min_element() < 2.4 || town.keep_out.iter().any(|k| c.x + h.x > k[0] && c.x - h.x < k[1] && c.y + h.y > k[2] && c.y - h.y < k[3]) {
            continue;
        }
        let lim = [DVec2::ZERO, DVec2::new(-1.0, -1.0), DVec2::new(1.0, 1.0), DVec2::new(-1.0, 1.0), DVec2::new(1.0, -1.0)].iter().map(|k| (town.limit)((c + h * *k).x, (c + h * *k).y)).fold(f64::MAX, f64::min);
        let most = ((lim - 12.0) / 3.6).max(0.0) as usize;
        if most < 2 {
            continue;
        }
        // nobody builds a needle out of brick
        let slender = (h.min_element() * 2.0 * 7.0 / 3.6) as usize;
        let floors = floors.min(most).min(slender.max(5));
        let kind = kind.unwrap_or_else(|| TowerKind::pick(seed, h, floors));
        let floors = if kind == TowerKind::Pencil && lim > 1e6 { floors + 24 } else { floors };
        list.push(Stands { centre: c, half: h, floors, kind });
        let detail = if c.distance(town.whole.0) < town.whole.1 {
            Detail::Whole
        } else {
            Detail::Skin
        };
        let t = StreetTower { centre: DVec2::ZERO, half: h, floors, seed, detail, kind, party };
        if detail == Detail::Skin {
            let first = far.pieces.len();
            let away = town.eyes.iter().all(|e| e.distance(c) > 330.0);
            street_tower(&mut far, &mut kits[usize::from(away)], &StreetTower { centre: c, ..t });
            // it stands on the ground where it is
            for p in &mut far.pieces[first..] {
                p.m[1][3] += (ground(c.x, c.y) + 0.08) as f32;
            }
            continue;
        }
        let mut one = BuildingModel::default();
        street_tower(&mut one, &mut Kit::default(), &t);
        city.append(&one, v3(c.x, ground(c.x, c.y) + 0.08, c.y), 0.0);
    }
    let tris: usize = far.shapes.iter().flat_map(|s| &s.lods).map(|l| l.mesh.indices.len() / 3).sum();
    println!("town: {} shapes of {} triangles in all grades", far.shapes.len(), tris);
    city.append(&far, DVec3::ZERO, 0.0);
    (city, list)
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
