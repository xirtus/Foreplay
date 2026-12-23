// SPDX-License-Identifier: MPL-2.0
//! Blocks, lots and buildings of the city: row houses on 25 ft lots along every street the survey
//! shows, the Painted Ladies on Steiner Street facing Alamo Square, City Hall, Civic Center Plaza
//! and UN Plaza, the parks and their trees.

use bevy_math::{DMat3, DVec3};
use foreplay_polyamour::building_model::BuildingModel;
use foreplay_polyamour::sf_victorian::{self, CityPart, RowHouseSpec, RowStyle, row_house, row_house_city};
use foreplay_tessera_scatter::{ScatterInstance, ScatterPrototype};

use crate::ground::{Ground, STREET, wild};
use crate::house::{Scene, lod};
use crate::{mat, material};

pub const FT: f64 = 0.3048;
/// Middle of City Hall in the map (from its published coordinates, 37.77919 N 122.41914 W).
pub const CITY_HALL: [f64; 2] = [1393.7, -91.6];

fn hash(a: u64) -> u64 {
    let mut h = a.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 31;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 29)
}
fn unit(a: u64) -> f64 {
    (hash(a) >> 11) as f64 / (1u64 << 53) as f64
}

/// Levels with something in them; a level left empty falls back on the one before, and a part
/// with nothing at all gets one tiny hidden triangle.
fn kept(levels: impl Iterator<Item = foreplay_tessera_scatter::ScatterLod>) -> Vec<foreplay_tessera_scatter::ScatterLod> {
    let mut out: Vec<foreplay_tessera_scatter::ScatterLod> = Vec::new();
    for l in levels {
        if l.indices.is_empty() {
            if let Some(last) = out.last_mut() {
                last.min_px = l.min_px.min(last.min_px);
            }
        } else {
            out.push(l);
        }
    }
    if out.is_empty() {
        let v = foreplay_tessera_scatter::ScatterVertex { pos: [0.0, -1000.0, 0.0], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], aux: 0.0 };
        out.push(foreplay_tessera_scatter::ScatterLod { vertices: vec![v; 3], indices: vec![0, 1, 2], min_px: 0.0 });
    }
    out
}

/// Puts a model into the scene turned by `yaw` about y, stretched along its own x by `sx`, and
/// lifted to `at`; `tint` is added to every piece's tint.
pub fn place(s: &mut Scene, m: &BuildingModel, at: DVec3, yaw: f64, sx: f64, tint: f32) {
    let base = s.protos.len() as u32;
    for sh in &m.shapes {
        s.protos.push(ScatterPrototype { lods: kept(sh.lods.iter().map(|l| lod(&l.mesh, l.min_px))), material: material(sh.stuff), two_sided: false });
    }
    let turn = DMat3::from_rotation_y(yaw) * DMat3::from_diagonal(DVec3::new(sx, 1.0, 1.0));
    for p in &m.pieces {
        let local = DMat3::from_cols(
            DVec3::new(f64::from(p.m[0][0]), f64::from(p.m[1][0]), f64::from(p.m[2][0])),
            DVec3::new(f64::from(p.m[0][1]), f64::from(p.m[1][1]), f64::from(p.m[2][1])),
            DVec3::new(f64::from(p.m[0][2]), f64::from(p.m[1][2]), f64::from(p.m[2][2])),
        );
        let t = DVec3::new(f64::from(p.m[0][3]), f64::from(p.m[1][3]), f64::from(p.m[2][3]));
        let m3 = turn * local;
        let o = turn * t + at;
        let row = |i: usize| [m3.row(i).x as f32, m3.row(i).y as f32, m3.row(i).z as f32, o[i] as f32];
        s.instances.push(ScatterInstance { m: [row(0), row(1), row(2)], proto: base + p.shape, seed: p.seed, a: p.tint + tint, sat: 0.0 });
    }
}

/// A house kind drawn many times: its parts as prototypes.
struct Kind {
    parts: Vec<(u32, f32)>,
    width: f64,
}

fn kind(s: &mut Scene, spec: &RowHouseSpec) -> Kind {
    let parts = row_house_city(spec)
        .into_iter()
        .map(|CityPart { stuff, role, lods }| {
            s.protos.push(ScatterPrototype { lods: kept(lods.iter().map(|l| lod(&l.mesh, l.min_px))), material: material(stuff), two_sided: false });
            (s.protos.len() as u32 - 1, role)
        })
        .collect();
    Kind { parts, width: spec.lot_width }
}

/// A lot: front middle on the property line, the way the house faces (unit, in xz), width.
#[derive(Clone, Copy, Debug)]
pub struct Lot {
    pub x: f64,
    pub z: f64,
    pub face: [f64; 2],
    pub width: f64,
    pub depth: f64,
}

/// Lines of the street grid along one axis: the distinct positions, sorted.
fn lines(g: &Ground, ns: bool) -> Vec<f64> {
    let mut v: Vec<f64> = g.streets.iter().filter(|s| s.ns == ns).map(|s| s.at).collect();
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() < 6.0);
    v
}

/// Is the stretch of street line `at` from `a` to `b` a street?
fn street(g: &Ground, ns: bool, at: f64, a: f64, b: f64) -> bool {
    let mid = (a + b) * 0.5;
    g.streets.iter().any(|s| s.ns == ns && (s.at - at).abs() < 6.0 && s.a <= mid && s.b >= mid)
}

/// Where row houses don't belong: parks, Civic Center and downtown, the big sites.
pub fn kept_free(x: f64, z: f64) -> bool {
    let alamo = x > -150.0 && x < 136.0 && z > -100.0 && z < 101.0;
    let panhandle = x > -1790.0 && x < -600.0 && z > 225.0 && z < 322.0;
    let park = x < -1785.0 && z > -95.0;
    let civic = x > 1150.0;
    alamo || panhandle || park || civic || wild(x, z) > 0.2
}

/// Every lot of every block bounded by streets: end lots 137.5 ft deep facing the north-south
/// streets, the middle of the long sides facing the east-west streets, 25 ft wide or so.
pub fn lots(g: &Ground) -> Vec<Lot> {
    let (xs, zs) = (lines(g, true), lines(g, false));
    let w = STREET * 0.5;
    let mut out = Vec::new();
    for i in 0..xs.len().saturating_sub(1) {
        for j in 0..zs.len().saturating_sub(1) {
            let (x0, x1, z0, z1) = (xs[i] + w, xs[i + 1] - w, zs[j] + w, zs[j + 1] - w);
            if x1 - x0 < 30.0 || z1 - z0 < 30.0 || x1 - x0 > 260.0 || z1 - z0 > 200.0 {
                continue;
            }
            let west = street(g, true, xs[i], zs[j], zs[j + 1]);
            let east = street(g, true, xs[i + 1], zs[j], zs[j + 1]);
            let north = street(g, false, zs[j], xs[i], xs[i + 1]);
            let south = street(g, false, zs[j + 1], xs[i], xs[i + 1]);
            if [west, east, north, south].iter().filter(|b| **b).count() < 2 {
                continue;
            }
            let end = (137.5 * FT).min((x1 - x0) * 0.5);
            let deep = (z1 - z0) * 0.5;
            let mut run = |a: f64, b: f64, at: f64, ns: bool, face: [f64; 2], depth: f64| {
                let n = ((b - a) / (25.0 * FT)).round().max(1.0) as usize;
                let wd = (b - a) / n as f64;
                for k in 0..n {
                    let c = a + wd * (k as f64 + 0.5);
                    let (x, z) = if ns { (at, c) } else { (c, at) };
                    out.push(Lot { x, z, face, width: wd, depth });
                }
            };
            if west {
                run(z0, z1, x0, true, [-1.0, 0.0], end);
            }
            if east {
                run(z0, z1, x1, true, [1.0, 0.0], end);
            }
            let (m0, m1) = (x0 + if west { end } else { 0.0 }, x1 - if east { end } else { 0.0 });
            if m1 - m0 > 6.0 {
                if north {
                    run(m0, m1, z0, false, [0.0, -1.0], deep);
                }
                if south {
                    run(m0, m1, z1, false, [0.0, 1.0], deep);
                }
            }
        }
    }
    out.retain(|l| !kept_free(l.x - l.face[0] * 8.0, l.z - l.face[1] * 8.0));
    out
}

/// Haight Street (z about 528) and its commercial blocks: the Haight-Ashbury from Stanyan to
/// Masonic, and the Lower Haight from Steiner to Webster. Lots on Haight and the corner lots
/// of the cross streets next to it hold flats over shops.
pub const HAIGHT: f64 = 527.8;
fn on_haight(l: &Lot) -> bool {
    let blocks = (l.x > -1785.0 && l.x < -1030.0) || (l.x > 130.0 && l.x < 590.0);
    let near = (l.z - HAIGHT).abs() < STREET * 0.5 + 2.0;
    let corner = l.face[1] == 0.0 && (l.z - HAIGHT).abs() < STREET * 0.5 + 9.0;
    blocks && (near || corner)
}

/// Mirror and corner flags of the four variants of each house kind.
const SIDES: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// Which side wall of a lot's house is on a cross street: `Some(true)` the house's left wall
/// (unmirrored corner house), `Some(false)` its right wall, `None` an inside lot.
fn corner_side(g: &Ground, l: &Lot) -> Option<bool> {
    let yw = yaw(l.face);
    let xdir = [yw.cos(), -yw.sin()];
    let faces_ns = l.face[1] == 0.0;
    let reach = l.width * 0.5 + STREET * 0.5;
    let probe = |k: f64| {
        g.street_near(l.x + xdir[0] * reach * k - l.face[0] * 5.0, l.z + xdir[1] * reach * k - l.face[1] * 5.0, STREET * 0.5)
            .is_some_and(|s| s.ns != faces_ns)
    };
    if probe(-1.0) {
        Some(true)
    } else if probe(1.0) {
        Some(false)
    } else {
        None
    }
}

/// Yaw that turns a house's +z front to `face`.
fn yaw(face: [f64; 2]) -> f64 {
    face[0].atan2(face[1])
}

/// The Painted Ladies' lots: east side of Steiner from Hayes south.
fn painted_ladies_spot(g: &Ground) -> Option<(f64, f64)> {
    let xs = lines(g, true);
    let zs = lines(g, false);
    let steiner = xs.iter().copied().find(|x| (*x - 140.0).abs() < 12.0)?;
    let hayes = zs.iter().copied().find(|z| (*z - 104.0).abs() < 12.0)?;
    Some((steiner + STREET * 0.5, hayes + STREET * 0.5))
}

pub struct Built {
    pub houses: usize,
    pub lots: usize,
}

/// Row houses on every lot; the Painted Ladies in full detail.
pub fn houses(s: &mut Scene, clear: &mut Scene, g: &Ground) -> Result<Built, Box<dyn std::error::Error>> {
    let mut kinds = Vec::new();
    for (i, style) in [RowStyle::QueenAnne, RowStyle::QueenAnne, RowStyle::Stick, RowStyle::Italianate, RowStyle::QueenAnne, RowStyle::Stick, RowStyle::Italianate, RowStyle::QueenAnneTower]
        .into_iter()
        .enumerate()
    {
        for (m, corner) in SIDES {
            let mut spec = RowHouseSpec::new(style, 40 + i as u64);
            spec.mirror = m;
            spec.corner = corner;
            spec.garage = i % 3 == 1;
            if i >= 4 && style != RowStyle::QueenAnneTower {
                spec.storeys = 2;
            }
            kinds.push(kind(s, &spec));
        }
    }
    // flats over shops for the commercial blocks of Haight Street
    let mut shops = Vec::new();
    for (i, style) in [RowStyle::Italianate, RowStyle::QueenAnne, RowStyle::Stick].into_iter().enumerate() {
        for (m, corner) in SIDES {
            let mut spec = RowHouseSpec::over_shop(style, 70 + i as u64);
            spec.mirror = m;
            spec.corner = corner;
            shops.push(kind(s, &spec));
        }
    }
    let all = lots(g);
    let spot = painted_ladies_spot(g);
    let mut n = 0;
    for (i, l) in all.iter().enumerate() {
        // the Painted Ladies go in their own lots
        if let Some((px, pz)) = spot {
            if (l.x - px).abs() < 2.0 && l.z > pz - 1.0 && l.z < pz + 7.0 * 25.0 * FT + 1.0 && l.face[0] < 0.0 {
                continue;
            }
        }
        let h = hash(i as u64 * 31 + 7);
        let shop = on_haight(l);
        // a corner house has windows in the side wall on the cross street; the plain ones
        // come mirrored or not at random
        let side = match corner_side(g, l) {
            Some(left) => if left { 2 } else { 3 },
            None => (h / 7 % 2) as usize,
        };
        let (set, n4) = if shop { (&shops, shops.len() / 4) } else { (&kinds, kinds.len() / 4) };
        let k = &set[(h % n4 as u64) as usize * 4 + side];
        let scheme = (1 + hash(h) % 15) as f32;
        let side = [l.face[1], -l.face[0]];
        let half = l.width * 0.5;
        // the sidewalk is highest at one corner of the lot: the house stands there and steps
        let y = (-1..=1).map(|t| g.survey_at(l.x + side[0] * half * f64::from(t) * 0.9, l.z + side[1] * half * f64::from(t) * 0.9)).fold(f64::MIN, f64::max) - 0.1;
        let yw = yaw(l.face);
        let xdir = DVec3::new(yw.cos(), 0.0, -yw.sin());
        let at = DVec3::new(l.x, y + 0.16, l.z) - xdir * half;
        let sx = l.width / k.width;
        let (c, sn) = (yw.cos(), yw.sin());
        for &(proto, role) in &k.parts {
            let row = |r: [f64; 4]| r.map(|v| v as f32);
            s.instances.push(ScatterInstance {
                m: [row([c * sx, 0.0, sn, at.x]), row([0.0, 1.0, 0.0, at.y]), row([-sn * sx, 0.0, c, at.z])],
                proto,
                seed: hash(h + 3) as u32,
                a: role + 8.0 * scheme,
                sat: 0.0,
            });
        }
        // footing down to the yard on the low side
        let low = (-1..=1)
            .map(|t| g.at(l.x - l.face[0] * l.depth * 0.5 + side[0] * half * f64::from(t), l.z - l.face[1] * l.depth * 0.5 + side[1] * half * f64::from(t)))
            .fold(f64::MAX, f64::min)
            .min(y - 0.5);
        let back = 16.0f64.min(l.depth - 3.0);
        let f0 = DVec3::new(l.x, 0.0, l.z) - DVec3::new(l.face[0], 0.0, l.face[1]) * if shop { 0.05 } else { 3.2 };
        let f1 = f0 - DVec3::new(l.face[0], 0.0, l.face[1]) * back;
        let (lo, hi) = (f0.min(f1) - DVec3::new(side[0].abs(), 0.0, side[1].abs()) * (half - 0.15), f0.max(f1) + DVec3::new(side[0].abs(), 0.0, side[1].abs()) * (half - 0.15));
        s.block(DVec3::new(lo.x, low - 1.0, lo.z), DVec3::new(hi.x, y + 0.2, hi.z), 0.02, mat::FOOTING, 0.0);
        n += 1;
    }
    // the Painted Ladies, every board and baluster
    if let Some((px, pz)) = spot {
        for lot in sf_victorian::painted_ladies_lots(0.0) {
            let m = row_house(&lot.spec)?;
            let z = pz + lot.x;
            let y = (0..=2).map(|t| g.survey_at(px + 0.5, z + lot.width * 0.5 * f64::from(t))).fold(f64::MIN, f64::max) + 0.06;
            // the row's x runs south from Hayes; the fronts face west across Steiner
            let at = DVec3::new(px, y, z);
            let [mut solid, glass] = crate::split(&m);
            let _ = &mut solid;
            place(s, &solid, at, -std::f64::consts::FRAC_PI_2, 1.0, 8.0 * lot.scheme as f32);
            place(clear, &glass, at, -std::f64::consts::FRAC_PI_2, 1.0, 0.0);
            let low = g.at(px + 12.0, z + 3.8).min(y - 0.5);
            s.block(DVec3::new(px + 3.0, low - 1.0, z + 0.15), DVec3::new(px + 19.0, y + 0.1, z + lot.width - 0.15), 0.02, mat::FOOTING, 0.0);
        }
    }
    Ok(Built { houses: n, lots: all.len() })
}

/// City Hall, Civic Center Plaza and UN Plaza in their published places, on the survey.
pub fn civic(s: &mut Scene, clear: &mut Scene, g: &Ground) -> Result<Vec<(f64, f64)>, Box<dyn std::error::Error>> {
    use foreplay_polyamour::sf_civic::{CityHallSpec, city_hall, civic_center_plaza, un_plaza, un_plaza_trees};
    let [cx, cz] = CITY_HALL;
    let y = g.survey_at(cx + 90.0, cz);
    let at = DVec3::new(cx, y, cz);
    let hall = city_hall(&CityHallSpec::default())?;
    let (plaza, mut trees) = civic_center_plaza()?;
    let un = un_plaza()?;
    for m in [&hall, &plaza, &un] {
        let [solid, glass] = crate::split(m);
        place(s, &solid, at, 0.0, 1.0, 0.0);
        place(clear, &glass, at, 0.0, 1.0, 0.0);
    }
    trees.extend(un_plaza_trees());
    Ok(trees.into_iter().map(|(x, z)| (x + cx, z + cz)).collect())
}

/// Places for trees: street trees here and there, groves in the parks.
pub fn tree_spots(g: &Ground, dell: &crate::park::Grove) -> (Vec<(f64, f64, f64)>, Vec<(f64, f64, f64)>) {
    let mut street = Vec::new();
    let mut park = Vec::new();
    let (x0, x1, z0, z1) = g.extent();
    let mut k = 0u64;
    // Golden Gate Park, Buena Vista and the Panhandle: cypress, pine and eucalyptus in groves,
    // with meadows between
    let mut z = z0 + 6.0;
    while z < z1 - 6.0 {
        let mut x = x0 + 6.0;
        while x < x1 - 6.0 {
            k += 1;
            let jx = x + (unit(k) - 0.5) * 11.0;
            let jz = z + (unit(k + 999) - 0.5) * 11.0;
            let w = wild(jx, jz);
            let pan = jx > -1790.0 && jx < -600.0 && jz > 232.0 && jz < 315.0;
            let grove = 0.5 + 0.5 * (jx * 0.011).sin() * (jz * 0.014 + 1.3).cos() + 0.3 * ((jx * 0.031 + jz * 0.023).sin());
            if (w > 0.3 && grove > 0.45 && g.street_near(jx, jz, 9.0).is_none() && crate::park::drive_gap(&g.drives, jx, jz) > 3.0 && !crate::park::in_dell(g, dell, jx, jz)) || (pan && unit(k + 5) < 0.35) {
                park.push((jx, jz, 0.8 + 0.5 * unit(k + 77)));
            }
            x += 9.0;
        }
        z += 9.0;
    }
    // Alamo Square: cypress and pine round the edge of the lawn
    for i in 0..60 {
        let t = i as f64 / 60.0 * std::f64::consts::TAU;
        let (rx, rz) = (125.0, 82.0);
        let (x, z) = (-7.0 + rx * t.cos() * (0.85 + 0.15 * unit(i + 1)), 1.0 + rz * t.sin() * (0.85 + 0.15 * unit(i + 2)));
        if !(x > 60.0 && z > -40.0 && z < 60.0) {
            park.push((x, z, 0.7 + 0.4 * unit(i + 3)));
        }
    }
    // street trees: about one lot in five
    for st in &g.streets {
        let n = ((st.b - st.a) / 9.0) as usize;
        for i in 0..n {
            k += 1;
            if unit(k * 13) > 0.22 {
                continue;
            }
            for side in [-1.0, 1.0] {
                let (x, z) = st.point(st.a + 12.0 + 9.0 * i as f64);
                let off = side * (STREET * 0.5 - 1.2);
                let (x, z) = if st.ns { (x + off, z) } else { (x, z + off) };
                if unit(k * 7 + side as u64) < 0.5 && !kept_free(x, z) {
                    street.push((x, z, 0.45 + 0.2 * unit(k * 3)));
                }
            }
        }
    }
    (street, park)
}
