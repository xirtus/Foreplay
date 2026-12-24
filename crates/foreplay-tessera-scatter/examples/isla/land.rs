// SPDX-License-Identifier: MPL-2.0
//! The island's ground, sea, roads and forest as pieces to draw.

use std::collections::HashSet;

use bevy_math::{DVec2, DVec3, IVec2, Vec2, Vec3};
use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_isla::{Isla, Quarter, smooth};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::skyline_kit::Mesher;
use foreplay_terrain::landform::RouteStation;
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};

use crate::city::mat;
use crate::house::Scene;

pub const LAND: u32 = 45;
pub const SEA: u32 = 46;
pub const CROWN: u32 = 47;

/// Cells of the height grid along a side of one tile.
const TILE: u32 = 64;

/// Ground in tiles, each with coarser levels and a skirt that hides the seams between levels.
/// `paved` says where streets lie on the ground, so that it stays under them.
pub fn ground(s: &mut Scene, isla: &Isla, paved: &dyn Fn(Vec2) -> f32) {
    let f = isla.map.height_field();
    let (land, paint) = (&isla.map.land, &isla.map.ground);
    let tiles = f.width.div_ceil(TILE);
    for tz in 0..tiles {
        for tx in 0..tiles {
            let mut deepest = f32::MIN;
            let mut lods = Vec::new();
            for (step, min_px) in [(1u32, 900.0f32), (2, 420.0), (4, 170.0), (8, 0.0)] {
                let n = TILE / step;
                let mut vertices = Vec::with_capacity(((n + 3) * (n + 3)) as usize);
                for j in 0..n + 3 {
                    for i in 0..n + 3 {
                        let skirt = i == 0 || j == 0 || i == n + 2 || j == n + 2;
                        let at = |k: u32, t: u32| (t * TILE + (k.clamp(1, n + 1) - 1) * step).min(f.width - 1);
                        let (x, z) = (at(i, tx), at(j, tz));
                        let p = f.cell_world_pos(x, z);
                        let mut h = f.data[(z * f.width + x) as usize];
                        deepest = deepest.max(h);
                        h -= 0.9 * paved(p);
                        let worn = (land.trodden.get_f32(x, z) * 0.75).max(land.compaction.get_f32(x, z) * 0.8);
                        vertices.push(ScatterVertex {
                            pos: [p.x, if skirt { h - 6.0 * step as f32 } else { h }, p.y],
                            normal: f.normal_at_cell(x, z).to_array(),
                            uv: [paint.grass.get_f32(x, z).max(paint.trees.get_f32(x, z)), worn],
                            aux: paint.rock.get_f32(x, z),
                        });
                    }
                }
                let mut indices = Vec::new();
                let row = n + 3;
                for j in 0..n + 2 {
                    for i in 0..n + 2 {
                        let k = j * row + i;
                        indices.extend([k, k + row, k + row + 1, k, k + row + 1, k + 1]);
                    }
                }
                lods.push(ScatterLod { vertices, indices, min_px });
            }
            // nothing to see where the whole tile lies deep under water
            if deepest < -14.0 {
                continue;
            }
            s.protos.push(ScatterPrototype { lods, material: LAND, two_sided: true });
            s.put(s.protos.len() as u32 - 1, DVec3::ZERO, 0.0, DVec3::ONE, 0.0);
        }
    }
}

/// The sea, fine along the shore and wide outside.
pub fn sea(s: &mut Scene, isla: &Isla) {
    let f = isla.map.height_field();
    let half = 4096.0f32;
    let mut part = |x0: f32, z0: f32, size: f32, n: u32| {
        let mut m = Mesher::default();
        let mut ids = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let p = Vec2::new(x0, z0) + Vec2::new(i as f32, j as f32) * size / n as f32;
                let deep = if p.abs().max_element() < half { -f.sample_bilinear(p) } else { 30.0 };
                ids.push(m.v(DVec3::new(f64::from(p.x), 0.0, f64::from(p.y)), DVec3::Y, DVec2::new(f64::from(deep.max(-1.0)), 0.0), 0.0));
            }
        }
        for j in 0..n {
            for i in 0..n {
                let k = (j * (n + 1) + i) as usize;
                let row = n as usize + 1;
                m.quad([ids[k], ids[k + row], ids[k + row + 1], ids[k + 1]]);
            }
        }
        s.once(&m.done(), SEA, DVec3::ZERO, 0.0);
    };
    let t = half / 8.0;
    for j in 0..16 {
        for i in 0..16 {
            let lo = Vec2::new(i as f32, j as f32) * t - half;
            let wet = (0..=16).any(|b| (0..=16).any(|a| f.sample_bilinear(lo + Vec2::new(a as f32, b as f32) * t / 16.0) < 1.0));
            if wet {
                part(lo.x, lo.y, t, 64);
            }
        }
    }
    for j in -7..=7i32 {
        for i in -7..=7i32 {
            if i != 0 || j != 0 {
                part(-half + i as f32 * 2.0 * half, -half + j as f32 * 2.0 * half, 2.0 * half, 4);
            }
        }
    }
}

/// A band along stations, `rows` as (metres to the side, metres up); `mark` gives uv and aux.
fn band(st: &[RouteStation], rows: &[(f32, f32)], mark: &dyn Fn(&RouteStation, f32) -> (DVec2, f32)) -> PieceMesh {
    let mut m = Mesher::default();
    let mut last: Vec<u32> = Vec::new();
    for c in st {
        let side = Vec2::new(-c.tangent.y, c.tangent.x);
        let ids: Vec<u32> = rows
            .iter()
            .map(|&(a, up)| {
                let p = c.center + Vec3::new(side.x * a, up - c.bank * a, side.y * a);
                let n = Vec3::new(side.x * c.bank - c.tangent.x * c.grade, 1.0, side.y * c.bank - c.tangent.y * c.grade).normalize();
                let (uv, aux) = mark(c, a);
                m.v(p.as_dvec3(), n.as_dvec3(), uv, f64::from(aux))
            })
            .collect();
        for k in 1..rows.len() {
            if !last.is_empty() {
                m.quad([last[k - 1], last[k], ids[k], ids[k - 1]]);
            }
        }
        last = ids;
    }
    m.done()
}

/// Road surfaces, kerb walls and piers of the bridges.
pub fn roads(s: &mut Scene, isla: &Isla) {
    let pier = foreplay_polyamour::building_trim::lathe(&[DVec2::new(1.25, 0.0), DVec2::new(1.1, 0.5), DVec2::new(1.1, 1.0), DVec2::new(0.0, 1.0)], DVec3::ZERO, 16);
    let pier = s.proto(&pier, mat::CONCRETE);
    for r in &isla.map.land.routes {
        let wide = r.spec.half_width_m;
        let paved = wide > 4.0;
        // every fourth metre is enough for a drawn line
        let st: Vec<RouteStation> = r.stations.iter().step_by(if paved { 4 } else { 3 }).copied().collect();
        for run in 0..st.len().div_ceil(40) {
            let part = &st[run * 40..(run * 40 + 41).min(st.len())];
            if part.len() < 2 {
                continue;
            }
            if paved {
                let mark = |c: &RouteStation, a: f32| (DVec2::new(f64::from(a), f64::from(c.along_m)), wide / 20.0);
                let crown = 0.16;
                s.once(&band(part, &[(-wide, 0.05), (0.0, 0.05 + crown), (wide, 0.05)], &mark), mat::ASPHALT, DVec3::ZERO, 0.0);
                // shoulders, and a wall down the middle of the motorway
                let earth = |_: &RouteStation, _: f32| (DVec2::new(0.2, 0.75), 0.0);
                for k in [-1.0f32, 1.0] {
                    let rows = [(k * wide, 0.05), (k * (wide + 1.6), -0.1), (k * (wide + 4.5), -1.6)];
                    let rows = if k > 0.0 { rows } else { [rows[2], rows[1], rows[0]] };
                    s.once(&band(part, &rows, &earth), LAND, DVec3::ZERO, 0.0);
                }
                let none = |c: &RouteStation, a: f32| (DVec2::new(f64::from(a), f64::from(c.along_m)), 0.0);
                let wall = |at: f32, high: f32| [(at - 0.32, 0.0), (at - 0.12, high * 0.35), (at - 0.09, high), (at + 0.09, high), (at + 0.12, high * 0.35), (at + 0.32, 0.0)];
                if wide > 6.0 {
                    s.once(&band(part, &wall(0.0, 0.95), &none), mat::CONCRETE, DVec3::ZERO, 0.0);
                }
                for piece in part.chunk_by(|a, b| a.bridge == b.bridge).filter(|p| p[0].bridge && p.len() > 1) {
                    for k in [-1.0, 1.0] {
                        s.once(&band(piece, &wall(k * (wide + 0.4), 1.05), &none), mat::CONCRETE, DVec3::ZERO, 0.0);
                    }
                    let deck = [(wide + 0.75, 0.0), (wide + 0.75, -0.9), (wide * 0.55, -2.1), (-wide * 0.55, -2.1), (-wide - 0.75, -0.9), (-wide - 0.75, 0.0)];
                    s.once(&band(piece, &deck, &none), mat::CONCRETE, DVec3::ZERO, 0.0);
                    for c in piece.iter().step_by(8) {
                        let side = Vec2::new(-c.tangent.y, c.tangent.x);
                        for k in [-0.5, 0.5] {
                            let p = Vec2::new(c.center.x, c.center.z) + side * wide * k;
                            let foot = isla.height(p.x, p.y) - 1.0;
                            let high = c.center.y - 2.0 - foot;
                            if high > 1.5 {
                                s.put(pier, DVec3::new(f64::from(p.x), f64::from(foot), f64::from(p.y)), 0.0, DVec3::new(1.0, f64::from(high), 1.0), 0.0);
                            }
                        }
                    }
                }
            } else {
                let earth = |_: &RouteStation, a: f32| (DVec2::new(0.4, if a.abs() < wide * 0.95 { 1.0 } else { 0.1 }), 0.0);
                s.once(&band(part, &[(-wide - 0.9, -0.12), (-wide * 0.8, 0.16), (-wide * 0.45, 0.06), (0.0, 0.17), (wide * 0.45, 0.06), (wide * 0.8, 0.16), (wide + 0.9, -0.12)], &earth), LAND, DVec3::ZERO, 0.0);
            }
        }
    }
}

pub fn unit(h: u32) -> f32 {
    let h = h.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

/// How the trees of the forest grow: height of the crown to its width, how far its boughs reach
/// out, and how low they hang.
const HABITS: [(f64, f64, f64); 6] = [
    // a broad rain tree, two round ones, a tall one that stands over the others, a flat
    // umbrella and a narrow one
    (0.55, 0.72, 0.15), (0.85, 0.55, 0.35), (0.75, 0.62, 0.30), (1.45, 0.45, 0.55), (0.30, 0.85, 0.05), (1.70, 0.30, 0.80),
];

/// The crown of a forest tree as it looks from afar: boughs that each carry a cloud of leaves of
/// their own, with gaps and shadow between them. `fine` boughs stand round the middle one.
fn crown(seed: u32, fine: usize, cols: usize) -> PieceMesh {
    let mut m = Mesher::default();
    let r = |k: usize| f64::from(unit(seed * 97 + k as u32));
    let (tall, reach, low) = HABITS[seed as usize % HABITS.len()];
    for b in 0..=fine {
        let a = b as f64 * 2.399 + r(b * 5) * 1.1;
        // the middle bough on top, the others round it, the lower the farther out
        let t = b as f64 / fine as f64;
        let out = reach * t.sqrt() * (0.75 + 0.5 * r(b * 5 + 1));
        let c = DVec3::new(a.cos() * out, 0.75 + tall * (0.42 - (0.42 + low) * t * (0.7 + 0.6 * r(b * 5 + 2))), a.sin() * out);
        let size = (0.52 - 0.16 * t) * (0.8 + 0.45 * r(b * 5 + 3));
        let form = DVec3::new(1.0, (0.55 + 0.25 * tall).min(0.9), 1.0) * size;
        let rows = cols / 2;
        let mut ids = Vec::new();
        for j in 0..=rows {
            for i in 0..=cols {
                let (t, a) = (j as f64 / rows as f64 * std::f64::consts::PI * 0.86, (i % cols) as f64 / cols as f64 * std::f64::consts::TAU);
                let d = DVec3::new(t.sin() * a.cos(), t.cos(), t.sin() * a.sin());
                let ragged = 0.82 + 0.36 * r(400 + b * 64 + j * cols + i % cols);
                // light falls on the whole tree more than on the single bough
                let n = d * 0.75 + (c - DVec3::Y * 0.6 + d * size).normalize_or(DVec3::Y) * 0.6;
                ids.push(m.v(c + d * form * ragged, n, DVec2::ZERO, 0.0));
            }
        }
        for j in 0..rows {
            for i in 0..cols {
                let k = j * (cols + 1) + i;
                m.quad([ids[k], ids[k + 1], ids[k + cols + 2], ids[k + cols + 1]]);
            }
        }
    }
    m.done()
}

/// A coconut palm, one metre high when unscaled: a leaning ringed trunk and drooping fronds.
fn palm(seed: u32, sides: usize) -> (PieceMesh, PieceMesh) {
    let lean = 0.10 + 0.16 * f64::from(unit(seed));
    let line: Vec<DVec3> = (0..=8).map(|i| f64::from(i) / 8.0).map(|t| DVec3::new(lean * t * t, t, 0.03 * (t * 5.0).sin())).collect();
    let trunk = foreplay_polyamour::building_trim::tube(&line, 0.014, sides);
    let mut m = Mesher::default();
    for k in 0..17u32 {
        let a = f64::from(k) * 2.399 + f64::from(unit(seed + k)) * 0.5;
        let rise = 0.75 - 1.25 * f64::from(k) / 17.0;
        let (dir, side) = (DVec3::new(a.cos(), 0.0, a.sin()), DVec3::new(-a.sin(), 0.0, a.cos()));
        let mut last: Option<[u32; 3]> = None;
        for i in 0..=6 {
            let t = f64::from(i) / 6.0;
            let c = DVec3::new(lean, 1.0, 0.0) + dir * 0.30 * t + DVec3::Y * (rise * 0.30 * t - 0.30 * t * t);
            let wide = 0.055 * (t * std::f64::consts::PI * 0.9 + 0.25).sin().max(0.02);
            let n = (DVec3::Y + dir * (0.8 * t - rise * 0.4)).normalize();
            let v = [c + side * wide - DVec3::Y * wide * 0.7, c, c - side * wide - DVec3::Y * wide * 0.7].map(|p| m.v(p, n, DVec2::ZERO, 0.0));
            if let Some(l) = last {
                m.quad([l[0], l[1], v[1], v[0]]);
                m.quad([l[1], l[2], v[2], v[1]]);
            }
            last = Some(v);
        }
    }
    (trunk, m.done())
}

/// A grown tree from Flora at the size of [`crown`], for the ones that stand near: leaves in three
/// levels, with the wood in the first.
fn leafy(k: u32) -> Vec<ScatterLod> {
    let recipe = FloraRecipe { height_m: 14.0, crown_radius_m: 5.5, wind: [0.2, 0.0, 0.1], ..FloraRecipe::hornbeam([1337u64, 77, 4242][k as usize % 3]) };
    let Ok(tree) = grow_hornbeam(&recipe) else { return Vec::new() };
    let small = |p: Vec3| p / 5.5 - Vec3::Y * 1.15;
    let leaves = |every: f32, grow: f32, min_px: f32| {
        let mut l = ScatterLod { vertices: Vec::new(), indices: Vec::new(), min_px };
        for (i, f) in tree.leaves.iter().enumerate().filter(|(i, _)| unit(*i as u32 * 7 + 1) * every <= 1.0) {
            let across = f.axis.cross(f.normal).normalize_or(Vec3::X);
            let (long, wide) = (f.length_m * grow, f.width_m * grow * 0.5);
            let round = (f.base - Vec3::Y * 7.0).normalize_or(Vec3::Y);
            let up = if f.normal.dot(round) < 0.0 { -f.normal } else { f.normal };
            let normal = (up * 0.7 + round * 0.6 + Vec3::Y * 0.15).normalize().to_array();
            let n = l.vertices.len() as u32;
            for (a, w, uv) in [(0.0, 0.0, [0.5, 0.0]), (0.42, wide, [1.0, 0.4]), (1.0, 0.0, [0.5, 1.0]), (0.42, -wide, [0.0, 0.4])] {
                let p = f.base + f.axis * long * a + across * w;
                l.vertices.push(ScatterVertex { pos: small(p).to_array(), normal, uv, aux: 1.0 + unit(i as u32 + 9) });
            }
            l.indices.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
        }
        l
    };
    let mut near = leaves(1.6, 1.7, 420.0);
    let wood = tree.mesh(HornbeamLod::Far);
    let n = near.vertices.len() as u32;
    near.vertices.extend(wood.vertices.iter().map(|v| ScatterVertex { pos: small(Vec3::from(v.position)).to_array(), normal: v.normal, uv: v.uv, aux: 3.0 }));
    near.indices.extend(wood.indices.chunks_exact(3).filter(|t| t.iter().all(|&i| wood.vertices[i as usize].surface != HornbeamSurface::Lamina)).flatten().map(|i| i + n));
    vec![near, leaves(5.0, 2.9, 150.0), leaves(16.0, 5.0, 34.0)]
}

/// Rain forest where the land carries trees, palms along the beaches.
/// `clear` are points that new roads run over.
pub fn forest(s: &mut Scene, isla: &Isla, clear: &[DVec2]) -> usize {
    let cell = |p: Vec2| (p / 9.0).floor().as_ivec2();
    let clear: HashSet<_> = clear.iter().map(|p| cell(p.as_vec2())).collect();
    let crowns: Vec<u32> = (0..6)
        .map(|k| {
            let lod = |boughs, cols, min_px| crate::house::lod(&crown(k, boughs, cols), min_px);
            let mut lods = leafy(k);
            lods.extend([lod(13, 8, 16.0), lod(6, 6, 0.0)]);
            s.protos.push(ScatterPrototype { lods, material: CROWN, two_sided: true });
            s.protos.len() as u32 - 1
        })
        .collect();
    let palms: Vec<[u32; 2]> = (0..4)
        .map(|k| {
            let (trunk, fronds) = palm(k * 31 + 3, 7);
            let trunk = s.proto(&trunk, mat::BARK);
            s.protos.push(ScatterPrototype { lods: vec![crate::house::lod(&fronds, 0.0)], material: CROWN, two_sided: true });
            [trunk, s.protos.len() as u32 - 1]
        })
        .collect();
    let f = isla.map.height_field();
    let trees = &isla.map.ground.trees;
    let mut n = 0;
    let step = 9.5f32;
    let across = (8192.0 / step) as u32;
    for j in 0..across {
        for i in 0..across {
            let k = j * across + i;
            let p = Vec2::new(i as f32 + unit(k * 3), j as f32 + unit(k * 3 + 1)) * step - 4090.0;
            let h = f.sample_bilinear(p);
            if h < 1.3 {
                continue;
            }
            if (-1..=1).any(|j| (-1..=1).any(|i| clear.contains(&(cell(p) + IVec2::new(i, j))))) {
                continue;
            }
            let field = isla.district(p).is_some_and(|d| d.quarter == Quarter::Farms);
            if foreplay_isla::streets::streets().depth(p) > -2.0 || field && unit(k * 7) > 0.06 {
                continue;
            }
            let g = f.world_to_grid(p).as_uvec2();
            let on_road = isla.map.land.footprint.get_f32(g.x, g.y) > 0.05;
            let own = unit(k * 3 + 2);
            let at = |down: f32| DVec3::new(f64::from(p.x), f64::from(h - down), f64::from(p.y));
            if on_road {
                continue;
            }
            if h < 7.0 {
                if own < 0.24 {
                    let high = f64::from(8.0 + 8.0 * unit(k * 5));
                    for id in palms[k as usize % 4] {
                        s.put(id, at(0.3), f64::from(own) * 40.0, DVec3::splat(high), 0.0);
                    }
                    n += 1;
                }
                continue;
            }
            // the wet west and south are forest, the dry lee of the mountains is open
            let wet = 0.42 + 0.35 * smooth(1500.0, -2500.0, p.x);
            let slope = f.slope_at(p).tan();
            if own < (trees.get_f32(g.x, g.y) * 0.9 + wet * 0.6) * smooth(1.1, 0.6, slope) * smooth(760.0, 520.0, h) {
                let r = f64::from(5.0 + 5.0 * unit(k * 5));
                s.put(crowns[k as usize % crowns.len()], at(0.5), f64::from(own) * 60.0, DVec3::new(r, r * (1.0 + 0.5 * f64::from(unit(k * 11))), r), 0.0);
                n += 1;
            }
        }
    }
    n
}
