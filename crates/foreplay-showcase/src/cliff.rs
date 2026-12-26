//! High-detail escarpment rock: a dedicated ~0.5 m mesh draped over the
//! stretched heightfield cliff band.
//!
//! For every 0.5 m column along X the baked terrain is profiled across the
//! cliff line (Z) to find the sheer face. The profile (plateau apron, face,
//! foot apron) is resampled by arc length and every point is pushed out along
//! the smoothed profile normal by a rock displacement: storeys with terraces,
//! dipping beds that jut out or are eaten away, joints, blocks, broken faces,
//! gullies, and cones of scree under them. The displacement is always outward
//! on the face, so the heightfield behind stays hidden; around the falls, the
//! bunker, side ribbons and roads it tucks 0.45 m under the terrain so the
//! mesh merges into it. On the long slopes at both ends only outcrops of the
//! harder beds come through ([`Column::bare`]).
//!
//! `cargo run --release -p foreplay-showcase --example cliff_look` draws it in
//! ten seconds without a graphics card.
//!
//! The profile uses the outer envelope of the 1 m bake and of the 2 m
//! triangulated render mesh (same diagonal split as `render.rs`), so the
//! coarse terrain cannot poke through the rock.

use crate::layout::{Layout, RoadKind, CELL, EXT_X, EXT_Z, POOL_LEVEL};
use crate::mesh::{mat, Mesh, Vertex};
use crate::noise::{fbm, ridged, smoothstep};
use bevy_math::{Vec2, Vec3};

/// Column spacing along X (metres).
pub const DX: f32 = 0.5;
const X0: f32 = -452.0;
const X1: f32 = 366.0;
pub(crate) const ROWS_TOP: usize = 12;
pub(crate) const ROWS_FACE: usize = 112;
const ROWS_FOOT: usize = 20;
/// Total profile points per column.
pub const ROWS: usize = ROWS_TOP + ROWS_FACE + ROWS_FOOT + 1;
const APRON_TOP: f32 = 6.0;
const APRON_FOOT: f32 = 10.0;
/// How far a tucked vertex sinks under the terrain.
const TUCK: f32 = -0.45;
/// Rock base tint (linear), a cool grey granite.
pub const GRANITE: [f32; 3] = [0.30, 0.295, 0.28];

#[inline]
fn hash(a: i32, b: i32, seed: u32) -> f32 {
    let mut h = (a as u32).wrapping_mul(0x8da6_b343) ^ (b as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h & 0xffffff) as f32 / 16_777_216.0
}

/// The cell of an uneven row of cells of about `size`: (cell, distance from its near edge,
/// its length).
fn cell(x: f32, size: f32, salt: i32, seed: u32) -> (i32, f32, f32) {
    let edge = |k: i32| (k as f32 + 0.72 * hash(k, salt, seed)) * size;
    let mut k = (x / size).floor() as i32;
    if x < edge(k) {
        k -= 1;
    }
    let (a, b) = (edge(k), edge(k + 1));
    (k, x - a, b - a)
}

/// Rock broken the way hard rock breaks: shallow hollows that meet in sharp ridges.
/// 0..about 1 over cells of one unit.
fn broken(p: Vec2, seed: u32) -> f32 {
    let (ci, cj) = (p.x.floor() as i32, p.y.floor() as i32);
    let mut low = f32::MAX;
    for i in ci - 1..=ci + 1 {
        for j in cj - 1..=cj + 1 {
            let c = Vec2::new(i as f32 + hash(i, j, seed), j as f32 + hash(i, j, seed + 1));
            let d = p - c;
            let tilt = Vec2::new(hash(i, j, seed + 2) - 0.5, hash(i, j, seed + 3) - 0.35) * 0.9;
            low = low.min(0.5 * hash(i, j, seed + 4) + tilt.dot(d) + 0.55 * d.length_squared());
        }
    }
    low.clamp(-0.4, 1.2)
}

/// How deep in one of the gullies that run down the face a place is, 0..1.
pub fn gully(x: f32, y: f32) -> f32 {
    let u = x + fbm(Vec2::new(y * 0.045, x * 0.004), 3, 611) * 9.0;
    let mut deep: f32 = 0.0;
    for near in -1..=1 {
        let (k, at, long) = cell(u + near as f32 * 30.0, 30.0, 5, 613);
        let middle = at - long * 0.5 - near as f32 * 30.0;
        // narrow at the foot, open at the top, none like the other
        let half = 2.2 + 3.6 * hash(k, 7, 613) + 0.09 * (y - 15.0).max(0.0);
        let own = 0.35 + 0.65 * hash(k, 9, 613);
        deep = deep.max(own * (1.0 - middle.abs() / half).max(0.0).powf(0.7));
    }
    deep
}

/// The height in the stack of beds of a place on the face.
fn bedding(u: f32, y: f32, fault: i32, seed: u32) -> f32 {
    y + u * 0.045 + fbm(Vec2::new(u * 0.012, 0.37), 3, seed) * 6.0 + fbm(Vec2::new(u * 0.07, 1.7), 2, seed + 5) * 0.9 + 3.0 * hash(fault, 1, seed + 6)
}

/// The colour of the rock there: every bed has its own, with thin dark and rusty seams, and
/// where blocks have come away it is pale and fresh.
fn bed_colour(u: f32, y: f32, seed: u32) -> [f32; 3] {
    let (fault, ..) = cell(u + y * 0.35, 47.0, 21, seed);
    let yy = bedding(u, y, fault, seed);
    let (bed, up, _) = cell(yy, 4.4, 3, seed);
    let (thin, ..) = cell(yy + fbm(Vec2::new(u * 0.3, y * 0.3), 2, seed + 61) * 0.5, 1.15, 63, seed);
    let mut tone = 0.74 + 0.42 * hash(bed, 65, seed) + 0.26 * (hash(thin, 67, seed) - 0.5);
    let mut rust = 0.55 * hash(bed, 69, seed).powi(2) + 0.5 * f32::from(u8::from(hash(thin, 71, seed) > 0.82));
    // soft rock under the ledges, stained by what seeps out of the seam
    let seep = (1.0 - up / 1.4).max(0.0) * f32::from(u8::from(hash(bed, 17, seed) < 0.45));
    rust += 0.5 * seep;
    tone *= 1.0 - 0.22 * seep;
    let scar = smoothstep(0.12, 0.3, fbm(Vec2::new(u * 0.09 + 40.0, y * 0.06), 3, seed + 73));
    tone += 0.24 * scar;
    rust *= 1.0 - 0.5 * scar;
    let rust = rust.min(1.0);
    [tone * (1.0 + 0.16 * rust), tone * (1.0 - 0.05 * rust), tone * (1.0 - 0.30 * rust)]
}

/// Gives a mesh sharp edges where its faces meet at more than about 32 degrees.
fn sharpen(m: &mut Mesh) {
    let at = |m: &Mesh, i: u32| Vec3::from(m.vertices[i as usize].pos);
    let faces: Vec<Vec3> = m.indices.chunks_exact(3).map(|t| (at(m, t[1]) - at(m, t[0])).cross(at(m, t[2]) - at(m, t[0]))).collect();
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); m.vertices.len()];
    for (k, i) in m.indices.iter().enumerate() {
        around[*i as usize].push(k as u32);
    }
    for (v, corners) in around.into_iter().enumerate() {
        // the sides that meet here, each with the sum of its faces
        let mut sides: Vec<(Vec3, Vec<u32>)> = Vec::new();
        for k in corners {
            let f = faces[k as usize / 3];
            let n = f.normalize_or(Vec3::Y);
            match sides.iter_mut().find(|s| s.0.normalize_or(Vec3::Y).dot(n) > 0.85) {
                Some(s) => {
                    s.0 += f;
                    s.1.push(k);
                }
                None => sides.push((f, vec![k])),
            }
        }
        for (i, (sum, corners)) in sides.into_iter().enumerate() {
            let mut own = m.vertices[v];
            own.normal = sum.normalize_or(Vec3::Y).to_array();
            if i == 0 {
                m.vertices[v] = own;
                continue;
            }
            let new = m.vertices.len() as u32;
            m.vertices.push(own);
            for k in corners {
                m.indices[k as usize] = new;
            }
        }
    }
}

/// How far the rock stands out of the face (metres, >= 0) at `u` along it and height `y`:
/// dipping beds that jut out as ledges or are eaten away under them, joints that run down
/// through several beds, the blocks between them each at its own depth, and broken faces.
/// Returns (metres, crack 0..1).
pub fn slab_disp(u: f32, y: f32, seed: u32) -> (f32, f32) {
    // beds dip and wander, and are faulted a little here and there
    let (fault, ..) = cell(u + y * 0.35, 47.0, 21, seed);
    let yy = bedding(u, y, fault, seed);
    let (bed, up, thick) = cell(yy, 4.4, 3, seed);
    let jut = |k: i32| {
        // no ledge runs on for ever
        let runs = smoothstep(-0.25, 0.25, fbm(Vec2::new(u * 0.035, k as f32 * 7.3), 2, seed + 9));
        1.9 * hash(k, 13, seed).powf(1.6) * runs
    };
    // the bed above rests on this one: its edge is sharp above and undercut below
    let mut d = jut(bed - 1) + (jut(bed) - jut(bed - 1)) * smoothstep(0.0, 0.45, up);
    let soft = if hash(bed, 17, seed) < 0.45 { 0.35 + 0.8 * hash(bed, 19, seed) } else { 0.0 };
    let seam = (1.0 - up / (0.5 + 0.2 * thick)).max(0.0) * soft;
    // joints
    let ju = u + fbm(Vec2::new(y * 0.07, u * 0.02), 3, seed + 7) * 3.2;
    let storey = (bed + (hash((ju / 19.0).floor() as i32, 23, seed) * 3.0) as i32).div_euclid(3);
    let (j, at, long) = cell(ju + 2.6 * hash(storey, 25, seed), 6.4, 27, seed);
    let side = at.min(long - at);
    let near = if at < long - at { j } else { j + 1 };
    let open = hash(near, storey, seed + 8);
    let notch = (1.0 - side / (0.25 + 0.9 * open)).max(0.0) * smoothstep(0.25, 0.6, open);
    let own = hash(j, storey, seed + 1);
    let tilt = Vec2::new(hash(j, storey, seed + 2) - 0.5, hash(j, storey, seed + 3) - 0.4);
    let block = 1.9 * own * own + tilt.x * (at - long * 0.5) * 0.32 + tilt.y * (up - thick * 0.5) * 0.22;
    // each block meets the next in a step, not a slope
    d += block.max(0.0) * smoothstep(0.0, 0.35, side);
    // the face goes up in storeys: a steep wall, then a terrace where the next stands back
    let (st, rise, tall) = cell(yy + 5.0 * hash((ju / 23.0).floor() as i32, 29, seed), 13.0, 31, seed);
    let r = rise / tall;
    d += (1.2 + 2.6 * hash(st, 33, seed)) * r * (1.0 - smoothstep(0.93, 1.0, r));
    // broken faces, large and small, with calmer slabs between them
    let q = Vec2::new(u + 0.35 * y, y);
    let rough = 0.6 + 0.4 * smoothstep(-0.25, 0.3, fbm(q * 0.06, 3, seed + 15));
    d += (broken(q * 0.27, seed + 31) * 4.4 + broken(Vec2::new(q.x, q.y * 1.3) * 0.62, seed + 41) * 2.3 + broken(q * 1.5, seed + 51) * 0.8) * rough;
    d += fbm(q * 0.9, 3, seed + 13) * 0.14;
    d -= notch * (0.7 + 1.5 * open) + seam;
    let crack = notch * 0.9 + (seam * 0.7).min(0.6);
    ((d + 0.55).max(0.0), crack.clamp(0.0, 1.0))
}

/// Scree at the foot: `back` metres out from the face. It lies in cones under the gullies,
/// blocks and all.
fn talus(x: f32, z: f32, back: f32) -> f32 {
    let cone = gully(x, 14.0).max(0.7 * gully(x - 2.0, 14.0)).max(0.7 * gully(x + 2.0, 14.0));
    let heap = (0.7 + 3.4 * cone + 1.1 * fbm(Vec2::new(x * 0.06, 3.3), 3, 925) - back * 0.52).max(0.0);
    let p = Vec2::new(x, z);
    let blocks = (0.75 - broken(p * 0.55, 921)).max(0.0) * 1.3 * smoothstep(0.42, 0.62, hash((x * 0.4) as i32, (z * 0.4) as i32, 927) * 0.3 + 0.35 + 0.3 * cone) + (0.6 - broken(p * 1.4, 923)).max(0.0) * 0.4;
    heap + blocks * smoothstep(0.0, 0.5, heap + 0.12)
}

#[derive(Clone, Debug)]
pub struct Column {
    pub x: f32,
    pub z_top: f32,
    pub z_bot: f32,
    pub h_top: f32,
    pub h_bot: f32,
    /// Final displaced profile points (z, y) per row, and the outward profile normal.
    pub pts: Vec<Vec2>,
    pub nrm: Vec<Vec2>,
    /// Displacement per row (negative = tucked under the terrain).
    pub disp: Vec<f32>,
    /// How much of the slope is bare rock: 1 on the sheer face, less where it runs out into
    /// the long slopes at both ends and only outcrops break through.
    pub bare: f32,
    /// Strip id (columns of one strip are stitched together).
    pub strip: u32,
}

impl Column {
    /// Height of the rock's foot, on top of the scree that lies against it.
    pub fn foot(&self) -> f32 {
        self.pts[ROWS_TOP + ROWS_FACE].y.max(self.h_bot)
    }
}

/// The escarpment rock surface.
#[derive(Clone, Debug, Default)]
pub struct Cliff {
    pub cols: Vec<Column>,
}

/// See [`Column::bare`].
fn bareness(x: f32) -> f32 {
    1.0 - 0.72 * smoothstep(236.0, 330.0, x).max(smoothstep(-318.0, -410.0, x)) - 0.28 * smoothstep(318.0, 366.0, x).max(smoothstep(-415.0, -452.0, x))
}

/// Render-mesh terrain height: the 2 m decimated grid split like `render.rs`
/// (triangles a-c-b and b-c-d per quad).
pub(crate) fn h_render(lay: &Layout, x: f32, z: f32) -> f32 {
    let step = 2usize;
    let g = &lay.height;
    let nx = (g.nx - 1) / step + 1;
    let nz = (g.nz - 1) / step + 1;
    let fx = ((x + EXT_X) / (CELL * step as f32)).clamp(0.0, nx as f32 - 1.001);
    let fz = ((z + EXT_Z) / (CELL * step as f32)).clamp(0.0, nz as f32 - 1.001);
    let (i, j) = (fx as usize, fz as usize);
    let (tx, tz) = (fx - i as f32, fz - j as f32);
    let at = |i: usize, j: usize| g.data[g.idx(i * step, j * step)];
    let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
    if tx + tz <= 1.0 {
        a + (b - a) * tx + (c - a) * tz
    } else {
        d + (c - d) * (1.0 - tx) + (b - d) * (1.0 - tz)
    }
}

/// Outer envelope of the baked and the rendered terrain.
pub(crate) fn h_env(lay: &Layout, x: f32, z: f32) -> f32 {
    lay.h(x, z).max(h_render(lay, x, z))
}

/// Find the sheer part of the profile at column x: (z_top, z_bot).
fn find_face(lay: &Layout, x: f32) -> Option<(f32, f32)> {
    let zc = lay.cliff_line(x);
    let step = 0.25;
    let n = 400;
    let z0 = zc - 50.0;
    let hs: Vec<f32> = (0..=n).map(|k| h_env(lay, x, z0 + k as f32 * step)).collect();
    let slope = |k: usize| (hs[k] - hs[k + 1]) / step;
    // runs of steep descent (> 45 deg, less on the long slopes), merging gaps shorter than 1.5 m
    let least = 0.38 + 0.62 * smoothstep(0.55, 1.0, bareness(x));
    let mut best: Option<(usize, usize, f32)> = None;
    let mut k = 0;
    while k < n {
        if slope(k) > least {
            let s = k;
            let mut e = k;
            let mut gap = 0;
            let mut j = k;
            while j < n {
                if slope(j) > least {
                    e = j + 1;
                    gap = 0;
                } else if slope(j) > -0.2 && gap < 6 {
                    gap += 1;
                } else {
                    break;
                }
                j += 1;
            }
            let drop = hs[s] - hs[e];
            if best.map(|b| drop > b.2).unwrap_or(true) {
                best = Some((s, e, drop));
            }
            k = e.max(k + 1);
        } else {
            k += 1;
        }
    }
    let (mut s, mut e, drop) = best?;
    if drop < 9.0 {
        return None;
    }
    // widen to take in the rounded shoulders
    let mut w = 0;
    while s > 0 && slope(s - 1) > 0.3 * least && w < 14 {
        s -= 1;
        w += 1;
    }
    w = 0;
    while e < n - 1 && slope(e) > 0.3 * least && w < 14 {
        e += 1;
        w += 1;
    }
    Some((z0 + s as f32 * step, z0 + e as f32 * step))
}

fn median(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

/// Distance from p to a road segment (xz) and the road height there.
fn seg_dist(p: Vec2, a3: Vec3, b3: Vec3) -> (f32, f32) {
    let a = Vec2::new(a3.x, a3.z);
    let b = Vec2::new(b3.x, b3.z);
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    ((a + ab * t).distance(p), a3.y + (b3.y - a3.y) * t)
}

impl Cliff {
    pub fn build(lay: &Layout) -> Self {
        // ---- 1. raw face extents per column
        let ncol = ((X1 - X0) / DX) as usize + 1;
        let xs: Vec<f32> = (0..ncol).map(|i| X0 + i as f32 * DX).collect();
        let raw: Vec<Option<(f32, f32)>> = xs.iter().map(|x| find_face(lay, *x)).collect();
        // median filter over +-2 m to drop single-column jumps
        let mut faces: Vec<Option<(f32, f32)>> = vec![None; ncol];
        for i in 0..ncol {
            if raw[i].is_none() {
                continue;
            }
            let lo = i.saturating_sub(4);
            let hi = (i + 5).min(ncol);
            let tops: Vec<f32> = raw[lo..hi].iter().flatten().map(|f| f.0).collect();
            let bots: Vec<f32> = raw[lo..hi].iter().flatten().map(|f| f.1).collect();
            if tops.len() >= 5 {
                faces[i] = Some((median(&tops), median(&bots)));
            }
        }

        // ---- 2. exclusion zones
        let falls: Vec<(f32, f32)> = lay.falls.iter().map(|f| (f.lip.x, f.width)).collect();
        let fall_lo = falls.iter().map(|(x, w)| x - w * 0.5).fold(f32::MAX, f32::min) - 0.75;
        let fall_hi = falls.iter().map(|(x, w)| x + w * 0.5).fold(f32::MIN, f32::max) + 0.75;
        let fall_top = lay.falls.iter().map(|f| f.lip.y).fold(f32::MIN, f32::max);
        let ribbons: Vec<(f32, f32, f32)> = crate::scene::side_falls(lay).iter().map(|f| (f.lip.x, f.width, f.lip.y)).collect();
        let bunker = lay.bunker_door;
        // road segments (a, b, half width) for the proximity test
        let segs: Vec<(Vec3, Vec3, f32)> = lay
            .roads
            .iter()
            .filter(|r| matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane | RoadKind::Dirt | RoadKind::Cobble))
            .flat_map(|r| r.pts.windows(2).map(move |w| (w[0], w[1], r.width * 0.5)))
            // a painted trail "climbing" a sheer face (rise > run) cannot be
            // walked anyway; the rock covers it
            .filter(|(a, b, _)| (a.y - b.y).abs() < Vec2::new(a.x - b.x, a.z - b.z).length())
            .collect();
        // columns inside the falls zone are dropped entirely: the curtains
        // fall in front of the bare heightfield there
        for (i, x) in xs.iter().enumerate() {
            if *x > fall_lo && *x < fall_hi {
                faces[i] = None;
            }
        }

        // ---- 3. strips (break on gaps and on jumps of the face line)
        let mut strip_of: Vec<Option<u32>> = vec![None; ncol];
        let mut sid = 0u32;
        for i in 0..ncol {
            if let Some(f) = faces[i] {
                let cont = i > 0
                    && strip_of[i - 1].is_some()
                    && faces[i - 1].map(|p| (p.0 - f.0).abs() < 8.0 && (p.1 - f.1).abs() < 8.0).unwrap_or(false);
                if !cont {
                    sid += 1;
                }
                strip_of[i] = Some(sid);
            }
        }
        // drop strips shorter than 6 m
        let mut len = std::collections::HashMap::<u32, usize>::new();
        for s in strip_of.iter().flatten() {
            *len.entry(*s).or_default() += 1;
        }
        for s in strip_of.iter_mut() {
            if let Some(id) = *s {
                if len[&id] < 12 {
                    *s = None;
                }
            }
        }
        // distance (m) to the nearest strip end
        let mut end_dist = vec![0.0f32; ncol];
        for i in 0..ncol {
            if let Some(id) = strip_of[i] {
                let mut a = 0;
                while i > a && strip_of[i - a - 1] == Some(id) {
                    a += 1;
                }
                let mut b = 0;
                while i + b + 1 < ncol && strip_of[i + b + 1] == Some(id) {
                    b += 1;
                }
                end_dist[i] = a.min(b) as f32 * DX;
            }
        }

        // ---- 4. profiles + displacement
        let mut cols = Vec::new();
        for i in 0..ncol {
            let (Some((z_top, z_bot)), Some(strip)) = (faces[i], strip_of[i]) else { continue };
            let x = xs[i];
            let near: Vec<(Vec3, Vec3, f32)> = segs.iter().filter(|(a, b, w)| a.x.min(b.x) - w - 7.0 < x && a.x.max(b.x) + w + 7.0 > x).copied().collect();
            // base profile points (z, y)
            let mut base: Vec<Vec2> = Vec::with_capacity(ROWS);
            for r in 0..ROWS_TOP {
                let z = z_top - APRON_TOP + APRON_TOP * r as f32 / ROWS_TOP as f32;
                base.push(Vec2::new(z, h_env(lay, x, z)));
            }
            // face: fine polyline, monotone, resampled by arc length
            let mut fine: Vec<Vec2> = Vec::new();
            let mut z = z_top;
            let mut ymin = f32::MAX;
            while z <= z_bot + 1e-3 {
                let y = h_env(lay, x, z).min(ymin);
                ymin = y;
                fine.push(Vec2::new(z, y));
                z += 0.1;
            }
            let mut acc = vec![0.0f32];
            for w in fine.windows(2) {
                acc.push(acc.last().unwrap() + w[0].distance(w[1]));
            }
            let total = *acc.last().unwrap();
            let mut k = 0;
            for r in 0..ROWS_FACE {
                let s = total * r as f32 / ROWS_FACE as f32;
                while k + 1 < acc.len() - 1 && acc[k + 1] < s {
                    k += 1;
                }
                let t = ((s - acc[k]) / (acc[k + 1] - acc[k]).max(1e-5)).clamp(0.0, 1.0);
                base.push(fine[k].lerp(fine[k + 1], t));
            }
            for r in 0..=ROWS_FOOT {
                let z = z_bot + APRON_FOOT * r as f32 / ROWS_FOOT as f32;
                base.push(Vec2::new(z, h_env(lay, x, z)));
            }
            let h_top = base[ROWS_TOP].y;
            let h_bot = base[ROWS_TOP + ROWS_FACE].y;
            // smoothed outward normals in the (z, y) plane
            let tang: Vec<Vec2> = (0..ROWS)
                .map(|r| {
                    let a = base[r.saturating_sub(1)];
                    let b = base[(r + 1).min(ROWS - 1)];
                    (b - a).normalize_or(Vec2::X)
                })
                .collect();
            let nrm: Vec<Vec2> = (0..ROWS)
                .map(|r| {
                    let lo = r.saturating_sub(7);
                    let hi = (r + 8).min(ROWS);
                    let mut t = Vec2::ZERO;
                    for tt in &tang[lo..hi] {
                        t += *tt;
                    }
                    let t = t.normalize_or(Vec2::X);
                    Vec2::new(-t.y, t.x)
                })
                .collect();

            // per-column keep factor (x only)
            // strip ends next to the falls stay full (the curtains hide them);
            // elsewhere they ramp into the terrain over 5 m
            let by_falls = (x - fall_lo).abs() < 3.0 || (x - fall_hi).abs() < 3.0;
            let mut keep_x: f32 = if by_falls { 1.0 } else { smoothstep(0.0, 5.0, end_dist[i]) };
            let bare = bareness(x);
            // distance beyond the falls' outer edges
            let fall_dx = (fall_lo - x).max(x - fall_hi);
            for (rx, rw, _) in &ribbons {
                keep_x = keep_x.min(smoothstep(rw * 0.5 + 0.6, rw * 0.5 + 3.5, (x - rx).abs()));
            }
            let buttress = 4.2 * smoothstep(0.05, 0.75, fbm(Vec2::new(x * 0.021, 5.1), 3, 931) * 0.5 + 0.5) + 0.8 * ridged(Vec2::new(x * 0.07, 2.0), 2, 933);
            let talus_foot = talus(x, z_bot, 0.0);
            let mut disp = vec![0.0f32; ROWS];
            for r in 0..ROWS {
                let p = base[r];
                let y = p.y;
                let (face_d, _) = slab_disp(x, y, 77);
                let below_lip = h_top - y;
                let above_foot = y - h_bot;
                let cut = gully(x, y);
                let mut d = 0.5 + (1.6 + buttress) * smoothstep(0.0, 5.0, below_lip) * (1.0 - cut) + face_d * (1.0 - 0.45 * cut);
                // soft cap: bulges past ~6 m flatten out
                d = d / (1.0 + d / 17.0);
                // soften the lip and the foot
                d = (d.min(1.1)).max(0.0) + (d - d.min(1.1)) * smoothstep(0.0, 3.0, below_lip);
                d = d * smoothstep(-0.5, 2.5, above_foot) + talus_foot * (1.0 - smoothstep(-0.5, 2.5, above_foot)) + 0.2;
                if r < ROWS_TOP {
                    let t = r as f32 / ROWS_TOP as f32;
                    let lip = (0.9 + face_d * 0.35).min(1.3);
                    d = TUCK + (lip - TUCK) * smoothstep(0.0, 1.0, t).powf(1.3);
                } else if r > ROWS_TOP + ROWS_FACE {
                    let t = (r - ROWS_TOP - ROWS_FACE) as f32 / ROWS_FOOT as f32;
                    let tl = talus(x, p.x, p.x - z_bot) + 0.1;
                    let start = disp[ROWS_TOP + ROWS_FACE];
                    let v = start + (tl - start) * smoothstep(0.0, 0.25, t);
                    d = v + (TUCK - v) * smoothstep(0.55, 1.0, t);
                }
                // outcrops: whole ledges of the harder beds come through the slope
                if bare < 0.999 {
                    let bed = y + x * 0.045 + fbm(Vec2::new(x * 0.03, 4.4), 3, 951) * 5.0;
                    let (a, b) = (base[r.saturating_sub(3)], base[(r + 3).min(ROWS - 1)]);
                    // steep ground sheds its soil
                    let steep = smoothstep(0.55, 1.25, (a.y - b.y) / (b.x - a.x).max(0.05));
                    let come = 0.42 + 0.34 * steep + 0.55 * fbm(Vec2::new(x * 0.05, bed * 0.16), 3, 953) + 0.45 * fbm(Vec2::new(x * 0.19, y * 0.27), 3, 955);
                    let through = smoothstep(-0.06, 0.16, come - 1.02 + bare * 0.92);
                    d = TUCK + (d * (0.32 + 0.68 * bare) - TUCK) * through;
                }
                // exclusions: the falls curtains (they fan out ~3 m per side
                // toward the pool), bunker block, roads and paths
                let mut keep = keep_x;
                if fall_dx < 8.0 {
                    let fan = 0.3 + 3.6 * smoothstep(fall_top, POOL_LEVEL, y) + 1.6 * broken(Vec2::new(x * 0.35, y * 0.35), 961).max(0.0);
                    keep = keep.min(smoothstep(fan, fan + 0.4 + fan * 0.4, fall_dx));
                }
                let bx = (x - bunker.x).abs() - 2.4 * fbm(Vec2::new(y * 0.16, x.signum()), 3, 957).max(-0.2) - 1.3 * broken(Vec2::new(x * 0.4, y * 0.4), 959);
                keep = keep.min(1.0 - (1.0 - smoothstep(9.5, 13.0, bx)) * (1.0 - smoothstep(bunker.y + 12.5, bunker.y + 18.0, y)));
                // roads and paths run on the aprons, never up the sheer face
                let steep = {
                    let (a, b) = (base[r.saturating_sub(2)], base[(r + 2).min(ROWS - 1)]);
                    (a.y - b.y).abs() > (a.x - b.x).abs()
                };
                if !steep {
                    let wp = Vec2::new(x, p.x);
                    for (a, b, hw) in &near {
                        let (dist, ry) = seg_dist(wp, *a, *b);
                        if dist < hw + 6.0 && (ry - y).abs() < 4.0 {
                            keep = keep.min(smoothstep(hw + 1.0, hw + 6.0, dist));
                        }
                    }
                    let m = lay.masks(x, p.x);
                    keep = keep.min(1.0 - smoothstep(0.05, 0.4, m.road.max(m.paved).max(m.dirt)));
                }
                disp[r] = TUCK + (d - TUCK) * keep;
            }
            let pts: Vec<Vec2> = (0..ROWS).map(|r| base[r] + nrm[r] * disp[r]).collect();
            cols.push(Column { x, z_top, z_bot, h_top, h_bot, pts, nrm, disp, bare, strip });
        }
        Self { cols }
    }

    /// Triangle mesh of the cliff (mat ROCK, aux 1 = escarpment). Vertex
    /// colour alpha carries dryness (1 - wetness); `ao` is a cavity term.
    pub fn mesh(&self, lay: &Layout) -> Mesh {
        let mut m = Mesh::new();
        let falls: Vec<(f32, f32)> = lay.falls.iter().map(|f| (f.lip.x, f.width)).collect();
        let ribbons: Vec<(f32, f32, f32)> = crate::scene::side_falls(lay).iter().map(|f| (f.lip.x, f.width, f.lip.y)).collect();
        let n = self.cols.len();
        let mut start: Vec<u32> = Vec::with_capacity(n);
        for (ci, c) in self.cols.iter().enumerate() {
            start.push(m.vertices.len() as u32);
            // cavity: displacement below its local (column + neighbours) average
            for r in 0..ROWS {
                let mut sum = 0.0;
                let mut cnt = 0.0;
                for dc in -4i32..=4 {
                    let cj = ci as i32 + dc;
                    if cj < 0 || cj >= n as i32 || self.cols[cj as usize].strip != c.strip {
                        continue;
                    }
                    let cc = &self.cols[cj as usize];
                    for dr in -4i32..=4 {
                        let rr = (r as i32 + dr).clamp(0, ROWS as i32 - 1) as usize;
                        sum += cc.disp[rr];
                        cnt += 1.0;
                    }
                }
                let avg = sum / cnt;
                let cav = (1.0 - (avg - c.disp[r]).max(0.0) * 0.6).clamp(0.25, 1.0);
                let p = c.pts[r];
                let y = p.y;
                let (_, crack) = slab_disp(c.x, y, 77);
                let foot = 0.65 + 0.35 * smoothstep(0.0, 4.0, y - c.h_bot);
                let ao = cav * (1.0 - 0.45 * crack) * if r > ROWS_TOP + ROWS_FACE { 0.85 } else { foot };
                // wetness: spray beside the main falls, seep chutes, the pool
                let mut wet: f32 = 0.0;
                for (fx, fw) in &falls {
                    let dx = ((c.x - fx).abs() - fw * 0.5).max(0.0);
                    wet = wet.max((1.0 - smoothstep(3.0, 26.0, dx)) * (1.0 - smoothstep(POOL_LEVEL + 4.0, POOL_LEVEL + 26.0, y)) * 0.9);
                }
                for (rx, rw, top) in &ribbons {
                    let dx = ((c.x - rx).abs() - rw * 0.5).max(0.0);
                    wet = wet.max((1.0 - smoothstep(0.5, 4.5, dx)) * smoothstep(top + 0.5, top - 3.0, y) * 0.85);
                }
                let tone = 0.9 + 0.2 * hash((c.x * 0.1) as i32, (y * 0.25) as i32, 5);
                let own = bed_colour(c.x, y, 77);
                let col = [GRANITE[0] * tone * own[0], GRANITE[1] * tone * own[1], GRANITE[2] * tone * own[2], 1.0 - wet.clamp(0.0, 1.0)];
                let nz = c.nrm[r];
                m.vertices.push(Vertex {
                    pos: [c.x, p.y, p.x],
                    normal: [0.0, nz.y, nz.x],
                    uv: [c.x, y],
                    color: col,
                    mat: mat::ROCK,
                    aux: 1.0,
                    wind: 0.0,
                    ao,
                });
            }
            if ci > 0 && self.cols[ci - 1].strip == c.strip {
                let a0 = start[ci - 1];
                let b0 = start[ci];
                for r in 0..ROWS as u32 - 1 {
                    // columns go +X, rows go down the face toward +Z: outward
                    // (+Z / +Y) winding is (a, a+1, b+1, b)
                    let (a, b) = (a0 + r, b0 + r);
                    m.quad_idx(a, a + 1, b + 1, b);
                }
            }
        }
        sharpen(&mut m);
        m
    }

    /// Displaced lip point (top of the face) of the column nearest x.
    pub fn column(&self, x: f32) -> Option<&Column> {
        let i = self.cols.partition_point(|c| c.x < x);
        [i.saturating_sub(1), i.min(self.cols.len().saturating_sub(1))]
            .into_iter()
            .filter_map(|k| self.cols.get(k))
            .filter(|c| (c.x - x).abs() <= DX)
            .min_by(|a, b| (a.x - x).abs().total_cmp(&(b.x - x).abs()))
    }

    /// Ledges on the face: (position, outward horizontal direction, ledge width
    /// estimate) where the displaced surface faces up and is not tucked.
    pub fn ledges(&self, every: usize) -> Vec<(Vec3, f32)> {
        let mut out = Vec::new();
        for c in self.cols.iter().step_by(every.max(1)) {
            for r in ROWS_TOP + 6..ROWS_TOP + ROWS_FACE - 4 {
                let (a, b) = (c.pts[r - 1], c.pts[r + 1]);
                let t = (b - a).normalize_or(Vec2::Y);
                // a shelf: the surface runs out (+z) more than it drops
                if t.x > 0.75 && c.disp[r] > 0.6 && c.pts[r].y < c.h_top - 3.0 {
                    out.push((Vec3::new(c.x, c.pts[r].y, c.pts[r].x), c.disp[r]));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cliff_mesh_sane() {
        let lay = Layout::new();
        let cliff = Cliff::build(&lay);
        assert!(cliff.cols.len() > 300, "too few cliff columns: {}", cliff.cols.len());
        let m = cliff.mesh(&lay);
        let tris = m.triangle_count();
        eprintln!("cliff: {} columns, {} tris, {} ledges", cliff.cols.len(), tris, cliff.ledges(4).len());
        assert!(tris < 600_000, "cliff mesh too heavy: {tris}");
        for v in &m.vertices {
            assert!(v.pos.iter().chain(v.normal.iter()).all(|f| f.is_finite()));
        }
        // never in the falls zone
        for f in &lay.falls {
            assert!(cliff.cols.iter().all(|c| (c.x - f.lip.x).abs() > f.width * 0.5 + 0.5));
        }
        // the face is pushed out, so the heightfield stays behind it
        let mut out = 0;
        let mut total = 0;
        for c in &cliff.cols {
            for r in ROWS_TOP + 4..ROWS_TOP + ROWS_FACE - 4 {
                total += 1;
                if c.disp[r] >= TUCK - 1e-3 {
                    out += 1;
                }
            }
        }
        assert_eq!(out, total);
    }
}
