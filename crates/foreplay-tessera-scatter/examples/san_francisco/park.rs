// SPDX-License-Identifier: MPL-2.0
//! Golden Gate Park's east end: its drives where the survey shows them graded (Kezar Drive
//! running on as Martin Luther King Jr Drive, John F Kennedy Drive, Middle Drive East; traced
//! by `data/trace_drives.py`), and the National AIDS Memorial Grove in de Laveaga Dell: coast
//! redwoods and tree ferns down the hollow, a path along its floor, and the Circle of Friends,
//! a ring of flagstones with a ring of boulders round it at the dell's east end. The names cut
//! in the flagstones are not carved here.

use bevy_math::DVec3;
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};

use crate::ground::{Drive, Ground};
use crate::house::Scene;
use crate::mat;

fn unit(a: u64) -> f64 {
    let mut h = a.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn instance(s: &mut Scene, mut lod: ScatterLod, material: u32, a: f32) {
    if lod.indices.is_empty() {
        return;
    }
    // wind every triangle the way its vertices' normal points
    for t in lod.indices.chunks_exact_mut(3) {
        let p = |i: u32| DVec3::from(lod.vertices[i as usize].pos.map(f64::from));
        let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        if n.dot(DVec3::from(lod.vertices[t[0] as usize].normal.map(f64::from))) < 0.0 {
            t.swap(1, 2);
        }
    }
    s.protos.push(ScatterPrototype { lods: vec![lod], material, two_sided: false });
    let proto = s.protos.len() as u32 - 1;
    s.instances.push(foreplay_tessera_scatter::ScatterInstance {
        m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        proto,
        seed: proto.wrapping_mul(2_654_435_761),
        a,
        sat: 0.0,
    });
}

/// A band along a line of points draped on the survey: `half` either side, `lift` above the
/// ground; uv = (distance along, offset across). Cut in pieces of `piece` points.
fn ribbon(g: &Ground, pts: &[(f64, f64)], half: f64, lift: f64, piece: usize) -> Vec<ScatterLod> {
    let across = ((2.0 * half) / 1.5).ceil().max(2.0) as usize;
    let mut along = vec![0.0];
    for w in pts.windows(2) {
        let d = ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
        along.push(along.last().unwrap() + d);
    }
    let mut out = Vec::new();
    let mut k0 = 0;
    while k0 + 1 < pts.len() {
        let k1 = (k0 + piece).min(pts.len() - 1);
        let mut l = ScatterLod::default();
        for k in k0..=k1 {
            let (a, b) = (pts[k.saturating_sub(1)], pts[(k + 1).min(pts.len() - 1)]);
            let (tx, tz) = (b.0 - a.0, b.1 - a.1);
            let n = (tx * tx + tz * tz).sqrt().max(1e-6);
            let (nx, nz) = (-tz / n, tx / n);
            for q in 0..=across {
                let c = -half + 2.0 * half * q as f64 / across as f64;
                let (x, z) = (pts[k].0 + nx * c, pts[k].1 + nz * c);
                let y = g.survey_at(x, z) + lift;
                let up = DVec3::new(-(g.survey_at(x + 0.5, z) - g.survey_at(x - 0.5, z)), 1.0, -(g.survey_at(x, z + 0.5) - g.survey_at(x, z - 0.5))).normalize();
                l.vertices.push(ScatterVertex { pos: [x as f32, y as f32, z as f32], normal: up.as_vec3().to_array(), uv: [along[k] as f32, c as f32], aux: 0.0 });
            }
        }
        let w = (across + 1) as u32;
        for k in 0..(k1 - k0) as u32 {
            for q in 0..across as u32 {
                let i = k * w + q;
                l.indices.extend([i, i + 1, i + w + 1, i, i + w + 1, i + w]);
            }
        }
        out.push(l);
        k0 = k1;
    }
    out
}

/// The park's drives, paved, two lanes with a double yellow line (Kezar Drive four).
pub fn drives(s: &mut Scene, g: &Ground) {
    for d in &g.drives {
        for lod in ribbon(g, &d.pts, d.half, 0.05, 14) {
            instance(s, lod, mat::ASPHALT, 0.0);
        }
    }
}

/// The AIDS Memorial Grove: where it lies and what grows there.
pub struct Grove {
    /// The path along the floor of the dell, west to east.
    pub path: Vec<(f64, f64)>,
    /// Centre of the Circle of Friends.
    pub circle: (f64, f64),
    pub redwoods: Vec<(f64, f64, f64)>,
    pub ferns: Vec<(f64, f64, f64)>,
}

/// De Laveaga Dell runs west to east south of Middle Drive East, from about x -2670 to -2380.
pub const DELL: (f64, f64) = (-2670.0, -2385.0);

/// Is a point inside the dell (on its floor or its slopes)?
pub fn in_dell(g: &Ground, grove: &Grove, x: f64, z: f64) -> bool {
    if x < DELL.0 || x > DELL.1 {
        return false;
    }
    let (fz, fy) = floor_at(g, grove, x);
    (z - fz).abs() < 42.0 && g.survey_at(x, z) < fy + 10.0
}

fn floor_at(g: &Ground, grove: &Grove, x: f64) -> (f64, f64) {
    let k = grove.path.partition_point(|p| p.0 < x).clamp(1, grove.path.len() - 1);
    let (a, b) = (grove.path[k - 1], grove.path[k]);
    let t = ((x - a.0) / (b.0 - a.0).max(1e-6)).clamp(0.0, 1.0);
    let z = a.1 + (b.1 - a.1) * t;
    (z, g.survey_at(x, z))
}

/// Finds the dell's floor in the survey (lowest ground across it, every 4 m), and places the
/// redwoods, ferns and the Circle of Friends.
pub fn grove(g: &Ground) -> Grove {
    let mut path = Vec::new();
    let mut x = DELL.0;
    while x <= DELL.1 {
        let mut best = (0.0, f64::MAX);
        let mut z = 320.0;
        while z <= 405.0 {
            let y = g.survey_at(x, z);
            if y < best.1 {
                best = (z, y);
            }
            z += 1.0;
        }
        path.push((x, best.0));
        x += 4.0;
    }
    // the path wanders gently along the floor
    for _ in 0..6 {
        let p = path.clone();
        for k in 1..p.len() - 1 {
            path[k].1 = 0.25 * p[k - 1].1 + 0.5 * p[k].1 + 0.25 * p[k + 1].1;
        }
    }
    let cx = DELL.1 - 40.0;
    let k = path.partition_point(|p| p.0 < cx).min(path.len() - 1);
    let mut gr = Grove { circle: (cx, path[k].1), path, redwoods: Vec::new(), ferns: Vec::new() };
    let near_path = |gr: &Grove, x: f64, z: f64| {
        let (fz, _) = floor_at(g, gr, x);
        (z - fz).abs()
    };
    let mut n = 0u64;
    let mut z = 300.0;
    while z < 420.0 {
        let mut x = DELL.0;
        while x < DELL.1 {
            n += 1;
            let (jx, jz) = (x + (unit(n) - 0.5) * 6.0, z + (unit(n + 7) - 0.5) * 6.0);
            let circle = ((jx - gr.circle.0).powi(2) + (jz - gr.circle.1).powi(2)).sqrt();
            if in_dell(g, &gr, jx, jz) && near_path(&gr, jx, jz) > 4.5 && circle > 14.0 && unit(n + 3) < 0.7 {
                gr.redwoods.push((jx, jz, 0.42 + 0.3 * unit(n + 11)));
            }
            x += 7.5;
        }
        z += 7.5;
    }
    let mut z = 300.0;
    while z < 420.0 {
        let mut x = DELL.0;
        while x < DELL.1 {
            n += 1;
            let (jx, jz) = (x + (unit(n) - 0.5) * 2.4, z + (unit(n + 5) - 0.5) * 2.4);
            let circle = ((jx - gr.circle.0).powi(2) + (jz - gr.circle.1).powi(2)).sqrt();
            if in_dell(g, &gr, jx, jz) && near_path(&gr, jx, jz) > 1.8 && circle > 9.5 && unit(n + 9) < 0.55 {
                gr.ferns.push((jx, jz, 0.8 + 0.6 * unit(n + 13)));
            }
            x += 2.2;
        }
        z += 2.2;
    }
    gr
}

/// Flagstones of a ring sector, `r0` to `r1`, angles `a0` to `a1`, a slab `t` thick.
fn slab(l: &mut ScatterLod, c: (f64, f64), y: f64, r0: f64, r1: f64, a0: f64, a1: f64, t: f64, drop: f64) {
    let steps = 4;
    let base = l.vertices.len() as u32;
    let mut ring = Vec::new();
    for i in 0..=steps {
        let a = a0 + (a1 - a0) * i as f64 / steps as f64;
        ring.push((c.0 + r1 * a.cos(), c.1 + r1 * a.sin()));
    }
    for i in (0..=steps).rev() {
        let a = a0 + (a1 - a0) * i as f64 / steps as f64;
        ring.push((c.0 + r0 * a.cos(), c.1 + r0 * a.sin()));
    }
    // top
    for &(x, z) in &ring {
        l.vertices.push(ScatterVertex { pos: [x as f32, (y + t) as f32, z as f32], normal: [0.0, 1.0, 0.0], uv: [x as f32, z as f32], aux: 0.0 });
    }
    let m = ring.len() as u32;
    for i in 0..steps as u32 {
        let (a, b) = (base + i, base + i + 1);
        let (c2, d) = (base + m - 1 - i, base + m - 2 - i);
        l.indices.extend([a, c2, b, b, c2, d]);
    }
    // sides
    for i in 0..ring.len() {
        let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
        let (dx, dz) = (q.0 - p.0, q.1 - p.1);
        let len = (dx * dx + dz * dz).sqrt().max(1e-6);
        let nrm = [(dz / len) as f32, 0.0, (-dx / len) as f32];
        let s = l.vertices.len() as u32;
        for (x, z, yy) in [(p.0, p.1, y + t), (q.0, q.1, y + t), (q.0, q.1, y - drop), (p.0, p.1, y - drop)] {
            l.vertices.push(ScatterVertex { pos: [x as f32, yy as f32, z as f32], normal: nrm, uv: [x as f32, yy as f32], aux: 1.0 });
        }
        l.indices.extend([s, s + 2, s + 1, s, s + 3, s + 2]);
    }
}

/// A walked path draped on the survey: its width wanders, the walked line is worn a little
/// lower, and past the edge it sinks under the ground so the litter closes over it unevenly.
/// uv = (metres along, metres across), aux = half width there.
fn trail(g: &Ground, pts: &[(f64, f64)], half: f64, seed: u64) -> ScatterLod {
    // even steps of 0.3 m along the line
    let mut line = vec![pts[0]];
    for w in pts.windows(2) {
        let d = ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
        let n = (d / 0.3).ceil().max(1.0) as usize;
        for k in 1..=n {
            let t = k as f64 / n as f64;
            line.push((w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t));
        }
    }
    let wave = |s: f64, k: u64| {
        // smooth noise along the path: a few sines of odd lengths
        let ph = unit(seed * 31 + k) * 6.283;
        0.55 * (s / 7.3 + ph).sin() + 0.3 * (s / 2.9 + 2.0 * ph).sin() + 0.15 * (s / 1.1 + 3.0 * ph).sin()
    };
    let across = 16;
    let mut l = ScatterLod::default();
    let mut along = 0.0;
    for k in 0..line.len() {
        if k > 0 {
            along += ((line[k].0 - line[k - 1].0).powi(2) + (line[k].1 - line[k - 1].1).powi(2)).sqrt();
        }
        let (a, b) = (line[k.saturating_sub(1)], line[(k + 1).min(line.len() - 1)]);
        let (tx, tz) = (b.0 - a.0, b.1 - a.1);
        let n = (tx * tx + tz * tz).sqrt().max(1e-6);
        let (nx, nz) = (-tz / n, tx / n);
        // each side has its own ragged edge
        let wl = half * (1.0 + 0.16 * wave(along, 1));
        let wr = half * (1.0 + 0.16 * wave(along, 2));
        let mid = 0.22 * half * wave(along, 3);
        for q in 0..=across {
            let f = q as f64 / across as f64 * 2.0 - 1.0;
            let (w, c) = if f < 0.0 { (wl, f * (wl + 0.35)) } else { (wr, f * (wr + 0.35)) };
            let (x, z) = (line[k].0 + nx * c, line[k].1 + nz * c);
            let out = ((c.abs() - w) / 0.35).clamp(0.0, 1.0);
            let worn = 0.014 * (-((c - mid) / (0.45 * half)).powi(2)).exp();
            let bump = 0.006 * (along * 3.7 + c * 5.0 + unit(seed + 9) * 9.0).sin() * (c * 2.3 - along * 1.3).cos();
            let lift = 0.04 - worn + bump - 0.09 * out * out;
            let y = g.survey_at(x, z) + lift;
            let up = DVec3::new(-(g.survey_at(x + 0.5, z) - g.survey_at(x - 0.5, z)), 1.0, -(g.survey_at(x, z + 0.5) - g.survey_at(x, z - 0.5))).normalize();
            l.vertices.push(ScatterVertex { pos: [x as f32, y as f32, z as f32], normal: up.as_vec3().to_array(), uv: [along as f32, c as f32], aux: w as f32 });
        }
    }
    let w = across as u32 + 1;
    for k in 0..line.len() as u32 - 1 {
        for q in 0..across as u32 {
            let i = k * w + q;
            l.indices.extend([i, i + 1, i + w + 1, i, i + w + 1, i + w]);
        }
    }
    l
}

/// RockForge's quarried rocks (Flora's set), as prototypes in sandstone, with their half widths.
pub fn rocks(s: &mut Scene) -> Vec<(u32, f64)> {
    let shapes = foreplay_flora::stones::Shapes::quarry();
    shapes
        .protos()
        .iter()
        .map(|p| {
            let mut p = p.clone();
            p.material = mat::FLAGSTONE;
            let v = &p.lods[0].vertices;
            let (lo, hi) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v.pos[0]).min(v.pos[2]), b.max(v.pos[0]).max(v.pos[2])));
            s.protos.push(p);
            (s.protos.len() as u32 - 1, f64::from(hi - lo) * 0.5)
        })
        .collect()
}

/// Stones kicked to the sides of a path, and a few pebbles left on it near the edges.
fn kicked_stones(s: &mut Scene, g: &Ground, pts: &[(f64, f64)], half: f64, rocks: &[(u32, f64)], seed: u64) {
    let mut n = seed * 1000;
    let mut along = 0.0;
    for w in pts.windows(2) {
        let d = ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
        let (tx, tz) = ((w[1].0 - w[0].0) / d.max(1e-6), (w[1].1 - w[0].1) / d.max(1e-6));
        let mut t = 0.0;
        while t < d {
            n += 1;
            t += 0.15 + 0.55 * unit(n);
            let side = if unit(n + 1) < 0.5 { -1.0 } else { 1.0 };
            // most sit just past the edge, a few out on the tread
            let on = unit(n + 2) < 0.18;
            let c = side * if on { half * (0.55 + 0.4 * unit(n + 3)) } else { half * (1.0 + 0.3 * unit(n + 3)) };
            let size = if on { 0.025 + 0.035 * unit(n + 4) } else { 0.05 + 0.16 * unit(n + 4).powi(2) };
            let (x, z) = (w[0].0 + tx * t - tz * c, w[0].1 + tz * t + tx * c);
            let (proto, r) = rocks[(n as usize) % rocks.len()];
            let k = size / r.max(0.05);
            s.put(proto, DVec3::new(x, g.survey_at(x, z) + 0.02 - size * 0.45, z), unit(n + 5) * 6.283, DVec3::new(k, k * (0.6 + 0.4 * unit(n + 6)), k), 1.0);
        }
        along += d;
    }
    let _ = along;
}

/// The grove's path and the Circle of Friends.
pub fn grove_paths(s: &mut Scene, g: &Ground, gr: &Grove) {
    // the path ends at the circle's edge and comes on again past it
    let c = gr.circle;
    let off = |p: &(f64, f64)| ((p.0 - c.0).powi(2) + (p.1 - c.1).powi(2)).sqrt() > 7.4;
    let west: Vec<(f64, f64)> = gr.path.iter().copied().take_while(off).collect();
    let east: Vec<(f64, f64)> = gr.path.iter().copied().skip_while(|p| p.0 < c.0).skip_while(|p| !off(p)).collect();
    let rocks = rocks(s);
    for (k, part) in [&west, &east].into_iter().enumerate() {
        if part.len() < 2 {
            continue;
        }
        instance(s, trail(g, part, 0.9, k as u64 + 1), mat::PATH, 0.0);
        kicked_stones(s, g, part, 0.9, &rocks, k as u64 + 7);
    }
    // the circle is laid level, cut into the uphill side, its edge stepped down to the lowest ground
    let ring: Vec<f64> = (0..16).map(|i| {
        let a = std::f64::consts::TAU * i as f64 / 16.0;
        g.survey_at(c.0 + 7.0 * a.cos(), c.1 + 7.0 * a.sin())
    }).collect();
    let y = ring.iter().copied().fold(f64::MIN, f64::max) + 0.02;
    let y = y.min(g.survey_at(c.0, c.1) + 0.6);
    let drop = y - ring.iter().copied().fold(f64::MAX, f64::min) + 0.2;
    // three rings of flagstones round a small round centre stone
    let mut l = ScatterLod::default();
    slab(&mut l, c, y, 0.0, 1.1, 0.0, std::f64::consts::TAU, 0.08, 0.15);
    let mut n = 0u64;
    for (r0, r1, count) in [(1.15, 3.0, 14usize), (3.05, 5.0, 22), (5.05, 7.2, 30)] {
        for i in 0..count {
            n += 1;
            let w = std::f64::consts::TAU / count as f64;
            let a0 = w * i as f64 + 0.012 + (unit(n) - 0.5) * 0.02;
            slab(&mut l, c, y, r0, r1, a0, a0 + w - 0.024, 0.06 + 0.02 * unit(n + 1), if r1 > 7.0 { drop } else { 0.15 });
        }
    }
    instance(s, l, mat::FLAGSTONE, 0.0);
    // boulders round the circle, the way into it left open on the east, towards the path
    for i in 0..18 {
        let a = std::f64::consts::TAU * (i as f64 + 0.5) / 18.0;
        if a.cos() > 0.9 {
            continue;
        }
        let r = 8.6 + 0.6 * unit(i + 40);
        let (x, z) = (c.0 + r * a.cos(), c.1 + r * a.sin());
        let size = 0.45 + 0.35 * unit(i + 50);
        let yb = g.survey_at(x, z);
        let (proto, r) = rocks[i as usize % rocks.len()];
        let k = size / r.max(0.05);
        s.put(proto, DVec3::new(x, yb - 0.25 * size, z), unit(i + 60) * 6.283, DVec3::new(k, k * 1.1, k * 0.85), 1.0);
    }
}

/// How far a point is from the nearest drive's edge (negative on it).
pub fn drive_gap(drives: &[Drive], x: f64, z: f64) -> f64 {
    let mut best = f64::MAX;
    for d in drives {
        for w in d.pts.windows(2) {
            let (ax, az, bx, bz) = (w[0].0, w[0].1, w[1].0, w[1].1);
            let (dx, dz) = (bx - ax, bz - az);
            let t = (((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
            let (px, pz) = (ax + dx * t, az + dz * t);
            best = best.min(((x - px).powi(2) + (z - pz).powi(2)).sqrt() - d.half);
        }
    }
    best
}
