// SPDX-License-Identifier: MPL-2.0
//! The ground the landmarks stand on: cliff, rocks and sea for the baths; stands and planting for
//! the exposition hall.

use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_polyamour::building_trim::{join, lathe, soft_box, tube};
use foreplay_polyamour::iron_glass::{part_one, put};

pub const SEA: f64 = -6.2;

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn hash(x: i64, y: i64) -> f64 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
}
fn noise(p: DVec2) -> f64 {
    let c = p.floor();
    let f = p - c;
    let f = f * f * (DVec2::splat(3.0) - 2.0 * f);
    let (x, y) = (c.x as i64, c.y as i64);
    let a = hash(x, y) + (hash(x + 1, y) - hash(x, y)) * f.x;
    let b = hash(x, y + 1) + (hash(x + 1, y + 1) - hash(x, y + 1)) * f.x;
    a + (b - a) * f.y
}
fn fbm(p: DVec2, octaves: u32) -> f64 {
    let (mut s, mut a, mut q, mut t) = (0.0, 0.5, p, 0.0);
    for _ in 0..octaves {
        s += a * noise(q);
        t += a;
        a *= 0.5;
        q = v2(q.x * 1.62 - q.y * 1.21, q.x * 1.21 + q.y * 1.62) + v2(7.3, 1.9);
    }
    s / t
}
fn ease(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn grid(x: [f64; 2], z: [f64; 2], step: f64, at: impl Fn(f64, f64) -> DVec3) -> PieceMesh {
    let (nx, nz) = (((x[1] - x[0]) / step).round() as usize, ((z[1] - z[0]) / step).round() as usize);
    let p = |i: usize, j: usize| at(x[0] + (x[1] - x[0]) * i as f64 / nx as f64, z[0] + (z[1] - z[0]) * j as f64 / nz as f64);
    let mut m = PieceMesh::default();
    for j in 0..=nz {
        for i in 0..=nx {
            let c = p(i, j);
            let dx = p(i + 1, j) - c;
            let dz = p(i, j + 1) - c;
            let n = dz.cross(dx).normalize_or(DVec3::Y);
            m.vertices.push(PieceVertex { pos: c.as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: [c.x as f32, c.z as f32], edge: 0.0 });
        }
    }
    let w = nx + 1;
    for j in 0..nz {
        for i in 0..nx {
            let q = [j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i].map(|k| k as u32);
            m.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
        }
    }
    m
}

/// Height of the shore: a flat shelf blasted for the building, the cliff behind it, rocks that
/// fall to the sea on both sides.
fn land(x: f64, z: f64, half: f64, z0: f64, z3: f64) -> f64 {
    let beyond = (x.abs() - half - 1.0).max(0.0);
    let behind = (z0 - 0.8 - z).max(0.0);
    let sea = (z - z3 + 4.0 + 26.0 * (fbm(v2(x * 0.02, 4.0), 3) - 0.5) - beyond * 0.10).max(-60.0);
    let rough = fbm(v2(x, z) * 0.045, 6) - 0.5;
    let crag = 1.0 - (2.0 * fbm(v2(x, z) * 0.11 + 31.0, 5) - 1.0).abs();
    let up = 25.0 * ease(0.0, 21.0, behind + 9.0 * rough) + 13.0 * ease(16.0, 90.0, behind) + 5.0 * ease(80.0, 200.0, behind);
    let head = ease(0.0, 45.0, beyond) * ease(30.0, -30.0, z - 10.0) * 13.0;
    let mut y = -1.3 + up + head;
    y += (rough * 7.0 + (crag - 0.6) * 3.0) * ease(0.5, 9.0, beyond.max(behind));
    // beds of harder stone stand out as ledges
    let t = y / 2.6 + 0.8 * rough;
    let f = t - t.floor();
    y += 2.6 * (f * f * f - f) * 0.55 * ease(0.5, 9.0, beyond.max(behind)) * ease(0.35, 0.6, fbm(v2(x, z) * 0.03 + 5.0, 3));
    // down to the water
    y -= 12.0 * ease(-14.0, 22.0, sea) * if beyond > 0.0 { 1.0 } else { ease(-3.0, 0.0, z - z3) };
    if beyond <= 0.0 && behind <= 0.0 && z < z3 + 0.5 {
        y = y.min(-1.3);
    }
    // the shelf in front of the gate house
    let g = v2(x - half * 0.52, z - (z0 - 36.0)).length();
    y + (25.2 - y) * ease(27.0, 15.0, g)
}

pub fn shore(m: &mut BuildingModel, length: f64, lines: &[f64]) {
    let (half, z0, z3) = (length * 0.5, lines[0], lines[lines.len() - 1]);
    m.bears = false;
    m.tint = 0.0;
    // the ground, in squares so that views may cull it; fine near, coarse far
    let mut tile = |x: f64, z: f64, s: f64, step: f64| {
        let g = grid([x, x + s], [z, z + s], step, |x, z| v3(x, land(x, z, half, z0, z3), z));
        if g.vertices.iter().any(|v| f64::from(v.pos[1]) > SEA - 1.5) {
            m.once(g, Stuff::Earth);
        }
    };
    for i in -4..4 {
        for j in -3..2 {
            let (x, z) = (40.0 * f64::from(i), 40.0 * f64::from(j));
            tile(x, z, 40.0, 0.5);
        }
    }
    for i in -8..8 {
        for j in -7..2 {
            if (-4..4).contains(&i) && (-3..2).contains(&j) {
                continue;
            }
            tile(40.0 * f64::from(i), 40.0 * f64::from(j), 40.0, 1.25);
        }
    }
    // boulders along the foot of the sea wall and stacks out in the water
    let stone = |seed: i64| {
        let n = 34usize;
        let mut g = PieceMesh::default();
        for j in 0..=n {
            for i in 0..=2 * n {
                let (a, b) = (std::f64::consts::PI * i as f64 / n as f64, std::f64::consts::PI * j as f64 / n as f64);
                let d = v3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                // cut by a few random planes, then roughened
                let mut r = 1.25f64;
                for k in 0..19 {
                    let (u, v) = (hash(seed * 31 + k, 5) * 6.283, hash(seed * 17 + k, 9) * 2.0 - 1.0);
                    let c = (1.0 - v * v).sqrt();
                    let q = v3(c * u.cos(), v, c * u.sin());
                    let t = d.dot(q);
                    if t > 0.05 {
                        r = r.min((0.62 + 0.50 * hash(seed * 7 + k, 77)) / t);
                    }
                }
                let q = v2(d.x * 2.2 + d.y * 1.7 + seed as f64 * 3.0, d.z * 2.2 - d.y * 1.3);
                r *= 0.72 + 0.50 * (1.0 - (2.0 * fbm(q, 5) - 1.0).abs()) * (0.7 + 0.6 * fbm(q * 3.1, 4));
                g.vertices.push(PieceVertex { pos: (d * r).as_vec3().to_array(), normal: [0.0; 3], uv: [0.0; 2], edge: 0.0 });
            }
        }
        let w = 2 * n + 1;
        for j in 0..n {
            for i in 0..2 * n {
                let q = [j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i].map(|k| k as u32);
                g.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
            }
        }
        let p = |g: &PieceMesh, i: u32| DVec3::from(g.vertices[i as usize].pos.map(f64::from));
        let mut nor = vec![DVec3::ZERO; g.vertices.len()];
        for t in g.indices.chunks(3) {
            let c = (p(&g, t[1]) - p(&g, t[0])).cross(p(&g, t[2]) - p(&g, t[0]));
            t.iter().for_each(|&i| nor[i as usize] += c);
        }
        for (v, n) in g.vertices.iter_mut().zip(nor) {
            v.normal = n.normalize_or(DVec3::from(v.pos.map(f64::from)).normalize_or(DVec3::Y)).as_vec3().to_array();
        }
        g
    };
    let rocks: Vec<u32> = (0..7).map(|k| m.shape(stone(k + 3), Stuff::Earth)).collect();
    let mut lay = |x: f64, y: f64, z: f64, r: f64, k: i64| {
        let q = [hash(k, 1), hash(k, 2), hash(k, 3), hash(k, 4)];
        let t = DMat3::from_rotation_y(q[0] * 6.28) * DMat3::from_rotation_x(q[1] - 0.5);
        m.place(rocks[(q[2] * 6.99) as usize], v3(x, y, z), t, v3(r, r * (0.6 + 0.4 * q[3]), r * 0.85));
    };
    for k in 0..330 {
        let u = [hash(k, 11), hash(k, 12), hash(k, 13)];
        let x = -half - 40.0 + (length + 80.0) * u[0];
        let z = z3 + 1.5 + 15.0 * u[1] * u[1];
        let r = 0.5 + 1.9 * u[2] * u[2] * (1.0 - 0.4 * u[1]);
        lay(x, SEA - 0.5 + (1.0 - u[1]) * 1.3, z, r, k);
    }
    for (k, (x, z, r)) in [(-96.0, 74.0, 6.0), (-88.0, 80.0, 3.6), (-52.0, 86.0, 2.6), (30.0, 96.0, 5.0), (39.0, 92.0, 3.0), (100.0, 80.0, 8.0), (112.0, 90.0, 5.0)].into_iter().enumerate() {
        lay(x, SEA + 0.1 * r, z, r, 900 + k as i64);
    }
    // the sea: swell in the mesh, small waves in the shader
    m.tint = 1.0;
    let swell = |x: f64, z: f64| {
        let near = ease(z3 + 2.0, z3 + 40.0, z);
        let w = |a: f64, l: f64, h: f64, p: f64| h * ((x * a.sin() + z * a.cos()) * 6.283 / l + p + 1.3 * noise(v2(x, z) * 0.03)).sin();
        SEA + near * (w(0.25, 34.0, 0.55, 0.0) + w(-0.35, 17.0, 0.24, 2.0) + w(0.7, 8.5, 0.10, 1.0)) + 0.1 * (noise(v2(x, z) * 0.5) - 0.5)
    };
    for i in -8..8 {
        for j in 0..7 {
            let (x, z) = (40.0 * f64::from(i), z3 - 20.0 + 40.0 * f64::from(j));
            m.once(grid([x, x + 40.0], [z, z + 40.0], 1.0, |x, z| v3(x, swell(x, z), z)), Stuff::Water);
        }
    }
    m.once(grid([-1400.0, 1400.0], [z3 + 220.0, 1600.0], 50.0, |x, z| v3(x, SEA - 0.3, z)), Stuff::Water);
    for e in [-1.0, 1.0] {
        let x = if e < 0.0 { [-1400.0, -320.0] } else { [320.0, 1400.0] };
        m.once(grid(x, [z3 - 60.0, z3 + 220.0], 40.0, |x, z| v3(x, SEA - 0.3, z)), Stuff::Water);
    }
    m.tint = 0.0;
}

/// Exhibits down the nave: railed stands, a clock tower in the middle, flags and plants.
pub fn fair(m: &mut BuildingModel, length: f64) {
    let h = length * 0.5;
    m.tint = 0.0;
    // pavilions: posts, counters and a striped awning roof
    let mut post = soft_box(v3(-0.09, 0.0, -0.09), v3(0.09, 4.2, 0.09), 0.02);
    join(&mut post, &lathe(&[v2(0.0, 0.0), v2(0.12, 0.0), v2(0.2, 0.2), v2(0.05, 0.45), v2(0.0, 0.7)], v3(0.0, 4.9, 0.0), 12));
    let post = part_one(m, post, Stuff::PaintedWood);
    let base = part_one(m, soft_box(v3(-4.4, 0.0, -3.4), v3(4.4, 0.22, 3.4), 0.03), Stuff::Timber);
    let frieze = {
        let mut f = soft_box(v3(-4.1, 4.2, -3.1), v3(4.1, 4.9, -2.9), 0.03);
        join(&mut f, &soft_box(v3(-4.1, 4.2, 2.9), v3(4.1, 4.9, 3.1), 0.03));
        join(&mut f, &soft_box(v3(-4.1, 4.2, -2.9), v3(-3.9, 4.9, 2.9), 0.03));
        join(&mut f, &soft_box(v3(3.9, 4.2, -2.9), v3(4.1, 4.9, 2.9), 0.03));
        // a pitched canopy
        let gable = [v2(-4.45, 4.9), v2(4.45, 4.9), v2(4.45, 5.05), v2(0.0, 6.7), v2(-4.45, 5.05)];
        (f, foreplay_polyamour::iron_glass::two_faced(&gable, 3.45))
    };
    let (frieze, canopy) = frieze;
    let canopy = part_one(m, canopy, Stuff::StainedGlass);
    let frieze = part_one(m, frieze, Stuff::PaintedWood);
    let case = {
        let mut c = soft_box(v3(-1.3, 0.22, -0.5), v3(1.3, 0.95, 0.5), 0.02);
        for (x, z) in [(-1.27, -0.47), (1.27, -0.47), (-1.27, 0.47), (1.27, 0.47)] {
            join(&mut c, &soft_box(v3(x - 0.025, 0.95, z - 0.025), v3(x + 0.025, 2.1, z + 0.025), 0.004));
        }
        join(&mut c, &soft_box(v3(-1.32, 2.1, -0.52), v3(1.32, 2.2, 0.52), 0.02));
        c
    };
    let case = part_one(m, case, Stuff::Timber);
    let glass = part_one(m, soft_box(v3(-1.24, 0.95, -0.44), v3(1.24, 2.1, 0.44), 0.004), Stuff::Glass);
    let pole = part_one(m, tube(&[v3(0.0, 5.0, 0.0), v3(0.0, 10.5, 0.0)], 0.05, 8), Stuff::PaintedWood);
    let flag = part_one(m, soft_box(v3(0.05, 8.7, -0.008), v3(2.6, 10.3, 0.008), 0.002), Stuff::StainedGlass);
    let i3 = DMat3::IDENTITY;
    let nx = (length / 15.0) as i64;
    for i in 0..nx {
        for (j, z) in [-42.0f64, -26.0, -11.0, 11.0, 26.0, 42.0].into_iter().enumerate() {
            let k = i * 10 + j as i64;
            let at = v3(-h + 9.0 + 15.0 * i as f64, 0.0, z);
            if at.x.abs() < 14.0 && z.abs() < 20.0 || at.x > h - 24.0 {
                continue;
            }
            m.tint = (hash(k, 3) * 3.0).floor() as f32;
            put(m, base, at, i3);
            for (x, z) in [(-4.0, -3.0), (4.0, -3.0), (-4.0, 3.0), (4.0, 3.0), (0.0, -3.0), (0.0, 3.0)] {
                put(m, post, at + v3(x, 0.0, z), i3);
            }
            put(m, frieze, at, i3);
            m.tint += 4.0;
            put(m, canopy, at, i3);
            m.tint = 0.0;
            for (x, z) in [(-2.2, -1.4), (2.0, -1.4), (-2.0, 1.4), (2.2, 1.4)] {
                put(m, case, at + v3(x, 0.0, z), i3);
                put(m, glass, at + v3(x, 0.0, z), i3);
            }
            put(m, pole, at, i3);
            m.tint = 1.0 + (hash(k, 7) * 2.99).floor() as f32;
            put(m, flag, at, DMat3::from_rotation_y(hash(k, 9) * 0.8 - 0.4));
            m.tint = 0.0;
        }
    }
    // clock tower
    let mut t = soft_box(v3(-3.4, 0.0, -3.4), v3(3.4, 5.0, 3.4), 0.06);
    for (r, y0, y1) in [(3.9, 5.0, 5.7), (2.5, 5.7, 17.0), (3.1, 17.0, 17.8), (2.7, 17.8, 23.0), (3.3, 23.0, 23.9), (1.9, 23.9, 28.0), (2.3, 28.0, 28.6)] {
        join(&mut t, &soft_box(v3(-r, y0, -r), v3(r, y1, r), 0.06));
    }
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        join(&mut t, &soft_box(v3(x * 2.6 - 0.3, 5.7, z * 2.6 - 0.3), v3(x * 2.6 + 0.3, 17.0, z * 2.6 + 0.3), 0.05));
    }
    join(&mut t, &lathe(&[v2(2.1, 0.0), v2(2.0, 1.2), v2(1.3, 2.6), v2(0.5, 3.6), v2(0.18, 5.6), v2(0.0, 7.0)], v3(0.0, 28.6, 0.0), 8));
    m.once(t, Stuff::Stucco);
    let dial = part_one(m, lathe(&[v2(0.0, 0.0), v2(1.9, 0.0), v2(1.9, 0.14), v2(1.6, 0.10), v2(0.0, 0.10)], DVec3::ZERO, 40), Stuff::PaintedWood);
    for k in 0..4 {
        let turn = DMat3::from_rotation_y(f64::from(k) * std::f64::consts::FRAC_PI_2);
        put(m, dial, turn * v3(0.0, 20.4, 2.7), turn * DMat3::from_rotation_x(std::f64::consts::FRAC_PI_2));
    }
}
