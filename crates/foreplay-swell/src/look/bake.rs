// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the shaders read, worked out once: the wave's table cut finer, the
//! volume of light inside and around it, and the water's small patterns.

use crate::sheet::{AGES, RUNGS, Rung};
use crate::wave::Wave;
use bevy_math::Vec3;

/// The table is drawn this many times finer than it was solved.
pub const FINER: (usize, usize) = (4, 2);
/// Size of the light volume: age, height, across.
pub const VOLUME: [usize; 3] = [96, 72, 200];
/// What it covers, in the tank's units: height, across.
pub const LOW: f32 = -0.42;
pub const HIGH: f32 = 0.58;
pub const SEA: f32 = -2.8;
pub const LAND: f32 = 2.6;
pub const PATTERN: usize = 1024;

pub fn half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 255) as i32 - 112;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return if e < -10 { sign } else { sign | (((m | 0x80_0000) >> (14 - e)) as u16) };
    }
    if e >= 31 { sign | 0x7bff } else { sign | ((e as u16) << 10) | (m >> 13) as u16 }
}

fn cubic(p: [f32; 4], t: f32) -> f32 {
    let [a, b, c, d] = p;
    b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
}

/// The table as two pictures: (x, y, label, white) and (u, v, 0, 0), ages across and rungs down.
pub fn table(w: &Wave) -> (usize, usize, Vec<[u16; 4]>, Vec<[u16; 4]>) {
    let (wide, tall) = ((AGES - 1) * FINER.0 + 1, (RUNGS - 1) * FINER.1 + 1);
    let s = &w.sheet;
    let get = |a: isize, r: isize| s.rungs[a.clamp(0, AGES as isize - 1) as usize * RUNGS + r.clamp(0, RUNGS as isize - 1) as usize];
    let list = |r: Rung| [r.x, r.y, r.label, r.white, r.u, r.v];
    let mut place = Vec::with_capacity(wide * tall);
    let mut flow = Vec::with_capacity(wide * tall);
    for j in 0..tall {
        let (r, fr) = ((j / FINER.1) as isize, (j % FINER.1) as f32 / FINER.1 as f32);
        for i in 0..wide {
            let (a, fa) = ((i / FINER.0) as isize, (i % FINER.0) as f32 / FINER.0 as f32);
            let grid: [[[f32; 6]; 4]; 4] = std::array::from_fn(|q| std::array::from_fn(|p| list(get(a + p as isize - 1, r + q as isize - 1))));
            let v: [f32; 6] = std::array::from_fn(|k| cubic(std::array::from_fn(|q| cubic(std::array::from_fn(|p| grid[q][p][k]), fa)), fr));
            let age = s.from + (s.to - s.from) * i as f32 / (wide - 1) as f32;
            // the walk of the crest line is put back by the shader, where a short number would lose it
            place.push([half(v[0]), half(v[1]), half(v[2] - s.pace * age), half(v[3])]);
            flow.push([half(v[4]), half(v[5]), 0, 0]);
        }
    }
    (wide, tall, place, flow)
}

fn threads<T: Send>(rows: &mut [T], per: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let count = rows.len() / per;
    let share = count.div_ceil(n).max(1);
    std::thread::scope(|s| {
        for (k, part) in rows.chunks_mut(share * per).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, row) in part.chunks_mut(per).enumerate() {
                    f(k * share + i, row);
                }
            });
        }
    });
}

/// In every cell: metres to the water's skin (under zero inside), metres of
/// water the sun's light has crossed to get there, and how much of the sky it
/// sees (outside) or how far it is from the sky's light (inside, metres).
pub fn volume(w: &Wave, sun: Vec3) -> Vec<[u16; 4]> {
    let [na, ny, nz] = VOLUME;
    let (ky, kz) = (w.depth * w.tall, w.depth * w.narrow);
    let cell = [(w.sheet.to - w.sheet.from) / (na - 1) as f32, (HIGH - LOW) * ky / (ny - 1) as f32, (LAND - SEA) * kz / (nz - 1) as f32];
    let at = |a: usize, y: usize, z: usize| a * ny * nz + y * nz + z;
    let mut near = vec![0.0f32; na * ny * nz];
    threads(&mut near, ny * nz, |a, slice| {
        let age = w.sheet.from + a as f32 * cell[0];
        let line: Vec<[f32; 2]> = (0..RUNGS).map(|r| w.sheet.at(age, r as f32)).map(|r| [r.x * kz, r.y * ky]).collect();
        for y in 0..ny {
            for z in 0..nz {
                let p = [SEA * kz + z as f32 * cell[2], LOW * ky + y as f32 * cell[1]];
                let (mut best, mut turns) = (f32::MAX, 0i32);
                for s in line.windows(2) {
                    let (a, b) = (s[0], s[1]);
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let (px, py) = (p[0] - a[0], p[1] - a[1]);
                    let t = ((px * dx + py * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
                    best = best.min((px - t * dx).powi(2) + (py - t * dy).powi(2));
                    // count the skin over the point: once to the beach is water below it, back again is a roof
                    if (a[0] <= p[0]) != (b[0] <= p[0]) && a[1] + (p[0] - a[0]) / dx * dy > p[1] {
                        turns += if b[0] > a[0] { 1 } else { -1 };
                    }
                }
                slice[y * nz + z] = if turns > 0 { -best.sqrt() } else { best.sqrt() };
            }
        }
    });
    // three-dimensional from here: ages lie along the crest
    let along = -w.peel * w.beat();
    let read = |p: [f32; 3]| -> f32 {
        let c = [p[0].clamp(0.0, na as f32 - 1.001), p[1].clamp(0.0, ny as f32 - 1.001), p[2].clamp(0.0, nz as f32 - 1.001)];
        let i = c.map(|v| v as usize);
        let f = [c[0] - i[0] as f32, c[1] - i[1] as f32, c[2] - i[2] as f32];
        let mut v = 0.0;
        for k in 0..8 {
            let o = [k & 1, (k >> 1) & 1, k >> 2];
            let g: f32 = (0..3).map(|d| if o[d] == 1 { f[d] } else { 1.0 - f[d] }).product();
            v += g * near[at(i[0] + o[0], i[1] + o[1], i[2] + o[2])];
        }
        v + (p[1] - c[1]).max(0.0) * cell[1]
    };
    let water = |from: [f32; 3], dir: Vec3, reach: f32, first: f32| {
        // metres of water along a ray
        let d = [dir.x / (along * cell[0]), dir.y / cell[1], dir.z / cell[2]];
        let (mut t, mut sum) = (first, 0.0);
        let mut last = read(from);
        while t < reach {
            let q = [from[0] + d[0] * t, from[1] + d[1] * t, from[2] + d[2] * t];
            if q[1] > ny as f32 + 4.0 {
                break;
            }
            let n = read(q);
            let step = (n.abs() * 0.8).clamp(0.14, 1.2);
            // soft edge, or the cells would show
            sum += step * (0.5 - 0.5 * (last + n) / 0.24).clamp(0.0, 1.0);
            last = n;
            t += step;
        }
        sum
    };
    // light bends down as it enters
    let bent = {
        let flat = Vec3::new(sun.x, 0.0, sun.z) / 1.333;
        Vec3::new(flat.x, (1.0 - flat.length_squared()).sqrt(), flat.z)
    };
    let mut out = vec![[0u16; 4]; na * ny * nz];
    threads(&mut out, nz, |row, cells| {
        let (a, y) = (row / ny, row % ny);
        for (z, c) in cells.iter_mut().enumerate() {
            let p = [a as f32, y as f32, z as f32];
            let d = near[at(a, y, z)];
            let inside = d < 0.0;
            let path = water(p, if inside { bent } else { sun }, 26.0, 0.0);
            let mut seen = 0.0;
            for k in 0..9 {
                let turn = k as f32 * 2.399;
                let up = 1.0 - (k as f32 + 0.5) / 9.0 * 0.93;
                let flat = (1.0 - up * up).sqrt();
                let l = water(p, Vec3::new(turn.cos() * flat, up, turn.sin() * flat), 9.0, 0.0);
                seen += if inside { l } else { (-0.9 * l).exp() };
            }
            *c = [half(d), half(path), half(seen / 9.0), 0];
        }
    });
    out
}

fn hash(x: i32, y: i32, k: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77) ^ k.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) >> 8) as f32 / 16_777_216.0
}

fn value(u: f32, v: f32, n: i32, k: u32) -> f32 {
    let (x, y) = (u * n as f32, v * n as f32);
    let (i, j) = (x.floor(), y.floor());
    let q = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (fx, fy) = (q(x - i), q(y - j));
    let g = |a: i32, b: i32| hash((i as i32 + a).rem_euclid(n), (j as i32 + b).rem_euclid(n), k);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    l(l(g(0, 0), g(1, 0), fx), l(g(0, 1), g(1, 1), fx), fy)
}

/// Distances to the nearest and second nearest of scattered points, repeating over the square.
fn cells(u: f32, v: f32, n: i32, k: u32) -> (f32, f32) {
    let (x, y) = (u * n as f32, v * n as f32);
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let (mut a, mut b) = (9.0f32, 9.0f32);
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = ((i + dx).rem_euclid(n), (j + dy).rem_euclid(n));
            let px = (i + dx) as f32 + 0.1 + 0.8 * hash(cx, cy, k);
            let py = (j + dy) as f32 + 0.1 + 0.8 * hash(cx, cy, k + 1);
            let d = (px - x).hypot(py - y);
            if d < a {
                b = a;
                a = d;
            } else if d < b {
                b = d;
            }
        }
    }
    (a, b)
}

/// Slopes of the wind ripples, with their smaller copies.
pub fn slopes() -> Vec<Vec<[u16; 2]>> {
    let n = PATTERN;
    let ripples = ripples();
    let mut first = vec![[0.0f32; 2]; n * n];
    threads(&mut first, n, |j, row| {
        let v = j as f32 / n as f32;
        for (i, c) in row.iter_mut().enumerate() {
            let u = i as f32 / n as f32;
            for r in &ripples {
                // crests a little sharper than troughs
                let a = (r[0] * u + r[1] * v) * std::f32::consts::TAU + r[2];
                let d = r[3] * (a.cos() + 0.35 * (2.0 * a).cos());
                c[0] += d * r[0];
                c[1] += d * r[1];
            }
        }
    });
    let size = (first.iter().map(|c| c[0] * c[0] + c[1] * c[1]).sum::<f32>() / (n * n) as f32).sqrt();
    let mut all = Vec::new();
    let mut last = first;
    let mut m = n;
    loop {
        all.push(last.iter().map(|c| c.map(|v| half(v / size))).collect());
        if m == 1 {
            return all;
        }
        let h = m / 2;
        last = (0..h * h)
            .map(|i| {
                let (x, y) = (i % h * 2, i / h * 2);
                std::array::from_fn(|c| 0.25 * (last[y * m + x][c] + last[y * m + x + 1][c] + last[(y + 1) * m + x][c] + last[(y + 1) * m + x + 1][c]))
            })
            .collect();
        m = h;
    }
}

/// Waves of whole numbers over the square, longer ones higher, most of them along the wind.
fn ripples() -> Vec<[f32; 4]> {
    (0..56)
        .map(|k| {
            let len = 2.0 * 1.075f32.powi(k);
            let turn = (hash(k, 3, 7) - 0.5) * 2.6 + 0.35;
            [(len * turn.cos()).round(), (len * turn.sin()).round(), hash(k, 9, 2) * std::f32::consts::TAU, len.powf(-1.25)]
        })
        .collect()
}

/// Ripples, foam lace, billows and blotches, one in each channel, with all their smaller copies.
pub fn patterns() -> Vec<Vec<[u8; 4]>> {
    let n = PATTERN;
    let mut first = vec![[0u8; 4]; n * n];
    let ripples = ripples();
    let size: f32 = ripples.iter().map(|r| r[3] * r[3] * 0.5).sum::<f32>().sqrt();
    threads(&mut first, n, |j, row| {
        let v = j as f32 / n as f32;
        for (i, c) in row.iter_mut().enumerate() {
            let u = i as f32 / n as f32;
            let h: f32 = ripples.iter().map(|r| r[3] * ((r[0] * u + r[1] * v) * std::f32::consts::TAU + r[2]).sin()).sum::<f32>() / size;
            // lace: walls between bubbles of open water, bent and torn, big holes with small ones in the walls
            let (wx, wy) = (value(u, v, 9, 20) - 0.5 + 0.5 * (value(u, v, 23, 22) - 0.5), value(u, v, 9, 21) - 0.5 + 0.5 * (value(u, v, 23, 23) - 0.5));
            let (lu, lv) = (u + 0.075 * wx, v + 0.075 * wy);
            let mut lace = 0.0f32;
            for (k, (cells_across, weight)) in [(10, 1.0f32), (23, 0.80), (52, 0.62)].into_iter().enumerate() {
                let (a, b) = cells(lu, lv, cells_across, 30 + 2 * k as u32);
                let wall = 1.0 - ((b - a) * 1.5).min(1.0);
                lace = lace.max(wall * wall * weight * (0.55 + 0.9 * value(u, v, 6 + 5 * k as i32, 40 + k as u32)));
            }
            let lace = (lace + 0.12 * (value(u, v, 180, 50) - 0.5)).clamp(0.0, 1.0);
            // billows: round heads on round heads
            let mut billow = 0.0;
            let mut amp = 0.5;
            for (k, m) in [7, 15, 31, 63, 127].into_iter().enumerate() {
                let (a, _) = cells(u + 0.02 * wx, v + 0.02 * wy, m, 60 + 2 * k as u32);
                billow += amp * (1.0 - a * a).max(0.0);
                amp *= 0.55;
            }
            let blot = [3, 6, 12, 24, 48].into_iter().zip([0.5f32, 0.25, 0.125, 0.0625, 0.0625]).enumerate().map(|(k, (m, a))| a * value(u, v, m, 80 + k as u32)).sum::<f32>();
            let q = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            *c = [q(0.5 + h * 0.16), q(lace), q(billow * 0.98), q(blot)];
        }
    });
    let mut all = vec![first];
    let mut m = n;
    while m > 1 {
        let last = &all[all.len() - 1];
        let h = m / 2;
        let next = (0..h * h)
            .map(|i| {
                let (x, y) = (i % h * 2, i / h * 2);
                std::array::from_fn(|c| ((u32::from(last[y * m + x][c]) + u32::from(last[y * m + x + 1][c]) + u32::from(last[(y + 1) * m + x][c]) + u32::from(last[(y + 1) * m + x + 1][c]) + 2) / 4) as u8)
            })
            .collect();
        all.push(next);
        m = h;
    }
    all
}

/// Pictures in one loop of the light under small waves, how long the loop is (s), and their size.
pub const NETS: usize = 24;
pub const NET: usize = 512;

/// Sunlight on a floor under small waves: every bit of the surface bends its
/// light to where it lands. [`NETS`] pictures of one tile that joins itself on
/// all sides and in time, each with its smaller copies; 1 is even light.
pub fn nets() -> Vec<Vec<Vec<u16>>> {
    use std::f32::consts::TAU;
    const WIDE: f32 = 5.6;
    const LOOP: f32 = 4.0;
    // whole waves on the tile, whole beats in the loop
    let mut waves: Vec<[f32; 5]> = Vec::new();
    let mut luck = 12_345u32;
    let mut roll = || {
        luck = luck.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (luck >> 8) as f32 / 16_777_216.0
    };
    for i in -11i32..=11 {
        for j in -11i32..=11 {
            let n = ((i * i + j * j) as f32).sqrt();
            if !(2.0..=11.0).contains(&n) || roll() > 0.40 {
                continue;
            }
            let k = TAU * n / WIDE;
            let beats = ((9.81 * k + 7.0e-5 * k * k * k).sqrt() * LOOP / TAU).round();
            // steeper with the wind, which blows to the beach
            let with = (0.35 + 0.65 * (0.5 + 0.5 * j as f32 / n)).powi(2);
            let steep = 0.034 * with * (n / 4.0).powf(-0.35) * (0.5 + roll());
            waves.push([i as f32 / WIDE * TAU, j as f32 / WIDE * TAU, beats * TAU, roll() * TAU, steep]);
        }
    }
    let turns: Vec<(Vec<f32>, Vec<f32>)> = (-11i32..=11).map(|i| (0..2 * NET).map(|x| { let (s, c) = (TAU * i as f32 * x as f32 / (2 * NET) as f32).sin_cos(); (c, s) }).unzip()).collect();
    let one = |k: usize| {
        let t = k as f32 / NETS as f32;
        let m = NET * 2;
        // along a row only 23 lengths of wave are left once those that share one are added up
        let (mut sx, mut sz) = (vec![0.0f32; m * m], vec![0.0f32; m * m]);
        for y in 0..m {
            let mut sums = [[0.0f32; 4]; 23];
            for [kx, kz, w, p, steep] in &waves {
                let n = kx.hypot(*kz);
                let (s, c) = (kz * WIDE * y as f32 / m as f32 - w * t + p).sin_cos();
                let (a, b) = (steep * kx / n, steep * kz / n);
                let sum = &mut sums[((kx * WIDE / TAU).round() + 11.0) as usize];
                for (to, v) in sum.iter_mut().zip([a * c, a * s, b * c, b * s]) {
                    *to += v;
                }
            }
            let (sx, sz) = (&mut sx[y * m..][..m], &mut sz[y * m..][..m]);
            for ([ac, as_, bc, bs], (cos, sin)) in sums.iter().zip(&turns) {
                for ((x, z), (c, s)) in sx.iter_mut().zip(sz.iter_mut()).zip(cos.iter().zip(sin)) {
                    *x += ac * c - as_ * s;
                    *z += bc * c - bs * s;
                }
            }
        }
        let far = 0.25 * 3.1 / WIDE * NET as f32;
        let mut got = vec![0.0f32; NET * NET];
        for y in 0..m {
            for x in 0..m {
                let q = y * m + x;
                let (u, v) = (x as f32 * 0.5 - sx[q] * far, y as f32 * 0.5 - sz[q] * far);
                let (i, j) = (u.floor(), v.floor());
                let (a, b) = (u - i, v - j);
                let at = |i: f32, j: f32| (j as i32).rem_euclid(NET as i32) as usize * NET + (i as i32).rem_euclid(NET as i32) as usize;
                got[at(i, j)] += (1.0 - a) * (1.0 - b) * 0.25;
                got[at(i + 1.0, j)] += a * (1.0 - b) * 0.25;
                got[at(i, j + 1.0)] += (1.0 - a) * b * 0.25;
                got[at(i + 1.0, j + 1.0)] += a * b * 0.25;
            }
        }
        let mut mips = Vec::new();
        let (mut n, mut now) = (NET, got);
        loop {
            mips.push(now.iter().map(|v| half(*v)).collect::<Vec<u16>>());
            if n == 1 {
                break mips;
            }
            let h = n / 2;
            now = (0..h * h).map(|q| { let (x, y) = (q % h * 2, q / h * 2); 0.25 * (now[y * n + x] + now[y * n + x + 1] + now[(y + 1) * n + x] + now[(y + 1) * n + x + 1]) }).collect();
            n = h;
        }
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..4).map(|w| { let one = &one; s.spawn(move || (0..NETS).filter(|k| k % 4 == w).map(|k| (k, one(k))).collect::<Vec<_>>()) }).collect();
        let mut out = vec![Vec::new(); NETS];
        for h in all {
            for (k, v) in h.join().expect("a net of light") {
                out[k] = v;
            }
        }
        out
    })
}
