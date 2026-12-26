// SPDX-License-Identifier: MPL-2.0
//! What holds a glass tunnel under the sea: rings of glass that stiffen it, with a line of light at
//! their root, arch frames of steel for a sturdier one, benches with slats along both walls, the
//! heavy collars where it meets a dome, and the cradles that carry it over the sea floor.
//!
//! The middle of the tube is the origin and it runs along z. At size 1 its glass has a radius of
//! 3.4 m and one walks 2.2 m under the middle.

use crate::boat::{Gear, bar, seen, spar};
use crate::kinds::{CLEAR, ICE, LAMP};
use crate::sculpt::{turned, v2, v3};
use bevy_math::{DQuat, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// A ring of clear glass all the way round, light at its root, and the fittings that hold it.
    Fin,
    /// One arch frame of steel.
    Rib,
    /// Two and a half metres of bench on both sides.
    Bench,
    Collar,
    /// The cradle, its legs down to 4.05 under the middle.
    Saddle,
    /// The block those legs stand on, its foot 0.65 under the ground at height 0.
    Footing,
    /// A pillar one metre high under a cradle, its top at 0.
    Pillar,
}

/// Tints of the steel.
const MID: f32 = 0.0;
const DARK: f32 = 0.5;
const PALE: f32 = 1.0;

const STEEL: Stuff = Stuff::Aluminium;

/// On the arch: `a` degrees from the top, `r` from the middle, `z` along the tube.
fn on(a: f64, r: f64, z: f64) -> DVec3 {
    let (s, c) = a.to_radians().sin_cos();
    v3(s * r, c * r, z)
}

/// A section of (radius, z) swept from one angle to another.
fn arch(section: &[[f64; 2]], from: f64, to: f64, step: f64) -> PieceMesh {
    let n = ((to - from).abs() / step).ceil().max(1.0) as i32;
    let rows: Vec<Vec<DVec3>> = (0..=n).map(|i| { let a = from + (to - from) * f64::from(i) / f64::from(n); section.iter().map(|p| on(a, p[0], p[1])).collect() }).collect();
    bar(&rows)
}

/// A bolt with its washer that stands on `at` and points along `up`.
fn bolt(g: &mut Gear, at: DVec3, up: DVec3, r: f64, tint: f32) {
    let line = [v2(r * 1.45, 0.0), v2(r * 1.45, r * 0.22), v2(r, r * 0.24), v2(r, r * 0.85), v2(r * 0.72, r * 1.05)];
    let mut m = seen(turned(&line, 6, 0, &|_| 0.0));
    let q = DQuat::from_rotation_arc(DVec3::Y, up);
    for v in &mut m.vertices {
        v.pos = (at + q * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
        v.normal = (q * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
    }
    g.put(m, STEEL, tint);
}

/// A plate through the outline `p` from `a` to `b`.
fn plate(p: &[DVec3], along: DVec3) -> PieceMesh {
    bar(&[p.to_vec(), p.iter().map(|q| *q + along).collect()])
}

/// A box with broken edges between two corners.
fn block(lo: DVec3, hi: DVec3, edge: f64) -> PieceMesh {
    let ring = |y: f64, d: f64| -> Vec<DVec3> {
        let (a, b) = (v2(lo.x + d, lo.z + d), v2(hi.x - d, hi.z - d));
        [(a.x + edge, a.y), (b.x - edge, a.y), (b.x, a.y + edge), (b.x, b.y - edge), (b.x - edge, b.y), (a.x + edge, b.y), (a.x, b.y - edge), (a.x, a.y + edge)].map(|(x, z)| v3(x, y, z)).to_vec()
    };
    bar(&[ring(lo.y, edge), ring(lo.y + edge, 0.0), ring(hi.y - edge, 0.0), ring(hi.y, edge)])
}

fn fin(g: &mut Gear, k: f64, fine: u32) {
    let s = |p: &[[f64; 2]]| -> Vec<[f64; 2]> { p.iter().map(|q| [q[0] * k, q[1]]).collect() };
    let step = if fine > 0 { 6.0 } else { 10.0 };
    // the edge that one could touch is polished round
    g.put(seen(arch(&s(&[[3.385, -0.030], [3.185, -0.030], [3.170, -0.018], [3.170, 0.018], [3.185, 0.030], [3.385, 0.030]]), 0.0, 360.0, step)), Stuff::Glass, CLEAR);
    for z in [-1.0, 1.0] {
        let line = [[3.372, z * 0.036], [3.356, z * 0.040], [3.356, z * 0.056], [3.372, z * 0.060]];
        g.put(seen(arch(&s(&line), 0.0, 360.0, step)), Stuff::Glass, ICE);
        if fine == 0 {
            continue;
        }
        // small flat discs of white steel, so that it is seen to be held
        for i in 0..10 {
            let a = 36.0 * f64::from(i) + 18.0;
            let line = [v2(0.030, 0.0), v2(0.030, 0.007), v2(0.026, 0.010), v2(0.0, 0.010)];
            let mut m = seen(turned(&line, 14, 0, &|_| 0.0));
            let q = DQuat::from_rotation_arc(DVec3::Y, DVec3::Z * z);
            for v in &mut m.vertices {
                v.pos = (on(a, 3.275 * k, z * 0.030) + q * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
                v.normal = (q * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
            }
            g.put(m, Stuff::Steel, 0.0);
        }
    }
}

fn rib(g: &mut Gear, k: f64, fine: u32) {
    let s = |p: &[[f64; 2]]| -> Vec<[f64; 2]> { p.iter().map(|q| [q[0] * k, q[1]]).collect() };
    // a box with a groove for the light on the inside
    let body = s(&[[3.60, -0.125], [3.27, -0.125], [3.215, -0.088], [3.20, -0.070], [3.20, -0.036], [3.226, -0.030], [3.226, 0.030], [3.20, 0.036], [3.20, 0.070], [3.215, 0.088], [3.27, 0.125], [3.60, 0.125]]);
    let plain = s(&[[3.60, -0.125], [3.25, -0.125], [3.20, -0.075], [3.20, 0.075], [3.25, 0.125], [3.60, 0.125]]);
    let (parts, end) = (6, 128.0);
    let each = 2.0 * end / f64::from(parts);
    if fine == 0 {
        g.put(arch(&plain, -end, end, 8.0), STEEL, DARK);
        g.put(arch(&s(&[[3.196, -0.026], [3.196, 0.026], [3.21, 0.026], [3.21, -0.026]]), -118.0, 118.0, 8.0), Stuff::Glass, ICE);
        return;
    }
    let gap = 0.05;
    let step = if fine > 1 { 3.6 } else { 5.4 };
    for i in 0..parts {
        let a = -end + each * f64::from(i);
        g.put(arch(&body, a + gap, a + each - gap, step), STEEL, DARK);
        let (from, to) = ((a + 0.6).max(-118.0), (a + each - 0.6).min(118.0));
        g.put(arch(&s(&[[3.212, -0.026], [3.207, 0.0], [3.212, 0.026], [3.224, 0.026], [3.224, -0.026]]), from, to, step), Stuff::Glass, ICE);
    }
    for z in [-1.0, 1.0] {
        // the rubber that the glass sits in
        g.put(arch(&s(&[[3.372, z * 0.120], [3.366, z * 0.146], [3.384, z * 0.158], [3.418, z * 0.158], [3.432, z * 0.146], [3.428, z * 0.120]]), -127.0, 127.0, step), Stuff::Dark, 0.0);
    }
    if fine < 2 {
        return;
    }
    for z in [-1.0, 1.0] {
        for i in 1..parts {
            // a fishplate over every joint
            let a = -end + each * f64::from(i);
            g.put(arch(&s(&[[3.285, z * 0.122], [3.281, z * 0.133], [3.290, z * 0.138], [3.345, z * 0.138], [3.354, z * 0.133], [3.350, z * 0.122]]), a - 2.6, a + 2.6, 1.3), STEEL, MID);
            for d in [-1.9, -0.75, 0.75, 1.9] {
                bolt(g, on(a + d, 3.318 * k, z * 0.138), DVec3::Z * z, 0.0095, PALE);
            }
        }
        for i in 0..36 {
            let a = -118.0 + 236.0 * (f64::from(i) + 0.5) / 36.0;
            let near = (a + end).rem_euclid(each);
            if near > 3.6 && near < each - 3.6 {
                bolt(g, on(a, 3.318 * k, z * 0.124), DVec3::Z * z, 0.0075, MID);
            }
        }
    }
}

fn bench(g: &mut Gear, k: f64, fine: u32) {
    let half = 1.25 - 0.012;
    let p = |x: f64, y: f64| v2(x * k, y * k);
    for side in [1.0, -1.0] {
        let sweep = |line: &[DVec2], z: [f64; 2]| bar(&z.map(|z| line.iter().map(|q| v3(q.x * side, q.y, z)).collect::<Vec<_>>()));
        // the plinth: a folded sheet with a toe hollow that glows
        let front = [p(1.930, -2.120), p(1.922, -2.108), p(1.922, -1.796), p(1.932, -1.780), p(1.965, -1.780), p(1.965, -2.120)];
        g.put(sweep(&front, [-half, half]), STEEL, MID);
        g.put(sweep(&[p(1.945, -2.140), p(1.945, -2.122), p(1.995, -2.122), p(1.995, -2.140)], [-half + 0.03, half - 0.03]), Stuff::Glass, ICE);
        g.put(sweep(&[p(1.995, -2.195), p(1.995, -1.790), p(2.03, -1.790), p(2.03, -2.195)], [-half, half]), STEEL, DARK);
        // the seat: slats with round noses on three brackets
        let at = |t: f64, up: f64| { let (a, b) = (p(1.935, -1.716), p(2.850, -1.772)); let d = (b - a).normalize(); a.lerp(b, t) + v2(-d.y, d.x) * up };
        let n = if fine > 0 { 5 } else { 1 };
        for i in 0..n {
            let (a, b) = (f64::from(i) / f64::from(n) + 0.006, f64::from(i + 1) / f64::from(n) - 0.006);
            let (z0, z1) = (-half + g.r.next() * 0.003, half - g.r.next() * 0.003);
            let e = 0.010;
            let slat = [at(a, -0.034), at(a, -e), at(a + e * 0.35, -e * 0.3), at(a + e, 0.0), at(b - e, 0.0), at(b - e * 0.35, -e * 0.3), at(b, -e), at(b, -0.034)];
            g.put(sweep(&slat, [z0, z1]), Stuff::Timber, [0.30, 0.36, 0.33, 0.40, 0.35][i as usize]);
        }
        for z in [-0.98, 0.0, 0.98] {
            let arm = [at(0.02, -0.036), at(0.98, -0.036), at(0.98, -0.055), at(0.12, -0.10), at(0.02, -0.10)];
            g.put(sweep(&arm, [z - 0.02, z + 0.02]), STEEL, DARK);
        }
        // light in the face: a long slot and a warm eye, each in its own frame
        let x = 1.922 * k;
        let framed = |g: &mut Gear, z: [f64; 2], y: [f64; 2], tint: f32| {
            let w = 0.012;
            let face = |x0: f64, x1: f64, z: [f64; 2], y: [f64; 2]| plate(&[v3(x0 * side, y[0], z[0]), v3(x0 * side, y[0], z[1]), v3(x0 * side, y[1], z[1]), v3(x0 * side, y[1], z[0])], DVec3::X * side * (x1 - x0));
            for (z, y) in [([z[0] - w, z[1] + w], [y[0] - w, y[0]]), ([z[0] - w, z[1] + w], [y[1], y[1] + w]), ([z[0] - w, z[0]], y), ([z[1], z[1] + w], y)] {
                g.put(face(x - 0.007, x + 0.002, z, y), STEEL, PALE);
            }
            g.put(face(x - 0.002, x + 0.002, z, y), Stuff::Glass, tint);
        };
        framed(g, [-0.55, 0.55], [-2.066 * k, -2.044 * k], ICE);
        framed(g, [0.87, 0.99], [-1.880 * k, -1.835 * k], LAMP);
        if fine > 1 {
            for z in [-1.0, 1.0] {
                for y in [-2.075, -1.83] {
                    bolt(g, v3(x * side, y * k, z * (half - 0.05)), DVec3::X * -side, 0.007, PALE);
                }
                // a pressed edge that keeps the sheet stiff
                let (a, b) = (z * (half - 0.022), z * (half - 0.010));
                g.put(plate(&[v3((x - 0.004) * side, -2.10 * k, a), v3((x - 0.004) * side, -2.10 * k, b), v3((x - 0.004) * side, -1.80 * k, b), v3((x - 0.004) * side, -1.80 * k, a)], DVec3::X * side * 0.006), STEEL, DARK);
            }
            for i in 0..5 {
                for z in [-0.98, 0.0, 0.98] {
                    let q = at((f64::from(i) + 0.5) / 5.0, 0.0);
                    bolt(g, v3(q.x * side, q.y - 0.004, z), DVec3::Y, 0.006, PALE);
                }
            }
        }
    }
}

fn collar(g: &mut Gear, k: f64, fine: u32) {
    let round = |p: &[[f64; 2]]| arch(&p.iter().map(|q| [q[0] * k, q[1]]).collect::<Vec<_>>(), 0.0, 360.0, if fine > 1 { 4.0 } else { 7.5 });
    g.put(round(&[[3.12, -0.60], [3.10, -0.58], [3.10, 0.58], [3.12, 0.60], [3.74, 0.60], [3.74, -0.60]]), STEEL, MID);
    for z in [-1.0, 1.0] {
        g.put(round(&[[3.70, z * 0.50], [3.96, z * 0.50], [3.98, z * 0.52], [3.98, z * 0.60], [3.96, z * 0.62], [3.70, z * 0.62]]), STEEL, DARK);
        g.put(round(&[[3.13, z * 0.598], [3.13, z * 0.616], [3.24, z * 0.616], [3.24, z * 0.598]]), STEEL, PALE);
    }
    g.put(round(&[[3.735, -0.05], [3.755, -0.04], [3.755, 0.04], [3.735, 0.05]]), Stuff::Glass, ICE);
    if fine == 0 {
        return;
    }
    for i in 0..30 {
        // webs between the flanges, clear of the light
        let a = 12.0 * f64::from(i);
        for z in [-1.0, 1.0] {
            let d = on(a + 90.0, 0.014, 0.0);
            let p = [on(a, 3.73 * k, z * 0.11), on(a, 3.76 * k, z * 0.11), on(a, 3.93 * k, z * 0.42), on(a, 3.93 * k, z * 0.505), on(a, 3.73 * k, z * 0.505)].map(|q| q - d);
            g.put(plate(&p, d * 2.0), STEEL, MID);
        }
    }
    if fine > 1 {
        for i in 0..60 {
            for z in [-1.0, 1.0] {
                bolt(g, on(6.0 * f64::from(i) + 3.0, 3.87 * k, z * 0.62), DVec3::Z * z, 0.020, PALE);
            }
        }
    }
}

fn saddle(g: &mut Gear, k: f64, fine: u32) {
    let s = |p: &[[f64; 2]]| -> Vec<[f64; 2]> { p.iter().map(|q| [q[0] * k, q[1]]).collect() };
    let step = if fine > 1 { 4.0 } else { 10.0 };
    // a rubber bed, then a slim bent beam: one sees it through a glass floor
    g.put(arch(&s(&[[3.415, -0.07], [3.415, 0.07], [3.445, 0.07], [3.445, -0.07]]), 143.0, 217.0, step), Stuff::Dark, 0.0);
    g.put(arch(&s(&[[3.44, -0.085], [3.44, 0.085], [3.462, 0.085], [3.462, -0.085]]), 142.0, 218.0, step), STEEL, PALE);
    g.put(arch(&s(&[[3.60, -0.065], [3.60, 0.065], [3.62, 0.065], [3.62, -0.065]]), 143.5, 216.5, step), STEEL, PALE);
    g.put(arch(&s(&[[3.455, -0.009], [3.455, 0.009], [3.605, 0.009], [3.605, -0.009]]), 142.5, 217.5, step), STEEL, PALE);
    let foot = -4.05 * k;
    for x in [-2.0 * k, 2.0 * k] {
        let top = -2.90 * k;
        // a round leg on a plate
        g.put(spar(v3(x, foot + 0.02, 0.0), v3(x, top, 0.0), [0.070, 0.062]), STEEL, PALE);
        g.put(block(v3(x - 0.20, foot, -0.20), v3(x + 0.20, foot + 0.030, 0.20), 0.006), STEEL, PALE);
        // zinc that the sea eats first
        g.put(block(v3(x - 0.045, foot + 0.32, 0.072), v3(x + 0.045, foot + 0.56, 0.118), 0.014), Stuff::Zinc, 0.0);
        if fine > 1 {
            for (a, b) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                bolt(g, v3(x + a * 0.155, foot + 0.030, b * 0.155), DVec3::Y, 0.018, PALE);
            }
        }
    }
    let y = -3.86 * k;
    g.put(spar(v3(-1.99 * k, y, 0.0), v3(1.99 * k, y, 0.0), [0.030, 0.030]), STEEL, PALE);
}

/// One part at `size`; `fine` is 2 up close, 1 a little way off, 0 far away.
#[must_use]
pub fn part(what: Part, size: f64, fine: u32, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x7B3) };
    match what {
        Part::Fin => fin(&mut g, size, fine),
        Part::Rib => rib(&mut g, size, fine),
        Part::Bench => bench(&mut g, size, fine),
        Part::Collar => collar(&mut g, size, fine),
        Part::Saddle => saddle(&mut g, size, fine),
        Part::Footing => {
            g.put(block(v3(-2.5, -0.65, -0.45), v3(2.5, 0.05, 0.45), 0.05), Stuff::Concrete, 0.0);
            for x in [-2.0 * size, 2.0 * size] {
                g.put(block(v3(x - 0.32, 0.03, -0.32), v3(x + 0.32, 0.10, 0.32), 0.03), Stuff::Concrete, 0.0);
            }
        }
        Part::Pillar => {
            for x in [-2.0 * size, 2.0 * size] {
                g.put(block(v3(x - 0.28, -1.0, -0.28), v3(x + 0.28, 0.0, 0.28), 0.06), Stuff::Concrete, 0.0);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tube_parts_are_whole_get_lighter_and_leave_the_way_free() {
        for what in [Part::Fin, Part::Rib, Part::Bench, Part::Collar, Part::Saddle, Part::Footing, Part::Pillar] {
            let count = [2, 1, 0].map(|fine| part(what, 0.9, fine, 1).triangles(0));
            assert!(count[0] < 40_000 && count[0] >= count[1] && count[1] >= count[2], "{what:?} {count:?}");
            let m = part(what, 1.0, 2, 1);
            for p in &m.pieces {
                for v in &m.shapes[p.shape as usize].lods[0].mesh.vertices {
                    let q = p.m.map(|r| r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3]);
                    assert!(q.iter().chain(&v.normal).all(|x| x.is_finite()));
                    if matches!(what, Part::Rib | Part::Bench | Part::Collar) {
                        // nothing stands where people walk
                        assert!(q[0].abs() > 1.85 || !(-2.1..2.4).contains(&q[1]), "{what:?} {q:?}");
                    }
                }
            }
        }
    }
}
