// SPDX-License-Identifier: MPL-2.0
//! The way down to a glass tunnel under the sea: a stone terrace on the beach, a stair cut through
//! it, and over both a roof like the wings of a ray, of bent timber on forked steel legs.
//!
//! The terrace's middle is the origin, its floor is at 0 and the sea is at +z. The stair starts at
//! [`HEAD`] and goes down towards the sea; [`passage`] leads on from its foot.

use crate::boat::{Gear, bar, seen, spar};
use crate::jetty::beam;
use crate::kinds::{ICE, LAMP};
use crate::sculpt::{turned, v2, v3};
use bevy_math::{DQuat, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;

/// Half the terrace, across and towards the sea.
pub const HALF: [f64; 2] = [8.4, 6.6];
/// Where the stair starts and ends, along z.
pub const HEAD: f64 = -4.2;
pub const FOOT: f64 = 4.62;
/// How deep it goes.
pub const DOWN: f64 = 4.41;
/// Half the stair between its walls.
pub const WAY: f64 = 1.65;
const STEPS: i32 = 26;
/// Height of the door at the foot.
const DOOR: f64 = 2.75;

const DARK: f32 = 0.5;
const PALE: f32 = 1.0;

/// A block with broken edges, a little out of true.
fn stone(g: &mut Gear, lo: DVec3, hi: DVec3, edge: f64, wild: f64, stuff: Stuff) {
    let mut p = |q: DVec3| q + v3(g.r.pm(wild), g.r.pm(wild), g.r.pm(wild));
    let c = |x: f64, y: f64, z: f64| v3(if x > 0.5 { hi.x } else { lo.x }, if y > 0.5 { hi.y } else { lo.y }, if z > 0.5 { hi.z } else { lo.z });
    let foot = [c(0., 0., 0.), c(1., 0., 0.), c(1., 0., 1.), c(0., 0., 1.)].map(&mut p);
    let top = [c(0., 1., 0.), c(1., 1., 0.), c(1., 1., 1.), c(0., 1., 1.)].map(&mut p);
    let ring = |q: &[DVec3; 4], d: f64, dy: f64| -> Vec<DVec3> {
        (0..4)
            .flat_map(|i| {
                let (a, b, e) = (q[(i + 3) % 4], q[(i + 1) % 4], q[i]);
                let (u, w) = ((a - e).normalize(), (b - e).normalize());
                [e + u * (edge + d) + w * d, e + w * (edge + d) + u * d]
            })
            .map(|v| v + DVec3::Y * dy)
            .collect()
    };
    let m = bar(&[ring(&foot, edge, 0.0), ring(&foot, 0.0, edge), ring(&top, 0.0, -edge), ring(&top, edge, 0.0)]);
    g.put(m, stuff, 0.0);
}

/// The underside of the roof.
fn wing(x: f64, z: f64) -> f64 {
    let (u, w) = (x / 10.6, z / 7.4);
    3.02 + 1.55 * u.abs().powf(2.3) + 0.42 * (-(x / 1.5).powi(2)).exp() - 0.22 * (1.0 - u.abs()) * w * w + 0.30 * u.abs() * w * w * w.signum().max(0.0)
}

/// How far the roof reaches along z at `x`, back and front.
fn reach(x: f64) -> [f64; 2] {
    let u = (x / 10.6).abs().min(1.0);
    let taper = (1.0 - u.powf(2.6)).max(0.0);
    [-(1.1 + 5.6 * taper) + 1.4 * u, 1.3 + 6.5 * taper + 1.4 * u]
}

fn walls(g: &mut Gear, low: f64) {
    let course = 0.40;
    let n = (low / course).ceil() as i32;
    let [hx, hz] = HALF;
    for k in 0..n {
        let top = -0.14 - course * f64::from(k);
        let out = 0.012 * f64::from(k);
        // the four faces, their blocks bonded
        for face in 0..4 {
            let along = if face % 2 == 0 { hx } else { hz - 0.42 };
            let turn = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2 * f64::from(face));
            let deep = if face % 2 == 0 { hz } else { hx };
            let mut a = -along;
            while a < along - 0.05 {
                let mut b = a + g.r.span(0.55, 1.15);
                if along - b < 0.45 {
                    b = along;
                }
                let own = g.r.pm(0.012);
                let (p, q) = (turn * v3(a + 0.004, top - course + 0.007, deep - 0.42), turn * v3(b - 0.004, top, deep + out + own));
                stone(g, p.min(q), p.max(q), 0.014, 0.004, Stuff::Limestone);
                a = b;
            }
        }
    }
    // the coping, its nose over the wall
    for face in 0..4 {
        let along = if face % 2 == 0 { hx + 0.06 } else { hz - 0.50 };
        let deep = if face % 2 == 0 { hz } else { hx };
        let turn = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2 * f64::from(face));
        let count = (2.0 * along / 1.3).round();
        for i in 0..count as i32 {
            let step = 2.0 * along / count;
            let a = -along + step * f64::from(i);
            let (p, q) = (turn * v3(a + 0.003, -0.135, deep - 0.50), turn * v3(a + step - 0.003, 0.012, deep + 0.06));
            stone(g, p.min(q), p.max(q), 0.016, 0.0025, Stuff::Limestone);
        }
    }
}

/// Flags in broken bond, open where the stair goes down.
fn floor(g: &mut Gear) {
    let [hx, hz] = [HALF[0] - 0.50, HALF[1] - 0.50];
    let well = [WAY + 0.30, HEAD, FOOT + 0.02];
    let mut cuts = vec![-hz];
    while hz - cuts[cuts.len() - 1] > 0.9 {
        let z = cuts[cuts.len() - 1] + g.r.span(0.48, 0.70);
        cuts.push(z);
    }
    cuts.push(hz);
    // rows meet the ends of the stair
    for e in [well[1], well[2]] {
        if let Some(c) = cuts.iter_mut().skip(1).min_by(|a, b| (**a - e).abs().total_cmp(&(**b - e).abs())) {
            *c = e;
        }
    }
    for w in cuts.windows(2) {
        let inside = (w[0] + w[1]) * 0.5 > well[1] && (w[0] + w[1]) * 0.5 < well[2];
        for run in if inside { vec![[-hx, -well[0]], [well[0], hx]] } else { vec![[-hx, hx]] } {
            let mut a = run[0];
            while a < run[1] - 0.02 {
                let mut b = a + g.r.span(0.62, 1.25);
                if run[1] - b < 0.5 {
                    b = run[1];
                }
                let up = g.r.pm(0.0025);
                stone(g, v3(a + 0.004, -0.09, w[0] + 0.004), v3(b - 0.004, up, w[1] - 0.004), 0.007, 0.0015, Stuff::Travertine);
                a = b;
            }
        }
    }
    g.put(bar(&[-0.16, -0.07].map(|y| vec![v3(-hx, y, -hz), v3(hx, y, -hz), v3(hx, y, well[1]), v3(-hx, y, well[1])])), Stuff::Mortar, 0.0);
    g.put(bar(&[-0.16, -0.07].map(|y| vec![v3(-hx, y, well[2]), v3(hx, y, well[2]), v3(hx, y, hz), v3(-hx, y, hz)])), Stuff::Mortar, 0.0);
    for s in [-1.0, 1.0] {
        g.put(bar(&[-0.16, -0.07].map(|y| vec![v3(s * well[0], y, well[1]), v3(s * hx, y, well[1]), v3(s * hx, y, well[2]), v3(s * well[0], y, well[2])])), Stuff::Mortar, 0.0);
    }
}

fn stair(g: &mut Gear) {
    let (run, rise) = ((FOOT - HEAD) / f64::from(STEPS), DOWN / f64::from(STEPS));
    for i in 0..STEPS {
        let (z, y) = (HEAD + run * f64::from(i), -rise * f64::from(i + 1));
        // two or three stones to a step, worn hollow where people tread
        let split = [g.r.span(-0.5, -0.1), g.r.span(0.5, 0.9)];
        for (a, b) in [(-WAY, split[0]), (split[0], split[1]), (split[1], WAY)] {
            let line = |x: f64| {
                let worn = 0.010 * (-(x / 0.75).powi(2)).exp();
                vec![v3(x, y - 0.19, z), v3(x, y - 0.012, z), v3(x, y - worn * 0.4, z + 0.012), v3(x, y - worn, z + run * 0.8), v3(x, y - worn, z + run + 0.018), v3(x, y - worn - 0.014, z + run + 0.030), v3(x, y - 0.045, z + run + 0.030), v3(x, y - 0.052, z + run + 0.004), v3(x, y - 0.19, z + run + 0.004)]
            };
            let n = 5;
            let rows: Vec<Vec<DVec3>> = (0..=n).map(|k| line(a + 0.002 + (b - a - 0.004) * f64::from(k) / f64::from(n))).collect();
            g.put(bar(&rows), Stuff::Granite, 0.0);
        }
        if i % 4 == 1 {
            // a line of light under the nose
            g.put(bar(&[-1.3, 1.3].map(|x| vec![v3(x, y - 0.048, z + run + 0.024), v3(x, y - 0.048, z + run + 0.010), v3(x, y - 0.056, z + run + 0.010), v3(x, y - 0.056, z + run + 0.024)])), Stuff::Glass, LAMP);
        }
    }
    // cast walls in lifts, with the marks of their ties
    for s in [-1.0, 1.0] {
        let bays = 5;
        let long = (FOOT - HEAD + 0.02) / f64::from(bays);
        for b in 0..bays {
            for k in 0..4 {
                let (z0, z1) = (HEAD + long * f64::from(b), HEAD + long * f64::from(b + 1));
                let (y1, y0) = (-0.10 - 1.15 * f64::from(k), -0.10 - 1.15 * f64::from(k + 1));
                let foot = -DOWN * (z1 - HEAD) / (FOOT - HEAD) - 0.4;
                if y1 < foot {
                    continue;
                }
                let own = g.r.pm(0.003);
                let (p, q) = (v3(s * (WAY + own), y0 + 0.006, z0 + 0.006), v3(s * (WAY + 0.30), y1 - 0.006, z1 - 0.006));
                stone(g, p.min(q), p.max(q), 0.012, 0.001, Stuff::Concrete);
                for (dz, dy) in [(0.22, 0.25), (0.78, 0.25), (0.22, 0.78), (0.78, 0.78)] {
                    let at = v3(s * (WAY + own - 0.001), y0 + 1.15 * dy, z0 + long * dz);
                    g.put(seen(spar(at, at + v3(s * -0.003, 0.0, 0.0), [0.022, 0.020])), Stuff::Dark, 0.0);
                }
            }
        }
        g.put(bar(&[HEAD, FOOT].map(|z| vec![v3(s * (WAY + 0.012), 0.0, z), v3(s * (WAY + 0.31), 0.0, z), v3(s * (WAY + 0.31), -DOWN - 0.3, z), v3(s * (WAY + 0.012), -DOWN - 0.3, z)])), Stuff::Dark, 0.0);
        // the kerb round the opening, and the rail that goes down with the steps
        stone(g, v3(if s > 0.0 { WAY - 0.02 } else { -WAY - 0.32 }, -0.10, HEAD), v3(if s > 0.0 { WAY + 0.32 } else { -WAY + 0.02 }, 0.11, FOOT + 0.3), 0.018, 0.002, Stuff::Limestone);
        let slope = |z: f64| -DOWN * (z - HEAD) / (FOOT - HEAD);
        let hand: Vec<Vec<DVec3>> = [HEAD + 0.1, FOOT - 0.15].iter().map(|z| (0..10).map(|i| { let a = std::f64::consts::TAU * f64::from(i) / 10.0; v3(s * (WAY - 0.085) + a.cos() * 0.022, slope(*z) + 0.92 + a.sin() * 0.026, *z) }).collect()).collect();
        g.put(bar(&hand), Stuff::Timber, 0.30);
        for i in 0..7 {
            let z = HEAD + 0.5 + 1.28 * f64::from(i);
            let y = slope(z) + 0.90;
            g.put(spar(v3(s * WAY, y - 0.10, z), v3(s * (WAY - 0.085), y - 0.085, z), [0.011, 0.011]), Stuff::Aluminium, PALE);
            g.put(spar(v3(s * (WAY - 0.085), y - 0.092, z), v3(s * (WAY - 0.085), y, z), [0.011, 0.011]), Stuff::Aluminium, PALE);
            let plate = v3(s * (WAY - 0.004), y - 0.10, z);
            g.put(spar(plate + v3(s * 0.01, 0.0, 0.0), plate - v3(s * 0.006, 0.0, 0.0), [0.040, 0.036]), Stuff::Aluminium, DARK);
        }
    }
    // the end wall over the door, a deep steel frame and its light
    let top = -DOWN + DOOR;
    stone(g, v3(-WAY - 0.3, top + 0.02, FOOT), v3(WAY + 0.3, -0.10, FOOT + 0.34), 0.014, 0.001, Stuff::Concrete);
    let frame = |d: f64, z: [f64; 2], w: f64| -> Vec<PieceMesh> {
        let (x, y) = (WAY - d, top - d);
        vec![
            bar(&[-DOWN, y + w].map(|h| vec![v3(-x - w, h, z[0]), v3(-x, h, z[0]), v3(-x, h, z[1]), v3(-x - w, h, z[1])])),
            bar(&[-DOWN, y + w].map(|h| vec![v3(x, h, z[0]), v3(x + w, h, z[0]), v3(x + w, h, z[1]), v3(x, h, z[1])])),
            bar(&[-x, x].map(|h| vec![v3(h, y, z[0]), v3(h, y + w, z[0]), v3(h, y + w, z[1]), v3(h, y, z[1])])),
        ]
    };
    for m in frame(0.16, [FOOT - 0.05, FOOT + 0.40], 0.17) {
        g.put(m, Stuff::Aluminium, DARK);
    }
    for m in frame(0.185, [FOOT + 0.10, FOOT + 0.14], 0.03) {
        g.put(m, Stuff::Glass, ICE);
    }
}

/// Stanchions with a timber rail and thin rods, along the opening and across its far end.
fn guard(g: &mut Gear) {
    let x = WAY + 0.17;
    let runs = [[v3(-x, 0.11, HEAD + 0.12), v3(-x, 0.11, FOOT + 0.16)], [v3(-x, 0.11, FOOT + 0.16), v3(x, 0.11, FOOT + 0.16)], [v3(x, 0.11, FOOT + 0.16), v3(x, 0.11, HEAD + 0.12)]];
    for [a, b] in runs {
        let n = (a.distance(b) / 1.35).round().max(1.0) as i32;
        let d = (b - a).normalize();
        for i in 0..=n {
            let p = a.lerp(b, f64::from(i) / f64::from(n));
            let side = d.cross(DVec3::Y);
            for o in [-0.017, 0.017] {
                g.put(beam(p + side * o, p + side * o + DVec3::Y * 0.90, side, bevy_math::DVec2::new(0.010, 0.050)), Stuff::Aluminium, DARK);
            }
            let mut foot = turned(&[v2(0.062, 0.0), v2(0.062, 0.010), v2(0.050, 0.014), v2(0.0, 0.016)], 14, 0, &|_| 0.0);
            foot.vertices.iter_mut().for_each(|v| v.pos = [v.pos[0] + p.x as f32, v.pos[1] + p.y as f32, v.pos[2] + p.z as f32]);
            g.put(seen(foot), Stuff::Aluminium, PALE);
        }
        for k in 0..6 {
            let y = DVec3::Y * (0.13 + 0.13 * f64::from(k));
            g.put(spar(a + y, b + y, [0.0055, 0.0055]), Stuff::Aluminium, PALE);
        }
        let top = |p: DVec3| p + DVec3::Y * 0.925;
        g.put(beam(top(a) - d * 0.04, top(b) + d * 0.04, d.cross(DVec3::Y), bevy_math::DVec2::new(0.095, 0.050)), Stuff::Timber, 0.32);
    }
}

fn roof(g: &mut Gear) {
    // bent ribs, deeper in the middle
    let count = 14;
    for i in 0..=count {
        let x = -10.0 + 20.0 * f64::from(i) / f64::from(count);
        let [z0, z1] = reach(x);
        let (z0, z1) = (z0 + 0.16, z1 - 0.16);
        let n = 12;
        let rows: Vec<Vec<DVec3>> = (0..=n)
            .map(|k| {
                let t = f64::from(k) / f64::from(n);
                let z = z0 + (z1 - z0) * t;
                let deep = 0.09 + 0.21 * (std::f64::consts::PI * t).sin().powf(0.7);
                let y = wing(x, z) - 0.028;
                let (w, e) = (0.045, 0.010);
                vec![v3(x - w, y, z), v3(x + w, y, z), v3(x + w, y - deep + e, z), v3(x + w - e, y - deep, z), v3(x - w + e, y - deep, z), v3(x - w, y - deep + e, z)]
            })
            .collect();
        let tint = g.r.span(0.30, 0.42) as f32;
        g.put(bar(&rows), Stuff::Timber, tint);
    }
    // slats across them, each a board that follows the curve
    let wide = 0.135;
    let mut z = -6.6;
    while z < 7.7 {
        let mut run: Vec<f64> = Vec::new();
        let n = 44;
        for k in 0..=n {
            let x = -10.45 + 20.9 * f64::from(k) / f64::from(n);
            let [a, b] = reach(x);
            if z > a + 0.03 && z + wide < b - 0.03 {
                run.push(x);
            }
        }
        // the hollow behind the wing tips can cut a board in two
        let mut parts: Vec<Vec<f64>> = Vec::new();
        for x in run {
            match parts.last_mut() {
                Some(p) if x - p[p.len() - 1] < 0.6 => p.push(x),
                _ => parts.push(vec![x]),
            }
        }
        for part in parts.into_iter().filter(|p| p.len() > 1) {
            let tint = if g.r.next() < 0.12 { g.r.span(0.15, 0.24) } else { g.r.span(0.32, 0.46) } as f32;
            let cut = part.len() / 2 - part.len() / 6 + g.r.below(part.len() / 3 + 1);
            for half in [&part[..=cut.min(part.len() - 1)], &part[cut.min(part.len() - 1)..]] {
                if half.len() < 2 {
                    continue;
                }
                let rows: Vec<Vec<DVec3>> = half.iter().map(|&x| { let y = |z: f64| wing(x, z); vec![v3(x, y(z) - 0.026, z + 0.004), v3(x, y(z), z + 0.004), v3(x, y(z + wide), z + wide - 0.004), v3(x, y(z + wide) - 0.026, z + wide - 0.004)] }).collect();
                g.put(bar(&rows), Stuff::Timber, tint);
            }
        }
        z += wide;
    }
    // zinc over it in long trays with standing seams, and a rolled edge
    let trays = 34;
    let at = |i: i32| -10.55 + 21.1 * f64::from(i) / f64::from(trays);
    for i in 0..trays {
        let (a, b) = (at(i), at(i + 1));
        let n = 12;
        let row = |x: f64, up: f64| -> Vec<DVec3> { let [z0, z1] = reach(x); (0..=n).map(|k| { let z = z0 + (z1 - z0) * f64::from(k) / f64::from(n); v3(x, wing(x, z) + 0.055 + up, z) }).collect() };
        let (l, r) = (row(a, 0.0), row(b, 0.0));
        let sag = g.r.pm(0.003);
        let rows: Vec<Vec<DVec3>> = (0..=n as usize).map(|k| { let m = (l[k] + r[k]) * 0.5 + DVec3::Y * sag; vec![l[k] - DVec3::Y * 0.05, l[k], m, r[k], r[k] - DVec3::Y * 0.05] }).collect();
        g.put(bar(&rows), Stuff::Zinc, 0.0);
        if i > 0 {
            let seam: Vec<Vec<DVec3>> = l.iter().map(|p| vec![*p + v3(-0.008, -0.004, 0.0), *p + v3(-0.008, 0.034, 0.0), *p + v3(0.010, 0.036, 0.0), *p + v3(0.010, 0.024, 0.0), *p + v3(0.004, -0.004, 0.0)]).collect();
            g.put(bar(&seam), Stuff::Zinc, 0.0);
        }
    }
    for end in 0..2 {
        let line: Vec<DVec3> = (0..=48).map(|k| { let x = -10.55 + 21.1 * f64::from(k) / 48.0; let z = reach(x)[end]; v3(x, wing(x, z) + 0.018, z) }).collect();
        let rows: Vec<Vec<DVec3>> = line.iter().enumerate().map(|(k, p)| {
            let d = (line[(k + 1).min(48)] - line[k.saturating_sub(1)]).normalize();
            let o = d.cross(DVec3::Y).normalize() * if end == 0 { 1.0 } else { -1.0 };
            vec![*p - DVec3::Y * 0.055, *p - o * 0.030 - DVec3::Y * 0.050, *p - o * 0.040 - DVec3::Y * 0.030, *p - o * 0.040 + DVec3::Y * 0.030, *p - o * 0.028 + DVec3::Y * 0.046, *p + DVec3::Y * 0.050]
        }).collect();
        g.put(bar(&rows), Stuff::Aluminium, DARK);
    }
}

/// Two long beams and the forked legs under them.
fn legs(g: &mut Gear) {
    for z in [-3.6, 4.5] {
        let line: Vec<f64> = (0..=24).map(|k| -8.1 + 16.2 * f64::from(k) / 24.0).collect();
        let under = |x: f64| wing(x, z) - 0.31;
        let rows: Vec<Vec<DVec3>> = line.iter().map(|&x| { let (y, d, w, e) = (under(x), 0.30 - 0.12 * (x / 8.1).powi(4), 0.075, 0.012); vec![v3(x, y, z - w), v3(x, y, z + w), v3(x, y - d + e, z + w), v3(x, y - d, z + w - e), v3(x, y - d, z - w + e), v3(x, y - d + e, z - w)] }).collect();
        g.put(bar(&rows), Stuff::Timber, 0.26);
        for s in [-1.0, 1.0] {
            let foot = v3(s * 5.0, 0.0, z);
            let mut base = turned(&[v2(0.26, 0.0), v2(0.255, 0.20), v2(0.235, 0.26), v2(0.150, 0.28), v2(0.145, 0.33), v2(0.0, 0.34)], 24, 0, &|_| 0.0);
            base.vertices.iter_mut().for_each(|v| v.pos = [v.pos[0] + foot.x as f32, v.pos[1], v.pos[2] + foot.z as f32]);
            g.put(seen(base), Stuff::Granite, 0.0);
            for x in [2.6, 5.0, 7.4] {
                let top = v3(s * x, under(x) - 0.29, z);
                let from = foot + v3(0.0, 0.36, 0.0) + (top - foot).normalize() * 0.05;
                let mid = from.lerp(top, 0.45);
                g.put(spar(from, mid, [0.034, 0.052]), Stuff::Aluminium, PALE);
                g.put(spar(mid, top - (top - from).normalize() * 0.08, [0.052, 0.032]), Stuff::Aluminium, PALE);
                // a shoe that holds the beam
                g.put(spar(top - (top - from).normalize() * 0.10, top + DVec3::Y * 0.02, [0.040, 0.046]), Stuff::Aluminium, DARK);
                for o in [-0.083, 0.083] {
                    g.put(beam(v3(s * x - 0.13, top.y + 0.10, z + o), v3(s * x + 0.13, top.y + 0.10, z + o), DVec3::Y, bevy_math::DVec2::new(0.20, 0.010)), Stuff::Aluminium, DARK);
                    for (dx, dy) in [(-0.09, 0.05), (0.09, 0.05), (-0.09, 0.15), (0.09, 0.15)] {
                        let p = v3(s * x + dx, top.y + dy, z + o);
                        g.put(spar(p, p + v3(0.0, 0.0, o.signum() * 0.016), [0.013, 0.012]), Stuff::Aluminium, PALE);
                    }
                }
            }
            // a lamp in a brass-dark cup over each foot
            let l = v3(s * 5.0, under(5.0) - 0.34, z);
            g.put(spar(l + v3(0.32, 0.02, 0.0), l + v3(0.32, -0.12, 0.0), [0.05, 0.06]), Stuff::Aluminium, DARK);
            g.put(spar(l + v3(0.32, -0.112, 0.0), l + v3(0.32, -0.126, 0.0), [0.048, 0.044]), Stuff::Glass, LAMP);
        }
    }
}

/// Long seats that look at the sea, on stone cheeks.
fn seats(g: &mut Gear) {
    for s in [-1.0, 1.0] {
        let x = s * 6.9;
        for z in [-2.2, 0.0, 2.2] {
            stone(g, v3(x - 0.25, 0.0, z - 0.11), v3(x + 0.25, 0.40, z + 0.11), 0.02, 0.003, Stuff::Limestone);
        }
        for k in 0..5 {
            let o = -0.236 + 0.118 * f64::from(k);
            let up = g.r.pm(0.0015);
            let ends = [g.r.pm(0.004), g.r.pm(0.004)];
            g.put(beam(v3(x + o, 0.43 + up, -2.62 + ends[0]), v3(x + o, 0.43 + up, 2.62 + ends[1]), DVec3::X, bevy_math::DVec2::new(0.108, 0.052)), Stuff::Timber, 0.36);
        }
    }
}

/// The whole house over the stair; its walls go down to `low` under the floor.
#[must_use]
pub fn sea_door(low: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x5EA) };
    walls(&mut g, low);
    floor(&mut g);
    stair(&mut g);
    guard(&mut g);
    legs(&mut g);
    roof(&mut g);
    seats(&mut g);
    // two broad steps on the land side
    for (k, y) in [-0.17, -0.34].into_iter().enumerate() {
        let z = -HALF[1] - 0.06 - 0.36 * k as f64;
        let mut a = -3.2;
        while a < 3.15 {
            let b = (a + g.r.span(1.0, 1.5)).min(3.2);
            let b = if 3.2 - b < 0.5 { 3.2 } else { b };
            stone(&mut g, v3(a + 0.003, y - 0.5, z - 0.36), v3(b - 0.003, y, z + 0.02), 0.016, 0.003, Stuff::Limestone);
            a = b;
        }
    }
    m
}

/// `long` metres of the passage under the beach, along z from 0: the walked floor at 0, ribs of
/// steel between cast panels and a line of light down each side.
#[must_use]
pub fn passage(long: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0xBA5) };
    // a horseshoe section, from the floor on one side to the other
    let line = |out: f64| -> Vec<[f64; 2]> {
        let (w, h) = (WAY - 0.02 + out, DOOR - 0.10 + out);
        let mut p = vec![[-w, -0.02]];
        p.extend((0..=12).map(|i| { let a = std::f64::consts::PI * (1.0 - f64::from(i) / 12.0); [a.cos() * w, h - 1.05 + a.sin().powf(0.8) * 1.05] }));
        p.push([w, -0.02]);
        p
    };
    let shell = |lo: f64, hi: f64, z: [f64; 2], keep: std::ops::Range<usize>| -> PieceMesh {
        let (a, b) = (line(lo), line(hi));
        bar(&keep.map(|k| vec![v3(a[k][0], a[k][1], z[0]), v3(a[k][0], a[k][1], z[1]), v3(b[k][0], b[k][1], z[1]), v3(b[k][0], b[k][1], z[0])]).collect::<Vec<_>>())
    };
    let bays = (long / 1.5).round().max(1.0);
    let bay = long / bays;
    for i in 0..bays as i32 {
        let z = bay * f64::from(i);
        for (a, b) in [(0, 5), (4, 11), (10, 15)] {
            let own = g.r.pm(0.003);
            // not flush with the frames, or their corners would lie in them and be dark
            let (l, h) = (line(own), line(0.14));
            let (z0, z1) = (z + 0.106, z + bay - 0.106);
            let along = [z0, z0 + 0.22, (z0 + z1) * 0.5, z1 - 0.22, z1];
            let sections: Vec<_> = (a..b).map(|k| along.iter().map(|z| v3(l[k][0], l[k][1], *z)).chain([z1, z0].map(|z| v3(h[k][0], h[k][1], z))).collect()).collect();
            g.put(bar(&sections), Stuff::Concrete, 0.0);
        }
        g.put(shell(-0.045, 0.15, [z - 0.10, z - 0.055], 0..15), Stuff::Aluminium, DARK);
        g.put(shell(-0.045, 0.15, [z + 0.055, z + 0.10], 0..15), Stuff::Aluminium, DARK);
        g.put(shell(-0.012, 0.15, [z - 0.056, z + 0.056], 0..15), Stuff::Aluminium, 0.0);
        // tiles of dark stone
        for k in 0..3 {
            let (z0, z1) = (z + bay / 3.0 * f64::from(k), z + bay / 3.0 * f64::from(k + 1));
            let off = if (i * 3 + k) % 2 == 0 { 0.0 } else { 0.42 };
            let mut x = -WAY - off;
            while x < WAY {
                let (a, b) = (x.max(-WAY - 0.05), (x + 0.84).min(WAY + 0.05));
                stone(&mut g, v3(a + 0.003, -0.08, z0 + 0.003), v3(b - 0.003, 0.0, z1 - 0.003), 0.005, 0.0008, Stuff::Granite);
                x += 0.84;
            }
        }
        for s in [-1.0, 1.0] {
            let x = s * (WAY - 0.09);
            g.put(bar(&[z, z + bay].map(|z| vec![v3(x - 0.03, 0.88, z), v3(x + 0.03, 0.88, z), v3(x + 0.03, 0.95, z), v3(x - 0.03, 0.95, z)])), Stuff::Aluminium, 0.0);
            g.put(bar(&[z + 0.05, z + bay - 0.05].map(|z| vec![v3(x - 0.022, 0.874, z), v3(x + 0.022, 0.874, z), v3(x + 0.022, 0.882, z), v3(x - 0.022, 0.882, z)])), Stuff::Glass, ICE);
            g.put(spar(v3(x, 0.91, z + bay * 0.5), v3(s * (WAY + 0.02), 0.91, z + bay * 0.5), [0.016, 0.016]), Stuff::Aluminium, DARK);
        }
        g.put(bar(&[z + 0.2, z + bay - 0.2].map(|z| vec![v3(-0.07, DOOR - 0.115, z), v3(0.07, DOOR - 0.115, z), v3(0.07, DOOR - 0.07, z), v3(-0.07, DOOR - 0.07, z)])), Stuff::Glass, LAMP);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(m: &BuildingModel) -> impl Iterator<Item = [f32; 3]> + '_ {
        m.pieces.iter().flat_map(|p| m.shapes[p.shape as usize].lods[0].mesh.vertices.iter().map(|v| p.m.map(|r| r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3])))
    }

    #[test]
    fn the_way_down_is_free() {
        let m = sea_door(2.4, 1);
        assert!(m.triangles(0) < 160_000, "{}", m.triangles(0));
        for q in points(&m) {
            assert!(q.iter().all(|x| x.is_finite()));
            let z = f64::from(q[2]).clamp(HEAD, FOOT);
            let floor = -DOWN * (z - HEAD) / (FOOT - HEAD);
            let up = f64::from(q[1]) - floor;
            let on_stair = f64::from(q[2]) > HEAD && f64::from(q[2]) < FOOT + 0.4 && f64::from(q[0]).abs() < WAY - 0.2;
            assert!(!on_stair || !(0.25..2.2).contains(&up), "{q:?} stands in the way");
        }
    }

    #[test]
    fn light_reaches_every_wall_of_the_passage() {
        use crate::bake::{Care, bake_with};
        for long in [6.0, f64::from(6.183_012_5_f32), f64::from(6.250_003_3_f32)] {
            let b = bake_with(&passage(long, 1), Care { reach: 0.6, rays: 40, alike: false });
            let walls = b.points.iter().filter(|p| p.normal.x.abs() > 0.9 && p.normal.x * p.pos.x < 0.0 && (1.62..1.64).contains(&p.pos.x.abs()) && p.pos.y > 1.0);
            for p in walls {
                assert!(p.open > 0.2, "{:?} is only {} open", p.pos, p.open);
            }
        }
    }

    #[test]
    fn one_walks_upright_through_the_passage() {
        for q in points(&passage(6.0, 1)) {
            assert!(f64::from(q[0]).abs() > 1.2 || !(0.05..2.2).contains(&q[1]), "{q:?}");
        }
    }
}
