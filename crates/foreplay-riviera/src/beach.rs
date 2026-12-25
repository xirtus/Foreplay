// SPDX-License-Identifier: MPL-2.0
//! The surf beach: a hut under a tin roof shaped like a breaking wave, a watchtower on splayed
//! legs, racks of boards, a board in the sand, loungers and towels. The sea is towards +z.

use crate::boat::{COAT, Gear, WHITE, bar, coat, seen, spar};
use crate::church::{Site, Structure};
use crate::house::face_marked;
use crate::jetty::{Boards, Jetty, JettySpec, WEED, beam, casement, small_door, wall};
use crate::kinds::LAMP;
use crate::sculpt::{grid, v2, v3};
use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{lathe, tube};
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Paints by their place in the boat paints.
const BLUE: usize = 1;
const SEA: usize = 2;
const RED: usize = 3;
const YELLOW: usize = 4;
const GREEN: usize = 7;
const SKY: usize = 8;

/// A surfboard: metres long, half its width, how round its nose is, and its colours.
#[derive(Clone, Copy, Debug)]
struct Board {
    long: f64,
    half: f64,
    round: f64,
    paint: [usize; 2],
}

fn any_board(r: &mut Rng) -> Board {
    let long = r.span(1.85, 2.75);
    const PAIRS: [[usize; 2]; 8] = [[WHITE, RED], [WHITE, BLUE], [SKY, WHITE], [YELLOW, WHITE], [WHITE, SEA], [RED, WHITE], [WHITE, YELLOW], [GREEN, WHITE]];
    Board { long, half: 0.235 + 0.045 * (long - 1.85) / 0.9, round: if long > 2.3 { 3.0 } else { 1.7 }, paint: PAIRS[r.below(8)] }
}

/// Lays a board: its middle at `at`, its nose along `to`, its deck towards `up`.
fn board(g: &mut Gear, b: Board, at: DVec3, to: DVec3, up: DVec3) {
    let to = to.normalize();
    let side = up.cross(to).normalize();
    let up = to.cross(side);
    let put = |p: DVec3| at + side * p.x + up * p.y + to * p.z;
    let half = |u: f64| b.half * if u > 0.0 { (1.0 - u.powf(b.round)).max(0.0).powf(0.62) } else { (1.0 - 0.62 * u.abs().powf(2.6)).max(0.0) };
    let spine = |u: f64| 0.055 * if u > 0.0 { 2.4 * u.powf(3.4) } else { u.abs().powi(3) };
    let thick = |u: f64| 0.031 * (1.0 - 0.72 * u.abs().powf(3.2)) + 0.002;
    let ring = |u: f64, grow: f64| -> Vec<DVec3> {
        (0..14)
            .map(|i| {
                let a = TAU * f64::from(i) / 14.0;
                let (c, s) = (a.cos(), a.sin());
                let (w, t) = (half(u).max(0.012) + grow, thick(u) + grow);
                // full rails, a flat bottom
                let y = s.signum() * s.abs().powf(0.75) * t * if s > 0.0 { 1.0 } else { 0.72 };
                put(v3(c.signum() * c.abs().powf(0.82) * w, y + spine(u), u * b.long * 0.5))
            })
            .collect()
    };
    let span = |a: f64, c: f64, n: usize, grow: f64| bar(&(0..=n).map(|i| ring(a + (c - a) * i as f64 / n as f64, grow)).collect::<Vec<_>>());
    let (nose, tail) = (g.r.span(0.38, 0.62), g.r.span(-0.72, -0.4));
    g.put(span(-1.0, tail, 5, 0.0), COAT, coat(b.paint[1]));
    g.put(span(tail, nose, 9, 0.0), COAT, coat(b.paint[0]));
    g.put(span(nose, 0.997, 9, 0.0), COAT, coat(b.paint[1]));
    let ring_at = nose - 0.09;
    g.put(span(ring_at, ring_at + 0.035, 1, 0.0008), COAT, coat(b.paint[1]));
    // the wooden string down its middle
    let line: Vec<Vec<DVec3>> = (0..=14)
        .map(|i| {
            let u = -0.97 + 1.92 * f64::from(i) / 14.0;
            let y = thick(u) + spine(u);
            [(-0.003, y - 0.004), (0.003, y - 0.004), (0.003, y + 0.0012), (-0.003, y + 0.0012)].map(|(x, y)| put(v3(x, y, u * b.long * 0.5))).to_vec()
        })
        .collect();
    g.put(bar(&line), Stuff::Timber, 0.1);
    for (x, u, h) in [(0.0, -0.90, 0.115), (0.55, -0.74, 0.10), (-0.55, -0.74, 0.10)] {
        let (x, z, y) = (x * half(u), u * b.long * 0.5, spine(u) - thick(u) * 0.70);
        let fin: Vec<Vec<DVec3>> = (0..=5)
            .map(|i| {
                let t = f64::from(i) / 5.0;
                let (back, deep) = (-0.085 * t * t, 0.105 * (1.0 - t * t * 0.86));
                let w = 0.0045 * (1.0 - 0.7 * t);
                [(-w, 0.0), (0.0, deep * 0.5), (w, 0.0), (0.0, -deep * 0.5)].map(|(dx, dz)| put(v3(x + dx + x.signum() * 0.02 * t * f64::from(u8::from(x != 0.0)), y - h * t, z + back + dz))).to_vec()
            })
            .collect();
        g.put(bar(&fin), COAT, coat(6));
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HutSpec {
    pub wide: f64,
    pub deep: f64,
    /// Of the deck before it.
    pub porch: f64,
    /// Its floor over the sand at the foot of its steps, and how far down its posts go.
    pub drop: f64,
    pub sunk: f64,
    /// Walls and shutters.
    pub paint: [usize; 2],
    pub seed: u64,
}

impl Default for HutSpec {
    fn default() -> Self {
        Self { wide: 9.0, deep: 6.4, porch: 3.0, drop: 0.7, sunk: 1.6, paint: [SEA, YELLOW], seed: 1 }
    }
}

/// Sheets of corrugated tin over `x` from -half to half, along the line `h(z)`.
fn tin(y: &mut Site, half: f64, z: [f64; 2], h: &dyn Fn(f64) -> f64) {
    let sheets = (2.0 * half / 0.92).round();
    let wide = 2.0 * half / sheets;
    let (waves, along) = (10, ((z[1] - z[0]) / 0.42).ceil() as i32);
    for k in 0..sheets as i32 {
        let x0 = -half + wide * f64::from(k);
        let (lift, slip, tilt) = (y.r.pm(0.002) + if k % 2 == 0 { 0.006 } else { 0.0 }, y.r.pm(0.025), y.r.pm(0.004));
        let at = |i: i32, j: i32, down: f64| {
            let zz = z[0] + (z[1] - z[0]) * f64::from(i) / f64::from(along);
            let t = f64::from(j) / f64::from(waves * 4);
            v3(x0 - 0.02 + (wide + 0.04) * t, h(zz) + 0.010 * (t * TAU * f64::from(waves)).cos() + lift + tilt * t - down, zz + slip)
        };
        for down in [0.0, 0.003] {
            let rows: Vec<Vec<DVec3>> = (0..=along).map(|i| (0..=waves * 4).map(|j| at(if down > 0.0 { along - i } else { i }, j, down)).collect()).collect();
            let mut m = grid(&rows, false);
            // the upper side looks up, the lower one down
            let up = m.vertices[m.vertices.len() / 2].normal[1] > 0.0;
            if up != (down == 0.0) {
                m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
                m.vertices.iter_mut().for_each(|v| v.normal = v.normal.map(|q| -q));
            }
            y.m.once(seen(m), Stuff::Zinc);
        }
    }
}

fn gear<R>(y: &mut Site, f: impl FnOnce(&mut Gear) -> R) -> R {
    let r = Rng::new(y.r.seed());
    f(&mut Gear { m: &mut y.m, r })
}

/// Bulbs on a line between hooks.
fn bulbs(g: &mut Gear, a: DVec3, b: DVec3, sag: f64) {
    g.rope(a, b, sag, 0.006);
    let n = ((b - a).length() / 0.42).round() as i32;
    for k in 1..n {
        let t = f64::from(k) / f64::from(n);
        let p = a.lerp(b, t) - DVec3::Y * sag * 4.0 * t * (1.0 - t);
        g.put(seen(lathe(&[v2(0.0, 0.0), v2(0.013, -0.004), v2(0.013, -0.036), v2(0.0, -0.036)], p, 7)), Stuff::CastIron, 0.0);
        g.put(seen(lathe(&[v2(0.0, -0.098), v2(0.022, -0.088), v2(0.030, -0.066), v2(0.014, -0.036), v2(0.0, -0.036)], p, 8)), Stuff::Glass, LAMP);
    }
}

/// A line of posts with two ropes through them, from `a` to `b`.
fn rope_rail(g: &mut Gear, a: DVec3, b: DVec3) {
    let n = ((b - a).length() / 1.5).round().max(1.0) as i32;
    let at = |k: i32| a.lerp(b, f64::from(k) / f64::from(n));
    for k in 0..=n {
        let (p, turn) = (at(k), g.r.pm(0.02));
        g.put(spar(p - DVec3::Y * 0.2, p + v3(turn, 1.0, turn * 0.5), [0.052, 0.046]), Stuff::Timber, 0.8);
        g.put(seen(lathe(&[v2(0.048, 0.0), v2(0.052, 0.02), v2(0.03, 0.045), v2(0.0, 0.05)], p + v3(turn, 1.0, turn * 0.5), 10)), COAT, coat(WHITE));
    }
    for k in 0..n {
        for h in [0.48, 0.90] {
            let sag = g.r.span(0.03, 0.06);
            g.rope(at(k) + DVec3::Y * h, at(k + 1) + DVec3::Y * h, sag, 0.014);
        }
    }
}

/// The hut: a counter behind a hatch, a deck under the same roof, steps to the sand.
#[must_use]
pub fn hut(s: &HutSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x5eaf, false);
    let (hw, hd) = (s.wide * 0.5, s.deep * 0.5);
    let front = hd + s.porch;
    let (z0, z1) = (-hd - 0.45, front + 0.45);
    // a wave: steep up its back, a long hollow face
    let line = move |z: f64| {
        let t = (z - z0) / (z1 - z0);
        if t < 0.35 { 2.85 + 0.85 * (FRAC_PI_2 * t / 0.35).sin() } else { 2.62 + 1.08 * (0.5 + 0.5 * (PI * (t - 0.35) / 0.65).cos()) }
    };
    let white = coat(WHITE);
    let put = |y: &mut Site, m: PieceMesh, stuff: Stuff, tint: f32| {
        y.m.tint = tint;
        y.m.once(m, stuff);
        y.m.tint = 0.0;
    };

    // floor of boards on beams and posts
    let joists: Vec<f64> = (0..11).map(|k| (hw - 0.15) * (f64::from(k) / 5.0 - 1.0)).collect();
    let r = Rng::new(s.seed ^ 0xf100);
    Jetty { g: Gear { m: &mut y.m, r }, s: JettySpec::default() }.boards([-hd, front], hw, &joists);
    for x in &joists {
        put(&mut y, beam(v3(*x, -0.15, -hd), v3(*x, -0.15, front), DVec3::Y, v2(0.18, 0.07)), Stuff::Timber, 0.6);
    }
    for z in [-hd + 0.03, front - 0.03] {
        put(&mut y, beam(v3(-hw - 0.02, -0.16, z), v3(hw + 0.02, -0.16, z), DVec3::Y, v2(0.21, 0.05)), Stuff::Timber, 0.7);
    }
    for i in 0..5 {
        for j in 0..4 {
            let p = v3((hw - 0.2) * (f64::from(i) / 2.0 - 1.0), -0.24, -hd + 0.2 + (front + hd - 0.4) * f64::from(j) / 3.0);
            let lean = v3(y.r.pm(0.03), 0.0, y.r.pm(0.03));
            let tint = y.r.span(0.4, 0.8) as f32;
            put(&mut y, spar(p - DVec3::Y * s.sunk + lean, p, [0.125, 0.11]), Stuff::Timber, tint);
        }
    }

    // walls that rise to the roof, a wide hatch to the sea
    let hatch = ([1.3 - hw, 1.4], [1.05, 2.25]);
    let top = |z: f64| line(z) - 0.10;
    let gap = |u: f64| { let x = u - hw; if x > hatch.0[0] && x < hatch.0[1] { Some([hatch.1[0] - 0.05, hatch.1[1]]) } else { None } };
    wall(&mut y, &Boards { a: v3(-hw, 0.0, hd), b: v3(hw, 0.0, hd), top: &|_| top(hd), gap: &gap, paint: s.paint[0] });
    let light = |u: f64| if (u - s.wide * 0.32).abs() < 0.75 { Some([1.25, 2.05]) } else { None };
    wall(&mut y, &Boards { a: v3(hw, 0.0, -hd), b: v3(-hw, 0.0, -hd), top: &|_| top(-hd), gap: &light, paint: s.paint[0] });
    let (door_z, win_z) = (-hd + 1.5, hd - 1.5);
    let sea_side = |z: f64| if (z - win_z).abs() < 0.56 { Some([1.05, 2.15]) } else { None };
    let right = |u: f64| { let z = hd - u; if (z - door_z).abs() < 0.46 { Some([0.0, 2.02]) } else { sea_side(z) } };
    wall(&mut y, &Boards { a: v3(hw, 0.0, hd), b: v3(hw, 0.0, -hd), top: &|u| top(hd - u), gap: &right, paint: s.paint[0] });
    wall(&mut y, &Boards { a: v3(-hw, 0.0, -hd), b: v3(-hw, 0.0, hd), top: &|u| top(u - hd), gap: &|u| sea_side(u - hd), paint: s.paint[0] });
    for (x, z) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        let p = v3(x * (hw - 0.045), 0.0, z * (hd - 0.045));
        put(&mut y, beam(p, p + DVec3::Y * top(z * hd), DVec3::X, v2(0.18, 0.18)), COAT, white);
    }
    small_door(&mut y, v3(hw, 0.0, door_z), 1.0, s.paint[1]);
    casement(&mut y, v3(hw, 1.05, win_z), DVec3::X, [0.55, 1.10], Some(s.paint[1]));
    casement(&mut y, v3(-hw, 1.05, win_z), -DVec3::X, [0.55, 1.10], Some(s.paint[1]));
    casement(&mut y, v3(hw - s.wide * 0.32, 1.25, -hd), -DVec3::Z, [0.74, 0.80], None);

    counter(&mut y, s, hd, hatch);
    // under the roof: rafters that follow the wave, a beam on posts along the porch
    for k in 0..9 {
        let x = (hw + 0.25) * (f64::from(k) / 4.0 - 1.0);
        let rib: Vec<Vec<DVec3>> = (0..=20)
            .map(|i| {
                let z = z0 + 0.06 + (z1 - z0 - 0.12) * f64::from(i) / 20.0;
                let h = line(z) - 0.047;
                vec![v3(x - 0.032, h, z), v3(x + 0.032, h, z), v3(x + 0.032, h - 0.13, z), v3(x - 0.032, h - 0.13, z)]
            })
            .collect();
        put(&mut y, bar(&rib), Stuff::Timber, 0.35);
    }
    for i in 1..14 {
        let z = z0 + (z1 - z0) * f64::from(i) / 14.0;
        put(&mut y, beam(v3(-hw - 0.40, line(z) - 0.034, z), v3(hw + 0.40, line(z) - 0.034, z), DVec3::Z, v2(0.07, 0.028)), Stuff::Timber, 0.3);
    }
    tin(&mut y, hw + 0.45, [z0, z1], &line);
    // white boards along the edges of the roof show the wave
    for e in [-1.0, 1.0] {
        let edge: Vec<Vec<DVec3>> = (0..=26)
            .map(|i| {
                let z = z0 + (z1 - z0) * f64::from(i) / 26.0;
                let (x, h) = (e * (hw + 0.47), line(z) + 0.03);
                vec![v3(x - 0.014, h, z), v3(x + 0.014, h, z), v3(x + 0.014, h - 0.20, z), v3(x - 0.014, h - 0.20, z)]
            })
            .collect();
        put(&mut y, bar(&edge), COAT, white);
    }
    let pz = front - 0.14;
    let beam_y = line(pz) - 0.27;
    put(&mut y, beam(v3(-hw - 0.2, beam_y, pz), v3(hw + 0.2, beam_y, pz), DVec3::Y, v2(0.20, 0.12)), Stuff::Timber, 0.55);
    let posts = [-hw + 0.14, -1.45, 1.45, hw - 0.14];
    for x in posts {
        put(&mut y, spar(v3(x, 0.0, pz), v3(x, beam_y - 0.08, pz), [0.085, 0.07]), Stuff::Timber, 0.65);
        for e in [-1.0, 1.0] {
            if (x + e * 0.6).abs() < hw {
                put(&mut y, beam(v3(x, beam_y - 0.62, pz), v3(x + e * 0.55, beam_y - 0.06, pz), DVec3::Z, v2(0.06, 0.09)), Stuff::Timber, 0.6);
            }
        }
    }
    gear(&mut y, |g| {
        for w in posts.windows(2) {
            bulbs(g, v3(w[0], beam_y - 0.14, pz + 0.09), v3(w[1], beam_y - 0.14, pz + 0.09), 0.13);
        }
        for e in [-1.0, 1.0] {
            bulbs(g, v3(e * (hw - 0.14), beam_y - 0.14, pz), v3(e * (hw - 0.14), line(hd) - 0.42, hd + 0.05), 0.12);
            rope_rail(g, v3(e * (hw - 0.09), 0.0, hd + 0.35), v3(e * (hw - 0.09), 0.0, front - 0.45));
        }
        rope_rail(g, v3(-hw + 0.45, 0.0, pz), v3(-1.75, 0.0, pz));
        rope_rail(g, v3(1.75, 0.0, pz), v3(hw - 0.45, 0.0, pz));
        // its sign is a long board over the hatch
        let sign = Board { long: 2.9, half: 0.29, round: 3.0, paint: [WHITE, RED] };
        board(g, sign, v3(-0.9, 2.62, hd + 0.10), v3(1.0, 0.02, 0.0), DVec3::Z);
        // three boards lean on the side
        for k in 0..3 {
            let b = any_board(&mut g.r);
            let z = -1.7 + 0.78 * f64::from(k) + g.r.pm(0.05);
            let foot = v3(-hw - 0.62, -s.drop, z);
            let to = (v3(-hw - 0.05, 2.0, z + g.r.pm(0.12)) - foot).normalize();
            board(g, b, foot + to * b.long * 0.5, to, v3(-1.0, 0.3, 0.0));
        }
    });
    steps(&mut y, front, s.drop);
    Structure { model: y.m, roofs: Vec::new(), eave: 2.8 }
}

/// Treads between two cheeks, as wide as the gap in the railing.
fn steps(y: &mut Site, front: f64, drop: f64) {
    let n = (drop / 0.18).ceil().clamp(1.0, 14.0);
    let (rise, run) = (drop / n, 0.30);
    for k in 1..n as i32 {
        let (h, z) = (-rise * f64::from(k), front + run * (f64::from(k) - 0.5));
        for d in [-0.075, 0.075] {
            y.m.tint = y.r.span(0.6, 1.0) as f32;
            let off = y.r.pm(0.003);
            y.m.once(beam(v3(-1.32, h - 0.025 + off, z + d), v3(1.32, h - 0.025 - off, z + d), DVec3::Z, v2(0.142, 0.046)), Stuff::Timber);
        }
    }
    y.m.tint = 0.7;
    for x in [-1.24, 0.0, 1.24] {
        y.m.once(beam(v3(x, -0.17, front), v3(x, -drop - 0.17, front + run * n), DVec3::Y, v2(0.22, 0.06)), Stuff::Timber);
    }
    y.m.tint = 0.0;
}

/// The hatch with its flap propped open, the counter and what stands behind it.
fn counter(y: &mut Site, s: &HutSpec, z: f64, (x, h): ([f64; 2], [f64; 2])) {
    let white = coat(WHITE);
    y.m.tint = white;
    for xx in x {
        y.m.once(beam(v3(xx, h[0] - 0.05, z), v3(xx, h[1] + 0.06, z), DVec3::X, v2(0.11, 0.12)), COAT);
    }
    y.m.once(beam(v3(x[0] - 0.10, h[1] + 0.05, z + 0.01), v3(x[1] + 0.10, h[1] + 0.05, z + 0.01), DVec3::Y, v2(0.12, 0.14)), COAT);
    // one thick slab, its front edge as the tree grew
    y.m.tint = 0.12;
    let slab: Vec<Vec<DVec3>> = (0..=24)
        .map(|i| {
            let t = f64::from(i) / 24.0;
            let xx = x[0] - 0.16 + (x[1] - x[0] + 0.32) * t;
            let out = z + 0.36 + 0.035 * (t * 9.0).sin() + 0.018 * (t * 23.0 + 1.0).sin();
            vec![v3(xx, h[0], z - 0.34), v3(xx, h[0], out - 0.015), v3(xx, h[0] - 0.03, out), v3(xx, h[0] - 0.07, out - 0.03), v3(xx, h[0] - 0.07, z - 0.34)]
        })
        .collect();
    y.m.once(bar(&slab), Stuff::Timber);
    y.m.tint = 0.5;
    for k in 0..4 {
        let xx = x[0] + 0.2 + (x[1] - x[0] - 0.4) * f64::from(k) / 3.0;
        y.m.once(beam(v3(xx, h[0] - 0.46, z + 0.03), v3(xx, h[0] - 0.09, z + 0.27), DVec3::X, v2(0.06, 0.07)), Stuff::Timber);
    }
    // the flap: boards on two ledges
    let hinge = v3(0.0, h[1] + 0.12, z + 0.08);
    let out = v3(0.0, 0.34, 0.94).normalize();
    let up = v3(0.0, 0.94, -0.34).normalize();
    let n = ((x[1] - x[0]) / 0.17).round();
    for k in 0..n as i32 {
        let xx = x[0] + (x[1] - x[0]) * (f64::from(k) + 0.5) / n;
        y.m.tint = coat(if k % 4 < 2 { s.paint[1] } else { WHITE });
        let lift = up * y.r.pm(0.003);
        y.m.once(beam(hinge + DVec3::X * xx + lift, hinge + DVec3::X * xx + out * 1.12 + lift, DVec3::X, v2((x[1] - x[0]) / n - 0.004, 0.026)), COAT);
    }
    y.m.tint = white;
    for d in [0.16, 0.94] {
        let p = hinge + out * d - up * 0.026;
        y.m.once(beam(p + DVec3::X * (x[0] + 0.05), p + DVec3::X * (x[1] - 0.05), out, v2(0.09, 0.026)), COAT);
    }
    y.m.tint = 0.6;
    for xx in [x[0] + 0.12, x[1] - 0.12] {
        y.m.once(spar(v3(xx, h[0], z + 0.10), hinge + DVec3::X * xx + out * 0.94 - up * 0.04, [0.018, 0.018]), Stuff::Timber);
    }
    // shelves with bottles and cups on the wall behind
    for (k, hh) in [1.25, 1.62, 1.99].into_iter().enumerate() {
        let back = z - 2.0;
        y.m.tint = 0.25;
        y.m.once(beam(v3(x[0] - 0.3, hh, back), v3(x[1] + 0.3, hh, back), DVec3::Z, v2(0.24, 0.035)), Stuff::Timber);
        let mut xx = x[0] - 0.2;
        while xx < x[1] + 0.2 {
            let (r, tall) = (y.r.span(0.032, 0.048), y.r.span(0.15, 0.29));
            y.m.tint = coat([GREEN, WHITE, YELLOW, SKY, RED, SEA][y.r.below(6)]);
            let at = v3(xx, hh + 0.018, back + y.r.pm(0.04));
            let shape = if k == 1 { vec![v2(0.0, 0.0), v2(r, 0.0), v2(r * 1.15, 0.09), v2(r * 1.05, 0.09), v2(0.0, 0.02)] } else { vec![v2(0.0, 0.0), v2(r, 0.0), v2(r, tall * 0.62), v2(r * 0.35, tall * 0.78), v2(r * 0.35, tall), v2(0.0, tall)] };
            y.m.once(seen(lathe(&shape, at, 9)), COAT);
            xx += r * 2.0 + y.r.span(0.02, 0.16);
        }
    }
    // the wall they hang on, and a lamp over the counter
    y.m.tint = coat(WHITE);
    let mut p = PieceMesh::default();
    face_marked(&mut p, &[v3(x[0] - 1.0, 0.0, z - 2.14), v3(x[1] + 1.0, 0.0, z - 2.14), v3(x[1] + 1.0, 2.9, z - 2.14), v3(x[0] - 1.0, 2.9, z - 2.14)], 0.0);
    y.m.once(p, COAT);
    y.m.tint = 0.0;
    for xx in [x[0] * 0.6 + x[1] * 0.4 - 0.7, x[0] * 0.4 + x[1] * 0.6 + 0.7] {
        let c = v3(xx, 2.18, z - 0.75);
        y.m.once(seen(tube(&[c + DVec3::Y * 0.8, c + DVec3::Y * 0.1], 0.006, 5)), Stuff::CastIron);
        y.m.once(seen(lathe(&[v2(0.0, 0.13), v2(0.03, 0.12), v2(0.05, 0.06), v2(0.16, -0.02), v2(0.165, -0.035), v2(0.0, 0.01)], c, 16)), Stuff::Zinc);
        y.m.tint = LAMP;
        y.m.once(seen(lathe(&[v2(0.0, -0.075), v2(0.035, -0.06), v2(0.045, -0.02), v2(0.0, 0.01)], c, 9)), Stuff::Glass);
        y.m.tint = 0.0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WatchSpec {
    /// Its floor over the sand under its middle.
    pub high: f64,
    /// How far its legs go into the sand, and how far the foot of the ramp lies over (or under)
    /// the sand under its middle.
    pub sunk: f64,
    pub ramp: f64,
    pub seed: u64,
}

impl Default for WatchSpec {
    fn default() -> Self {
        Self { high: 2.75, sunk: 0.8, ramp: 0.0, seed: 1 }
    }
}

/// The lifeguards' tower: striped walls under a barrel roof, a porch to the sea, a ramp behind.
#[must_use]
pub fn watchtower(s: &WatchSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x9a7c, false);
    let f = s.high;
    let white = coat(WHITE);
    let put = |y: &mut Site, m: PieceMesh, stuff: Stuff, tint: f32| {
        y.m.tint = tint;
        y.m.once(m, stuff);
        y.m.tint = 0.0;
    };
    // splayed legs, braced
    let leg = |x: f64, z: f64, h: f64| v3(x * (1.42 - 0.22 * h / f), h, z * (1.42 - 0.22 * h / f));
    for x in [-1.0, 1.0] {
        for z in [-1.0, 1.0] {
            put(&mut y, spar(leg(x, z, -s.sunk), leg(x, z, f - 0.24), [0.115, 0.095]), Stuff::Timber, 0.65);
            put(&mut y, spar(leg(x, z, -s.sunk), leg(x, z, 0.12), [0.120, 0.117]), Stuff::Timber, WEED * 0.6);
        }
    }
    for e in [-1.0, 1.0] {
        for (a, b) in [((e, -1.0), (e, 1.0)), ((e, 1.0), (e, -1.0)), ((-1.0, e), (1.0, e)), ((1.0, e), (-1.0, e))] {
            let off = if a.0 + a.1 > b.0 + b.1 { 0.05 } else { -0.05 };
            let o = if a.0 == b.0 { v3(off, 0.0, 0.0) } else { v3(0.0, 0.0, off) };
            put(&mut y, beam(leg(a.0, a.1, 0.35) + o, leg(b.0, b.1, f - 0.45) + o, DVec3::Y, v2(0.12, 0.045)), Stuff::Timber, 0.6);
        }
    }
    let floor = |y: &mut Site, z: f64| {
        y.m.tint = y.r.span(0.6, 1.0) as f32;
        let off = y.r.pm(0.003);
        y.m.once(beam(v3(-1.55, f - 0.025 + off, z), v3(1.55, f - 0.025 - off, z), DVec3::Z, v2(0.142, 0.05)), Stuff::Timber);
    };
    for k in 0..24 {
        floor(&mut y, -1.42 + 0.15 * f64::from(k));
    }
    for x in [-1.35, -0.45, 0.45, 1.35] {
        put(&mut y, beam(v3(x, f - 0.14, -1.5), v3(x, f - 0.14, 2.1), DVec3::Y, v2(0.18, 0.08)), Stuff::Timber, 0.6);
    }

    // the cabin
    let (hw, hd) = (1.3, 1.2);
    let (eave, rise) = (2.05, 0.52);
    let vault = |x: f64| eave + rise * (1.0 - (x / (hw + 0.28)).powi(2)).max(0.0).sqrt() - 0.10;
    let win = |u: f64, c: f64, h: f64| if (u - c).abs() < h { Some([1.0, 1.92]) } else { None };
    let sea = |u: f64| if (u - 2.05).abs() < 0.44 { Some([0.0, 1.95]) } else { win(u, 0.85, 0.62) };
    let base = v3(0.0, f, 0.0);
    wall(&mut y, &Boards { a: base + v3(-hw, 0.0, hd), b: base + v3(hw, 0.0, hd), top: &|u| vault(u - hw), gap: &sea, paint: WHITE });
    wall(&mut y, &Boards { a: base + v3(hw, 0.0, -hd), b: base + v3(-hw, 0.0, -hd), top: &|u| vault(u - hw), gap: &|u| if (u - hw).abs() < 0.46 { Some([0.0, 1.95]) } else { None }, paint: WHITE });
    for e in [-1.0, 1.0] {
        let (a, b) = (base + v3(e * hw, 0.0, e * hd), base + v3(e * hw, 0.0, -e * hd));
        wall(&mut y, &Boards { a, b, top: &|_| vault(hw), gap: &|u| win(u, hd, 0.70), paint: RED });
        casement(&mut y, base + v3(e * hw, 1.0, 0.0), DVec3::X * e, [0.69, 0.92], None);
        for z in [-hd + 0.03, hd - 0.03] {
            let p = base + v3(e * (hw - 0.03), 0.0, z);
            put(&mut y, beam(p, p + DVec3::Y * vault(hw), DVec3::X, v2(0.14, 0.14)), COAT, white);
        }
    }
    casement(&mut y, base + v3(0.85 - hw, 1.0, hd), DVec3::Z, [0.61, 0.92], None);
    // frames of the two doorways
    for (x, z) in [(2.05 - hw, hd), (0.0, -hd)] {
        for e in [-1.0, 1.0] {
            put(&mut y, beam(base + v3(x + e * 0.47, 0.0, z), base + v3(x + e * 0.47, 1.98, z), DVec3::X, v2(0.08, 0.12)), COAT, coat(RED));
        }
        put(&mut y, beam(base + v3(x - 0.53, 1.99, z), base + v3(x + 0.53, 1.99, z), DVec3::Y, v2(0.09, 0.13)), COAT, coat(RED));
    }
    // barrel roof of boards, red and white, with its edge boards
    let n = 22;
    let arc = |k: f64, up: f64| { let a = PI * k; base + v3(-(hw + 0.28 + up) * a.cos(), eave + (rise + up) * a.sin(), 0.0) };
    let (back, front) = (-hd - 0.35, hd + 0.95);
    for k in 0..n {
        let (a, b) = (arc((f64::from(k) + 0.02) / f64::from(n), 0.0), arc((f64::from(k) + 0.98) / f64::from(n), 0.0));
        let (c, d) = (arc((f64::from(k) + 0.98) / f64::from(n), 0.026), arc((f64::from(k) + 0.02) / f64::from(n), 0.026));
        let slip = y.r.pm(0.012);
        put(&mut y, bar(&[back, front].map(|z| [a, b, c, d].map(|p| p + DVec3::Z * (z + slip)).to_vec())), COAT, coat(if k / 2 % 2 == 0 { RED } else { WHITE }));
    }
    for z in [back + 0.05, 0.0, front - 0.05] {
        let rib: Vec<Vec<DVec3>> = (0..=20).map(|i| { let (a, b) = (arc(f64::from(i) / 20.0, -0.002) + DVec3::Z * z, arc(f64::from(i) / 20.0, -0.085) + DVec3::Z * z); [a - DVec3::Z * 0.03, a + DVec3::Z * 0.03, b + DVec3::Z * 0.03, b - DVec3::Z * 0.03].to_vec() }).collect();
        put(&mut y, bar(&rib), Stuff::Timber, 0.4);
    }
    for e in [-1.0, 1.0] {
        put(&mut y, spar(base + v3(e * 1.45, 0.0, 2.02), base + v3(e * 1.45, eave + 0.02, 2.02), [0.045, 0.04]), COAT, white);
        put(&mut y, beam(base + v3(e * 1.45, eave + 0.0, back + 0.1), base + v3(e * 1.45, eave + 0.0, front - 0.05), DVec3::Y, v2(0.10, 0.07)), COAT, white);
    }
    ramp(&mut y, s);
    // rail, ring, a board and the flag
    gear(&mut y, |g| {
        for (a, b) in [(v3(-1.45, f, 2.02), v3(1.45, f, 2.02)), (v3(-1.45, f, 1.3), v3(-1.45, f, 2.02)), (v3(1.45, f, 1.3), v3(1.45, f, 2.02))] {
            for h in [0.5, 0.98] {
                g.put(spar(a + DVec3::Y * h, b + DVec3::Y * h, [0.026, 0.026]), COAT, white);
            }
        }
        g.ring(v3(-0.75, f + 0.64, 2.08), 0.0);
        let rescue = Board { long: 3.0, half: 0.27, round: 2.2, paint: [YELLOW, RED] };
        board(g, rescue, v3(1.50, f + 0.55, 0.1), v3(0.0, 0.0, 1.0), DVec3::X);
        for z in [-0.6, 0.8] {
            g.put(seen(tube(&[v3(1.30, f + 0.30, z), v3(1.60, f + 0.27, z), v3(1.60, f + 0.38, z)], 0.012, 6)), Stuff::CastIron, 0.0);
        }
        flag(g, v3(-1.45, f + eave, 2.02));
    });
    Structure { model: y.m, roofs: Vec::new(), eave: f + eave }
}

fn ramp(y: &mut Site, s: &WatchSpec) {
    let (a, b) = (v3(0.0, s.high - 0.02, -1.5), v3(0.0, s.ramp + 0.04, -5.7));
    let d = (b - a).normalize();
    for x in [-0.5, 0.5] {
        y.m.tint = 0.65;
        let e = DVec3::X * x;
        y.m.once(beam(a + e - DVec3::Y * 0.11, b + e - DVec3::Y * 0.11 + d * 0.3, DVec3::Y, v2(0.17, 0.06)), Stuff::Timber);
        // hand rail
        y.m.tint = coat(WHITE);
        for t in [0.02, 0.35, 0.68, 0.98] {
            let p = a.lerp(b, t) + e * 1.12;
            y.m.once(spar(p - DVec3::Y * 0.18, p + DVec3::Y * 0.95, [0.032, 0.028]), COAT);
        }
        let up = e * 1.12 + DVec3::Y * 0.95;
        y.m.once(spar(a + up - d * 0.1, b + up + d * 0.1, [0.027, 0.027]), COAT);
    }
    // one trestle carries its middle
    y.m.tint = 0.6;
    let mid = a.lerp(b, 0.5);
    for x in [-0.42, 0.42] {
        y.m.once(spar(v3(x * 1.25, s.ramp.min(0.0) - s.sunk, mid.z), mid + v3(x, -0.18, 0.0), [0.07, 0.06]), Stuff::Timber);
    }
    let n = ((b - a).length() / 0.152).floor();
    for k in 0..n as i32 {
        let p = a.lerp(b, (f64::from(k) + 0.5) / n);
        y.m.tint = y.r.span(0.6, 1.0) as f32;
        let off = v3(0.0, y.r.pm(0.003), 0.0);
        y.m.once(beam(p - DVec3::X * 0.56 + off, p + DVec3::X * 0.56 - off, d, v2(0.140, 0.03)), Stuff::Timber);
        if k % 3 == 1 {
            // laths for wet feet
            y.m.once(beam(p - DVec3::X * 0.42 + DVec3::Y * 0.024, p + DVec3::X * 0.42 + DVec3::Y * 0.024, d, v2(0.03, 0.022)), Stuff::Timber);
        }
    }
    y.m.tint = 0.0;
}

/// Red over yellow, half filled by the wind.
fn flag(g: &mut Gear, at: DVec3) {
    let high = 2.7;
    g.put(spar(at, at + DVec3::Y * high, [0.032, 0.022]), COAT, coat(WHITE));
    g.put(seen(lathe(&[v2(0.0, 0.0), v2(0.04, 0.02), v2(0.045, 0.045), v2(0.0, 0.085)], at + DVec3::Y * high, 10)), Stuff::Bronze, 0.0);
    let k = g.r.next() * TAU;
    let point = |u: f64, v: f64| at + v3(-0.03 - 1.02 * u, high - 0.10 - 0.70 * v - 0.16 * u * u, 0.13 * u.sqrt() * (u * 8.0 + v * 1.1 + k).sin());
    for (v0, v1, tint) in [(0.0, 0.5, 0.95f32), (0.5, 1.0, 0.4)] {
        for back in [false, true] {
            let rows: Vec<Vec<DVec3>> = (0..=4).map(|i| (0..=20).map(|j| { let u = f64::from(j) / 20.0; point(if back { 1.0 - u } else { u }, v0 + (v1 - v0) * f64::from(i) / 4.0) }).collect()).collect();
            g.put(seen(grid(&rows, false)), Stuff::Cloth, tint);
        }
    }
}

/// A rack of eight boards on two levels, open to both sides.
#[must_use]
pub fn rack(seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0xac4) };
    for z in [-0.55, 0.55] {
        for x in [-1.25, 0.0, 1.25] {
            let lean = g.r.pm(0.02);
            g.put(spar(v3(x, -0.6, z), v3(x + lean, 1.95, z), [0.055, 0.048]), Stuff::Timber, 0.75);
        }
        for h in [0.45, 1.20] {
            g.put(spar(v3(-1.42, h, z + 0.06), v3(1.42, h, z + 0.06), [0.036, 0.036]), Stuff::Timber, 0.6);
            for k in 0..=4 {
                let x = -1.2 + 0.6 * f64::from(k);
                g.put(spar(v3(x, h, z + 0.06), v3(x + 0.05, h + 0.36, z + 0.06), [0.018, 0.015]), Stuff::Timber, 0.5);
            }
        }
        g.put(beam(v3(-1.25, 0.1, z - 0.05), v3(0.0, 1.8, z - 0.05), DVec3::Y, v2(0.08, 0.025)), Stuff::Timber, 0.6);
    }
    for x in [-1.25, 1.25] {
        g.put(beam(v3(x, 1.80, -0.6), v3(x, 1.80, 0.6), DVec3::Y, v2(0.09, 0.03)), Stuff::Timber, 0.6);
    }
    for h in [0.45, 1.20] {
        for k in 0..4 {
            // on their rails, each leaning on a peg
            let b = any_board(&mut g.r);
            let x = -1.2 + 0.6 * f64::from(k) + 0.22 + g.r.pm(0.03);
            let tilt = 0.30 + g.r.pm(0.06);
            let up = v3(-tilt.cos(), tilt.sin(), 0.0);
            let end = if g.r.next() < 0.5 { 1.0 } else { -1.0 };
            let shift = g.r.pm(0.12);
            let to = v3(0.0, g.r.pm(0.02), end);
            board(&mut g, b, v3(x - 0.06, h + 0.036 + b.half * tilt.cos(), shift), to, up);
        }
    }
    m
}

/// A board stuck in the sand by its tail.
#[must_use]
pub fn standing_board(seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0xb0a2d) };
    let b = any_board(&mut g.r);
    let to = v3(g.r.pm(0.08), 1.0, -0.16 + g.r.pm(0.06)).normalize();
    board(&mut g, b, to * (b.long * 0.5 - 0.32), to, DVec3::Z);
    m
}

/// A bed of slats with a cushion, its head raised; feet towards +z.
#[must_use]
pub fn lounger(seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x10e) };
    let tint = g.r.span(0.2, 0.7) as f32;
    let rise = [0.35, 0.62, 0.85][g.r.below(3)];
    let (seat, joint) = (0.33, -0.28);
    let head = v3(0.0, f64::sin(rise), -f64::cos(rise));
    for x in [-0.32, 0.32] {
        g.put(beam(v3(x, seat - 0.04, joint - 0.62), v3(x, seat - 0.04, 0.98), DVec3::Y, v2(0.075, 0.032)), Stuff::Timber, tint);
        g.put(beam(v3(x * 0.88, seat - 0.03, joint), v3(x * 0.88, seat - 0.03, joint) + head * 0.78, head.cross(DVec3::X), v2(0.055, 0.028)), Stuff::Timber, tint);
        g.put(beam(v3(x, -0.12, 0.84), v3(x, seat - 0.05, 0.86), DVec3::Z, v2(0.055, 0.04)), Stuff::Timber, tint);
        g.put(beam(v3(x, 0.02, joint - 0.50), v3(x, seat - 0.05, joint - 0.52), DVec3::Z, v2(0.055, 0.04)), Stuff::Timber, tint);
        // a wheel at the head end
        let c = v3(x * 1.16, 0.10, joint - 0.50);
        let rim: Vec<DVec3> = (0..=18).map(|i| { let a = TAU * f64::from(i) / 18.0; c + v3(0.0, a.sin(), a.cos()) * 0.085 }).collect();
        g.put(seen(tube(&rim, 0.02, 7)), Stuff::CastIron, 0.0);
        g.put(beam(c - DVec3::Y * 0.08, c + DVec3::Y * 0.08, DVec3::Z, v2(0.03, 0.02)), Stuff::Timber, tint);
        // the strut that holds the head up
        g.put(beam(v3(x * 0.8, seat - 0.05, joint - 0.55), v3(x * 0.8, seat - 0.03, joint) + head * 0.55, DVec3::X, v2(0.02, 0.03)), Stuff::Timber, tint);
    }
    for k in 0..13 {
        let z = joint + 0.05 + 0.098 * f64::from(k);
        g.put(beam(v3(-0.33, seat + 0.006, z), v3(0.33, seat + 0.006, z), DVec3::Z, v2(0.066, 0.018)), Stuff::Timber, tint);
    }
    for k in 0..7 {
        let p = v3(0.0, seat + 0.006, joint) + head * (0.06 + 0.108 * f64::from(k));
        g.put(beam(p - DVec3::X * 0.29, p + DVec3::X * 0.29, head, v2(0.066, 0.018)), Stuff::Timber, tint);
    }
    // the cushion bends with it and is quilted across
    let cloth = [0.1f32, 0.75, 0.95, 0.55][g.r.below(4)];
    let pad = |g: &mut Gear, a: f64, b: f64, thick: f64, tint: f32| {
        let n = ((b - a) / 0.045).ceil() as i32;
        let rings: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let u = a + (b - a) * f64::from(i) / f64::from(n);
                let end = (f64::from(i.min(n - i)) / 2.0).min(1.0);
                let quilt = 0.72 + 0.28 * (PI * u / 0.30).sin().abs().powf(0.5);
                // u runs from the feet, over the joint, up the head
                let bend = v3(0.0, seat + 0.018, joint);
                let (p, up) = if u < 1.22 { (bend + DVec3::Z * (1.22 - u), DVec3::Y) } else { (bend + head * (u - 1.22), DVec3::X.cross(head) * -1.0) };
                let up = if up.y < 0.0 { -up } else { up };
                let t = thick * (0.35 + 0.65 * end) * quilt;
                let w = 0.29 - 0.03 * (1.0 - end);
                vec![p - DVec3::X * w, p + DVec3::X * w, p + DVec3::X * (w + 0.012) + up * t * 0.5, p + DVec3::X * (w - 0.03) + up * t, p + up * t * 1.12, p - DVec3::X * (w - 0.03) + up * t, p - DVec3::X * (w + 0.012) + up * t * 0.5]
            })
            .collect();
        g.put(bar(&rings), Stuff::Cloth, tint);
    };
    pad(&mut g, 0.02, 1.98, 0.075, cloth);
    if g.r.next() < 0.5 {
        // a towel left over the foot end
        let rows: Vec<Vec<DVec3>> = (0..=10).map(|i| (0..=16).map(|j| { let (u, v) = (f64::from(i) / 10.0, 2.0 * f64::from(j) / 16.0 - 1.0); let over = (v.abs() - 0.62).max(0.0); v3(v.signum() * (v.abs().min(0.62) * 0.53 + over * 0.06), seat + 0.112 - over * 0.72 + 0.006 * (u * 17.0 + v * 9.0).sin(), 0.35 + 0.42 * u + 0.02 * (v * 5.0).sin()) }).collect()).collect();
        let mut t = grid(&rows, false);
        if t.vertices[t.vertices.len() / 2].normal[1] < 0.0 {
            t.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
            t.vertices.iter_mut().for_each(|v| v.normal = v.normal.map(|q| -q));
        }
        g.put(seen(t), Stuff::Cloth, if cloth < 0.2 { 0.75 } else { 0.1 });
    }
    m
}

/// A towel on the sand with folds and stripes.
#[must_use]
pub fn towel(seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0x703) };
    let (k, q) = (g.r.next() * TAU, g.r.next() * TAU);
    let turned = g.r.next() < 0.5;
    let at = |u: f64, v: f64| {
        // one corner is folded over itself
        let mut p = v3(0.46 * u, 0.0, 0.92 * v);
        let mut y = 0.022 + 0.010 * (u * 3.1 + v * 7.0 + k).sin() + 0.007 * (v * 13.0 - u * 6.0 + q).sin();
        let past = u + v - 1.62;
        if turned && past > 0.0 {
            p -= v3(0.46 * past, 0.0, 0.92 * past);
            y += 0.016 + 0.03 * (past * 6.0).min(1.0);
        }
        p + DVec3::Y * y
    };
    let (ground, stripe) = [(0.1f32, 0.95f32), (0.75, 0.1), (0.95, 0.1), (0.4, 0.75), (0.1, 0.75)][g.r.below(5)];
    let bands: [f64; 10] = [-1.0, -0.86, -0.80, -0.70, -0.64, 0.64, 0.70, 0.80, 0.86, 1.0];
    for (i, w) in bands.windows(2).enumerate() {
        let n = ((w[1] - w[0]) / 0.06).ceil() as i32;
        let rows: Vec<Vec<DVec3>> = (0..=n).map(|i| (0..=18).map(|j| at(1.0 - f64::from(j) / 9.0, w[0] + (w[1] - w[0]) * f64::from(i) / f64::from(n))).collect()).collect();
        let mut t = grid(&rows, false);
        if t.vertices[4].normal[1] < 0.0 {
            t.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
            t.vertices.iter_mut().for_each(|v| v.normal = v.normal.map(|q| -q));
        }
        g.put(seen(t), Stuff::Cloth, if i % 2 == 1 { stripe } else { ground });
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sound(m: &BuildingModel, most: usize) {
        assert!(m.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite()))));
        assert!((500..most).contains(&m.triangles(0)), "{}", m.triangles(0));
    }

    #[test]
    fn the_hut_and_the_tower_stand_in_the_sand() {
        let h = hut(&HutSpec::default());
        let (lo, hi) = h.model.bounds().unwrap();
        assert!(lo.y < -1.5 && hi.y > 3.5 && hi.y < 4.2, "{lo} {hi}");
        sound(&h.model, 140_000);
        let t = watchtower(&WatchSpec::default());
        let (lo, hi) = t.model.bounds().unwrap();
        assert!(lo.y < -0.7 && hi.y < 8.0, "{lo} {hi}");
        sound(&t.model, 60_000);
    }

    #[test]
    fn what_lies_on_the_beach_is_small_and_sound() {
        for seed in 1..8 {
            sound(&rack(seed), 40_000);
            sound(&standing_board(seed), 8_000);
            assert!(standing_board(seed).bounds().is_some_and(|(lo, hi)| (hi - lo).y > 1.2 && lo.y < -0.1));
            sound(&lounger(seed), 9_000);
            sound(&towel(seed), 3_500);
            let (lo, hi) = towel(seed).bounds().unwrap();
            assert!(lo.y > -0.01 && hi.y < 0.10, "{lo} {hi}");
        }
    }
}
