// SPDX-License-Identifier: MPL-2.0
//! A stainless steel subway car of the middle 1960s, with everything a passenger sees.
//!
//! Published figures for the 60-foot cars of 1964: 18.36 m over couplers, 3.048 m wide, 3.682 m
//! high, floor 1.146 m above the rail, four pairs of 1.143 m doors on each side, 50 seats
//! (Wikipedia, "R32 (New York City Subway car)"). Truck centres (13.59 m), wheelbase and wheel
//! size are the usual ones for that class of car and were not checked against a drawing. The
//! rest is our own design. There is no operator's name or badge on it.
//!
//! X runs along the car, Y up from the top of the rail, Z across. The car looks the same turned
//! by half a circle, so it is built as one half placed twice.

use crate::rails::trucks;
use crate::letters::{bead, cut, frame};
use crate::works::{Coat, Finish as F, Works, coat, extrude, luck, moved, pierced, round_rect, sheet};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{lathe, soft_box, tube};
use std::f64::consts::{FRAC_PI_2, PI};

#[derive(Clone, Debug, PartialEq)]
pub struct CarSpec {
    pub length: f64,
    pub width: f64,
    pub height: f64,
    pub floor: f64,
    /// Pairs of doors on each side.
    pub doors: usize,
    pub door_width: f64,
    /// Doors on the +Z and -Z side, 0 shut to 1 open.
    pub open: [f64; 2],
    pub number: u32,
    pub route: String,
    pub to: String,
    pub door_paint: Vec3,
    pub seat: Vec3,
    pub lit: bool,
}

impl Default for CarSpec {
    fn default() -> Self {
        Self {
            length: 18.36,
            width: 3.048,
            height: 3.682,
            floor: 1.146,
            doors: 4,
            door_width: 1.143,
            open: [0.0; 2],
            number: 3614,
            route: "M".into(),
            to: "BAY RIDGE".into(),
            door_paint: Vec3::new(0.50, 0.50, 0.49),
            seat: Vec3::new(0.040, 0.050, 0.058),
            lit: true,
        }
    }
}

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

struct Kit {
    steel: Coat,
    bright: Coat,
    wall: Coat,
    ceiling: Coat,
    rubber: Coat,
    black: Coat,
    glass: Coat,
    paint: Coat,
    seat: Coat,
    under: Coat,
}

/// Half width at a height, following the roof.
fn section(s: &CarSpec) -> Vec<DVec2> {
    let (w, eave) = (s.width * 0.5, s.height - 0.62);
    (0..=20).map(|i| {
        let t = f64::from(i) / 20.0 * FRAC_PI_2;
        p2(w * t.cos().max(0.0).powf(0.72), eave + 0.62 * t.sin().powf(0.80))
    }).collect()
}

/// Horizontal flutes on a sheet from `y0` to `y1` at `z`.
fn flutes(z: f64, y0: f64, y1: f64, x0: f64, x1: f64) -> PieceMesh {
    let n = ((y1 - y0) / 0.038).round().max(1.0) as usize;
    let pitch = (y1 - y0) / n as f64;
    let mut l = vec![p2(z - 0.009, y0)];
    for k in 0..n {
        let y = y0 + k as f64 * pitch;
        for (a, d) in [(0.12, 0.0), (0.22, 0.65), (0.36, 0.95), (0.50, 1.0), (0.64, 0.95), (0.78, 0.65), (0.88, 0.0)] {
            l.push(p2(z - 0.009 + 0.009 * d, y + pitch * a));
        }
    }
    l.push(p2(z - 0.009, y1));
    extrude(&l, x0, x1)
}

/// Line with its corners rounded to `r`.
fn bent(line: &[DVec3], r: f64) -> Vec<DVec3> {
    let mut out = vec![line[0]];
    for q in line.windows(3) {
        let (a, b) = ((q[0] - q[1]).normalize(), (q[2] - q[1]).normalize());
        let r = r.min(q[0].distance(q[1]) * 0.49).min(q[2].distance(q[1]) * 0.49);
        out.extend((0..=8).map(|i| { let t = f64::from(i) / 8.0; (q[1] + a * r).lerp(q[1], t).lerp(q[1].lerp(q[1] + b * r, t), t) }));
    }
    out.push(line[line.len() - 1]);
    out
}

fn door_centres(s: &CarSpec) -> Vec<f64> {
    let pitch = (s.length - 0.36) / s.doors as f64;
    (0..s.doors).map(|i| (i as f64 - (s.doors as f64 - 1.0) * 0.5) * pitch).collect()
}

/// Seats in the whole car.
#[must_use]
pub fn seats(s: &CarSpec) -> usize {
    let ends = bench_seats((s.length - 0.36) / s.doors as f64 * 0.5 - s.door_width * 0.5 - 0.10);
    let mid = bench_seats((s.length - 0.36) / s.doors as f64 - s.door_width - 0.16);
    2 * (mid * (s.doors - 1) + ends)
}

fn bench_seats(long: f64) -> usize {
    (long / 0.445).floor().max(0.0) as usize
}

fn kit(s: &CarSpec) -> Kit {
    Kit {
        steel: coat(F::Stainless, 0.62, 0.62, 0.61),
        bright: coat(F::Polished, 0.70, 0.70, 0.69),
        wall: coat(F::Moulded, 0.70, 0.62, 0.40),
        ceiling: coat(F::Moulded, 0.66, 0.63, 0.53),
        rubber: coat(F::Rubber, 0.018, 0.018, 0.018),
        black: coat(F::Enamel, 0.012, 0.012, 0.013),
        glass: coat(F::Glass, 1.0, 1.0, 1.0),
        paint: Coat { finish: F::Stainless, color: s.door_paint },
        seat: Coat { finish: F::Moulded, color: s.seat },
        under: coat(F::CastIron, 0.05, 0.047, 0.043),
    }
}

/// The whole car on its trucks.
#[must_use]
pub fn car(s: &CarSpec) -> Works {
    let p = parts(s);
    let mut w = p.body;
    for (yaw, open) in [(0.0, s.open[0]), (PI, s.open[1])] {
        let turn = DMat3::from_rotation_y(yaw);
        for (leaves, h) in p.leaves.iter().zip([-1.0, 1.0]) {
            w.append(leaves, turn * v(h * open * p.slide, 0.0, 0.0), yaw);
        }
    }
    trucks(&mut w, f64::from(s.number % 97) * 0.31);
    w
}

/// A car taken apart where it moves.
#[derive(Clone, Debug)]
pub struct CarParts {
    /// Everything carried on the springs but the doors.
    pub body: Works,
    /// Door leaves of the +Z side, shut: those that slide towards -X, and towards +X. The other
    /// side's are the same turned by half a circle.
    pub leaves: [Works; 2],
    /// How far a leaf slides.
    pub slide: f64,
}

/// The car without its trucks, doors apart. Trucks: [`crate::rails::truck_parts`].
#[must_use]
pub fn parts(s: &CarSpec) -> CarParts {
    let k = kit(s);
    let mut body = Works::default();
    for yaw in [0.0, PI] {
        let mut half = Works::default();
        side(&mut half, s, &k);
        end(&mut half, s, &k);
        under(&mut half, s, &k);
        body.append(&half, DVec3::ZERO, yaw);
    }
    shell(&mut body, s, &k);
    let leaves = [-1.0, 1.0].map(|h| {
        let mut w = Works::default();
        door_centres(s).into_iter().for_each(|x| leaf(&mut w, s, &k, x, h));
        w.tidy();
        w
    });
    CarParts { body, leaves, slide: s.door_width * 0.5 - 0.035 }
}

/// One shut leaf of the doorway at `x`, on its `h` side (-1 or +1).
fn leaf(w: &mut Works, s: &CarSpec, k: &Kit, x: f64, h: f64) {
    let (f, z, d) = (s.floor, s.width * 0.5, s.door_width * 0.5);
    let (lo, hi) = (f + 0.012, f + 1.93);
    let at = v(x + h * d * 0.5, 0.0, z - 0.055);
    let hw = d * 0.5 - 0.004;
    let pane = (p2(-0.190, f + 0.90), p2(0.190, f + 1.70));
    w.add(moved(pierced(&[p2(-hw, lo), p2(hw, lo), p2(hw, hi), p2(-hw, hi)], &[round_rect(pane.0, pane.1, 0.06)], -0.015, 0.015), DMat3::IDENTITY, at), k.paint);
    for (z0, z1) in [(-0.019, -0.013), (0.013, 0.019)] {
        w.add(moved(pierced(&round_rect(pane.0 - 0.018, pane.1 + 0.018, 0.078), &[round_rect(pane.0, pane.1, 0.06)], z0, z1), DMat3::IDENTITY, at), k.bright);
    }
    w.block(at + v(pane.0.x, pane.0.y, -0.003), at + v(pane.1.x, pane.1.y, 0.003), 0.001, k.glass);
    // soft edge where the leaves meet
    w.block(at + v(-h * (hw + 0.004) - 0.010, lo, -0.014), at + v(-h * (hw + 0.004) + 0.010, hi, 0.014), 0.006, k.rubber);
    let back = DMat3::from_rotation_y(PI);
    plate(w, "DO NOT HOLD DOORS", 0.020, at + v(0.0, f + 1.815, -0.0150), back);
    plate(w, "DO NOT LEAN ON DOOR", 0.018, at + v(0.0, f + 0.815, -0.0150), back);
}

/// Floor, roof, ceiling, poles in the middle.
fn shell(w: &mut Works, s: &CarSpec, k: &Kit) {
    let (l, f) = (s.length * 0.5 - 0.18, s.floor);
    w.block(v(-l + 0.03, f - 0.04, -s.width * 0.5 + 0.12), v(l - 0.03, f, s.width * 0.5 - 0.12), 0.002, coat(F::Speckled, 0.150, 0.132, 0.112));
    w.block(v(-l, f - 0.16, -s.width * 0.5 + 0.04), v(l, f - 0.045, s.width * 0.5 - 0.04), 0.004, k.under);
    let half = section(s);
    let roof: Vec<DVec2> = half.iter().copied().chain(half.iter().rev().skip(1).map(|p| p2(-p.x, p.y))).collect();
    w.add(extrude(&roof, -l, l), k.steel);
    // beads stiffen the roof sheet
    for i in 6..=34 {
        if i % 2 == 0 {
            let q = roof[i];
            w.add(moved(bead(0.008, -l + 0.05, l - 0.05), DMat3::IDENTITY, v(0.0, q.y, q.x)), k.steel);
        }
    }
    for x in [-5.0, 0.0, 5.0] {
        let top = s.height;
        w.block(v(x - 0.9, top - 0.05, -0.34), v(x + 0.9, top + 0.045, 0.34), 0.03, k.steel);
        for i in 0..14 {
            let q = x - 0.8 + f64::from(i) * 0.123;
            w.block(v(q, top + 0.043, -0.28), v(q + 0.05, top + 0.052, 0.28), 0.002, k.under);
        }
    }
    // ceiling with the slot of the air grille
    let c = f + 2.12;
    for z in [-1.0, 1.0] {
        let line = [p2(1.394, f + 1.66), p2(1.385, f + 1.70), p2(1.16, f + 1.985), p2(1.09, f + 2.03), p2(0.99, f + 2.05), p2(0.93, f + 2.055)].map(|p| p2(p.x * z, p.y));
        w.add(extrude(&line, -l + 0.06, l - 0.06), k.ceiling);
        let line = [p2(0.67, f + 2.075), p2(0.5, f + 2.10), p2(0.42, c - 0.003)].map(|p| p2(p.x * z, p.y));
        w.add(extrude(&line, -l + 0.06, l - 0.06), k.ceiling);
        // a slot of bright strips on each side of the middle, dark behind: that is where the air comes in
        for i in 0..4 {
            let q = z * (0.3175 + f64::from(i) * 0.029);
            w.add(extrude(&[p2(q - 0.004, c - 0.010), p2(q + 0.004, c + 0.016)], -l + 0.06, l - 0.06), k.bright);
        }
        w.block(v(-l + 0.06, c + 0.03, (z * 0.29).min(z * 0.44)), v(l - 0.06, c + 0.04, (z * 0.29).max(z * 0.44)), 0.001, k.black);
        w.block(v(-l + 0.06, c - 0.006, z * 0.422 - 0.007), v(l - 0.06, c + 0.02, z * 0.422 + 0.007), 0.002, k.bright);
    }
    // sheets of laminate between the slots, screwed up end to end, with round outlets
    let n = (l * 2.0 / 1.24).round() as usize;
    let long = (2.0 * l - 0.12) / n as f64;
    let outlet = w.shape(lathe(&[p2(0.0, -0.018), p2(0.075, -0.016), p2(0.115, -0.004), p2(0.12, 0.004)], DVec3::ZERO, 32), F::Moulded);
    for i in 0..n {
        let x = -l + 0.06 + (i as f64 + 0.5) * long;
        w.block(v(x - long * 0.5 + 0.0015, c, -0.302), v(x + long * 0.5 - 0.0015, c + 0.008, 0.302), 0.0015, k.ceiling);
        if i % 2 == 1 {
            w.stand(outlet, k.ceiling, v(x, c, 0.0), 0.0);
        }
        for z in [-0.28, 0.28] {
            for e in [-0.45, 0.0, 0.45] {
                w.block(v(x + e * long - 0.004, c - 0.002, z - 0.004), v(x + e * long + 0.004, c + 0.002, z + 0.004), 0.001, k.bright);
            }
        }
    }
    let pole = w.shape(tube(&[v(0.0, f, 0.0), v(0.0, c, 0.0)], 0.019, 18), F::Polished);
    let foot = w.shape(lathe(&[p2(0.055, 0.0), p2(0.055, 0.008), p2(0.030, 0.022), p2(0.020, 0.05)], DVec3::ZERO, 18), F::Polished);
    // poles at the doors and half way between them
    let doors = door_centres(s);
    let poles = doors.iter().copied().chain(doors.windows(2).map(|q| (q[0] + q[1]) * 0.5));
    for x in poles {
        w.stand(pole, k.bright, v(x, 0.0, 0.0), 0.0);
        w.stand(foot, k.bright, v(x, f, 0.0), 0.0);
        w.put(foot, k.bright, v(x, c, 0.0), DMat3::from_rotation_x(PI));
    }
}

/// Black plate with white words, screwed on; `at` is the middle of its back, `turn` faces it.
fn plate(w: &mut Works, words: &str, tall: f64, at: DVec3, turn: DMat3) {
    let wide = crate::letters::width(words, tall) + tall * 1.6;
    w.block_turned(at + turn * v(0.0, 0.0, 0.0012), v(wide, tall * 2.1, 0.0024), 0.0006, coat(F::Enamel, 0.012, 0.012, 0.013), turn);
    w.add(moved(cut(words, tall, 0.0006), turn, at + turn * v(0.0, -tall * 0.5, 0.0026)), coat(F::Print, 0.86, 0.86, 0.83));
}

/// Moulded bench for `n` people between `x0` and `x1`, its back against `wall`.
fn bench(n: usize, x0: f64, x1: f64, wall: f64, f: f64) -> PieceMesh {
    let line = [(0.462, 0.375), (0.470, 0.41), (0.462, 0.438), (0.43, 0.450), (0.30, 0.440), (0.17, 0.425), (0.105, 0.440), (0.080, 0.50), (0.058, 0.66), (0.034, 0.835), (0.018, 0.868), (0.0, 0.872)];
    let at = move |t: f64| {
        let q = t * (line.len() - 1) as f64;
        let i = (q as usize).min(line.len() - 2);
        let g = |i: usize| p2(line[i].0, line[i].1);
        let (a, b) = (g(i), g(i + 1));
        let (p, r) = (g(i.saturating_sub(1)), g((i + 2).min(line.len() - 1)));
        let t = q - i as f64;
        // smooth through the points
        a * (1.0 + t * t * (2.0 * t - 3.0)) + b * (t * t * (3.0 - 2.0 * t)) + (b - p) * 0.5 * (t * (1.0 - t).powi(2)) + (r - a) * 0.5 * (t * t * (t - 1.0))
    };
    sheet(n * 14, 44, move |u, t| {
        let p = at(t);
        let one = (u * n as f64).fract();
        // places meet in a narrow groove
        let ridge = (1.0 - (2.0 * one - 1.0).abs().powi(22)).max(0.0);
        let sit = (-((t - 0.40) / 0.16).powi(2)).exp() * 0.012 * ridge - 0.004 * ridge;
        let lean = (-((t - 0.76) / 0.12).powi(2)).exp() * 0.008 * ridge - 0.004 * ridge;
        v(x0 + (x1 - x0) * u, f + p.y - sit, wall - p.x + lean)
    })
}

/// Our own posters, for the frames over the windows.
fn card(w: &mut Works, at: DVec3, turn: DMat3, size: DVec2, seed: u32) {
    let (g, i, words, small) = match seed % 7 {
        0 => ([0.75, 0.10, 0.06], [0.95, 0.90, 0.78], "FERNBANK ISLAND", "boats leave every morning"),
        1 => ([0.02, 0.20, 0.36], [0.90, 0.93, 0.95], "NEPTUNE SWIM CLUB", "come on in"),
        2 => ([0.93, 0.68, 0.08], [0.03, 0.03, 0.03], "CAUSEWAY TYRES", "holds the road"),
        3 => ([0.05, 0.26, 0.13], [0.95, 0.92, 0.80], "FLORA GARDEN SHOW", "half a million trees"),
        4 => ([0.90, 0.88, 0.80], [0.55, 0.03, 0.08], "HOMESTEAD PAINTS", "a colour for every room"),
        5 => ([0.18, 0.05, 0.22], [0.98, 0.72, 0.20], "RAINLINE AT THE LYRIC", "now in its third year"),
        _ => ([0.88, 0.90, 0.90], [0.03, 0.16, 0.42], "MIND YOUR HAT", "windows open from the top"),
    };
    let c = |a: [f64; 3]| coat(F::Print, a[0] as f32, a[1] as f32, a[2] as f32);
    w.block_turned(at, size.extend(0.002), 0.0005, c(g), turn);
    let tall = (size.y * 0.24).min(size.x * 0.84 / crate::letters::width(words, 1.0));
    w.add(moved(cut(words, tall, 0.0006), turn, at + turn * v(0.0, size.y * 0.06, 0.0012)), c(i));
    w.add(moved(cut(small, tall * 0.48, 0.0006), turn, at + turn * v(0.0, -size.y * 0.24, 0.0012)), c(i));
    w.block_turned(at + turn * v(0.0, -size.y * 0.06, 0.001), v(size.x * 0.84, size.y * 0.012, 0.001), 0.0002, c(i), turn);
}

/// Everything along the +Z side, inside and out.
fn side(w: &mut Works, s: &CarSpec, k: &Kit) {
    let (l, f, z) = (s.length * 0.5 - 0.18, s.floor, s.width * 0.5);
    let (sill, belt, top, eave) = (f - 0.13, f + 0.80, f + 1.62, s.height - 0.62);
    let doors = door_centres(s);
    let d = s.door_width * 0.5;
    let wall = z - 0.13;
    let mut segs = Vec::new();
    let mut from = -l;
    for x in &doors {
        segs.push((from, x - d));
        from = x + d;
    }
    segs.push((from, l));

    let last = segs.len() - 1;
    for (i, &(a, b)) in segs.iter().enumerate() {
        let long = b - a;
        let ends = i == 0 || i == last;
        // windows keep clear of the pockets the doors slide into
        let clear = |left: bool| if (left && i == 0) || (!left && i == last) { 0.16 } else { d + 0.06 };
        let (x0, x1) = (a + clear(true), b - clear(false));
        let n = if ends { 1 } else { 2 };
        let each = (x1 - x0 - 0.10 * (n as f64 - 1.0)) / n as f64;
        let panes: Vec<(f64, f64)> = (0..n).map(|q| (x0 + (each + 0.10) * q as f64, x0 + (each + 0.10) * q as f64 + each)).collect();
        let hole = |grow: f64| -> Vec<Vec<DVec2>> { panes.iter().map(|p| round_rect(p2(p.0 - grow, belt + 0.075 - grow), p2(p.1 + grow, top - 0.05 + grow), 0.055 + grow)).collect() };
        w.add(flutes(z, sill, belt, a, b), k.steel);
        w.add(moved(pierced(&[p2(a, belt), p2(b, belt), p2(b, top), p2(a, top)], &hole(0.0), z - 0.020, z - 0.004), DMat3::IDENTITY, DVec3::ZERO), k.steel);
        w.add(flutes(z, top, eave + 0.01, a, b), k.steel);
        let inside = pierced(&[p2(a, f), p2(b, f), p2(b, f + 1.67), p2(a, f + 1.67)], &hole(-0.012), wall, z - 0.076);
        w.add(inside, k.wall);
        for (q, p) in panes.iter().enumerate() {
            let (lo, hi) = (p2(p.0, belt + 0.075), p2(p.1, top - 0.05));
            w.add(pierced(&round_rect(lo - 0.012, hi + 0.012, 0.067), &[round_rect(lo + 0.014, hi - 0.014, 0.043)], z - 0.030, z + 0.002), k.rubber);
            w.block(v(lo.x, lo.y, z - 0.026), v(hi.x, hi.y, z - 0.020), 0.001, k.glass);
            // bright frame inside, and the top sash that drops
            let m = pierced(&round_rect(lo - 0.022, hi + 0.022, 0.075), &[round_rect(lo + 0.014, hi - 0.014, 0.043)], wall - 0.006, wall + 0.004);
            w.add(m, k.bright);
            let y = lo.y + (hi.y - lo.y) * 0.66;
            w.block(v(lo.x + 0.01, y - 0.014, z - 0.060), v(hi.x - 0.01, y + 0.014, z - 0.024), 0.004, k.bright);
            for x in [lo.x + 0.16, hi.x - 0.16] {
                w.block(v(x - 0.03, hi.y - 0.055, z - 0.075), v(x + 0.03, hi.y - 0.035, z - 0.052), 0.003, k.bright);
            }
            // route and destination in the top of one window of the middle bays
            if !ends && q == 0 {
                let (c, y0) = ((lo.x + hi.x) * 0.5, y + 0.012);
                w.block(v(lo.x + 0.012, y0, z - 0.074), v(hi.x - 0.012, hi.y - 0.01, z - 0.036), 0.003, k.black);
                let lit = coat(F::Print, 0.93, 0.92, 0.86);
                let words = format!("{}  {}", s.route, s.to);
                let tall = (0.085f64).min(each * 0.80 / crate::letters::width(&words, 1.0));
                w.add(moved(cut(&words, tall, 0.001), DMat3::IDENTITY, v(c, (y0 + hi.y) * 0.5 - tall * 0.5, z - 0.036)), lit);
                w.add(moved(cut(&words, tall, 0.001), DMat3::from_rotation_y(PI), v(c, (y0 + hi.y) * 0.5 - tall * 0.5, z - 0.0745)), lit);
            }
        }
        // cards over the windows, on the sloping cove
        let slope = DMat3::from_rotation_y(PI) * DMat3::from_rotation_x((0.225f64).atan2(0.285));
        let count = ((long - 0.1) / 0.74).floor().max(1.0) as usize;
        for q in 0..count {
            let x = (a + b) * 0.5 + (q as f64 - (count as f64 - 1.0) * 0.5) * 0.74;
            let at = v(x, f + 1.842, 1.2725) + slope * v(0.0, 0.0, 0.004);
            card(w, at, slope, p2(0.711, 0.279), (luck(i as u32 * 31 + q as u32, s.number) * 6999.0) as u32);
        }
        for y in [0.0, 1.0] {
            let c = p2(1.385, f + 1.70).lerp(p2(1.16, f + 1.985), y);
            w.block(v(a, c.y - 0.006, c.x - 0.016), v(b, c.y + 0.006, c.x - 0.001), 0.002, k.bright);
        }

        // at the +X end this side has the driver's cab instead of a bench
        if i == last {
            cab(w, s, k, a + 0.36);
            continue;
        }
        let (b0, b1) = (if i == 0 { a + 0.06 } else { a + 0.08 }, b - 0.08);
        let people = bench_seats(b1 - b0);
        if people == 0 {
            continue;
        }
        w.add(bench(people, b0, b1, wall - 0.001, f), k.seat);
        // the moulding's ends, cut to its own section
        let end: Vec<DVec2> = [(0.462, 0.372), (0.470, 0.41), (0.462, 0.440), (0.43, 0.452), (0.30, 0.444), (0.20, 0.450), (0.135, 0.490), (0.100, 0.58), (0.074, 0.72), (0.050, 0.845), (0.030, 0.872), (0.0, 0.874), (0.0, 0.372)].map(|q| p2(q.0, f + q.1)).to_vec();
        for (x, s) in [(b0, -1.0), (b1, 1.0)] {
            // section drawn from the wall towards the aisle
            w.add(moved(pierced(&end, &[], -0.005, 0.005), DMat3::from_cols(DVec3::NEG_Z, DVec3::Y, DVec3::X), v(x + s * 0.004, 0.0, wall)), k.seat);
        }
        // the heater's steel box under the seat, down to the floor, with punched grilles
        let (front, b2, b3) = (wall - 0.395, b0 + 0.012, b1 - 0.012);
        w.block(v(b2, f, front), v(b3, f + 0.375, wall), 0.005, coat(F::Stainless, 0.50, 0.50, 0.48));
        w.block(v(b2 - 0.002, f, front - 0.006), v(b3 + 0.002, f + 0.030, front + 0.004), 0.002, k.bright);
        let grille = {
            let holes: Vec<Vec<DVec2>> = (0..22 * 8).map(|q| { let (i, j) = (q % 22, q / 22); let c = p2(-0.158 + 0.015 * f64::from(i) + 0.0075 * f64::from(j % 2) - 0.004, -0.053 + 0.015 * f64::from(j)); (0..6).map(|e| { let a = f64::from(e) / 6.0 * 2.0 * PI; c + p2(a.cos(), a.sin()) * 0.0048 }).collect() }).collect();
            w.shape(pierced(&[p2(-0.18, -0.07), p2(0.18, -0.07), p2(0.18, 0.07), p2(-0.18, 0.07)], &holes, -0.0025, 0.0), F::Stainless)
        };
        let many = ((b3 - b2) / 0.62).floor().max(1.0);
        for q in 0..many as usize {
            let x = b2 + (b3 - b2) * (q as f64 + 0.5) / many;
            w.block(v(x - 0.176, f + 0.134, front - 0.0012), v(x + 0.176, f + 0.266, front + 0.002), 0.0004, k.black);
            w.put(grille, coat(F::Stainless, 0.42, 0.42, 0.40), v(x, f + 0.20, front - 0.0015), DMat3::from_rotation_y(PI));
        }
        // a low bent arm at each end that meets a door
        for (x, on) in [(b0, i > 0), (b1, true)] {
            if on {
                let p = |y: f64, out: f64| v(x, f + y, wall - out);
                w.add(tube(&bent(&[p(0.845, 0.0), p(0.845, 0.21), p(0.585, 0.490), p(0.395, 0.490)], 0.075), 0.0145, 16), k.bright);
                w.block(v(x - 0.022, f + 0.375, wall - 0.512), v(x + 0.022, f + 0.40, wall - 0.44), 0.004, k.bright);
                w.block(v(x - 0.032, f + 0.813, wall - 0.006), v(x + 0.032, f + 0.877, wall + 0.002), 0.003, k.bright);
            }
        }
        // the rail over the seats, turned back to the wall at both ends, hung from bent arms
        let (y, rz) = (f + 1.80, wall - 0.44);
        w.add(tube(&bent(&[v(b0 + 0.02, y, wall), v(b0 + 0.02, y, rz), v(b1 - 0.02, y, rz), v(b1 - 0.02, y, wall)], 0.085), 0.0155, 16), k.bright);
        for x in [b0 + 0.02, b1 - 0.02] {
            w.block(v(x - 0.034, y - 0.034, wall - 0.006), v(x + 0.034, y + 0.034, wall + 0.002), 0.003, k.bright);
        }
        let many = ((b1 - b0) / 0.80).round().max(1.0);
        let foot = w.shape(lathe(&[p2(0.040, 0.0), p2(0.040, -0.008), p2(0.020, -0.020)], DVec3::ZERO, 18), F::Polished);
        for q in 0..many as usize {
            let x = b0 + (b1 - b0) * (q as f64 + 0.5) / many;
            w.add(tube(&bent(&[v(x, y, rz), v(x, y + 0.055, rz - 0.095), v(x, f + 2.09, rz - 0.095)], 0.045), 0.0125, 12), k.bright);
            w.stand(foot, k.bright, v(x, f + 2.088, rz - 0.095), 0.0);
        }
        // posters where the doors slide into the wall
        let back = DMat3::from_rotation_y(PI);
        for (x, on) in [(a + d * 0.5 + 0.045, i > 0), (b - d * 0.5 - 0.045, true)] {
            if on {
                card(w, v(x, f + 1.255, wall - 0.004), back, p2(0.40, 0.56), (luck(i as u32 * 57 + u32::from(x > 0.0), s.number) * 6999.0) as u32);
                w.add(moved(frame(0.40, 0.56, 0.016, 0.008), back, v(x, f + 1.255, wall - 0.001)), k.bright);
            }
        }
        // the train's signs on a steel plate, over the inside of one window
        if i == 1 {
            let (p, h) = (panes[1], 0.70);
            let c = v((p.0 + p.1) * 0.5, f + 1.255, wall - 0.012);
            w.block_turned(c, v(p.1 - p.0 + 0.10, h + 0.06, 0.010), 0.004, k.bright, back);
            for (row, words) in [s.to.clone(), "LOCAL".into(), format!("{}  CITY LINE", s.route)].iter().enumerate() {
                let y = 0.225 - 0.225 * row as f64;
                let wide = p.1 - p.0 - 0.16;
                w.add(moved(pierced(&round_rect(p2(-wide * 0.5, -0.068), p2(wide * 0.5, 0.068), 0.055), &[], 0.0045, 0.0062), back, c + v(0.03, y, 0.0)), k.black);
                let tall = 0.075f64.min(wide * 0.86 / crate::letters::width(words, 1.0));
                w.add(moved(cut(words, tall, 0.0006), back, c + v(0.03, y - tall * 0.5, -0.0066)), coat(F::Print, 0.90, 0.88, 0.80));
                w.add(moved(moved(lathe(&[p2(0.0, 0.010), p2(0.016, 0.009), p2(0.019, 0.0)], DVec3::ZERO, 20), DMat3::from_rotation_x(FRAC_PI_2), v(wide * 0.5 + 0.045, 0.0, 0.005)), back, c + v(0.03, y - 0.05, 0.0)), k.bright);
            }
        }
    }

    // lamps in a bright trough, end to end
    let bays = (l * 2.0 / 1.24).floor();
    for i in 0..bays as usize {
        let x = -l + 0.1 + (i as f64 + 0.5) * (2.0 * l - 0.2) / bays;
        let (c, u) = (v(x, f + 2.060, 0.80), v(0.59, 0.0, 0.0));
        let n = v(0.0, 0.0, 0.105);
        if s.lit {
            w.lamp(c, u, n, Vec3::new(7.4, 7.6, 6.9));
        } else {
            w.block(c - u - n, c + u + n + v(0.0, 0.004, 0.0), 0.001, coat(F::Moulded, 0.8, 0.8, 0.78));
        }
        w.block(v(x + 0.592, f + 2.045, 0.68), v(x + 0.612, f + 2.075, 0.92), 0.003, k.bright);
    }
    for q in [0.675, 0.925] {
        w.block(v(-l + 0.06, f + 2.040, q - 0.018), v(l - 0.06, f + 2.085, q + 0.018), 0.006, k.bright);
    }

    // doors
    for (i, x) in doors.iter().enumerate() {
        for h in [-1.0, 1.0] {
            let q = x + h * (d + 0.012);
            w.block(v(q - 0.014, f, wall - 0.012), v(q + 0.014, f + 1.95, z - 0.004), 0.006, k.steel);
        }
        w.block(v(x - d - 0.02, f + 1.935, wall - 0.012), v(x + d + 0.02, f + 1.985, z), 0.006, k.steel);
        w.add(flutes(z, f + 1.915, eave + 0.01, x - d, x + d), k.steel);
        // machine box over the door, with its notice
        w.block(v(x - d - 0.03, f + 1.70, wall - 0.02), v(x + d + 0.03, f + 1.94, wall + 0.03), 0.008, k.wall);
        let slope = DMat3::from_rotation_y(PI);
        plate(w, &format!("{}", i * 2 + 1), 0.026, v(x + d - 0.05, f + 1.82, wall - 0.021), slope);
        // worn sill
        w.block(v(x - d, f - 0.004, wall - 0.03), v(x + d, f + 0.004, z + 0.03), 0.002, k.bright);
        for r in 0..6 {
            let q = wall - 0.015 + f64::from(r) * 0.028;
            w.block(v(x - d, f + 0.003, q), v(x + d, f + 0.007, q + 0.008), 0.001, k.bright);
        }
        w.block(v(x - d, sill, z - 0.02), v(x + d, f - 0.006, z - 0.004), 0.003, k.steel);
        // rain strip over the doorway outside
        w.add(moved(bead(0.012, x - d - 0.1, x + d + 0.1), DMat3::IDENTITY, v(0.0, f + 2.02, z)), k.steel);
        if i == 1 {
            let n = s.number.to_string();
            w.block(v(x + d + 0.10, f + 0.22, z - 0.002), v(x + d + 0.46, f + 0.36, z + 0.004), 0.002, k.paint);
            w.add(moved(cut(&n, 0.085, 0.002), DMat3::IDENTITY, v(x + d + 0.28, f + 0.248, z + 0.004)), coat(F::Enamel, 0.9, 0.9, 0.88));
        }
    }
    w.block(v(-l, sill - 0.10, z - 0.05), v(l, sill, z - 0.012), 0.004, k.under);
}

/// Driver's cab wall from the side wall to the end door, its door shut.
fn cab(w: &mut Works, s: &CarSpec, k: &Kit, x: f64) {
    let (l, f, wall) = (s.length * 0.5 - 0.18, s.floor, s.width * 0.5 - 0.13);
    let (z0, top) = (0.44, f + 2.08);
    w.block(v(x, f, z0), v(x + 0.035, top, wall), 0.004, k.wall);
    w.block(v(x, f, z0 - 0.02), v(l - 0.05, top, z0 + 0.015), 0.004, k.wall);
    // the door is on the aisle
    let turn = DMat3::from_rotation_y(PI);
    let c = v((x + l) * 0.5 + 0.02, 0.0, z0 - 0.02);
    w.add(moved(pierced(&[p2(-0.36, f + 0.03), p2(0.36, f + 0.03), p2(0.36, f + 1.88), p2(-0.36, f + 1.88)], &[round_rect(p2(-0.17, f + 1.18), p2(0.17, f + 1.66), 0.04)], 0.0, 0.022), turn, c), k.paint);
    w.add(moved(moved(frame(0.34, 0.48, 0.02, 0.006), DMat3::IDENTITY, v(0.0, f + 1.42, 0.022)), turn, c), k.bright);
    w.block(c + v(-0.17, f + 1.18, -0.012), c + v(0.17, f + 1.66, -0.008), 0.001, k.glass);
    w.add(tube(&[c + v(0.30, f + 0.95, -0.022), c + v(0.30, f + 0.95, -0.06), c + v(0.19, f + 0.95, -0.06)], 0.009, 10), k.bright);
    map(w, v(x - 0.004, f + 1.36, (z0 + wall) * 0.5 + 0.01), DMat3::from_rotation_y(-FRAC_PI_2), p2(0.74, 0.88));
}

/// A line map of a town that does not exist, under glass.
fn map(w: &mut Works, at: DVec3, turn: DMat3, size: DVec2) {
    w.block_turned(at, size.extend(0.004), 0.0005, coat(F::Print, 0.86, 0.85, 0.78), turn);
    w.add(moved(frame(size.x, size.y, 0.022, 0.012), turn, at), coat(F::Polished, 0.7, 0.7, 0.69));
    let water = coat(F::Print, 0.42, 0.60, 0.70);
    for (x, wide) in [(-0.40, 0.14), (0.14, 0.09)] {
        w.block_turned(at + turn * v(size.x * x, -size.y * 0.04, 0.0025), v(size.x * wide, size.y * 0.90, 0.001), 0.0003, water, turn);
    }
    let lines: [([f32; 3], &[(f64, f64)]); 6] = [
        ([0.02, 0.18, 0.50], &[(-0.22, 0.38), (-0.22, 0.05), (-0.08, -0.09), (0.30, -0.09), (0.42, -0.21)]),
        ([0.75, 0.22, 0.02], &[(-0.12, 0.38), (-0.12, -0.05), (0.02, -0.19), (0.02, -0.38)]),
        ([0.62, 0.03, 0.04], &[(-0.28, 0.34), (-0.28, -0.12), (-0.14, -0.26), (0.24, -0.26), (0.36, -0.38)]),
        ([0.02, 0.33, 0.14], &[(-0.03, 0.38), (-0.03, 0.20), (0.10, 0.07), (0.42, 0.07)]),
        ([0.80, 0.60, 0.03], &[(-0.32, 0.12), (0.18, 0.12), (0.34, 0.28), (0.42, 0.28)]),
        ([0.30, 0.10, 0.36], &[(-0.17, 0.26), (0.28, 0.26), (0.28, 0.02), (0.40, -0.10)]),
    ];
    for (c, l) in lines {
        let ink = coat(F::Print, c[0], c[1], c[2]);
        for (i, q) in l.windows(2).enumerate() {
            let p = |q: (f64, f64)| p2(q.0 * size.x, q.1 * size.y);
            let (a, b) = (p(q[0]), p(q[1]));
            let along = (b - a).normalize();
            let t = turn * DMat3::from_rotation_z(along.y.atan2(along.x));
            w.block_turned(at + turn * ((a + b) * 0.5).extend(0.0032), v(a.distance(b) + 0.007, 0.0085, 0.0008), 0.0003, ink, t);
            let stops = (a.distance(b) / 0.045).round().max(1.0) as usize;
            for k in 0..stops {
                let o = a.lerp(b, (k as f64 + 0.5) / stops as f64) + along.perp() * (if i % 2 == 0 { 0.017 } else { -0.017 });
                w.block_turned(at + turn * o.extend(0.0032), v(0.021, 0.0022, 0.0006), 0.0002, coat(F::Print, 0.03, 0.03, 0.03), turn);
            }
            for e in [a, b] {
                w.block_turned(at + turn * e.extend(0.0040), v(0.0085, 0.0085, 0.0006), 0.0002, coat(F::Print, 0.95, 0.95, 0.93), t);
            }
        }
    }
    let ink = coat(F::Print, 0.03, 0.03, 0.03);
    w.block_turned(at + turn * v(0.0, size.y * 0.455, 0.0028), v(size.x * 0.98, size.y * 0.075, 0.001), 0.0003, ink, turn);
    w.add(moved(cut("SUBWAY LINES", size.y * 0.038, 0.0005), turn, at + turn * v(0.0, size.y * 0.436, 0.0036)), coat(F::Print, 0.93, 0.92, 0.88));
}

/// The end at +X.
fn end(w: &mut Works, s: &CarSpec, k: &Kit) {
    let (l, f) = (s.length * 0.5 - 0.18, s.floor);
    let half = section(s);
    // looking at the end from outside, x runs to the right = towards -Z
    let turn = DMat3::from_rotation_y(FRAC_PI_2);
    let face = |w: &mut Works, m: PieceMesh, out: f64, c: Coat| w.add(moved(m, turn, v(l + out, 0.0, 0.0)), c);
    let low = f - 0.13;
    let mut rim = vec![p2(-s.width * 0.5 + 0.004, low), p2(s.width * 0.5 - 0.004, low)];
    rim.extend(half.iter().chain(half.iter().rev().skip(1)).enumerate().map(|(i, p)| p2(if i < half.len() { p.x } else { -p.x }, p.y - 0.002)));
    let (dw, dh) = (0.36, 1.93);
    let door = round_rect(p2(-dw, f), p2(dw, f + dh), 0.05);
    let (w0, w1) = (p2(0.58, f + 0.90), p2(1.22, f + 1.60));
    let flip = |a: DVec2, b: DVec2| (p2(-b.x, a.y), p2(-a.x, b.y));
    let other = flip(w0, w1);
    // the driver looks out on one side; the other is closed sheet
    let window = round_rect(other.0, other.1, 0.05);
    face(w, pierced(&rim, &[door.clone(), window.clone()], -0.03, 0.0), 0.0, k.steel);
    face(w, pierced(&rim.iter().map(|p| p2(p.x * 0.90, p.y.clamp(f, f + 2.1))).collect::<Vec<_>>(), &[door, window], -0.055, -0.035), 0.0, k.wall);
    let eye = (p2(-0.20, f + 0.98), p2(0.20, f + 1.68));
    face(w, pierced(&round_rect(p2(-dw + 0.005, f + 0.01), p2(dw - 0.005, f + dh - 0.005), 0.045), &[round_rect(eye.0, eye.1, 0.05)], -0.05, -0.015), 0.0, k.paint);
    for (a, b, back) in [(eye.0, eye.1, -0.013), (other.0, other.1, 0.0)] {
        face(w, pierced(&round_rect(a - 0.022, b + 0.022, 0.07), &[round_rect(a + 0.010, b - 0.010, 0.045)], back - 0.012, back + 0.010), 0.0, k.rubber);
        let mid = (a + b) * 0.5;
        face(w, moved(soft_box(((a - b) * 0.5).extend(-0.003), ((b - a) * 0.5).extend(0.003), 0.001), DMat3::IDENTITY, mid.extend(back - 0.004)), 0.0, k.glass);
    }
    // flutes on the end sheets below the windows
    for side in [-1.0, 1.0] {
        for i in 0..23 {
            let y = f + 0.05 + f64::from(i) * 0.036;
            // leaving room for the lamp
            let from = if (y - f - 0.31).abs() < 0.15 { 0.76 } else { 0.42 };
            let (a, b): (f64, f64) = (side * from, side * 1.46);
            face(w, moved(bead(0.009, a.min(b), a.max(b)), DMat3::IDENTITY, v(0.0, y, 0.0)), 0.0, k.steel);
        }
    }
    // raised panels above: the route over the door, a blank one beside it
    let hood = s.floor + dh + 0.05;
    for (a, b) in [(p2(-0.46, hood), p2(0.46, hood + 0.34)), (p2(0.50, hood), p2(0.98, hood + 0.20)), (p2(-0.98, hood), p2(-0.50, hood + 0.20))] {
        face(w, pierced(&round_rect(a, b, 0.055), &[round_rect(a + 0.022, b - 0.022, 0.040)], -0.002, 0.012), 0.0, k.steel);
    }
    face(w, pierced(&round_rect(p2(-0.17, hood + 0.055), p2(0.17, hood + 0.285), 0.05), &[], -0.002, 0.010), 0.0, k.black);
    let tall = (0.17f64).min(0.26 / crate::letters::width(&s.route, 1.0));
    face(w, moved(cut(&s.route, tall, 0.001), DMat3::IDENTITY, v(0.0, hood + 0.17 - tall * 0.5, 0.010)), 0.0, if s.lit { coat(F::Lamp, 2.0, 2.3, 1.5) } else { coat(F::Print, 0.9, 0.9, 0.85) });
    // a painted roundel on the closed side
    let disc = |m: PieceMesh, out: f64| moved(m, DMat3::from_rotation_x(FRAC_PI_2), v(0.90, f + 1.30, out));
    face(w, disc(lathe(&[p2(0.215, 0.0), p2(0.213, 0.003), p2(0.0, 0.003)], DVec3::ZERO, 48), 0.0), 0.0, coat(F::Enamel, 0.16, 0.035, 0.045));
    face(w, disc(lathe(&[p2(0.172, 0.0), p2(0.171, 0.003), p2(0.0, 0.003)], DVec3::ZERO, 48), 0.003), 0.0, coat(F::Enamel, 0.62, 0.62, 0.58));
    face(w, moved(cut(&format!("{:02}", s.number % 100), 0.15, 0.001), DMat3::IDENTITY, v(0.90, f + 1.225, 0.006)), 0.0, coat(F::Enamel, 0.16, 0.035, 0.045));
    for z in [-1.0, 1.0] {
        // one headlamp a side, low down in a deep ring
        let round = |m: PieceMesh, at: DVec3| moved(m, DMat3::from_rotation_x(FRAC_PI_2), at);
        let at = v(z * 0.59, f + 0.31, 0.0);
        face(w, round(lathe(&[p2(0.112, 0.0), p2(0.110, 0.045), p2(0.092, 0.060), p2(0.084, 0.030)], DVec3::ZERO, 32), at), 0.0, k.bright);
        let bulb = if s.lit { coat(F::Lamp, 15.0, 13.5, 10.0) } else { coat(F::Moulded, 0.75, 0.75, 0.72) };
        face(w, round(lathe(&[p2(0.085, 0.026), p2(0.055, 0.040), p2(0.0, 0.046)], DVec3::ZERO, 28), at), 0.0, bulb);
        let red = if s.lit { coat(F::Lamp, 2.2, 0.05, 0.03) } else { coat(F::Enamel, 0.35, 0.01, 0.01) };
        face(w, round(lathe(&[p2(0.040, 0.0), p2(0.036, 0.02), p2(0.0, 0.028)], DVec3::ZERO, 20), v(z * 0.56, f + 1.83, 0.0)), 0.0, red);
        // folding gate that closes the gap to the next car: two arms, a hooked post, braces
        let (hinge, post) = (z * 0.84, z * 1.26);
        for y in [f + 0.30, f + 0.98] {
            face(w, tube(&[v(hinge, y, 0.03), v(hinge + z * 0.10, y, 0.13), v(post, y + 0.02, 0.13)], 0.016, 10), 0.0, k.under);
            face(w, soft_box(v(hinge - 0.035, y - 0.05, 0.0), v(hinge + 0.035, y + 0.05, 0.045), 0.008), 0.0, k.under);
        }
        face(w, tube(&[v(post, f + 0.22, 0.13), v(post, f + 1.10, 0.13), v(post - z * 0.03, f + 1.16, 0.13), v(post - z * 0.08, f + 1.15, 0.13)], 0.020, 10), 0.0, k.under);
        face(w, tube(&[v(post, f + 0.94, 0.13), v(post - z * 0.20, f + 0.99, 0.13)], 0.011, 8), 0.0, k.under);
        // upright handhold at the corner
        let rail = [v(z * 1.16, f + 1.26, 0.0), v(z * 1.16, f + 1.26, 0.05), v(z * 1.16, f + 1.80, 0.05), v(z * 1.16, f + 1.80, 0.0)];
        face(w, tube(&rail, 0.012, 10), 0.0, k.bright);
        // rails to climb by
        let rail = [v(z * 0.45, f + 0.45, 0.0), v(z * 0.45, f + 0.45, 0.06), v(z * 0.45, f + 1.62, 0.06), v(z * 0.45, f + 1.62, 0.0)];
        face(w, tube(&rail, 0.012, 10), 0.0, k.bright);
    }
    // chains across the door
    for y in [f + 0.62, f + 1.02] {
        let sag: Vec<DVec3> = (0..=20).map(|q| {
            let t = f64::from(q) / 10.0 - 1.0;
            v(t * 0.44, y - 0.16 * (1.0 - t * t), 0.03)
        }).collect();
        face(w, tube(&sag, 0.007, 6), 0.0, k.under);
    }
    face(w, moved(cut(&s.number.to_string(), 0.10, 0.003), DMat3::IDENTITY, v(0.0, f + 1.775, -0.015)), 0.0, coat(F::Enamel, 0.9, 0.9, 0.88));
    // step plate, buffer ribs and coupler
    for i in 0..4 {
        let y = f - 0.03 - f64::from(i) * 0.045;
        w.block(v(l - 0.04, y - 0.030, -1.05), v(l + 0.11, y, 1.05), 0.006, k.under);
    }
    w.block(v(l - 1.0, f - 0.42, -0.09), v(l + 0.10, f - 0.28, 0.09), 0.02, k.under);
    w.block(v(l + 0.02, f - 0.50, -0.17), v(l + 0.18, f - 0.20, 0.17), 0.03, k.under);
    w.block(v(l + 0.06, f - 0.62, -0.13), v(l + 0.175, f - 0.50, 0.13), 0.01, k.under);
    for z in [-0.42, 0.42] {
        w.add(tube(&[v(l - 0.02, f - 0.24, z), v(l + 0.10, f - 0.30, z), v(l + 0.09, f - 0.52, z * 0.9), v(l + 0.13, f - 0.55, z * 0.6)], 0.018, 10), k.rubber);
    }
}

/// Trucks, boxes, tanks and pipes under the floor.
fn under(w: &mut Works, s: &CarSpec, k: &Kit) {
    let f = s.floor - 0.16;
    for (x, long, z0, z1, deep) in [(0.4, 1.5, 0.55, 1.36, 0.52), (2.1, 0.9, 0.62, 1.34, 0.46), (3.2, 0.7, 0.55, 1.38, 0.40), (-1.4, 1.2, 0.60, 1.36, 0.55), (-3.0, 1.2, 0.72, 1.34, 0.36)] {
        w.block(v(x, f - deep, z0), v(x + long, f, z1), 0.02, k.under);
        for q in [0.12, 0.88] {
            w.block(v(x + long * q - 0.02, f - deep * 0.72, z1 - 0.002), v(x + long * q + 0.02, f - deep * 0.55, z1 + 0.018), 0.005, k.under);
        }
        w.add(moved(frame(long * 0.80, deep * 0.66, 0.02, 0.008), DMat3::IDENTITY, v(x + long * 0.5, f - deep * 0.5, z1)), k.under);
    }
    let tank = lathe(&[p2(0.0, -0.62), p2(0.13, -0.58), p2(0.18, -0.50), p2(0.18, 0.50), p2(0.13, 0.58), p2(0.0, 0.62)], DVec3::ZERO, 24);
    w.add(moved(tank, DMat3::from_rotation_z(FRAC_PI_2), v(-0.9, f - 0.24, 0.28)), k.under);
    for (z, y) in [(0.46, 0.06), (0.51, 0.10), (0.42, 0.13)] {
        w.add(tube(&[v(-4.6, f - y, z), v(4.6, f - y, z)], 0.017, 8), k.under);
    }
}
