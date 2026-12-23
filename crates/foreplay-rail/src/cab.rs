// SPDX-License-Identifier: MPL-2.0
//! The driver's house and everything on the back of the boiler.

use crate::engine::{BOILER_Y, BROWN, LENGTH, LINE, PLATE, at, block, o, stripe};
use crate::look::{Finish, Kind, finish, of};
use crate::model::*;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use foreplay_crumple::shape::{Mesh, ease};
use std::f32::consts::{PI, TAU};

/// Footplate boards.
pub const FLOOR: f32 = 1.46;
/// Back of the boiler.
const BACK: f32 = 9.24;
const SIDE: f32 = 1.42;
const LINING: Finish = finish(Kind::Wood, 0.215, 0.088, 0.034);
const CREAM: Finish = finish(Kind::Enamel, 0.62, 0.54, 0.38);

/// Height of the roof across the engine.
fn roof(x: f32) -> f32 {
    3.58 + 0.42 * (1.0 - (x / 1.56).powi(2)).max(0.0).sqrt().powf(1.25)
}

/// Sheets, windows, roof, floor, steps' handrails.
pub fn house(m: &mut Model) {
    // side sheet: low behind, swept up to the window pillar in front
    let side = filleted(&[
        o(10.45, 1.30), o(8.96, 1.30), o(8.96, 3.56), o(9.86, 3.60), o(9.72, 3.40), o(9.60, 3.10), o(9.58, 2.72), o(9.70, 2.46), o(9.95, 2.36), o(10.45, 2.36),
    ], 0.07).iter().rev().copied().collect::<Vec<_>>();
    m.pair("cab side", plate_x(&side, &[], SIDE - 0.008, SIDE, 0.001), BROWN);
    let lines = filleted(&[o(10.40, 1.36), o(9.02, 1.36), o(9.02, 2.30), o(10.40, 2.30)], 0.04).iter().rev().copied().collect::<Vec<_>>();
    // boarded inside with teak
    m.pair("cab lining", plate_x(&side, &[], SIDE - 0.021, SIDE - 0.011, 0.001), LINING);
    m.pair("cab line", stripe(&lines, SIDE + 0.0006, 0.013, true), LINE);
    let lines = filleted(&[o(9.02, 2.40), o(9.02, 3.50), o(9.68, 3.52), o(9.55, 3.18), o(9.52, 2.70), o(9.60, 2.42)], 0.04).iter().rev().copied().collect::<Vec<_>>();
    m.pair("cab line", stripe(&lines, SIDE + 0.0006, 0.013, true), LINE);
    // rolled edge along the opening
    let edge: Vec<Vec3> = filleted(&[o(9.86, 3.60), o(9.72, 3.40), o(9.60, 3.10), o(9.58, 2.72), o(9.70, 2.46), o(9.95, 2.36), o(10.44, 2.365), o(10.45, 2.30), o(10.45, 1.32)], 0.06)[5..49].iter().map(|q| v(SIDE - 0.004, q.y, q.x)).collect();
    m.pair("cab bead", Mesh::sweep(&edge, &oval(Vec2::ZERO, 0.013, 0.013, 10), true, false, |_| Vec3::X, |_| 1.0), of::BRASS);
    let mut dots: Vec<Vec3> = along(at(SIDE, 1.325, 9.0), at(SIDE, 1.325, 10.42), 0.09).collect();
    dots.extend(along(at(SIDE, 1.40, 8.985), at(SIDE, 3.5, 8.985), 0.09));
    m.many("rivet", rivet(0.011), BROWN, dots.iter().flat_map(|p| [onto(*p, Vec3::X), onto(v(-p.x, p.y, p.z), Vec3::NEG_X)]));
    // front sheet round the boiler, with two round windows
    let mut f: Vec<Vec2> = vec![Vec2::new(-SIDE, PLATE), Vec2::new(-0.78, PLATE), Vec2::new(-0.78, 2.9)];
    f.extend((0..=16).map(|i| { let t = PI - PI * i as f32 / 16.0; let (s, c) = t.sin_cos(); Vec2::new(0.78 * c.signum() * c.abs().powf(0.6), 2.9 + 0.40 * s.powf(0.6)) }).skip(1).take(15));
    f.extend([Vec2::new(0.78, 2.9), Vec2::new(0.78, PLATE), Vec2::new(SIDE, PLATE)]);
    f.extend((0..=24).map(|i| { let x = SIDE - 2.0 * SIDE * i as f32 / 24.0; Vec2::new(x, roof(x) - 0.01) }));
    let eye = 0.185;
    let (wx, wy) = (1.10, 3.06);
    m.put("cab front", plate(&f, &[oval(Vec2::new(wx, wy), eye, eye, 40), oval(Vec2::new(-wx, wy), eye, eye, 40)], 0.008, 0.0).moved(at(0.0, 0.0, 8.96)), BROWN);
    m.put("cab front lining", plate(&f, &[oval(Vec2::new(wx, wy), eye + 0.004, eye + 0.004, 40), oval(Vec2::new(-wx, wy), eye + 0.004, eye + 0.004, 40)], 0.008, 0.0).moved(at(0.0, 0.0, 8.971)), LINING);
    for s in [-1.0f32, 1.0] {
        let c = at(s * wx, wy, 8.96);
        m.put("window ring", turned(c + v(0.0, 0.0, -0.022), Vec3::Z, &[[0.0, eye - 0.022], [0.0, eye + 0.020], [0.030, eye + 0.024], [0.040, eye + 0.030], [0.052, eye + 0.018], [0.056, eye - 0.010], [0.052, eye - 0.022], [0.0, eye - 0.022]], 48), of::BRASS);
        m.put("window glass", turned(c + v(0.0, 0.0, 0.004), Vec3::Z, &[[0.0, 0.0], [0.0, eye - 0.01], [0.005, eye - 0.01], [0.005, 0.0]], 48), of::GLASS);
        m.many("window screw", rivet(0.007), of::BRASS, (0..8).map(|k| { let t = k as f32 / 8.0 * TAU; onto(c + v(0.206 * t.cos(), 0.206 * t.sin(), 0.022), Vec3::Z) }));
        m.put("window hinge", block([-0.02, 0.02], [0.0, 0.05], [0.0, 0.03], 0.006).moved(c + v(0.0, eye + 0.01, 0.036)), of::BRASS);
    }
    // roof: one curved sheet over ribs, gutter along the eaves, sliding vent
    let (r0, r1) = (8.72, 11.62);
    m.put("cab roof", Mesh::grid(40, 6, |a, b| { let x = -1.56 + 3.12 * a; at(x, roof(x), r0 + (r1 - r0) * b) }).flipped().thick(0.007), BROWN);
    // cream under the roof, which throws the light back down
    m.put("cab ceiling", Mesh::grid(40, 6, |a, b| { let x = -1.50 + 3.0 * a; at(x, roof(x) - 0.012, 8.99 + (r1 - 9.06) * b) }).flipped().thick(0.003), CREAM);
    // an oil lamp hung from it
    let l = at(0.0, roof(0.0) - 0.05, 9.95);
    m.put("cab lamp", turned(l, Vec3::NEG_Y, &[[0.0, 0.0], [0.0, 0.012], [0.05, 0.012], [0.07, 0.075], [0.085, 0.078], [0.085, 0.070], [0.075, 0.0]], 28), of::BRASS);
    m.put("cab lamp flame", turned_smooth(l - v(0.0, 0.15, 0.0), Vec3::Y, &[[0.0, 0.0], [0.014, 0.018], [0.036, 0.012], [0.062, 0.0]], 10, 14), finish(Kind::Glow, 40.0, 22.0, 9.0));
    m.put("cab lamp glass", turned(l - v(0.0, 0.185, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.03, 0.044], [0.06, 0.040], [0.105, 0.030]], 28).thick(0.0015), of::CRYSTAL);
    for u in [r0 + 0.02, 9.6, 10.5, r1 - 0.03] {
        let l: Vec<Vec3> = (0..=40).map(|i| { let x = -1.55 + 3.10 * i as f32 / 40.0; at(x, roof(x) - 0.026, u) }).collect();
        m.put("roof rib", Mesh::sweep(&l, &rect(Vec2::new(-0.018, -0.022), Vec2::new(0.018, 0.022), 0.0), true, false, |_| Vec3::Y, |_| 1.0), BROWN);
        m.many("rivet", rivet(0.010), BROWN, l.iter().skip(1).step_by(2).map(|p| onto(*p + v(0.0, 0.034, 0.0), v(p.x * 0.22, 1.0, 0.0))));
    }
    m.pair("roof gutter", block([1.545, 1.585], [3.565, 3.600], [r0, r1], 0.008), BROWN);
    m.put("roof vent", block([-0.34, 0.34], [3.985, 4.035], [9.70, 10.40], 0.012), BROWN);
    // pillars at the back, the rails one climbs by
    m.pair("cab pillar", rod(at(1.36, 1.10, 10.92), at(1.40, 3.60, 10.92), 0.021), of::STEEL);
    m.pair("cab grab", pipe(&[at(SIDE - 0.02, 1.40, 10.52), at(SIDE + 0.05, 1.42, 10.52), at(SIDE + 0.05, 2.30, 10.52), at(SIDE - 0.02, 2.33, 10.52)], 0.03, 0.016), of::STEEL);
    // floor of boards on a frame
    m.put("cab floor frame", block([-1.40, 1.40], [FLOOR - 0.10, FLOOR - 0.032], [8.97, LENGTH], 0.01), of::FRAME);
    for k in 0..15 {
        let x = -1.39 + k as f32 * 0.186;
        m.put("cab board", block([x, x + 0.180], [FLOOR - 0.032, FLOOR], [BACK - 0.06, LENGTH + 0.02], 0.004), Finish { tint: [0.16, 0.095, 0.05], ..of::BOARDS });
    }
    m.pair("cab floor side", block([0.60, SIDE - 0.01], [FLOOR - 0.03, FLOOR + 0.045], [8.965, BACK - 0.05], 0.004), of::FRAME);
    m.put("fall plate", block([-0.80, 0.80], [FLOOR + 0.002, FLOOR + 0.012], [LENGTH - 0.10, LENGTH + 0.55], 0.003), of::STEEL);
    // seats: a plain drop board each side
    m.pair("cab seat", block([1.02, SIDE - 0.02], [2.02, 2.055], [9.72, 10.12], 0.012), of::OAK);
    m.pair("seat bracket", plate_x(&[o(9.76, 1.72), o(9.90, 2.02), o(9.74, 2.02)], &[], 1.20, 1.21, 0.0), of::FRAME);
}

fn wheel(p: Vec3, dir: Vec3, r: f32, spokes: u32) -> Mesh {
    let q = Quat::from_rotation_arc(Vec3::Z, dir.normalize());
    let mut m = Mesh::sweep(&(0..28).map(|i| { let t = i as f32 / 28.0 * TAU; v(r * t.cos(), r * t.sin(), 0.0) }).collect::<Vec<_>>(), &oval(Vec2::ZERO, r * 0.12, r * 0.12, 8), true, true, |_| Vec3::Z, |_| 1.0);
    for k in 0..spokes {
        let t = k as f32 / spokes as f32 * TAU;
        m.add(&rod(Vec3::ZERO, v(r * t.cos(), r * t.sin(), 0.0) * 0.95, r * 0.085));
    }
    m.add(&turned(v(0.0, 0.0, -r * 0.6), Vec3::Z, &[[0.0, 0.0], [0.0, r * 0.16], [r * 0.4, r * 0.22], [r * 0.75, r * 0.22], [r * 0.85, 0.0]], 14));
    m.turned(q).moved(p)
}

/// Round gauge on a stalk: brass case, white face, black figures and a needle.
fn gauge(m: &mut Model, p: Vec3, r: f32, reading: f32) {
    let d = v(0.0, -0.06, -1.0).normalize();
    let lay = Affine3A::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, d), p);
    m.within(lay, |m| {
        m.put("gauge case", turned(v(0.0, 0.0, -0.045), Vec3::Z, &[[0.0, 0.0], [0.0, r * 0.92], [0.012, r], [0.040, r], [0.044, r * 1.10], [0.060, r * 1.10], [0.066, r * 1.0], [0.062, r * 0.90], [0.046, r * 0.88], [0.046, 0.0]], 44), of::BRASS);
        m.put("gauge face", turned(v(0.0, 0.0, 0.002), Vec3::Z, &[[0.0, 0.0], [0.0, r * 0.89], [0.001, r * 0.89], [0.001, 0.0]], 40), finish(Kind::Paper, 0.80, 0.77, 0.68));
        let mut marks = Mesh::default();
        for k in 0..=20 {
            let t = -2.3 + 4.6 * k as f32 / 20.0;
            let d = v(-t.sin(), t.cos(), 0.0);
            let l = if k % 5 == 0 { 0.62 } else { 0.72 };
            marks.add(&Mesh::tube(&[d * r * l + v(0.0, 0.0, 0.0035), d * r * 0.82 + v(0.0, 0.0, 0.0035)], if k % 5 == 0 { 0.0018 } else { 0.0009 }, 4));
        }
        let t = -2.3 + 4.6 * reading;
        let d = v(-t.sin(), t.cos(), 0.0);
        marks.add(&Mesh::sweep(&[d * -r * 0.18 + v(0.0, 0.0, 0.007), d * r * 0.70 + v(0.0, 0.0, 0.007)], &oval(Vec2::ZERO, 0.004, 0.001, 6), true, false, |_| Vec3::Z, |s| 1.0 - 0.8 * s));
        m.put("gauge marks", marks, of::BLACK);
        m.put("gauge glass", turned(v(0.0, 0.0, 0.010), Vec3::Z, &[[0.0, 0.0], [0.0, r * 0.9], [0.002, r * 0.9], [0.002, 0.0]], 40), of::GLASS);
    });
}

/// Back of the boiler with its fire door, water glasses, valves and pipes.
pub fn backhead(m: &mut Model) {
    let dark = finish(Kind::Enamel, 0.016, 0.014, 0.013);
    // rounded plate, flanged over
    let ring = |k: f32, u: f32| -> Vec<Vec3> {
        (0..72).map(|i| {
            let t = i as f32 / 72.0 * TAU;
            let (s, c) = t.sin_cos();
            let q = (s.abs().powf(3.4) + c.abs().powf(3.4)).powf(-1.0 / 3.4);
            let mut p = Vec2::new(s, c) * q * 0.755;
            if p.y < 0.0 {
                p.y *= 1.35;
                p.x -= p.x.signum() * 0.14 * ease(0.0, -0.95, p.y) * (p.x.abs() / 0.755);
            }
            p *= k;
            at(p.x, BOILER_Y + p.y, u)
        }).collect()
    };
    let rows: Vec<Vec<Vec3>> = [(1.0, 8.90), (1.0, 9.17), (0.985, 9.21), (0.955, 9.235), (0.91, BACK), (0.6, BACK), (0.3, BACK), (0.0, BACK)].map(|(k, u)| ring(k, u)).to_vec();
    m.put("backhead", Mesh::grid(7, 72, |a, b| rows[(a * 7.0).round() as usize][(b * 72.0).round() as usize % 72]), dark);
    // collar that closes the front sheet round the boiler, with a brass edge
    let (near, far) = (ring(0.99, 8.985), ring(1.20, 8.985));
    m.put("boiler collar", Mesh::grid(1, 72, |a, b| (if a < 0.5 { &near } else { &far })[(b * 72.0).round() as usize % 72]).thick(0.005), dark);
    m.put("boiler collar bead", Mesh::tube(&far, 0.009, 8), of::BRASS);
    let stays = (0..9).flat_map(|j| (0..7).map(move |i| (i, j))).filter(|(i, j)| !((2..5).contains(i) && (3..7).contains(j))).map(|(i, j)| onto(at(-0.56 + i as f32 * 0.187, 1.62 + j as f32 * 0.17, BACK), -Vec3::Z));
    m.many("rivet", rivet(0.013), dark, stays);
    // fire hole: glow, ring, two sliding doors half open on their rails
    let fy = 2.10;
    m.put("fire", turned(at(0.0, fy, BACK + 0.004), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.17], [0.002, 0.17], [0.002, 0.0]], 32), finish(Kind::Glow, 26.0, 9.5, 2.2));
    m.put("fire ring", turned(at(0.0, fy, BACK), -Vec3::Z, &[[0.0, 0.165], [0.0, 0.225], [0.03, 0.225], [0.036, 0.215], [0.036, 0.172], [0.0, 0.165]], 40), of::IRON);
    for s in [-1.0f32, 1.0] {
        let x = s * 0.205;
        let door = rect(Vec2::new(x - 0.125, fy - 0.215), Vec2::new(x + 0.125, fy + 0.215), 0.03);
        m.put("fire door", plate(&door, &[], 0.016, 0.004).moved(at(0.0, 0.0, BACK + 0.058)), of::IRON);
        m.put("fire door grip", pipe(&[at(x - s * 0.06, fy - 0.08, BACK + 0.058), at(x - s * 0.06, fy - 0.08, BACK + 0.105), at(x - s * 0.06, fy + 0.08, BACK + 0.105), at(x - s * 0.06, fy + 0.08, BACK + 0.058)], 0.02, 0.011), of::STEEL);
    }
    for y in [fy - 0.235, fy + 0.235] {
        m.put("fire door rail", rod(at(-0.42, y, BACK + 0.05), at(0.42, y, BACK + 0.05), 0.013), of::STEEL);
    }
    m.put("fire shelf", block([-0.36, 0.36], [fy - 0.345, fy - 0.32], [BACK - 0.01, BACK + 0.24], 0.008), of::IRON);
    // regulator: gland, quadrant and the long bright handle
    let ry = 2.86;
    m.put("regulator gland", turned(at(0.0, ry, BACK), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.10], [0.02, 0.10], [0.025, 0.055], [0.10, 0.05], [0.11, 0.030], [0.19, 0.030], [0.19, 0.0]], 32), of::BRASS);
    let mut lever = Mesh::sweep(&[at(0.36, ry - 0.27, BACK + 0.175), at(0.0, ry, BACK + 0.17), at(-0.30, ry + 0.22, BACK + 0.175)], &oval(Vec2::ZERO, 0.010, 0.024, 12), true, false, |_| Vec3::Z, |_| 1.0);
    lever.add(&turned(at(0.33, ry - 0.2475, BACK + 0.175), v(0.80, -0.60, 0.0), &[[0.0, 0.0], [0.0, 0.016], [0.03, 0.020], [0.11, 0.022], [0.14, 0.014], [0.15, 0.0]], 16));
    m.put("regulator", lever, of::STEEL);
    m.put("regulator quadrant", plate(&(0..=16).map(|i| Vec2::from_angle(-1.15 + 1.2 * i as f32 / 16.0) * 0.285).chain((0..=16).rev().map(|i| Vec2::from_angle(-1.15 + 1.2 * i as f32 / 16.0) * 0.250)).map(|p| p + Vec2::new(0.0, ry)).collect::<Vec<_>>(), &[], 0.010, 0.002).moved(at(0.0, 0.0, BACK + 0.13)), of::BRASS);
    // two water glasses with their cocks and guards
    for s in [-1.0f32, 1.0] {
        let x = s * 0.40;
        let (y0, y1) = (2.52, 2.84);
        for (y, k) in [(y0, 1.0f32), (y1, -1.0)] {
            m.put("glass cock", turned(at(x, y, BACK), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.040], [0.015, 0.040], [0.02, 0.022], [0.075, 0.022], [0.08, 0.034], [0.13, 0.034], [0.135, 0.022], [0.155, 0.0]], 20)
                .with(&turned(at(x, y + k * 0.015, BACK + 0.105), Vec3::Y * k, &[[0.0, 0.0], [0.0, 0.024], [0.03, 0.024], [0.034, 0.018], [0.05, 0.018], [0.05, 0.0]], 6))
                .with(&rod(at(x, y, BACK + 0.09), at(x + s * 0.10, y - 0.02, BACK + 0.09), 0.008)), of::BRASS);
        }
        m.put("water glass", rod(at(x, y0 + 0.03, BACK + 0.105), at(x, y1 - 0.03, BACK + 0.105), 0.010), of::CRYSTAL);
        m.put("water", rod(at(x, y0 + 0.04, BACK + 0.105), at(x, y0 + 0.19, BACK + 0.105), 0.0065), finish(Kind::Glass, 0.7, 0.85, 0.9));
        m.put("glass drain", pipe(&[at(x, y0 - 0.03, BACK + 0.105), at(x, y0 - 0.20, BACK + 0.10), at(x + s * 0.16, y0 - 0.34, BACK + 0.05), at(x + s * 0.16, 1.50, BACK + 0.05)], 0.05, 0.007), of::COPPER);
        for e in [-0.026f32, 0.026] {
            m.put("glass guard", rod(at(x + e, y0 + 0.02, BACK + 0.135), at(x + e, y1 - 0.02, BACK + 0.135), 0.003), of::BRASS);
        }
    }
    // steam fountain across the top with six wheel valves, each feeding a copper pipe
    let ty = 3.30;
    m.put("steam fountain", turned(at(-0.52, ty, BACK - 0.02), Vec3::X, &[[0.0, 0.0], [0.0, 0.052], [0.02, 0.060], [0.05, 0.050], [0.99, 0.050], [1.02, 0.060], [1.04, 0.052], [1.04, 0.0]], 28), of::BRASS);
    let red = finish(Kind::Enamel, 0.42, 0.022, 0.012);
    for k in 0..6 {
        let x = -0.44 + k as f32 * 0.176;
        m.put("valve body", turned(at(x, ty, BACK + 0.02), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.030], [0.02, 0.034], [0.05, 0.038], [0.09, 0.034], [0.10, 0.022], [0.14, 0.014], [0.20, 0.010], [0.20, 0.0]], 20).with(&turned(at(x, ty - 0.02, BACK + 0.075), -Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.03, 0.026], [0.035, 0.032], [0.06, 0.032], [0.06, 0.0]], 6)), of::BRASS);
        m.put("valve wheel", wheel(at(x, ty, BACK + 0.215), -Vec3::Z, 0.052 - 0.006 * (k % 2) as f32, 5), if k == 2 { red } else if k % 2 == 0 { of::BRASS } else { of::STEEL });
        let s = if k < 3 { -1.0f32 } else { 1.0 };
        let out = 0.66 + 0.055 * (if k < 3 { k } else { 5 - k }) as f32;
        m.put("copper pipe", pipe(&[at(x, ty - 0.07, BACK + 0.075), at(x, ty - 0.13 - 0.018 * (k % 3) as f32, BACK + 0.075), at(s * out, ty - 0.19 - 0.03 * (k % 3) as f32, BACK + 0.07 - 0.02 * (k % 2) as f32), at(s * out, 1.95, BACK + 0.06), at(s * (out + 0.05), 1.47, BACK + 0.02)], 0.09, if k % 2 == 0 { 0.016 } else { 0.011 }), of::COPPER);
    }
    // gauges in a row under the roof
    for (k, (x, r, q)) in [(-0.40f32, 0.085f32, 0.35f32), (-0.12, 0.105, 0.78), (0.17, 0.085, 0.52), (0.42, 0.070, 0.30)].into_iter().enumerate() {
        let y = 3.565 + 0.02 * (k % 2) as f32;
        gauge(m, at(x, y, BACK + 0.10), r, q);
        m.put("gauge stalk", pipe(&[at(x, y, BACK + 0.05), at(x, y - 0.13, BACK + 0.03), at(x * 0.9, ty + 0.03, BACK - 0.02)], 0.03, 0.008), of::COPPER);
    }
    // two sight-feed lubricators on brackets
    for s in [-1.0f32, 1.0] {
        let x = s * 0.60;
        m.put("sight feed", turned(at(x, 2.92, BACK + 0.10), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.02, 0.050], [0.05, 0.055], [0.17, 0.055], [0.19, 0.040], [0.21, 0.020], [0.24, 0.022], [0.26, 0.0]], 24).with(&rod(at(x, 3.0, BACK), at(x, 3.0, BACK + 0.10), 0.014)), of::BRASS);
        for e in [-0.035f32, 0.035] {
            m.put("sight glass", rod(at(x + e, 2.80, BACK + 0.13), at(x + e, 2.92, BACK + 0.13), 0.012), of::CRYSTAL);
            m.put("sight foot", turned(at(x + e, 2.76, BACK + 0.13), Vec3::Y, &[[0.0, 0.0], [0.0, 0.016], [0.045, 0.016], [0.045, 0.0]], 6), of::BRASS);
        }
    }
    // driver's side: reversing screw on its stand, brake valve
    let px = 0.98;
    m.put("reverser stand", block([px - 0.06, px + 0.06], [FLOOR, 2.10], [9.30, 9.42], 0.012).with(&block([px - 0.10, px + 0.10], [2.10, 2.24], [9.12, 9.50], 0.014)), BROWN);
    m.put("reverser screw", rod(at(px, 2.17, 9.10), at(px, 2.17, 9.66), 0.022), of::STEEL);
    m.put("reverser wheel", wheel(at(px, 2.17, 9.64), -Vec3::Z, 0.215, 5).with(&turned(at(px + 0.195, 2.17, 9.65), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.014], [0.05, 0.020], [0.10, 0.016], [0.11, 0.0]], 16)), red);
    m.put("reverser scale", block([px - 0.055, px + 0.055], [2.242, 2.252], [9.14, 9.48], 0.002), of::BRASS);
    m.put("brake valve", turned(at(0.94, 2.62, 9.28), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.060], [0.05, 0.075], [0.11, 0.075], [0.12, 0.050], [0.15, 0.030], [0.17, 0.0]], 28).with(&rod(at(0.94, 2.62, 9.43), at(1.12, 2.70, 9.46), 0.011)), of::BRASS);
    m.put("brake pipe", pipe(&[at(0.94, 2.56, 9.33), at(0.94, 2.36, 9.33), at(1.16, 2.26, 9.33), at(1.16, 1.47, 9.33)], 0.06, 0.017), of::COPPER);
    // the fireman's side: feed valves and a can keeping warm on the shelf
    for u in [9.32f32, 9.50] {
        m.put("feed valve", wheel(at(-1.02, 2.10, u), Vec3::Y, 0.07, 4).with(&rod(at(-1.02, FLOOR, u), at(-1.02, 2.10, u), 0.013)), of::BRASS);
    }
    m.put("oil can", turned(at(-0.24, fy - 0.32, BACK + 0.12), Vec3::Y, &[[0.0, 0.0], [0.0, 0.065], [0.01, 0.070], [0.10, 0.062], [0.13, 0.030], [0.15, 0.016], [0.16, 0.0]], 28).with(&pipe(&[at(-0.20, fy - 0.29, BACK + 0.13), at(-0.10, fy - 0.20, BACK + 0.15), at(-0.03, fy - 0.10, BACK + 0.16)], 0.03, 0.007)), of::COPPER);
}
