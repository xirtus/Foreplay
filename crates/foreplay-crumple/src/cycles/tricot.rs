// SPDX-License-Identifier: MPL-2.0
//! Tricot: a Japanese scooter of 1986, all wedges and flat planes. A lamp that stands up out of its
//! nose, a dash of glowing segments, slats, vents, and a saddle on two levels.

use super::{Cycle, Stand, Ways};
use super::kit::{Fit, Guard, Head, Tread, Tubes, Tyre, cable, casting, disc, fins, grip, hex, hexes, lever, outward, pipe, plastic, pod, rim, shock, tube_steel};
use super::moto::{cast, panel};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, blob, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::glide;
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

const HEAD: Head = Head::new(26.0, 0.078, -0.022);
const BASE: f32 = 1.199;
const TYRE: Tyre = Tyre { r: 0.216, wide: 0.092, bead: 0.1290, sag: 0.004, tread: Tread::Sport };

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "tricot",
        trim: Trim { paint: [0.200, 0.330, 0.480], second: [0.045, 0.050, 0.058], metal: 0.65, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 112.0,
        drives: Drives { low: false, top_speed: 28.5, to_sixty: 19.0, grip: 0.8, front_drive: 0.0, redline_rpm: 8000.0, drag_area: 0.58, spring: 15_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.767, -0.860),
        grip: Vec3::new(0.272, 0.985, -0.432),
        peg: Vec3::new(0.130, 0.294, -0.440),
        head: Vec3::new(0.0, 0.80, -0.312_19),
        up: Vec3::new(0.0, 0.898_794, -0.438_371),
        cranks: None,
        springs: [0.070, 0.080],
    },
    ways: Ways { stand: Stand::Centre, dirt: false, turns: None, fixed: false },
};

/// Straight between the points, with the corners just eased.
fn crisp(p: &[[f32; 2]], x: f32, soft: f32) -> f32 {
    let line = |x: f32| {
        let i = p.iter().rposition(|q| q[0] <= x).unwrap_or(0).min(p.len() - 2);
        let k = ((x - p[i][0]) / (p[i + 1][0] - p[i][0])).clamp(0.0, 1.0);
        p[i][1] + (p[i + 1][1] - p[i][1]) * k
    };
    (-3..=3).map(|i| line(x + soft * i as f32 / 3.0)).sum::<f32>() / 7.0
}

/// The nose in level slices: height, how far ahead its flat front stands and half its width, where
/// the corner is and how wide, and where the flank ends.
const NOSE: [[f32; 6]; 8] = [[0.440, -0.236, 0.056, -0.020, 0.150, 0.225], [0.480, -0.262, 0.072, -0.030, 0.178, 0.225], [0.530, -0.252, 0.078, -0.020, 0.196, 0.222], [0.620, -0.186, 0.086, 0.010, 0.216, 0.224], [0.720, -0.112, 0.092, 0.046, 0.230, 0.232], [0.820, -0.038, 0.096, 0.090, 0.232, 0.246], [0.885, 0.012, 0.094, 0.122, 0.222, 0.258], [0.915, 0.062, 0.084, 0.150, 0.190, 0.268]];

/// A place on the nose: height, and from -1 at the right edge through the middle to 1 at the left.
fn nose(h: f32, s: f32) -> Vec3 {
    let c = |i: usize| crisp(&NOSE.map(|r| [r[0], r[i]]), h, 0.012);
    let (u0, f, u1, w, u2) = (c(1), c(2), c(3), c(4), c(5));
    let a = s.abs();
    let u = crisp(&[[-0.5, u0], [0.0, u0], [0.22, u0 + 0.012], [0.62, u1], [1.0, u2]], a, 0.030);
    let y = crisp(&[[-0.22, -f], [0.0, 0.0], [0.22, f], [0.62, w], [1.0, w + 0.004]], a, 0.030);
    at(u, y.max(0.0) * if s < 0.0 { -1.0 } else { 1.0 }, h)
}

/// The tail: place along, middle height, half width, up, down.
const TAIL: [[f32; 5]; 9] = [[0.640, 0.490, 0.120, 0.150, 0.180], [0.660, 0.490, 0.156, 0.196, 0.215], [0.740, 0.492, 0.172, 0.206, 0.222], [0.900, 0.505, 0.184, 0.205, 0.200], [1.050, 0.520, 0.188, 0.196, 0.160], [1.200, 0.540, 0.184, 0.180, 0.128], [1.380, 0.566, 0.168, 0.156, 0.100], [1.520, 0.590, 0.148, 0.130, 0.076], [1.585, 0.604, 0.136, 0.104, 0.060]];

/// Its skin: how far along, and once round from the top on the left.
fn tail(u: f32, t: f32) -> Vec3 {
    let c = |i: usize| crisp(&TAIL.map(|r| [r[0], r[i]]), u, 0.014);
    let (m, w, up, dn) = (c(1), c(2), c(3), c(4));
    // the section: flat above, a crease at the waist, a step, then tucked in below
    let s = 1.0 - (2.0 * t - 1.0).abs();
    let y = crisp(&[[-0.3, -0.80], [0.0, 0.0], [0.26, 0.80], [0.46, 1.0], [0.50, 0.965], [0.74, 0.900], [1.0, 0.0], [1.3, -0.9]], s, 0.010).max(0.0);
    let h = crisp(&[[-0.3, 1.0], [0.24, 1.0], [0.46, 0.16], [0.50, 0.08], [0.76, -1.0], [1.3, -1.0]], s, 0.012);
    at(u, y * w * if t < 0.5 { 1.0 } else { -1.0 }, m + h * if h > 0.0 { up } else { dn })
}

/// How far out the tail's left flank stands at a place.
fn flank(u: f32, h: f32) -> f32 {
    (0..=300).map(|i| tail(u, 0.10 + 0.32 * i as f32 / 300.0)).min_by(|a, b| (a.y - h).abs().total_cmp(&(b.y - h).abs())).map_or(0.0, |p| p.x)
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    // hidden under the plastic: one tube down from the head, two back under the floor and up
    let mut t = Tubes::new(Finish::Black, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.620), HEAD.axis(0.850)], 0.0270, 3.0);
    t.put(&mut b, "frame down tube", &[HEAD.axis(0.760) + at(0.010, 0.0, 0.0), at(0.265, 0.0, 0.420), at(0.290, 0.0, 0.265), at(0.360, 0.0, 0.215), at(0.440, 0.0, 0.210)], 0.0240, 2.4);
    t.put(&mut b, "frame rail ~", &[at(0.400, 0.010, 0.212), at(0.460, 0.090, 0.210), at(0.660, 0.110, 0.214), at(0.780, 0.116, 0.330), at(0.880, 0.120, 0.520), at(1.050, 0.110, 0.600), at(1.300, 0.096, 0.636), at(1.480, 0.080, 0.655)], 0.0150, 2.2);
    t.put(&mut b, "frame cross tube", &[at(0.800, -0.118, 0.368), at(0.800, 0.118, 0.368)], 0.0140, 2.2);
    t.put(&mut b, "frame tail tube", &[at(1.440, -0.084, 0.651), at(1.440, 0.084, 0.651)], 0.0120, 2.0);
    t.braze(&mut b, 26.0);
    b.stage = 1;
    engine(&mut b, rear);
    b.stage = 2;
    steering(&mut b, front);
    b.stage = 3;
    for (end, c) in [("front", front), ("rear", rear)] {
        let g = format!("{end} wheel");
        b.lump(&format!("{end} tyre"), TYRE.mesh().moved(c), Finish::Rubber, 2.8, &g);
        b.lump(&format!("{end} wheel casting"), rim(TYRE.bead, 0.0340, 0.020).with(&cast(5, [0.052, 0.034], TYRE.bead - 0.012, [0.0210, 0.0150], 0.0150, 0.1)).moved(c), Finish::Silver, 3.0, &g);
        b.inner(&format!("{end} wheel drum"), turned(c - x * 0.052, x, &[[0.0, 0.0], [0.0, 0.066], [0.006, 0.070], [0.030, 0.070], [0.034, 0.060], [0.034, 0.0]], 60).with(&hexes(&(0..5).map(|i| { let (s, k) = ((i as f32 + 0.1) / 5.0 * TAU).sin_cos(); c + Vec3::new(0.034, 0.036 * k, 0.036 * s) }).collect::<Vec<_>>(), x, 0.0058)), Finish::Black, 1.6, &g);
        b.inner(&format!("{end} axle"), rod(c - x * 0.098, c + x * 0.098, 0.0075).with(&hex(c + x * 0.092, x, 0.0100)).with(&hex(c - x * 0.092, -x, 0.0100)), Finish::Steel, 0.4, &g);
    }
    front_body(&mut b, front);
    floor(&mut b);
    rear_body(&mut b);
    seat(&mut b);
    b.done()
}

fn front_body(b: &mut Bench, front: Vec3) {
    let hard = plastic();
    b.stage = 4;
    let skin = |from: f32, to: f32, l: f32, r: f32, nu: usize, nv: usize, out: f32| Mesh::grid(nu, nv, |a, t| { let h = from + (to - from) * a; let s = r + (l - r) * t; let p = nose(h, s); let q = nose(h, s + 0.01) - nose(h, s - 0.01); p + q.cross(Vec3::Y).normalize_or_zero() * -out });
    let way = { let p = nose(0.6, 0.0) - (nose(0.6, 0.01) - nose(0.6, -0.01)).cross(Vec3::Y).normalize() * 0.01; if p.z > nose(0.6, 0.0).z { 1.0 } else { -1.0 } };
    let skin = move |f: f32, t: f32, l: f32, r: f32, nu: usize, nv: usize, out: f32| skin(f, t, l, r, nu, nv, out * way);
    let shell = skin(0.440, 0.915, 1.0, -1.0, 80, 150, 0.0);
    b.sheet("nose", outward(shell.thick(0.0026)), Finish::Paint, 2.6, 4.2, &hard);
    // the deck on top, falling back to the bars
    b.sheet("nose deck", outward(Mesh::grid(24, 60, |a, t| { let s = 1.0 - 2.0 * t; let p = nose(0.915, s); let m = at(0.262, p.x * 0.9, 0.918 + 0.010 * (1.0 - s * s)); p.lerp(m, a) }).thick(0.0024)), Finish::Paint, 2.4, 0.8, &hard);
    b.weld("nose deck", "nose", 0.03, 0.03, 2.5);
    b.bolt_once("nose deck", "head tube", at(0.300, 0.0, 0.860), 9.0);
    // bumper: a dark band right round with its own lamps
    b.rides("nose bumper", outward(skin(0.476, 0.518, 1.0, -1.0, 8, 150, 0.0120).thick(0.010)), Finish::Second, 0.8, "nose");
    b.rides("nose bumper line", outward(skin(0.519, 0.523, 1.0, -1.0, 2, 150, 0.0045).thick(0.003)), Finish::Chrome, 0.1, "nose");
    b.rides("nose side markers ~", outward(skin(0.484, 0.510, 0.66, 0.46, 6, 24, 0.0205).thick(0.004)), Finish::Amber, 0.05, "nose");
    // five bent slats in a dark opening, each pointing down in the middle
    let slat = |k: f32, half: f32, out: f32, deep: f32| {
        let mut m = Mesh::grid(6, 40, |a, t| {
            let s = (t * 2.0 - 1.0) * 0.205;
            let h = 0.590 + 0.043 * k + 0.150 * s.abs() + half * (a * 2.0 - 1.0);
            let p = nose(h, s);
            p + at(-1.0, 0.0, 0.60).normalize() * out
        });
        m = outward(m.thick(deep));
        m
    };
    b.rides("nose grille back", slat(2.0, 0.108, 0.0012, 0.0010), Finish::Black, 0.05, "nose");
    b.rides("nose grille", (0..5).fold(Mesh::default(), |m, i| m.with(&slat(i as f32, 0.0125, 0.0070, 0.0070))), Finish::Second, 0.3, "nose");
    b.rides("nose grille lips", (0..5).fold(Mesh::default(), |m, i| m.with(&slat(i as f32 + 0.30, 0.0013, 0.0118, 0.0016))), Finish::Silver, 0.05, "nose");
    // upright vents in the flanks
    let mut vents = Mesh::default();
    for i in 0..7 {
        let s = 0.700 + 0.034 * i as f32;
        vents.add(&outward(skin(0.560 + 0.004 * i as f32, 0.690, s + 0.0085, s - 0.0085, 12, 3, 0.0016).thick(0.0012)));
    }
    b.rides("nose vents ~", vents, Finish::Black, 0.05, "nose");
    // turn lamps wrapped round its upper corners
    b.rides("nose turn lamp ~", outward(skin(0.742, 0.806, 0.660, 0.300, 14, 40, 0.0050).thick(0.004)), Finish::Amber, 0.15, "nose");
    b.rides("nose turn lamp back ~", outward(skin(0.734, 0.814, 0.680, 0.284, 14, 40, 0.0012).thick(0.001)), Finish::Black, 0.05, "nose");
    // the lamp standing up in its hood
    let c = at(0.052, 0.0, 0.962);
    let hood = |grow: f32, u0: f32, u1: f32| casting(&[[u0, c.y - 0.052 - grow], [u0 + 0.006, c.y + 0.040 + grow], [u0 + 0.030, c.y + 0.046 + grow], [u1, c.y + 0.012 + grow], [u1 + 0.012, c.y - 0.052 - grow]], -0.086 - grow, 0.086 + grow, 0.007, 0.0);
    b.rides("nose lamp hood", hood(0.0, 0.052, 0.150), Finish::Second, 0.8, "nose");
    let mid = c.y - 0.008;
    let frame = [1.0f32, -1.0].iter().fold(Mesh::default(), |m, k| m.with(&boxed(at(0.048, 0.0, mid + 0.0425 * k), [0.0830, 0.0048, 0.0060], 0.0025)).with(&boxed(at(0.048, 0.0790 * k, mid), [0.0048, 0.0470, 0.0060], 0.0025)));
    b.rides("nose lamp rim", frame, Finish::Chrome, 0.15, "nose");
    let bowl = Mesh::grid(20, 40, |a, t| { let (y, z) = (0.074 * (2.0 * t - 1.0), 0.039 * (2.0 * a - 1.0)); at(0.054 + 0.030 * (1.0 - (y / 0.076).powi(2)) * (1.0 - (z / 0.041).powi(2)), y, c.y - 0.008 + z) });
    b.rides("nose lamp bowl", outward(bowl.thick(0.001)).with(&turned(at(0.082, 0.0, c.y - 0.008), at(-1.0, 0.0, 0.0), &[[0.0, 0.010], [0.018, 0.010], [0.024, 0.006], [0.025, 0.0]], 20)), Finish::Chrome, 0.1, "nose");
    let glass = Mesh::grid(30, 90, |a, t| { let (y, z) = (0.075 * (2.0 * t - 1.0), 0.040 * (2.0 * a - 1.0)); at(0.045 - 0.0008 * (y * 900.0).sin(), y, c.y - 0.008 + z) });
    b.rides("nose lamp glass", outward(glass.thick(0.003)), Finish::LampGlass, 0.3, "nose");
    // apron below, and the dark panel that faces the rider's knees
    let apron = |h: f32| [glide(&[[0.245, 0.300], [0.300, 0.262], [0.400, 0.238], [0.480, 0.226]], h), crisp(&[[0.245, 0.196], [0.330, 0.212], [0.480, 0.182]], h, 0.02)];
    b.sheet("leg shield", outward(Mesh::grid(34, 60, |a, t| { let h = 0.245 + 0.240 * a; let [u, w] = apron(h); let s = 2.0 * t - 1.0; at(u + 0.030 * ease(0.80, 1.0, s.abs()), w * s, h) }).thick(0.0026)), Finish::Paint, 2.6, 2.2, &hard);
    b.bolt_once("leg shield", "frame down tube", at(0.262, 0.0, 0.400), 9.0);
    let inner = |h: f32| [crisp(&[[0.262, 0.330], [0.420, 0.268], [0.600, 0.262], [0.915, 0.300]], h, 0.03), crisp(&[[0.262, 0.200], [0.330, 0.214], [0.480, 0.186], [0.530, 0.200], [0.720, 0.232], [0.820, 0.234], [0.915, 0.192]], h, 0.02)];
    b.sheet("leg shield panel", outward(Mesh::grid(60, 60, |a, t| { let h = 0.264 + 0.650 * a; let [u, w] = inner(h); let s = 2.0 * t - 1.0; let tunnel = ease(0.34, 0.24, s.abs()); at(u + 0.050 * tunnel * ease(0.90, 0.60, h) - 0.016 * ease(0.86, 1.0, s.abs()), w * s, h) }).thick(0.0026)), Finish::Second, 2.6, 2.4, &hard);
    b.weld("leg shield panel", "leg shield", 0.07, 0.04, 2.5);
    b.weld("leg shield panel", "nose", 0.07, 0.04, 2.5);
    b.bolt_once("leg shield panel", "head tube", at(0.270, 0.0, 0.680), 9.0);
    // glove box lid with its lock, and a hook
    let lid = Mesh::grid(20, 30, |a, t| { let (y, h) = (0.070 + 0.120 * t, 0.560 + 0.130 * a); at(inner(h)[0] + 0.005, y, h) });
    b.rides("leg shield locker", outward(lid.thick(0.004)), Finish::Black, 0.3, "leg shield panel");
    b.rides("leg shield lock", turned(at(0.270, 0.130, 0.668), at(1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.0095], [0.005, 0.0090], [0.006, 0.0]], 24).with(&turned(at(0.342, 0.045, 0.770), at(1.0, 0.0, 0.2), &[[-0.050, 0.0], [-0.050, 0.0130], [0.0, 0.0130], [0.002, 0.0100], [0.002, 0.0]], 28)).with(&cable(&[at(0.310, 0.0, 0.560), at(0.336, 0.0, 0.556), at(0.348, 0.0, 0.572), at(0.340, 0.0, 0.588)], 0.0035)), Finish::Chrome, 0.1, "leg shield panel");
    // dark mudguard hung under the nose
    let g = Guard { hub: front, from: 6.0, to: 190.0, rows: &[[6.0, 0.246, 0.060, 0.205], [40.0, 0.252, 0.068, 0.180], [90.0, 0.258, 0.070, 0.165], [140.0, 0.254, 0.070, 0.170], [190.0, 0.246, 0.062, 0.200]], crown: 0.024 };
    b.sheet("front mudguard", g.mesh().thick(0.0024), Finish::Black, 2.4, 1.0, &hard);
}

fn floor(b: &mut Bench) {
    let hard = plastic();
    let top = |y: f32| 0.274 + 0.004 * ease(0.190, 0.200, y.abs());
    b.sheet("floor", outward(Mesh::grid(36, 60, |a, t| { let u = 0.3185 + 0.350 * a; let y = (t * 2.0 - 1.0) * 0.206; at(u, y, top(y) + 0.030 * ease(0.350, 0.3185, u) + 0.012 * ease(0.640, 0.668, u)) }).thick(0.0030)), Finish::Second, 3.0, 2.2, &hard);
    b.bolt("floor", "frame rail ~", at(0.500, 0.094, 0.250), 9.0);
    b.bolt("floor", "frame rail ~", at(0.640, 0.105, 0.250), 9.0);
    b.weld("floor", "leg shield panel", 0.06, 0.04, 2.5);
    let ribs = (0..15).fold(Mesh::default(), |m, i| m.with(&boxed(at(0.500, -0.175 + 0.025 * i as f32, 0.2790), [0.0055, 0.0045, 0.135], 0.003)));
    b.rides("floor ribs", ribs, Finish::Rubber, 0.8, "floor");
    // painted sills with a dark step under them
    let sill = panel(&[[0.262, 0.262], [0.300, 0.292], [0.660, 0.292], [0.700, 0.330], [0.722, 0.300], [0.690, 0.205], [0.330, 0.190]], |_, h| 0.196 + 0.022 * ease(0.200, 0.262, h) - 0.012 * ease(0.270, 0.292, h), 0.0026);
    b.sheet("sill ~", sill, Finish::Paint, 2.6, 0.7, &hard);
    b.weld("sill ~", "floor", 0.035, 0.03, 2.5);
    b.rides("sill line ~", Mesh::sweep(&path(&[at(0.280, 0.2175, 0.240), at(0.500, 0.2195, 0.240), at(0.706, 0.2185, 0.240)], 0.01), &ellipse(0.0085, 0.0030, 12), true, false, |_| Vec3::X, |_| 1.0), Finish::Black, 0.05, "sill ~");
    b.rides("floor belly", casting(&[[0.340, 0.182], [0.350, 0.262], [0.660, 0.262], [0.680, 0.190], [0.640, 0.168], [0.380, 0.165]], -0.170, 0.170, 0.016, 0.0), Finish::Black, 1.0, "floor");
}

fn rear_body(b: &mut Bench) {
    let x = Vec3::X;
    let hard = plastic();
    let mut skin = Mesh::grid(120, 150, |a, t| tail(0.640 + 0.945 * a, t)).weld(1e-6);
    // open where the wheel and the engine swing
    skin = skin.keep(|p| { let u = -p.z; (crisp(&[[0.5, 0.262], [0.700, 0.262], [0.800, 0.372], [1.060, 0.404], [1.440, 0.496], [1.600, 0.530]], u, 0.012) - p.y).clamp(-0.02, 0.02) });
    b.sheet("body", outward(skin.thick(0.0028)), Finish::Paint, 2.8, 7.2, &hard);
    b.bolt("body", "frame rail ~", at(0.860, 0.150, 0.480), 9.0);
    b.bolt("body", "frame rail ~", at(1.100, 0.140, 0.610), 9.0);
    b.bolt("body", "frame rail ~", at(1.400, 0.110, 0.640), 9.0);
    b.weld("body", "floor", 0.06, 0.04, 2.5);
    let cap = |u: f32, grow: f32, out: f32| Mesh::grid(10, 80, |a, t| { let p = tail(u, t); let m = at(u, 0.0, 0.612); m.lerp(p, a * grow) + at(out, 0.0, 0.0) });
    b.rides("body front", outward(cap(0.6402, 1.0, -0.001).keep(|p| 0.262 - p.y).thick(0.002)), Finish::Second, 0.4, "body");
    b.rides("body back", outward(cap(1.5848, 1.0, 0.001).keep(|p| 0.545 - p.y).thick(0.002)), Finish::Second, 0.3, "body");
    // on its flank: a strip in the step, vents behind the rider's legs, a crease line and a lid
    let line = |h: &dyn Fn(f32) -> f32, u0: f32, u1: f32, out: f32| -> Vec<Vec3> { (0..=60).map(|i| { let u = u0 + (u1 - u0) * i as f32 / 60.0; at(u, flank(u, h(u)) + out, h(u)) }).collect() };
    let waist = |u: f32| crisp(&TAIL.map(|r| [r[0], r[1]]), u, 0.014) + 0.016;
    b.rides("body strip ~", Mesh::sweep(&line(&waist, 0.662, 1.575, 0.0015), &ellipse(0.0135, 0.0060, 16), true, false, |_| x, |_| 1.0), Finish::Second, 0.2, "body");
    b.rides("body strip line ~", Mesh::sweep(&line(&waist, 0.664, 1.573, 0.0070), &ellipse(0.0026, 0.0022, 10), true, false, |_| x, |_| 1.0), Finish::Chrome, 0.05, "body");
    let mut vents = Mesh::default();
    for i in 0..10 {
        let u = 0.712 + 0.0215 * i as f32;
        let (lo, hi) = (0.330 + 0.0040 * i as f32 + 0.05 * ease(0.78, 0.92, u), 0.464 + 0.0015 * i as f32);
        let l: Vec<Vec3> = (0..=12).map(|j| { let h = lo + (hi - lo) * j as f32 / 12.0; at(u + 0.10 * (h - lo), flank(u, h) + 0.0006, h) }).collect();
        vents.add(&Mesh::sweep(&l, &ellipse(0.0062, 0.0022, 12), true, false, |_| x, |_| 1.0));
    }
    b.rides("body vents ~", vents, Finish::Black, 0.05, "body");
    b.rides("body lid", outward(Mesh::grid(16, 30, |a, t| { let (u, h) = (0.980 + 0.200 * t, 0.585 + 0.062 * a); at(u, flank(u, h) + 0.0030, h) }).thick(0.0024)), Finish::Paint, 0.1, "body");
    b.rides("body lid lock", turned(at(1.150, flank(1.150, 0.616) + 0.004, 0.616), x, &[[0.0, 0.0], [0.0, 0.0085], [0.004, 0.0080], [0.005, 0.0]], 24), Finish::Chrome, 0.03, "body");
    // tail lamps right across, red with amber ends, in a dark frame
    let back = 1.589;
    let block = |y0: f32, y1: f32, h0: f32, h1: f32, u: f32| casting(&[[u, h0], [u - 0.004, h1], [u + 0.020, h1 - 0.002], [u + 0.028, h0 + 0.004]], y0, y1, 0.004, 0.0);
    b.rides("tail lamp frame", block(-0.134, 0.134, 0.566, 0.668, back - 0.010), Finish::Black, 0.3, "body");
    b.rides("tail lamp lens", block(-0.080, 0.080, 0.576, 0.658, back - 0.004), Finish::RedLens, 0.3, "body");
    b.rides("tail turn lamp ~", block(0.083, 0.128, 0.576, 0.658, back - 0.004), Finish::AmberLens, 0.1, "body");
    b.rides("tail lamp bars", (0..5).fold(Mesh::default(), |m, i| m.with(&boxed(at(back + 0.0235, 0.0, 0.590 + 0.0135 * i as f32), [0.079, 0.0014, 0.0030], 0.001))), Finish::Red, 0.03, "body");
    b.rides("rear flap", panel(&[[1.470, 0.565], [1.560, 0.565], [1.640, 0.300], [1.590, 0.290]], |_, _| 0.0, 0.004).map(|p| p), Finish::Black, 0.1, "body");
    b.rides("rear mudguard", outward(Mesh::grid(20, 14, |a, t| { let y = 0.072 * (2.0 * t - 1.0); at(1.500 + 0.130 * a, y, 0.560 - 0.270 * a - 0.10 * y * y / 0.072) }).thick(0.003)), Finish::Black, 0.5, "body");
    b.rides("number plate", outward(Mesh::grid(8, 14, |a, t| at(1.612 + 0.030 * a, 0.088 * (2.0 * t - 1.0), 0.520 - 0.105 * a)).thick(0.002)), Finish::White, 0.15, "body");
    // grab rail round the tail, and the carrier on it
    let half = [at(1.060, 0.172, 0.702), at(1.120, 0.190, 0.742), at(1.260, 0.186, 0.764), at(1.440, 0.168, 0.776), at(1.545, 0.130, 0.782), at(1.580, 0.060, 0.784), at(1.584, 0.0, 0.784)];
    let mut keys = half.to_vec();
    keys.extend(half.iter().rev().skip(1).map(|p| Vec3::new(-p.x, p.y, p.z)));
    b.rides("grab rail", Mesh::tube(&path(&keys, 0.006), 0.0100, 18), Finish::Chrome, 1.0, "body");
    let mut rack = Mesh::default();
    for y in [-0.066f32, -0.022, 0.022, 0.066] {
        rack.add(&Mesh::tube(&path(&[at(1.462, y, 0.728), at(1.475, y, 0.778), at(1.560, y, 0.788), at(1.700, y * 0.92, 0.792), at(1.716, y * 0.92, 0.784)], 0.005), 0.0062, 14));
    }
    rack.add(&rod(at(1.700, -0.074, 0.790), at(1.700, 0.074, 0.790), 0.0062));
    rack.add(&rod(at(1.590, -0.078, 0.789), at(1.590, 0.078, 0.789), 0.0062));
    b.rides("rear carrier", rack, Finish::Black, 0.8, "body");
}

fn seat(b: &mut Bench) {
    // two levels, pleated across
    let rows = [[0.650, 0.0, 0.716, 0.040, 0.020, 0.024, 2.6], [0.664, 0.0, 0.718, 0.092, 0.036, 0.034, 3.0], [0.740, 0.0, 0.722, 0.126, 0.044, 0.036, 3.6], [0.880, 0.0, 0.722, 0.150, 0.042, 0.032, 3.8], [0.985, 0.0, 0.726, 0.156, 0.046, 0.032, 3.8], [1.040, 0.0, 0.740, 0.156, 0.062, 0.042, 3.8], [1.085, 0.0, 0.748, 0.154, 0.070, 0.048, 3.8], [1.250, 0.0, 0.748, 0.146, 0.068, 0.048, 3.8], [1.420, 0.0, 0.746, 0.128, 0.064, 0.044, 3.6], [1.462, 0.0, 0.744, 0.104, 0.046, 0.038, 3.0], [1.472, 0.0, 0.744, 0.040, 0.020, 0.020, 2.6]];
    let pad = pod(&rows, 220, 84).map(|p| {
        let u = -p.z;
        let mid = glide(&rows.map(|r| [r[0], r[2]]), u);
        let on = ease(0.008, 0.020, p.y - mid) * ease(0.72, 0.75, u) * ease(1.42, 1.39, u) * ease(0.115, 0.105, p.x.abs());
        let k = ((u / 0.034).rem_euclid(1.0) - 0.5).abs() * 2.0;
        p - Vec3::Y * (0.0055 * on * ease(0.70, 1.0, k))
    });
    b.sheet("seat", pad, Finish::Leather, 4.0, 5.2, &plastic());
    b.bolt("seat", "body", at(0.760, 0.090, 0.700), 7.0);
    b.bolt("seat", "body", at(1.250, 0.090, 0.710), 7.0);
    let hem = |k: f32| (0..=50).map(|i| { let u = 0.672 + 0.780 * i as f32 / 50.0; at(u, (glide(&rows.map(|r| [r[0], r[3]]), u) + 0.0004) * k, glide(&rows.map(|r| [r[0], r[2]]), u) - 0.010) }).collect::<Vec<_>>();
    b.rides("seat piping ~", Mesh::tube(&hem(1.0), 0.0032, 8), Finish::Second, 0.05, "seat");
}

/// Steering column, a leading link each side under dark covers, and the bars in their own cowl.
fn steering(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let mut t = Tubes::new(Finish::Black, tube_steel());
    let pin = at(0.070, 0.084, 0.252);
    t.put(b, "fork column", &[HEAD.axis(0.930), HEAD.axis(0.700), HEAD.axis(0.520)], 0.0150, 3.2);
    t.put(b, "fork bridge", &[at(0.150, -0.084, 0.470), at(0.158, -0.050, 0.492), at(0.160, 0.050, 0.492), at(0.150, 0.084, 0.470)], 0.0165, 3.2);
    t.shaped(b, "fork leg ~", &[at(0.150, 0.084, 0.470), at(0.118, 0.085, 0.380), pin], [0.0170, 0.0190], 2.6);
    t.braze(b, 32.0);
    b.weld("fork column", "fork bridge", 0.06, 0.02, 24.0);
    b.weld("fork bridge", "fork leg ~", 0.05, 0.02, 24.0);
    b.bolt_once("head tube", "fork column", HEAD.axis(0.640), 40.0);
    b.bolt_once("head tube", "fork column", HEAD.axis(0.830), 40.0);
    let arm = casting(&[[-0.030, 0.196], [-0.030, 0.228], [-0.008, 0.244], [0.050, 0.276], [0.090, 0.280], [0.098, 0.240], [0.070, 0.216], [0.004, 0.188]], 0.070, 0.084, 0.006, 0.0);
    b.lump("front links", arm.both().with(&rod(pin - x * 0.010, pin + x * 0.022, 0.012).both()), Finish::Black, 1.4, "front links");
    b.bolt("fork leg ~", "front links", pin, 30.0);
    b.bolt_once("front links", "front wheel casting", front + x * 0.052, 34.0);
    b.bolt_once("front links", "front wheel casting", front - x * 0.052, 34.0);
    let cover = casting(&[[-0.012, 0.214], [-0.022, 0.262], [0.052, 0.400], [0.088, 0.462], [0.148, 0.462], [0.144, 0.390], [0.106, 0.256], [0.060, 0.214]], 0.100, 0.112, 0.008, 0.003);
    b.rides("fork covers ~", cover.with(&hexes(&[at(0.040, 0.114, 0.250), at(0.112, 0.114, 0.430)], x, 0.0052)), Finish::Second, 0.6, "fork leg ~");
    b.bolt("front mudguard", "fork leg ~", at(0.110, 0.074, 0.380), 6.0);
    b.rides("front brake cable", cable(&[HEAD.axis(0.600) + at(0.0, 0.040, 0.0), at(0.170, 0.110, 0.480), at(0.120, 0.122, 0.340), at(0.070, 0.104, 0.180), at(0.034, 0.080, 0.170)], 0.0035), Finish::Black, 0.08, "fork leg left");
    // the bars, and the cowl over them
    let top = HEAD.axis(0.930);
    let g = |y: f32, h: f32, u: f32| at(-top.z + u, y, top.y + h);
    b.lump("stem", turned(HEAD.axis(0.905), HEAD.up(), &[[0.0, 0.0], [0.0, 0.022], [0.050, 0.022], [0.056, 0.014], [0.058, 0.0]], 32), Finish::Black, 0.8, "stem");
    b.bolt_once("fork column", "stem", HEAD.axis(0.918), 26.0);
    let mut bar = Tubes::new(Finish::Black, tube_steel());
    let half = [g(0.050, 0.018, 0.0), g(0.110, 0.034, -0.004), g(0.190, 0.056, 0.012), g(0.325, 0.054, 0.078)];
    bar.put(b, "handlebar middle", &[g(-0.054, 0.016, 0.0), g(0.054, 0.016, 0.0)], 0.0111, 2.4);
    bar.put(b, "handlebar ~", &half, 0.0111, 2.4);
    bar.braze(b, 16.0);
    b.bolt_once("handlebar middle", "stem", g(0.0, 0.016, 0.0), 22.0);
    let (i, o) = (half[2].lerp(half[3], 0.22), half[3]);
    let along = (o - i).normalize();
    b.rides("bar grip ~", grip(i, o, 0.0165).with(&turned(o, along, &[[0.0, 0.0], [0.0, 0.0165], [0.012, 0.0160], [0.015, 0.011], [0.015, 0.0]], 28)), Finish::Rubber, 0.12, "handlebar ~");
    let ahead = at(-0.94, 0.10, -0.24).normalize();
    let perch = i - along * 0.030;
    let foot = perch + ahead * 0.036;
    b.rides("bar lever ~", lever(foot, foot + along * 0.145 + ahead * 0.030, ahead, 0.0080), Finish::Silver, 0.12, "handlebar ~");
    b.rides("bar perch ~", rod(perch, foot, 0.0085).with(&boxed(perch, [0.020, 0.0185, 0.0170], 0.006)), Finish::Black, 0.2, "handlebar ~");
    let knob = perch + at(0.018, 0.0, 0.0);
    b.rides("bar buttons ~", blob(Vec3::new(0.0075, 0.0040, 0.0035)).moved(knob + Vec3::Y * 0.009).with(&blob(Vec3::new(0.0050, 0.0050, 0.0035)).moved(knob - Vec3::Y * 0.006)), Finish::Amber, 0.01, "handlebar ~");
    // cowl: a wedge with a raked front and a flat back, lamps in its ends
    let wedge = |u0: f32, u1: f32, k: f32| move |y: f32| -> Vec<Vec3> {
        let a = (y.abs() / 0.176).min(1.0);
        let (lo, hi) = (0.918 + 0.026 * a, 1.006 - 0.018 * a);
        let f = u0 + 0.085 * a * a;
        [[f, lo + 0.018], [f + 0.030, hi - 0.012], [f + 0.058, hi], [u1 - 0.030, hi + 0.004], [u1, hi - 0.024], [u1 - 0.004, lo + 0.010], [u1 - 0.030, lo], [f + 0.020, lo]].iter().map(|p| { let m = at(0.5 * (u0 + u1), y, 0.962); m + (at(p[0], y, p[1]) - m) * k }).collect()
    };
    let hull = |section: &dyn Fn(f32) -> Vec<Vec3>, y0: f32, y1: f32| {
        let n = 24;
        let rings: Vec<Vec<Vec3>> = (0..=n).map(|i| crate::kit::resample(&section(y0 + (y1 - y0) * i as f32 / n as f32), 96)).collect();
        let mid = |r: &Vec<Vec3>| r.iter().sum::<Vec3>() / r.len() as f32;
        outward(Mesh::grid(n + 2, 96, |a, t| {
            let i = (a * (n + 2) as f32).round() as usize;
            let j = (t * 96.0).round() as usize % 96;
            if i == 0 { mid(&rings[0]) } else if i == n + 2 { mid(&rings[n]) } else { rings[i - 1][j] }
        }).weld(1e-6))
    };
    let body = wedge(0.262, 0.428, 1.0);
    b.lump("bar cowl", hull(&body, -0.150, 0.150), Finish::Paint, 0.9, "stem");
    let ends = wedge(0.262, 0.428, 0.985);
    b.inner("bar turn lamp", hull(&ends, 0.1505, 0.205).both(), Finish::Amber, 0.3, "stem");
    b.inner("bar cowl band", hull(&wedge(0.262, 0.428, 1.012), 0.146, 0.1515).both(), Finish::Black, 0.05, "stem");
    // smoked screen, low
    let screen = Mesh::grid(20, 60, |a, t| { let s = 2.0 * t - 1.0; let y = (0.150 - 0.034 * a) * s; at(0.300 + 0.080 * s * s + 0.058 * a, y, 0.992 + 0.078 * a * (1.0 - 0.30 * s * s)) });
    b.inner("bar screen", outward(screen.thick(0.003)), Finish::Pane, 0.3, "stem");
    b.inner("bar screen edge", Mesh::tube(&(0..=40).map(|i| { let s = i as f32 / 20.0 - 1.0; at(0.358 + 0.080 * s * s, 0.116 * s, 0.992 + 0.078 * (1.0 - 0.30 * s * s)) }).collect::<Vec<_>>(), 0.0030, 8), Finish::Black, 0.05, "stem");
    dash(b);
    // square mirrors on stalks
    let stalk = [half[1].lerp(half[2], 0.7) + Vec3::Y * 0.010, at(0.360, 0.232, 1.050), at(0.366, 0.276, 1.130)];
    b.rides("bar mirror ~", cable(&stalk, 0.0050).with(&super::kit::column(stalk[2] + at(-0.026, 0.024, 0.020), at(1.0, 0.0, 0.0), x, &[[0.0, 0.0], [0.0, 0.45], [0.010, 0.82], [0.028, 1.0], [0.033, 0.97], [0.033, 0.90], [0.031, 0.0]], [0.0, 0.0, 4.0], [0.056, 0.036, 5.0])), Finish::Black, 0.35, "handlebar ~");
    b.rides("bar mirror glass ~", boxed(stalk[2] + at(0.0082, 0.024, 0.020), [0.049, 0.030, 0.0010], 0.0008), Finish::Mirror, 0.05, "handlebar ~");
    b.rides("bar cables", cable(&[foot, foot - along * 0.060 + at(-0.020, 0.0, -0.010), at(0.300, 0.130, 0.930), at(0.280, 0.070, 0.900)], 0.0035).both(), Finish::Black, 0.1, "handlebar middle");
}

/// The dash: a dark glass with speed in digits, a fan of bars for the engine, and three gauges.
fn dash(b: &mut Bench) {
    let n = at(0.62, 0.0, 1.0).normalize();
    let up = at(-1.0, 0.0, 0.62).normalize();
    let c = at(0.408, 0.0, 1.014);
    let turn = bevy_math::Quat::from_mat3(&bevy_math::Mat3::from_cols(Vec3::NEG_X, up, Vec3::NEG_X.cross(up)));
    let place = |m: Mesh, lift: f32| m.map(move |p| c + turn * p + n * lift);
    b.inner("dash box", place(boxed(Vec3::ZERO, [0.124, 0.034, 0.014], 0.006), -0.010), Finish::Black, 0.6, "stem");
    b.inner("dash glass", place(boxed(Vec3::ZERO, [0.112, 0.0265, 0.0008], 0.0006), 0.0045), Finish::Dial, 0.1, "stem");
    let bar = |p: Vec2, half: [f32; 2], lean: f32| boxed(Vec3::ZERO, [half[0], half[1], 0.0005], 0.0004).turned(bevy_math::Quat::from_rotation_z(lean)).moved(Vec3::new(p.x, p.y, 0.0));
    // seven strokes to a digit
    let strokes = |o: Vec2, on: &str| {
        let (w, h) = (0.0066, 0.0080);
        on.chars().fold(Mesh::default(), |m, k| m.with(&match k {
            'a' => bar(o + Vec2::new(0.0, 2.0 * h), [w * 0.8, 0.0012], 0.0),
            'g' => bar(o, [w * 0.8, 0.0012], 0.0),
            'd' => bar(o - Vec2::new(0.0, 2.0 * h), [w * 0.8, 0.0012], 0.0),
            'b' => bar(o + Vec2::new(w, h), [0.0012, h * 0.82], 0.0),
            'c' => bar(o + Vec2::new(w, -h), [0.0012, h * 0.82], 0.0),
            'f' => bar(o + Vec2::new(-w, h), [0.0012, h * 0.82], 0.0),
            _ => bar(o + Vec2::new(-w, -h), [0.0012, h * 0.82], 0.0),
        }))
    };
    let mut lit = strokes(Vec2::new(-0.012, 0.0), "abged").with(&strokes(Vec2::new(0.010, 0.0), "afgcd"));
    // a rising fan
    for i in 0..12 {
        let k = i as f32;
        lit.add(&bar(Vec2::new(-0.098 + 0.0052 * k, -0.014 + 0.0011 * k), [0.0018, 0.0040 + 0.0011 * k], 0.0));
    }
    let mut warm = Mesh::default();
    for (j, u) in [0.040f32, 0.064, 0.088].iter().enumerate() {
        for i in 0..(5 - j) {
            warm.add(&bar(Vec2::new(*u, -0.016 + 0.0070 * i as f32), [0.0024 + 0.0016 * i as f32, 0.0022], 0.0));
        }
    }
    b.inner("dash digits", place(lit, 0.0062), Finish::White, 0.01, "stem");
    b.inner("dash gauges", place(warm, 0.0062), Finish::Amber, 0.01, "stem");
}

/// Motor, belt drive and rear wheel swing as one on a pin; water-cooled, with its pipe on the right.
fn engine(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    let g = "engine";
    let c = [0.930f32, 0.236];
    b.lump("engine case", casting(&[[0.850, 0.180], [0.846, 0.296], [0.900, 0.330], [1.010, 0.326], [1.050, 0.270], [1.040, 0.180], [0.990, 0.146], [0.890, 0.146]], -0.092, 0.086, 0.016, 0.0), Finish::Alloy, 14.0, g);
    b.lump("engine belt case", casting(&[[0.836, 0.214], [0.842, 0.300], [0.900, 0.336], [1.010, 0.328], [1.150, 0.292], [1.230, 0.286], [1.272, 0.240], [1.262, 0.180], [1.206, 0.148], [1.080, 0.160], [0.930, 0.148], [0.866, 0.160]], 0.086, 0.150, 0.018, 0.005), Finish::Second, 9.0, g);
    b.inner("engine belt cover", turned(at(c[0], 0.150, c[1]), x, &[[0.0, 0.0], [0.0, 0.070], [0.006, 0.072], [0.016, 0.068], [0.020, 0.056], [0.017, 0.050], [0.020, 0.030], [0.024, 0.026], [0.025, 0.0]], 64).with(&turned(at(1.192, 0.150, 0.216), x, &[[0.0, 0.0], [0.0, 0.050], [0.006, 0.050], [0.012, 0.044], [0.011, 0.020], [0.015, 0.016], [0.016, 0.0]], 56)), Finish::Silver, 0.8, g);
    let mut trim = (0..6).fold(Mesh::default(), |m, i| m.with(&boxed(at(1.066, 0.153, 0.198 + 0.0155 * i as f32), [0.0035, 0.0028, 0.044 - 0.002 * i as f32], 0.002)));
    trim.add(&hexes(&[[0.852, 0.240], [0.880, 0.308], [1.000, 0.312], [1.120, 0.284], [1.244, 0.262], [1.246, 0.186], [1.140, 0.166], [1.000, 0.164], [0.884, 0.170]].map(|p| at(p[0], 0.152, p[1])), x, 0.0040));
    b.inner("engine cover ribs", trim, Finish::Steel, 0.2, g);
    // barrel lying forward, with a water hose each way
    let mut rows = vec![[0.0, 1.0], [0.010, 1.0], [0.012, 0.6]];
    rows.extend(fins(0.014, 0.060, 4, 0.0040));
    rows.extend([[0.064, 1.0], [0.110, 0.95], [0.122, 0.80], [0.126, 0.0]]);
    b.lump("engine barrel", super::kit::column(at(0.850, -0.012, 0.250), at(-1.0, 0.0, 0.16), x, &rows, [0.050, 0.048, 2.6], [0.062, 0.060, 3.0]), Finish::Alloy, 7.0, g);
    b.inner("engine hoses", cable(&[at(0.760, -0.050, 0.310), at(0.720, -0.090, 0.330), at(0.640, -0.080, 0.226), at(0.420, -0.060, 0.226)], 0.0110).with(&cable(&[at(0.880, -0.092, 0.290), at(0.820, -0.120, 0.300), at(0.700, -0.070, 0.236), at(0.440, -0.030, 0.232)], 0.0110)), Finish::Rubber, 0.6, g);
    b.lump("engine air box", pod(&[[1.052, 0.128, 0.372, 0.020, 0.030, 0.026, 3.0], [1.062, 0.128, 0.372, 0.040, 0.050, 0.044, 4.0], [1.160, 0.128, 0.366, 0.044, 0.052, 0.048, 4.4], [1.262, 0.126, 0.354, 0.040, 0.044, 0.042, 4.0], [1.272, 0.126, 0.354, 0.020, 0.024, 0.024, 3.0]], 30, 64), Finish::Black, 1.6, g);
    b.lump("engine swing arm", casting(&[[0.786, 0.340], [0.784, 0.380], [0.830, 0.392], [0.900, 0.330], [0.880, 0.296], [0.840, 0.316]], -0.096, 0.096, 0.008, 0.0), Finish::Black, 2.0, g);
    b.bolt("frame rail ~", "engine swing arm", at(0.800, 0.106, 0.366), 34.0);
    b.bolt_once("frame cross tube", "engine swing arm", at(0.800, 0.0, 0.368), 34.0);
    b.bolt_once("engine belt case", "rear wheel casting", rear + x * 0.062, 60.0);
    b.bolt_once("engine belt case", "rear wheel casting", rear + x * 0.062 + at(0.0, 0.0, 0.030), 40.0);
    shock(b, "shock", at(1.226, 0.166, 0.270), at(1.190, 0.140, 0.580), 0.027, 0.0056, 7.0, Finish::Black, 1.8);
    b.bolt_once("engine belt case", "shock damper", at(1.226, 0.158, 0.270), 20.0);
    b.bolt_once("frame rail left", "shock damper", at(1.190, 0.122, 0.590), 20.0);
    // the pipe, and a flat-sided box of a silencer with a slotted shield
    b.inner("silencer pipe", pipe(&[at(0.775, -0.040, 0.215), at(0.790, -0.070, 0.176), at(0.880, -0.118, 0.158), at(1.010, -0.134, 0.176)], 0.0150), Finish::Steel, 0.8, "silencer");
    b.lump("silencer", pod(&[[0.990, -0.134, 0.184, 0.020, 0.026, 0.026, 2.4], [1.010, -0.136, 0.188, 0.036, 0.044, 0.042, 3.0], [1.080, -0.140, 0.208, 0.044, 0.062, 0.058, 3.8], [1.280, -0.144, 0.250, 0.046, 0.066, 0.062, 4.0], [1.420, -0.144, 0.280, 0.042, 0.058, 0.056, 3.8], [1.436, -0.144, 0.284, 0.028, 0.040, 0.040, 3.0], [1.440, -0.144, 0.285, 0.010, 0.014, 0.014, 2.4]], 50, 72), Finish::Black, 4.4, "silencer");
    let lie = |u: f32| 0.208 + 0.210 * (u - 1.080);
    let mut shield = outward(Mesh::grid(20, 60, |a, t| { let u = 1.090 + 0.290 * t; at(u, -0.196, lie(u) - 0.038 + 0.076 * a) }).thick(0.0016));
    for i in 0..4 {
        shield.add(&hex(at(1.110 + 0.250 * (i % 2) as f32, -0.197, lie(1.110 + 0.250 * (i % 2) as f32) + 0.026 * if i < 2 { 1.0 } else { -1.0 }), -x, 0.0044));
    }
    b.inner("silencer shield", shield, Finish::Chrome, 0.4, "silencer");
    b.inner("silencer slots", (0..7).fold(Mesh::default(), |m, i| { let u = 1.150 + 0.026 * i as f32; m.with(&boxed(at(u, -0.1972, lie(u)), [0.0008, 0.022, 0.0042], 0.0006)) }), Finish::Black, 0.02, "silencer");
    b.inner("silencer end", turned(at(1.434, -0.140, 0.276), at(1.0, 0.0, -0.1), &[[0.0, 0.0], [0.0, 0.0130], [0.024, 0.0130], [0.024, 0.0105], [0.004, 0.0105], [0.004, 0.0]], 28), Finish::Steel, 0.1, "silencer");
    b.bolt_once("engine case", "silencer", at(1.030, -0.110, 0.200), 14.0);
    b.bolt_once("engine case", "silencer", at(1.020, -0.110, 0.230), 14.0);
    b.inner("engine disc", disc(0.070, 0.030, 0.004, false).moved(at(1.000, -0.096, 0.236)), Finish::Steel, 0.4, g);
    b.rides("centre stand", pipe(&[at(0.842, 0.060, 0.150), at(0.930, 0.106, 0.104), at(1.030, 0.146, 0.098), at(1.052, 0.156, 0.102)], 0.0105).both().with(&rod(at(0.842, -0.070, 0.150), at(0.842, 0.070, 0.150), 0.0110)), Finish::Black, 1.6, "frame rail left");
    b.lump("radiator", boxed(at(0.300, 0.0, 0.330), [0.110, 0.060, 0.014], 0.004), Finish::Alloy, 1.6, "radiator");
    b.bolt_once("frame down tube", "radiator", at(0.284, 0.0, 0.330), 9.0);
}
