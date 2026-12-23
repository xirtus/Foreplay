// SPDX-License-Identifier: MPL-2.0
//! Houndstooth, second drawing: the same small saloon built to race, every outline laid out again
//! from measurements. The first one stays as it is in [`crate::houndstooth`]; engine, wheels and
//! running gear are shared with it.

use crate::chassis::Coupe;
use crate::hardtop::{Cabin, Cut, GAP};
use crate::houndstooth::wheels;
use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, boxed, rod, turned};
use crate::rig::Fix;
use crate::running::slant_four;
use crate::shape::{Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car { name: "houndstooth-v2", make, trim: Trim { seats: [0.072, 0.072, 0.077], ..crate::houndstooth::CAR.trim }, ..crate::houndstooth::CAR };

const FORM: Form = Form { skin: body, axle: 0.785, rear: 3.350, tail: 4.345 };
const TYRE: Tyre = Tyre { r: 0.3035, wide: 0.205, bead: 0.1905, hub: 0.296, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// How far the front falls back toward its corners: lamps, grille and bumper all follow it.
fn bow(y: f32) -> f32 { 0.100 * (y / 0.68).powi(2) + 0.120 * ease(0.66, 0.86, y) }
/// The front edge of the hood; it lifts over the two upright mouths.
fn lip(y: f32) -> f32 { 0.726 - 0.010 * (y / 0.64).powi(2) + 0.011 * ease(0.162, 0.144, y) }
/// The plane the grille lies in, leaning back toward its foot.
fn plane(y: f32, z: f32) -> f32 { 0.113 - (z - 0.553) * 0.21 + bow(y) }
fn nose(y: f32, z: f32) -> f32 {
    // chin, a ledge, the bumper, a step back to the grille, the lip of the hood
    glide(&[[0.10, 0.100], [0.140, 0.022], [0.155, 0.012], [0.215, 0.004], [0.300, 0.044], [0.319, 0.050], [0.396, 0.044], [0.408, 0.026], [0.420, 0.019], [0.500, 0.016], [0.522, 0.024], [0.532, 0.080], [0.540, 0.110], [0.553, 0.113], [0.722, 0.0775], [0.738, 0.071], [0.752, 0.078], [0.764, 0.098], [0.78, 0.160]], z) + bow(y)
}
fn tail(y: f32, z: f32) -> f32 {
    // the plate lies in a tray between the lamps
    let tray = 0.022 * ease(0.292, 0.272, y) * ease(0.556, 0.572, z) * ease(0.766, 0.752, z);
    glide(&[[0.19, 4.20], [0.225, 4.292], [0.250, 4.300], [0.300, 4.312], [0.390, 4.338], [0.460, 4.345], [0.505, 4.342], [0.526, 4.325], [0.537, 4.284], [0.556, 4.278], [0.590, 4.288], [0.700, 4.291], [0.780, 4.288], [0.900, 4.262], [0.930, 4.244], [0.955, 4.18]], z)
        - 0.034 * (y / 0.6).powi(2) - 0.085 * ease(0.63, 0.83, y) - tray
}
/// The crisp edge along the side.
fn crease(x: f32) -> f32 {
    glide(&[[0.0, 0.670], [0.20, 0.698], [0.40, 0.725], [0.60, 0.738], [0.80, 0.744], [1.36, 0.755], [2.40, 0.764], [3.35, 0.771], [4.30, 0.767]], x)
}
/// Where hood and boot lid end toward the wings.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.690], [0.15, 0.716], [0.25, 0.747], [0.40, 0.783], [0.60, 0.813], [0.80, 0.830], [1.00, 0.841], [1.30, 0.853], [1.45, 0.866], [2.00, 0.872], [2.60, 0.876], [3.30, 0.882], [3.60, 0.888], [3.90, 0.888], [4.20, 0.882], [4.30, 0.876]], x)
}
/// The top of the hood along the middle.
fn crown(x: f32) -> f32 {
    glide(&[[0.05, 0.735], [0.08, 0.752], [0.12, 0.776], [0.20, 0.807], [0.30, 0.832], [0.40, 0.849], [0.60, 0.874], [0.80, 0.892], [1.00, 0.908], [1.15, 0.920], [1.30, 0.930]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let edge = shoulder(x);
    let hood = {
        // the middle of the hood stands up between two folds that run in to the grille
        let fold = glide(&[[0.05, 0.142], [0.30, 0.186], [0.70, 0.240], [1.15, 0.276]], x);
        let rise = (crown(x) - edge) * (1.0 - (y / 0.66).min(1.0).powf(2.3));
        rise + (0.0055 * ease(fold + 0.013, fold - 0.013, y) - 0.0055) * ease(0.10, 0.32, x) * ease(1.24, 1.12, x)
    } * ease(1.75, 1.45, x);
    let lid = (0.022 * ease(0.668, 0.652, y) + 0.034 * (1.0 - (y / 0.65).min(1.0).powi(2))) * ease(3.62, 3.84, x);
    edge + hood + lid
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.640], [0.12, 0.684], [0.20, 0.712], [0.30, 0.740], [0.45, 0.764], [0.65, 0.778], [0.90, 0.786], [1.40, 0.792], [2.00, 0.797], [2.80, 0.800], [3.35, 0.800], [3.80, 0.793], [4.10, 0.779], [4.35, 0.760]], x);
    let k = crease(x);
    let d = z - k;
    let fall = if d > 0.0 { -0.10 * d - 5.4 * d * d } else { glide(&[[0.06, -0.060], [0.13, -0.034], [0.20, -0.022], [0.282, -0.014], [0.295, -0.003], [0.42, -0.001], [0.56, 0.0], [0.68, -0.001], [0.78, -0.004]], z) };
    // the wings swell over the wheels: up along the edge, then slanting down to the foot of the door
    let swell = |a: f32, w: f32, ends: [f32; 2], low: [f32; 2]| {
        let slant = [ends[0] - (x - a) * w, z];
        let along = ((slant[0]) * (low[1] - low[0]) - (slant[1] - low[0]) * (ends[0] - ends[1])) / (low[1] - low[0]).hypot(ends[0] - ends[1]);
        // a soft shoulder down the slant, a crisper one along the edge; the skirt takes over below
        let foot = if (x - a) * w > 0.31 { ease(0.285, 0.345, z) } else { 1.0 };
        ease(0.0, 0.125, along) * ease(0.0, 0.050, k - 0.012 - z) * foot
    };
    let out = 0.043 * swell(FORM.axle, 1.0, [0.640, 0.300], [0.300, 0.735]).max(swell(FORM.rear, -1.0, [0.800, 0.320], [0.300, 0.755]));
    let fade = ease(0.12, 0.42, x) * ease(4.36, 4.02, x);
    let bump = 0.010 * ease(0.534, 0.520, z) * (ease(0.50, 0.40, x) + ease(3.64, 3.74, x));
    let skirt = 0.022 * ease(0.292, 0.272, z) * ease(1.05, 1.12, x) * ease(3.05, 2.98, x);
    plan + fall + out * fade + bump + skirt
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.70, 1.300], [1.84, 1.338], [1.95, 1.354], [2.20, 1.366], [2.50, 1.371], [2.80, 1.368], [3.05, 1.359], [3.17, 1.346], [3.30, 1.320]], x)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.64).abs();
    let screen = (z - 0.860 - (x - 1.153 - 0.125 * k.powf(2.3)) * 0.690) * 0.82;
    let over = (z - roof_line(x) + 0.040 * k.powi(3)) * 0.98;
    let back = (z - 1.338 + (x - 3.190 + 0.045 * k.powi(2)) * 0.690) * 0.82;
    let side = (y - 0.7225 + (z - 0.885) * 0.345 + 0.020 * ((z - 1.08) / 0.2).powi(2)) * 0.94;
    smooth_max(smooth_max(smooth_max(over, back, 0.020), screen, 0.018), side, 0.026)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.80;
    let shell = smooth_max((q.y - flank(q.x, q.z)) * 0.92, (q.z - deck(q.x, q.y)) * 0.97, 0.018);
    let shell = smooth_max(shell, ends, 0.012);
    if q.z < 0.75 || q.x < 1.0 || q.x > 4.0 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.010) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.50 { return 0.3; }
    let hole = |a: f32| if q.z < 0.296 { (q.x - a).abs() - 0.341 - 0.10 * (0.296 - q.z) } else { (q.x - a).hypot(q.z - 0.296) - 0.341 };
    hole(FORM.axle).min(hole(FORM.rear))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.140], [0.44, 0.150], [1.10, 0.165], [2.0, 0.165], [3.05, 0.170], [3.68, 0.205], [4.1, 0.226], [4.4, 0.232]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.55).max(q.z - 0.5315).min((q.x - 0.150 - bow(q.y)).max(q.z - lip(q.y)).max(q.y - 0.688))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.5 { return 1.0; }
    let face = 4.180 - 0.034 * (q.y / 0.6).powi(2) - 0.085 * ease(0.63, 0.83, q.y) - q.x;
    (3.60 - q.x).max(q.z - 0.5345).min(face.max(q.z - 0.776).max(-boot(q) + GAP)).max(-0.3)
}
fn hood_end(y: f32) -> f32 { 1.150 + 0.150 * (y / 0.64).abs().powf(2.3) }
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.5 { return 1.0; }
    (q.x - hood_end(q.y)).max(q.y - glide(&[[0.10, 0.632], [0.50, 0.656], [1.00, 0.678], [1.35, 0.690]], q.x)).max(lip(q.y) + 0.0012 - q.z)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.6 { return 1.0; }
    (hood_end(q.y) - q.x).max(q.y - 0.690).max(q.x - 1.48)
}
/// The door wears a frame round its glass; this is the line under the gutter.
const FRAME: [[f32; 2]; 4] = [[1.424, 0.880], [1.872, 1.280], [1.950, 1.302], [2.592, 1.314]];
fn door(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[1.392, 0.292], [1.374, 0.50], [1.371, 0.72], [1.386, 0.82], FRAME[0], FRAME[1], FRAME[2], FRAME[3], [2.582, 1.08], [2.574, 0.88], [2.572, 0.292]], 0.006)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    (1.120 - q.x).max(q.x - 3.010).max(q.z - 0.288)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.25 || q.x > 4.00 { return 0.3; }
    let line = glide(&[[1.25, 0.874], [2.58, 0.886], [3.10, 0.894], [3.36, 0.906], [3.45, 0.930], [3.55, 0.948], [3.9, 0.960]], q.x);
    (line - q.z).min((q.x - 3.775 + 0.045 * (q.y / 0.64).powi(2)).max(q.y - 0.62).max(0.90 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.5 || q.x > 4.0 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.62, -0.7], [3.846, 0.662], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 3.6 || q.z < 0.54 { return 1.0; }
    // the lid runs over the edge and down between the lamps
    let top = square(q.x, q.y, [3.846, -0.7], [4.60, 0.660], 0.006).max(0.768 - q.z);
    let face = (q.y - 0.297).max(0.554 - q.z).max(4.14 - q.x);
    top.min(face)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.86 || q.x > 2.1 || q.x < 1.0 { return 1.0; }
    poly(q.x - 0.125 * (q.y / 0.64).abs().powf(2.3), q.y, &[[1.272, -0.1], [1.272, 0.650], [1.808, 0.512], [1.808, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x < 2.9 { return 1.0; }
    poly(q.x + 0.045 * (q.y / 0.64).powi(2), q.y, &[[3.222, -0.1], [3.222, 0.500], [3.742, 0.612], [3.742, -0.1]], 0.030)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.478, 0.892], [1.898, 1.248], [1.955, 1.270], [2.545, 1.281], [2.444, 0.898]], 0.012)
}
const PANE: [[f32; 2]; 9] = [[2.646, 1.281], [3.030, 1.272], [3.090, 1.248], [3.195, 1.148], [3.300, 1.038], [3.350, 0.978], [3.365, 0.938], [3.356, 0.902], [2.622, 0.897]];
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &PANE, 0.010)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.255, wall: 1.150, post: 2.555, seat: 2.960, back: 4.150, floor: 0.215, cowl: 0.832, belt: 0.872, boot: 0.420,
            pillar: [[1.440, 0.680, 0.905], [1.640, 0.612, 1.090], [1.815, 0.545, 1.255]], quarter: [[3.030, 0.550, 1.285], [3.270, 0.605, 1.120], [3.560, 0.645, 0.940]],
            rails: 0.385, track: [1.412, 1.434], tyre: TYRE, kg: 0.70, brow: 0.655, bumpers: [[0.095, 0.400, 0.440], [4.300, 0.400, 0.430]],
        },
        cell: 0.0080, wide: 0.88, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter,
        vent: None, over: Finish::Paint, bright: false, behind: None, bed: None, cloth: (mild, 0.8),
    }
}

/// The five and three quarter inch lamps: outer, inner.
const LAMPS: [[f32; 2]; 2] = [[0.566, 0.640], [0.396, 0.641]];
const LENS: f32 = 0.0730;

fn face(b: &mut Bench, nose: &Mesh, all: &Mesh) {
    let steel = mild();
    // the black band runs right up to the hood
    let mouth = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[-0.1, 0.5530], [0.648, 0.5530], [0.670, 0.5700], [0.6735, 0.6200], [0.658, 0.6850], [0.640, 0.7300], [0.60, 0.760], [-0.1, 0.760]], 0.008).max(0.540 - q.z) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5335 - p.y).drop(mouth), 0.002, 0.012).both(), Finish::Paint, 0.9, 4.0, &steel);
    // the bumper: one skin from arch to arch, chin and all
    let ahead = |q: Vec3| q.x - 0.42;
    let intake = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.1, 0.302], [0.218, 0.364], 0.006).max(ahead(q)) };
    let fog = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.474, 0.320], [0.644, 0.398], 0.006).max(ahead(q)) };
    let turn = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.486, 0.438], [0.636, 0.502], 0.006).max(ahead(q)) };
    let skin = nose.keep(|p| p.y - 0.5295).drop(intake).drop(fog).drop(turn);
    b.sheet("front bumper", fold(skin, 0.002, 0.016).both(), Finish::Paint, 3.0, 6.5, &plastic());
    let hole = |z: &dyn Fn(Vec3) -> f32, both: bool| { let m = nose.keep(z); if both { rim_of(&m.both(), 400) } else { rim_of(&m, 140) } };
    b.rides("intake", funnel(&hole(&intake, true), c(0.0, 0.0, 0.333), [0.01, 0.03], Vec3::NEG_Z, 0.002, 0.090), Finish::Black, 0.4, "front bumper");
    b.rides("intake back", Mesh::grid(4, 40, |s, t| { let y = 0.23 * (2.0 * t - 1.0); c(0.150 + bow(y.abs()), y, 0.290 + 0.090 * s) }), Finish::Black, 0.3, "front bumper");
    for (n, z, at, f) in [("fog lamp", &fog as &dyn Fn(Vec3) -> f32, [0.559f32, 0.359f32, 0.085, 0.039], Finish::LampGlass), ("turn lamp", &turn, [0.561, 0.470, 0.075, 0.032], Finish::AmberLens)] {
        let [y0, z0, hy, hz] = at;
        let at = FORM.front(y0, z0, 0.0);
        let clear = n == "fog lamp";
        // the lamp stands back in its opening, in a black box
        let sunk = if clear { 0.016 } else { 0.004 };
        b.rides(&format!("{n} box ~"), funnel(&hole(z, false), at, [0.0, 0.05], Vec3::NEG_Z, 0.001, 0.060), Finish::Black, 0.2, "front bumper");
        let lean = 0.100 * 2.0 * y0 / 0.68f32.powi(2);
        let put = |y: f32, z: f32, d: f32| at + Vec3::new(y, z, -d - lean * y);
        let (wy, wz) = (hy - if clear { 0.009 } else { 0.003 }, hz - if clear { 0.007 } else { 0.003 });
        let bowl = Mesh::grid(20, 36, |s, t| { let (u, v) = (2.0 * t - 1.0, 2.0 * s - 1.0); put(wy * u, wz * v, sunk + 0.006 + 0.040 * (1.0 - u.powi(4).max(v.powi(4)))) });
        b.rides(&format!("{n} bowl ~"), bowl, Finish::Mirror, 0.2, "front bumper");
        // fine upright ribs pressed in the glass
        let lens = Mesh::grid(24, 150, |s, t| {
            let (u, v) = (2.0 * t - 1.0, 2.0 * s - 1.0);
            let edge = 0.006 * (u.abs().powi(16) + v.abs().powi(10)).min(1.0);
            put(wy * u, wz * v, sunk + edge + 0.0010 * ((t * TAU * 24.0).sin() * 0.5 + 0.5) * ease(1.0, 0.92, u.abs()) * ease(1.0, 0.85, v.abs()))
        });
        b.rides(&format!("{n} glass ~"), lens, f, 0.2, "front bumper");
        let ring = |g: f32, d: f32| (0..100).map(|i| { let (sn, cs) = (i as f32 / 100.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.12); put((wy + g) * e(cs), (wz + g) * e(sn), d) }).collect::<Vec<_>>();
        b.rides(&format!("{n} frame ~"), bead(&ring(0.0015, sunk), 0.0028, 0.0035, true), Finish::Black, 0.05, "front bumper");
    }
    // rubber along the bumper, broken by lamp and plate
    let strip = |from: f32, to: f32, x: f32| all.keep(move |p| { let q = r(p); (0.462 - q.z).max(q.z - 0.494).max(from - q.y).max(q.y - to).max(q.x - x) }).offset(0.004).hem(0.0025, 0.007, |_| true);
    let mut rub = strip(0.262, 0.480, 0.3);
    rub.add(&strip(0.642, 1.0, 0.420));
    b.rides("front bumper strip", rub.both(), Finish::Rubber, 0.6, "front bumper");
    b.rides("front plate", boxed(c(0.004, 0.0, 0.444), [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "front bumper");
    // the band behind: slats all the way across, lamps standing in them
    b.stage = 8;
    let deep = |y: f32, z: f32| plane(y.abs(), z);
    b.sheet("grille surround", funnel(&hole(&mouth, true), c(0.0, 0.0, 0.640), [0.004, 0.012], Vec3::NEG_Z, 0.001, 0.050), Finish::Black, 1.5, 1.2, &plastic());
    b.sheet("grille", Mesh::grid(16, 120, |s, t| { let (y, z) = (0.664 * (2.0 * t - 1.0), 0.550 + 0.176 * s); c(deep(y, z) + 0.052, y, z) }), Finish::Black, 2.0, 1.4, &plastic());
    let mut fins = Mesh::default();
    for i in 0..8 {
        let z = 0.5685 + 0.0205 * i as f32;
        let end = glide(&[[0.55, 0.655], [0.62, 0.664], [0.685, 0.648], [0.73, 0.630]], z);
        // between the lamps there is room for short pieces only
        let mut spans = vec![[0.125f32, end]];
        for [y, h] in LAMPS {
            let w = (0.0840f32.powi(2) - (z - h).powi(2)).max(0.0).sqrt();
            if w > 0.0 {
                spans = spans.into_iter().flat_map(|[a, e]| [[a, e.min(y - w)], [a.max(y + w), e]]).filter(|[a, e]| e - a > 0.004).collect();
            }
        }
        for [a, e] in spans {
            for s in [1.0f32, -1.0] {
                fins.add(&bead(&(0..=20).map(|j| { let y = a + (e - a) * j as f32 / 20.0; c(deep(y, z) + 0.014, y * s, z) }).collect::<Vec<_>>(), 0.010, 0.0042, false));
            }
        }
    }
    b.rides("grille slats", fins, Finish::Black, 0.6, "grille");
    for (n, [y, z]) in ["outer headlamp", "inner headlamp"].iter().zip(LAMPS) {
        let p = c(deep(y, z) + 0.012, y, z);
        b.rides(&format!("{n} bowl ~"), turned(p - Vec3::Z * 0.058, Vec3::Z, &[[0.0, 0.0], [0.004, LENS * 0.34], [0.020, LENS * 0.70], [0.042, LENS * 0.92], [0.056, LENS * 0.98]], 60).flipped(), Finish::Mirror, 0.3, "grille");
        b.rides(&format!("{n} bulb ~"), turned(p - Vec3::Z * 0.054, Vec3::Z, &[[0.0, 0.0075], [0.024, 0.0075], [0.029, 0.005], [0.030, 0.0]], 20), Finish::Silver, 0.05, "grille");
        // the glass: a shallow dome, pressed into upright flutes that change from field to field
        b.rides(&format!("{n} glass ~"), Mesh::grid(60, 260, |a, t| {
            let (sn, cs) = (t * TAU).sin_cos();
            let (u, v) = (LENS * 0.975 * a * cs, LENS * 0.975 * a * sn);
            let field = if v.abs() < 0.022 { 0.0052 } else { 0.0084 };
            let flute = 0.0011 * (u / field * TAU).sin().abs() * ease(1.0, 0.94, a) * ease(0.0, 0.006, (v.abs() - 0.022).abs());
            p + Vec3::new(u, v, 0.0135 * (1.0 - a * a) - flute)
        }), Finish::LampGlass, 0.5, "grille");
        b.rides(&format!("{n} ring ~"), turned(p - Vec3::Z * 0.006, Vec3::Z, &[[0.0, LENS * 1.05], [0.008, LENS * 1.045], [0.011, LENS * 1.01], [0.009, LENS * 0.970], [0.0, LENS * 0.960]], 72), Finish::Chrome, 0.2, "grille");
        // a black collar carries each lamp
        b.rides(&format!("{n} collar ~"), turned(c(deep(y, z) + 0.050, y, z), Vec3::Z, &[[0.0, LENS * 1.12], [0.030, LENS * 1.13], [0.038, LENS * 1.115], [0.036, LENS * 1.08], [0.0, LENS * 1.07]], 80), Finish::Black, 0.1, "grille");
    }
    // two upright mouths in bright frames, a little wider at the top
    let mut rings = Mesh::default();
    let mut bars = Mesh::default();
    let mut walls = Mesh::default();
    let (z0, z1) = (0.5480f32, 0.7230f32);
    let outer = |z: f32| glide(&[[0.548, 0.118], [0.590, 0.128], [0.650, 0.134], [0.723, 0.138]], z);
    for s in [1.0f32, -1.0] {
        let ring = |grow: f32, x: f32| (0..120).map(|i| {
            let (sn, cs) = (i as f32 / 120.0 * TAU).sin_cos();
            let e = |v: f32| v.signum() * v.abs().powf(0.24);
            let z = 0.5 * (z0 + z1) + (0.5 * (z1 - z0) + grow) * e(sn);
            let (a, w) = (0.0095 - grow, outer(z) + grow);
            let y = a + (w - a) * 0.5 * (1.0 + e(cs));
            c(plane(y, z.min(0.70)) + x - 0.21 * (z - 0.70).max(0.0), s * y, z)
        }).collect::<Vec<_>>();
        rings.add(&bead(&ring(0.0, -0.016), 0.0068, 0.0060, true));
        let (a, z) = (ring(0.002, -0.014), ring(-0.004, 0.050));
        let w = Mesh::grid(4, 120, |u, t| { let i = (t * 120.0).round() as usize % 120; a[i].lerp(z[i], u) });
        walls.add(&if s > 0.0 { w } else { w.flipped() });
        for i in 0..8 {
            let t = (i as f32 + 0.8) / 8.6;
            let l: Vec<Vec3> = (0..=10).map(|j| { let z = z0 + 0.006 + (z1 - z0 - 0.012) * j as f32 / 10.0; let y = 0.0095 + (outer(z) - 0.0095) * t; c(plane(y, z) + 0.002, s * y, z) }).collect();
            bars.add(&beam(&l, 0.0016, 0.014));
        }
    }
    b.rides("kidney rings", rings, Finish::Chrome, 0.4, "nose panel");
    b.rides("kidney walls", walls, Finish::Black, 0.3, "nose panel");
    b.rides("kidney bars", bars, Finish::Black, 0.3, "nose panel");
    b.sheet("bumper beam", beam(&[c(0.215, -0.60, 0.430), c(0.110, 0.0, 0.430), c(0.215, 0.60, 0.430)], 0.018, 0.040), Finish::Under, 2.0, 7.5, &hot());
    for (x, y, reach, kn) in [("bumper beam", "front bumper bracket ~", 0.12, 16.0), ("front bumper", "bumper beam", 0.14, 3.0), ("front bumper", "front wing ~", 0.03, 2.5), ("front bumper", "nose panel", 0.05, 2.5), ("nose panel", "front wing ~", 0.04, 5.0), ("nose panel", "radiator support", 0.18, 6.0), ("grille surround", "nose panel", 0.03, 2.5), ("grille", "grille surround", 0.05, 2.5)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, tail_skin: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.299, 0.592], [1.0, 0.756], 0.008).max(4.188 - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail_skin.keep(|p| 0.5365 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    // the bumper is cut away over the pipes
    let pipes = |p: Vec3| square(p.x, p.y, [0.338, 0.0], [0.482, 0.268], 0.030);
    b.sheet("rear bumper", tail_skin.keep(|p| p.y - 0.5325).both().drop(pipes).hem(0.002, 0.016, |_| true), Finish::Paint, 3.0, 7.0, &plastic());
    let strip = all.keep(|p| { let q = r(p); (0.462 - q.z).max(q.z - 0.494).max(3.760 - q.x) });
    b.rides("rear bumper strip", strip.offset(0.004).hem(0.0025, 0.007, |p| p.x > 1e-4).both(), Finish::Rubber, 0.6, "rear bumper");
    b.sheet("rear bumper beam", beam(&[c(4.180, -0.58, 0.430), c(4.270, 0.0, 0.430), c(4.180, 0.58, 0.430)], 0.018, 0.040), Finish::Under, 2.0, 7.0, &hot());
    // a lip hanging under the bumper
    b.rides("rear lip", bead(&(0..=60).map(|i| { let y = 0.68 * (i as f32 / 30.0 - 1.0); c(tail(y.abs(), 0.245) - 0.010, y, 0.236) }).collect::<Vec<_>>(), 0.030, 0.006, false).drop(|p| pipes(p) - 0.002), Finish::Paint, 0.5, "rear bumper");
    // from the plate outward: clear, red in two fields, and amber round the corner
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.017).hem(0.002, 0.003, |_| true), Finish::White, 2.0, 1.2, &plastic());
    let ribs = |m: Mesh, up: bool| m.refine(0.004).map(|p| {
        // fine ribs pressed on the inside
        let fine = if up { (r(p).y * 520.0).sin() } else { (p.y * 520.0).sin() } * 0.5 + 0.5;
        p - FORM.out(p) * (0.0011 * fine)
    });
    for (n, a, z, f, up) in [("reversing lamp ~", 0.302f32, 0.3585f32, Finish::LampGlass, true), ("rear fog lamp ~", 0.3600, 0.4985, Finish::RedLens, false), ("tail lamp ~", 0.5000, 0.6335, Finish::RedLens, true), ("rear turn lamp ~", 0.6350, 1.2, Finish::AmberLens, false)] {
        let piece = glow.keep(|p| { let q = r(p); (a - q.y).max(q.y - z).max(square(q.y, q.z, [0.301, 0.5955], [1.0, 0.7525], 0.008)).max(4.192 - q.x) });
        b.rides(n, ribs(piece.offset(0.003), up).hem(0.0025, 0.012, |_| true), f, 0.3, "tail lamp housing ~");
    }
    let mut rows = Mesh::default();
    for z in [0.647f32, 0.702] {
        rows.add(&glow.keep(|p| ((p.y - z).abs() - 0.0009).max(0.302 - r(p).y)).offset(0.0036));
    }
    b.rides("tail lamp lines ~", rows, Finish::Black, 0.02, "tail lamp housing ~");
    b.rides("tail lamp gasket ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 300), 0.0026, 0.0028, true), Finish::Rubber, 0.1, "tail panel");
    let plate = FORM.back(0.0, 0.640, 0.005);
    b.rides("rear plate", boxed(plate, [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "boot lid");
    b.rides("plate lamps", boxed(FORM.back(0.12, 0.750, 0.006), [0.030, 0.007, 0.010], 0.004).both(), Finish::Black, 0.1, "boot lid");
    b.rides("boot lock", turned(FORM.back(0.0, 0.728, -0.004), Vec3::NEG_Z, &[[0.0, 0.013], [0.006, 0.012], [0.008, 0.0]], 28), Finish::Black, 0.1, "boot lid");
    // the wing: a thin blade right across, its ends spreading forward along the lid as they come down
    let mut half = vec![[0.0f32, 1.018]];
    half.extend([[0.30, 1.017], [0.50, 1.013], [0.575, 1.006], [0.606, 0.988], [0.628, 0.955], [0.640, 0.926], [0.644, 0.912]]);
    let mut l: Vec<Vec3> = half.iter().skip(1).rev().map(|p| Vec3::new(-p[0], p[1], 0.0)).collect();
    l.extend(half.iter().map(|p| Vec3::new(p[0], p[1], 0.0)));
    let l = path(&l, 0.012);
    let foil = 44;
    let wing = Mesh::grid(l.len() - 1, foil, |s, t| {
        let i = (s * (l.len() - 1) as f32).round() as usize;
        let (p, d) = (l[i], (l[(i + 1).min(l.len() - 1)] - l[i.saturating_sub(1)]).normalize());
        // across the blade: up in the middle, outward at the ends
        let up = Vec3::new(-d.y, d.x, 0.0);
        let foot = ease(0.995, 0.915, p.y);
        let bend = 0.030 * (p.x / 0.6).powi(2);
        let (from, to) = (4.108 - 0.150 * foot - bend, 4.268 - 0.018 * foot - bend);
        let (sn, cs) = (t * TAU).sin_cos();
        // round ahead, sharp behind
        let u = 0.5 + 0.5 * cs;
        let thick = 0.0125 * sn * (1.0 - u).powf(0.35).max(0.16) * (1.0 - 0.25 * foot);
        let rise = (u - 0.45) * 0.048 * (1.0 - foot);
        let q = p + up * thick + Vec3::Y * rise;
        c(from + (to - from) * u, q.x, q.y)
    });
    b.rides("tail wing", wing, Finish::Paint, 3.2, "boot lid");
    for (x, y, reach, kn) in [("rear bumper beam", "rear bumper bracket ~", 0.12, 16.0), ("rear bumper", "rear bumper beam", 0.14, 3.0), ("rear bumper", "quarter panel ~", 0.03, 2.5), ("rear bumper", "tail panel", 0.05, 2.5), ("tail panel", "quarter panel ~", 0.03, 6.0), ("tail panel", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail panel", 0.05, 2.5)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    b.stage = 6;
    let at = |x: f32, z: f32, o: f32| FORM.side(x, z, o);
    // flat black pull with its push button, lock below
    let pull = beam(&[at(2.330, 0.800, 0.006), at(2.352, 0.800, 0.013), at(2.430, 0.801, 0.014), at(2.468, 0.801, 0.012)], 0.005, 0.014);
    let button = boxed(at(2.488, 0.801, 0.008), [0.007, 0.013, 0.013], 0.004);
    b.rides("door handle ~", pull.with(&button).with(&k.plate(all, |q| square(q.x, q.z, [2.322, 0.784], [2.506, 0.818], 0.008).max(0.6 - q.y), 0.0015)).with(&turned(at(2.470, 0.752, 0.0), Vec3::X, &[[0.0, 0.010], [0.003, 0.009], [0.004, 0.0]], 24)), Finish::Black, 0.4, "front door ~");
    // the mirror: a square shell on a broad foot
    let foot = at(1.520, 0.925, 0.0);
    let m = Vec3::new(0.800, 0.962, FORM.axle - 1.600);
    let shell = Mesh::grid(30, 64, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let e = (s.abs().powf(5.0) + c.abs().powf(5.0)).powf(-0.2);
        let q = (1.0 - a.powf(2.6)).max(0.0).sqrt();
        // it leans: narrower toward the foot of its inner side
        let (u, v) = (c * e * q, s * e * q);
        m + Vec3::new(0.090 * u, (0.061 + 0.010 * u) * v + 0.006 * u, 0.092 * a - 0.012 * u)
    });
    let neck = Mesh::grid(10, 40, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let (p, q) = (foot + Vec3::new(-0.004, 0.022 * s, 0.052 * c), m + Vec3::new(-0.068, 0.004 + 0.040 * s, 0.054 + 0.030 * c));
        p.lerp(q, a) - Vec3::Y * 0.010 * (a * (1.0 - a) * 4.0)
    });
    b.rides("door mirror ~", shell.with(&neck), Finish::Paint, 0.9, "front door ~");
    let rim: Vec<Vec3> = (0..80).map(|i| { let (s, c) = (i as f32 / 80.0 * TAU).sin_cos(); let e = (s.abs().powf(5.0) + c.abs().powf(5.0)).powf(-0.2); let (u, v) = (c * e, s * e); m + Vec3::new(0.088 * u, (0.060 + 0.010 * u) * v + 0.006 * u, -0.001 - 0.012 * u) }).collect();
    b.rides("mirror rim ~", Mesh::grid(6, 80, |a, t| {
        let p = rim[(t * 80.0).round() as usize % 80];
        let (o, k) = (Vec3::Z * (0.006 - 0.012 * (a * std::f32::consts::PI).sin()), 1.025 - 0.095 * a);
        m + (p - m) * Vec3::new(k, k, 1.0) + o
    }).flipped(), Finish::Black, 0.05, "front door ~");
    b.rides("mirror glass ~", Mesh::grid(12, 60, |a, t| { let i = (t * 60.0) * 80.0 / 60.0; let p = rim[i.round() as usize % 80]; (m + Vec3::Z * 0.001).lerp(p + Vec3::Z * 0.002, a * 0.985) }).flipped(), Finish::Mirror, 0.1, "front door ~");
    // window frames, gutter and post are black; the sail carries the mirror
    let chip = |z: &dyn Fn(Vec3) -> f32, off: f32| k.plate(all, z, off);
    b.rides("window frame ~", chip(&|q| (door(q) + 0.0005).max(-glass(q) - 0.002).max(0.886 - q.z).max(0.4 - q.y), 0.0012), Finish::Black, 0.8, "front door ~");
    b.rides("mirror sail ~", chip(&|q| poly(q.x, q.z, &[[1.440, 0.890], [1.560, 0.985], [1.580, 0.890]], 0.002).max(0.4 - q.y), 0.0030), Finish::Black, 0.1, "front door ~");
    let round = |q: Vec3| poly(q.x, q.z, &[[2.5935, 0.886], [2.6055, 1.315], [3.060, 1.306], [3.118, 1.280], [3.222, 1.176], [3.330, 1.062], [3.384, 0.990], [3.398, 0.938], [3.388, 0.886]], 0.008);
    b.rides("quarter window frame ~", chip(&|q| round(q).max(-quarter(q) - 0.002).max(0.4 - q.y), 0.0012), Finish::Black, 0.4, "quarter panel ~");
    // the same frames from inside
    let lined = |z: &dyn Fn(Vec3) -> f32| all.keep(|p| z(r(p))).offset(-0.0245).flipped();
    b.rides("window frame trim ~", lined(&|q| (door(q) - 0.012).max(-glass(q) - 0.005).max(0.870 - q.z).max(0.4 - q.y)), Finish::Black, 0.4, "front door ~");
    b.rides("quarter trim ~", lined(&|q| round(q).max(-quarter(q) - 0.004).max(0.4 - q.y)), Finish::Black, 0.4, "quarter panel ~");
    b.rides("screen foot trim", all.keep(|p| { let q = r(p); (screen(q) - 0.034).max(-screen(q) - 0.005).max(q.z - 0.965).max(q.x - 1.6) }).offset(-0.0245).both().flipped(), Finish::Black, 0.3, "scuttle panel");
    let gutter = k.along(&[[1.412, 0.884], [1.640, 1.090], [1.866, 1.294], [1.948, 1.316], [2.300, 1.326], [2.700, 1.327], [3.066, 1.318], [3.128, 1.292], [3.234, 1.186], [3.342, 1.072], [3.400, 0.994], [3.414, 0.938], [3.404, 0.884]], 0.003);
    b.rides("roof gutter ~", bead(&gutter, 0.0055, 0.0050, false), Finish::Black, 0.8, "roof");
    b.rides("belt strip ~", bead(&k.along(&[[1.450, 0.887], [2.000, 0.8885], [2.560, 0.891]], 0.002), 0.0055, 0.0040, false), Finish::Black, 0.3, "front door ~");
    b.rides("repeater ~", chip(&|q| square(q.x, q.z, [1.190, 0.640], [1.250, 0.664], 0.005).max(0.6 - q.y), 0.004), Finish::Amber, 0.05, "front wing ~");
    let m = at(3.815, 0.690, 0.0);
    let hatch: Vec<Vec3> = (0..72).map(|i| { let (s, c) = (i as f32 / 72.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.35); let r = r(m); at(r.x + 0.074 * e(c), r.z + 0.072 * e(s), 0.0004) }).map(flip).collect();
    b.rides("fuel flap gap", bead(&hatch, 0.0014, 0.0010, true), Finish::Black, 0.05, "quarter panel right");
    let mut vents = Mesh::default();
    for s in [1.0f32, -1.0] {
        for i in 0..30 {
            let y = 0.06 + 0.0150 * i as f32;
            let x = hood_end(y) + 0.022;
            let (p, q) = (FORM.top(x, y, 0.0005), FORM.top(x + 0.030, y, 0.0005));
            vents.add(&beam(&[Vec3::new(p.x * s, p.y, p.z), Vec3::new(q.x * s, q.y, q.z)], 0.0042, 0.0008));
        }
    }
    b.stage = 7;
    b.rides("scuttle vents", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.46, 0.012], [-0.08, 0.075]], [[-0.06, 0.012], [-0.56, 0.100]]], |y, h| {
        let p = FORM.top(1.255 + 0.125 * (y / 0.64f32).abs().powf(2.3) + 0.82 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
}

fn flip(p: Vec3) -> Vec3 { Vec3::new(-p.x, p.y, p.z) }

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.40, -0.92).normalize();
    k.furnish(b, &Cabin {
        seat: [1.790, 0.345, 0.500],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.250, tall: 0.540, lean: 0.190, sewn: Sewn::Across, rest: Rest::OnPosts, hug: 0.050, kg: 18.0 },
        back: [2.530, 0.500],
        dash: &[[1.322, 0.898], [1.400, 0.906], [1.500, 0.902], [1.578, 0.888], [1.600, 0.866], [1.588, 0.840], [1.566, 0.805], [1.556, 0.715], [1.568, 0.675], [1.588, 0.645], [1.578, 0.600], [1.510, 0.560], [1.420, 0.545]],
        dash_wide: 0.655, dash_finish: Finish::Leather,
        helm: Helm { at: c(1.748, 0.345, 0.862), axis, r: 0.185, grip: 0.0150, spokes: &[0.0, 2.05, -2.05], broad: 0.030, slot: false, flat: 0.0, rim: Finish::Leather, arms: Finish::Leather, pad: 0.075 },
        pedals: 3,
    });
    let on = |y: f32, z: f32, d: f32| c(1.566 - (0.805 - z) * 0.05 + 0.035 * (y / 0.655f32).powi(4) + d, y, z);
    // the hood over the dials: a flat top with slanting shoulders, one of them running on into the
    // middle of the dash
    let brow = |y: f32| glide(&[[0.080, 0.884], [0.150, 0.905], [0.225, 0.940], [0.250, 0.946], [0.440, 0.946], [0.470, 0.940], [0.555, 0.900], [0.605, 0.876]], y);
    let hood = Mesh::grid(34, 90, |s, t| {
        let y = 0.080 + 0.525 * t;
        // up from the top of the dash, over, and a short way down and back in at the front
        let [x, k] = [glide(&[[0.0, 1.400], [0.70, 1.650], [0.80, 1.662], [0.90, 1.656], [1.0, 1.628]], s), glide(&[[0.0, 0.0], [0.45, 0.80], [0.70, 1.0], [0.80, 0.99], [0.90, 0.80], [1.0, 0.66]], s)];
        let foot = 0.872;
        c(x - 0.018 * ((y - 0.345) / 0.26).powi(2), y, foot + (brow(y) - foot) * k)
    });
    b.rides("dial hood", hood, Finish::Leather, 1.0, "dash");
    // dials in one grey panel under it, warning lights in a row along its foot
    let lean = Vec3::new(0.0, 0.22, -0.97).normalize();
    let panel = |y: f32, z: f32, d: f32| c(1.611 - (z - 0.83) * 0.25 + d, y, z);
    b.rides("dial panel", Mesh::grid(20, 60, |s, t| { let y = 0.140 + 0.410 * t; panel(y, 0.765 + (brow(y) - 0.012 - 0.765) * s, 0.0) }), Finish::Under, 0.8, "dash");
    let face = |y: f32, z: f32, r: f32, reads: f32| Dial { at: panel(y, z, 0.004), r, reads };
    dials(b, "dials", &[face(0.403, 0.856, 0.050, 0.06), face(0.292, 0.856, 0.050, 0.10), face(0.490, 0.842, 0.028, 0.60), face(0.205, 0.842, 0.028, 0.45)], lean, Finish::Black, 0.006, "dash");
    b.rides("warning lamps", Mesh::grid(3, 30, |s, t| panel(0.175 + 0.340 * t, 0.774 + 0.018 * s, 0.003)), Finish::Dial, 0.1, "dash");
    let mut lit = Mesh::default();
    for i in 0..9 { lit.add(&boxed(panel(0.200 + 0.036 * i as f32, 0.783, 0.004), [0.010, 0.0045, 0.0008], 0.0005)); }
    b.rides("warning lights", lit, Finish::Rubber, 0.02, "dash");
    // the middle of the dash is turned to the driver: two wide vents over radio and heater
    let q = Quat::from_rotation_y(-0.24) * Quat::from_rotation_x(-0.10);
    let mid = c(1.590, -0.015, 0.752);
    let block = |x: f32, z: f32, d: f32, half: [f32; 3], r: f32| boxed(Vec3::ZERO, half, r).moved(Vec3::new(x, z, -d)).turned(q).moved(mid);
    b.rides("centre stack", block(0.0, 0.0, -0.036, [0.158, 0.138, 0.036], 0.012), Finish::Leather, 2.0, "dash");
    b.rides("centre panel", block(0.0, -0.036, 0.0, [0.140, 0.092, 0.004], 0.004).with(&block(0.0, 0.092, 0.0, [0.144, 0.030, 0.003], 0.004)), Finish::Black, 0.6, "dash");
    let mut slats = Mesh::default();
    let mut frames = Mesh::default();
    for s in [0.071f32, -0.071] {
        for i in 0..6 { slats.add(&block(s, 0.0705 + 0.0086 * i as f32, 0.006, [0.064, 0.0012, 0.006], 0.001)); }
        frames.add(&block(s, 0.092, 0.012, [0.008, 0.007, 0.004], 0.002));
        for (x, z, w, h) in [(s, 0.0625, 0.069, 0.0025), (s, 0.1215, 0.069, 0.0025), (s + 0.067, 0.092, 0.0025, 0.030), (s - 0.067, 0.092, 0.0025, 0.030)] {
            frames.add(&block(x, z, 0.008, [w, h, 0.008], 0.002));
        }
    }
    b.rides("vents", slats, Finish::Rubber, 0.2, "dash");
    b.rides("vent frames", frames, Finish::Leather, 0.2, "dash");
    // a row of switches, the radio, the round heater knob between sliders, a clock at the far side
    let mut keys = Mesh::default();
    for i in 0..5 { keys.add(&block(-0.104 + 0.040 * i as f32, 0.040, 0.007, [0.016, 0.008, 0.004], 0.002)); }
    for i in 0..6 { keys.add(&block(-0.026 + 0.0165 * i as f32, 0.004, 0.012, [0.0068, 0.0042, 0.002], 0.001)); }
    for i in 0..3 { keys.add(&block(0.0, -0.072 - 0.013 * i as f32, 0.007, [0.044, 0.0022, 0.003], 0.001).with(&block(0.030 - 0.028 * i as f32, -0.072 - 0.013 * i as f32, 0.012, [0.005, 0.005, 0.005], 0.002))); }
    b.rides("radio", block(0.020, 0.010, 0.006, [0.092, 0.024, 0.004], 0.002).with(&block(-0.108, 0.002, 0.006, [0.026, 0.030, 0.002], 0.002)), Finish::Dial, 1.4, "dash");
    let knob = |x: f32, z: f32, r: f32, d: f32| turned(mid + q * Vec3::new(x, z, -0.005), q * Vec3::NEG_Z, &[[0.0, r], [d, r * 0.92], [d + 0.002, r * 0.8], [d + 0.002, 0.0]], 36);
    for (x, z, r, d) in [(0.092, 0.010, 0.010, 0.016), (-0.056, 0.010, 0.010, 0.016), (0.088, -0.082, 0.024, 0.014), (-0.094, -0.084, 0.019, 0.014)] { keys.add(&knob(x, z, r, d)); }
    b.rides("radio keys", keys, Finish::Rubber, 0.1, "dash");
    b.rides("radio lines", block(0.018, 0.022, 0.0108, [0.040, 0.0050, 0.0005], 0.0004), Finish::Amber, 0.02, "dash");
    b.rides("hazard switch", block(-0.024, 0.040, 0.0115, [0.009, 0.0050, 0.0008], 0.0006), Finish::Red, 0.02, "dash");
    // the far side: a padded ledge over the glove box
    let ledge = Mesh::grid(14, 60, |s, t| { let y = -0.190 - 0.440 * t; on(y, 0.782 + 0.012 * s, 0.034 * (s * std::f32::consts::PI).sin().max(0.0).sqrt() * ease(0.0, 0.05, t) * ease(1.0, 0.95, t)) });
    b.rides("dash ledge", ledge, Finish::Leather, 0.5, "dash");
    b.rides("glove box lid", Mesh::grid(10, 50, |s, t| on(-0.600 + 0.400 * t, 0.645 + 0.120 * s, 0.006)).hem(0.003, 0.010, |_| true), Finish::Leather, 1.0, "dash");
    b.rides("glove box catch", boxed(on(-0.400, 0.735, 0.010), [0.036, 0.009, 0.005], 0.003), Finish::Black, 0.1, "dash");
    let mut out = Mesh::default();
    for s in [1.0f32, -1.0] {
        for i in 0..6 { out.add(&boxed(on(0.610 * s, 0.800 + 0.0090 * i as f32, 0.010), [0.034, 0.0013, 0.008], 0.001)); }
        out.add(&boxed(on(0.610 * s, 0.822, 0.004), [0.038, 0.030, 0.003], 0.003));
    }
    b.rides("side vents", out, Finish::Rubber, 0.1, "dash");
    // stalks behind the wheel
    let w = c(1.690, 0.345, 0.838);
    b.rides("stalks", rod(w, w + Vec3::new(0.150, 0.010, -0.010), 0.006).with(&boxed(w + Vec3::new(0.165, 0.011, -0.011), [0.028, 0.009, 0.005], 0.004)).with(&rod(w, w + Vec3::new(-0.150, 0.010, -0.010), 0.006)).with(&boxed(w + Vec3::new(-0.165, 0.011, -0.011), [0.028, 0.009, 0.005], 0.004)), Finish::Black, 0.2, "steering column");
    k.console(b, &[[1.565, 0.575], [1.640, 0.510], [1.730, 0.470], [1.900, 0.446], [2.150, 0.446], [2.330, 0.452], [2.350, 0.410]], 0.092, 1.800, Finish::Leather);
    // no bright plate on this one
    b.parts.retain(|p| p.name != "console plate");
    let h = c(2.060, 0.030, 0.480);
    b.rides("handbrake", rod(h, h + Vec3::new(0.0, 0.030, 0.0), 0.012).with(&beam(&[c(2.210, 0.030, 0.462), c(2.040, 0.030, 0.500)], 0.011, 0.012)).with(&turned(c(2.045, 0.030, 0.499), Vec3::new(0.0, 0.22, 0.97).normalize(), &[[0.0, 0.0125], [0.012, 0.008], [0.020, 0.007], [0.022, 0.0]], 20)), Finish::Black, 0.8, "front floor");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    k.coupe.stiffen(&mut b, 1.4);
    b.stage = 4;
    let manifold = slant_four(&mut b, &FORM, [0.830, k.coupe.floor + 0.155], 0.50);
    k.coupe.gearbox(&mut b, 1.055, 0.92, 38.0);
    k.coupe.bay(&mut b, 0.045);
    k.coupe.struts(&mut b, 0.140);
    k.coupe.trailing(&mut b, 0.141, 0.85);
    k.coupe.mounts(&mut b);
    k.coupe.single_exhaust(&mut b, manifold, 1.0, 0.027);
    k.coupe.tank(&mut b);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose, &s.all);
    stern_parts(&mut b, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    // the hood hangs on two broad hinges by the scuttle
    for y in [0.40, 0.52] {
        b.bolt("hood frame", "scuttle panel", FORM.top(hood_end(y) - 0.020, y, -0.025), 26.0);
    }
    b.bolt("hood frame", "apron ~", FORM.top(1.12, 0.60, -0.030), 26.0);
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.215), ("lock post ~", k.coupe.post - 0.005));
    b.done()
}
