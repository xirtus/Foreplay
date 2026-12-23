// SPDX-License-Identifier: MPL-2.0
//! Sharkskin: an open fibreglass two-seater of 1963 on a steel frame. One sharp crease runs level
//! round the whole car, the wings swell over the wheels above it, the headlamps roll out of sight,
//! and two arched hoods stand side by side on the dash. Its proportions are read off photographs
//! taken square from the side.

use crate::damask_cabin::Board as Face;
use crate::damask_v2::ring;
use crate::fascia::{Board, Dial};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::spider::{Coat, GAP, Screen, Spider, folded_roof, seat_back};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "sharkskin",
    trim: Trim { paint: [0.012, 0.050, 0.150], second: [0.80, 0.80, 0.78], metal: 0.55, seats: [0.300, 0.018, 0.016], carpet: [0.170, 0.012, 0.012] },
    weighs: 1380.0,
    drives: Drives { low: true, top_speed: 61.0, to_sixty: 5.9, grip: 0.86, front_drive: 0.0, redline_rpm: 5800.0, drag_area: 0.80, spring: 26_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.840, rear: 3.329, tail: 4.453 };
const TYRE: Tyre = Tyre { r: 0.336, wide: 0.176, bead: 0.1905, hub: 0.326, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// Height of the crease that runs round the car.
fn crease(x: f32) -> f32 {
    glide(&[[0.0, 0.592], [0.10, 0.612], [0.22, 0.637], [0.40, 0.660], [0.65, 0.672], [2.0, 0.674], [3.6, 0.676], [4.1, 0.674], [4.45, 0.664]], x)
}
/// Half the width at the crease.
fn plan(x: f32) -> f32 {
    glide(&[[0.0, 0.690], [0.08, 0.748], [0.18, 0.792], [0.32, 0.834], [0.55, 0.870], [0.84, 0.884], [1.20, 0.876], [1.70, 0.853], [2.20, 0.843], [2.70, 0.852], [3.00, 0.870], [3.33, 0.884], [3.70, 0.880], [4.00, 0.856], [4.25, 0.816], [4.45, 0.765]], x)
}
fn nose(y: f32, z: f32) -> f32 {
    // a thin prow over a face that lies well back
    glide(&[[0.20, 0.380], [0.25, 0.235], [0.31, 0.160], [0.37, 0.128], [0.46, 0.116], [0.515, 0.104], [0.550, 0.070], [0.572, 0.020], [0.588, 0.0], [0.70, 0.0]], z)
        + 0.070 * (y / 0.70).powi(2) + 0.055 * ease(0.60, 0.84, y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.22, 4.020], [0.30, 4.215], [0.38, 4.315], [0.50, 4.375], [0.590, 4.398], [0.630, 4.415], [0.652, 4.446], [0.668, 4.453], [0.80, 4.453]], z) - 0.085 * (y / 0.76).abs().powf(2.6)
}
/// The middle of the car seen from the side, and the tops of the wings.
fn middle(x: f32) -> f32 {
    glide(&[[0.0, 0.602], [0.06, 0.640], [0.16, 0.686], [0.32, 0.728], [0.54, 0.768], [0.84, 0.800], [1.20, 0.828], [1.50, 0.856], [1.70, 0.874], [2.20, 0.880], [2.90, 0.886], [3.10, 0.893], [3.40, 0.880], [3.76, 0.836], [4.05, 0.778], [4.28, 0.724], [4.42, 0.684], [4.46, 0.660]], x)
}
fn crest(x: f32) -> f32 {
    glide(&[[0.0, 0.600], [0.08, 0.638], [0.20, 0.698], [0.374, 0.770], [0.54, 0.824], [0.72, 0.856], [0.92, 0.868], [1.20, 0.870], [1.60, 0.872], [2.00, 0.876], [2.60, 0.880], [2.90, 0.894], [3.15, 0.910], [3.40, 0.913], [3.64, 0.903], [3.85, 0.868], [4.05, 0.816], [4.24, 0.752], [4.38, 0.700], [4.46, 0.664]], x)
}
/// Two sunk panels on the hood, one each side of its spear.
fn sunk(x: f32, y: f32) -> f32 {
    if !(0.8..1.5).contains(&x) { return 1.0; }
    poly(x, y, &[[0.985, 0.235], [0.985, 0.435], [1.335, 0.500], [1.335, 0.262]], 0.012)
}
fn deck(x: f32, y: f32) -> f32 {
    let (m, k) = (middle(x), crest(x));
    let wing = ease(0.26, 0.61, y);
    // the spear: a sharp point behind the prow, broadening toward the screen
    let half = glide(&[[0.36, 0.0], [0.60, 0.060], [1.00, 0.120], [1.50, 0.185], [1.80, 0.21]], x);
    let spear = 0.020 * ease(0.36, 0.60, x) * ease(1.72, 1.45, x) * ease(half + 0.020, half - 0.012, y);
    let valley = 0.012 * ease(0.10, 0.36, y) * ease(0.62, 0.40, y) * ease(0.2, 0.7, x) * ease(1.7, 1.3, x);
    // behind the seats the deck is a little hollow between the wings
    let back = 0.014 * ease(0.62, 0.45, y) * ease(3.0, 3.3, x) * ease(4.2, 3.7, x);
    m + (k - m) * wing + spear - valley - back - 0.008 * ease(0.001, -0.005, sunk(x, y))
}
/// Two long gills behind the front wheel, open to the rear.
fn gill(x: f32, z: f32) -> f32 {
    let one = |mid: f32| {
        let half = 0.004 + 0.022 * ease(1.30, 1.76, x);
        ease(half + 0.010, half - 0.006, (z - mid - 0.010 * ease(1.3, 1.76, x)).abs()) * ease(1.30, 1.42, x) * ease(1.792, 1.782, x) * (0.006 + 0.022 * ease(1.34, 1.70, x))
    };
    one(0.514).max(one(0.396))
}
fn side(x: f32, z: f32) -> f32 {
    let d = z - crease(x);
    let ends = ease(0.75, 0.10, x).max(ease(3.7, 4.3, x));
    let lean = if d > 0.0 { (0.27 + 0.20 * ends) * d + (0.95 + 1.0 * ends) * d * d } else { 0.009 * ease(0.0, -0.012, d) - 0.060 * d + (0.20 + 0.25 * ends) * d * d };
    let lip = |a: f32| { let q = Vec2::new(x - a, z - 0.300).length(); 0.012 * ease(0.455, 0.385, q) * ease(0.002, -0.012, d) };
    plan(x) - lean + lip(FORM.axle).max(lip(FORM.rear)) - gill(x, z)
}
fn body(q: Vec3) -> f32 {
    let soft = glide(&[[0.0, 0.030], [0.3, 0.090], [0.8, 0.130], [1.5, 0.110], [2.0, 0.080], [2.7, 0.085], [3.2, 0.130], [3.8, 0.120], [4.2, 0.060], [4.45, 0.030]], q.x);
    let shell = smooth_max((q.y - side(q.x, q.z)) * 0.93, (q.z - deck(q.x, q.y)) * 0.95, soft);
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.75;
    smooth_max(shell, ends, 0.012)
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.55 { return 0.3; }
    let one = |x: f32, a: f32| {
        let d = Vec2::new(q.x - x, q.z - 0.292);
        if d.y > 0.0 { Vec2::new(d.x, d.y * 1.02).length() - a } else { d.x.abs() - a + 0.10 * d.y.abs() }
    };
    one(FORM.axle, 0.374).min(one(FORM.rear, 0.374))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.300], [0.16, 0.270], [0.45, 0.240], [1.20, 0.224], [2.95, 0.224], [3.72, 0.250], [4.10, 0.290], [4.46, 0.345]], x)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.66 || q.x > 1.8 { return 1.0; }
    let half = glide(&[[0.54, 0.460], [0.9, 0.508], [1.50, 0.575]], q.x);
    smooth_max((q.x - 1.515 - 0.115 * (q.y / 0.60).powi(2)).max(0.540 + 0.030 * (q.y / 0.5).powi(2) - q.x), q.y - half, 0.022)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.70 || !(1.45..2.0).contains(&q.x) { return 1.0; }
    (1.515 + 0.115 * (q.y / 0.60).powi(2) - q.x).max(q.y - 0.640)
}
fn cockpit(q: Vec3) -> f32 {
    if q.z < 0.72 || !(1.5..3.3).contains(&q.x) { return 1.0; }
    poly(q.x, q.y, &[[1.652, -0.2], [1.655, 0.15], [1.690, 0.36], [1.765, 0.545], [1.850, 0.650], [2.10, 0.672], [2.75, 0.672], [2.925, 0.640], [3.010, 0.520], [3.020, -0.2]], 0.020)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    poly(q.x, q.z, &[[1.833, 0.346], [1.833, 0.700], [1.850, 0.960], [2.905, 0.960], [2.895, 0.690], [2.838, 0.346]], 0.012)
}
/// The lid the folded top lies under.
fn boot(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x < 2.9 { return 1.0; }
    poly(q.x, q.y, &[[3.000, -0.2], [3.000, 0.555], [3.090, 0.640], [3.700, 0.590], [3.765, 0.530], [3.765, -0.2]], 0.020)
}
fn deck_panel(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x < 3.5 { return 1.0; }
    square(q.x, q.y, [3.765, -0.6], [4.60, 0.600], 0.004).max(-boot(q)).max(0.655 - q.z)
}
/// The rolling door in front of a pair of headlamps.
fn pod(q: Vec3) -> f32 {
    if q.x > 0.5 { return 1.0; }
    square(q.x - 0.07 * (q.y / 0.7).powi(2), q.y, [-0.2, 0.335], [0.300, 0.655], 0.004).max(0.5265 - q.z)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.6 { return 1.0; }
    let under = (q.z - crease(q.x) + 0.012).max(q.x - 0.330);
    let upper = (q.y - 0.333).max(q.x - 0.535 - 0.030 * (q.y / 0.5).powi(2));
    under.min(upper).min(pod(q))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.0 { return 1.0; }
    (q.z - 0.655).max(4.185 - 0.05 * (q.y / 0.76).powi(2) - q.x)
}
/// Pleats above, an arm rest below them.
fn casing(q: Vec3) -> f32 {
    let along = ease(1.90, 1.95, q.x) * ease(2.82, 2.76, q.x);
    let pleat = 0.0038 * (1.0 - (((q.x - 1.9) / 0.036).fract() - 0.5).abs() * 2.0).max(0.0).powf(0.4) * ease(0.600, 0.612, q.z) * ease(0.845, 0.825, q.z);
    let arm = 0.048 * ease(0.505, 0.530, q.z) * ease(0.575, 0.562, q.z) * ease(2.18, 2.26, q.x) * ease(2.80, 2.72, q.x);
    0.012 * ease(0.60, 0.61, q.z) * along + (pleat + arm) * along + 0.012 * ease(0.840, 0.865, q.z)
}

fn coat() -> Coat {
    Coat {
        on: Spider {
            form: FORM, front: 0.340, wall: 1.500, hinge: 1.792, post: 2.880, seat: 2.950, back: 4.230, floor: 0.262, cowl: 0.860, belt: 0.880, boot: 0.500, brow: 0.650,
            rails: [[0.360, 0.350], [0.570, 0.214], [0.470, 0.430]], rail: [0.038, 0.040], round: false, rail_mm: 2.6, tunnel: 0.150, track: [1.430, 1.448], tyre: TYRE,
            inner: (grp, 3.0), kg: 1.0, bumpers: [[0.030, 0.470, 0.462], [4.405, 0.520, 0.480]],
        },
        cell: 0.0084, wide: 0.92, high: 0.98, arch, low, nose: front, hood, scuttle, cockpit, door, boot, deck: deck_panel, tail: stern, cloth: (grp, 2.8), kg: 1.22, casing, flush: false, winds: true,
    }
}

/// Glass and frame of the screen.
fn screen() -> Screen<'static> {
    static LINES: std::sync::LazyLock<[Vec<Vec3>; 2]> = std::sync::LazyLock::new(|| [
        [[1.600, 0.0], [1.612, 0.20], [1.652, 0.40], [1.728, 0.565], [1.800, 0.662]].map(|[x, y]| { let p = FORM.top(x, y, 0.0); Vec3::new(p.x, p.y + 0.008, p.z) }).to_vec(),
        [[2.170, 0.0, 1.222], [2.178, 0.18, 1.221], [2.204, 0.34, 1.218], [2.252, 0.460, 1.213], [2.312, 0.532, 1.207]].map(|[x, y, z]| c(x, y, z)).to_vec(),
    ]);
    Screen { foot: &LINES[0], head: &LINES[1], swell: 0.014, bars: [0.0085, 0.0150, 0.0120], frame: Finish::Chrome, leg: None }
}

fn face(b: &mut Bench, k: &Coat, all: &Mesh, nose: &Mesh) {
    let shell = grp();
    let mouth = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[-0.1, 0.352], [0.520, 0.352], [0.622, 0.392], [0.640, 0.480], [-0.1, 0.492]], 0.014).max(q.x - 0.32) };
    let turn = |p: Vec3| { let q = r(p); (Vec2::new(q.y - 0.700, q.z - 0.402).length() - 0.046).max(q.x - 0.5) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.drop(|p| pod(r(p)) - GAP).drop(mouth).drop(turn), 0.002, 0.012).both(), Finish::Paint, 2.8, 7.0, &shell);
    b.sheet("headlamp door ~", fold(all.keep(|p| pod(r(p)) + GAP), 0.002, 0.014), Finish::Paint, 2.0, 2.2, &alloy());
    // what the doors hide: two lamps on each, looking up into the prow until they are rolled out
    let l = |y: f32| c(0.290 + 0.07 * (y / 0.7).powi(2), y, 0.600);
    for (n, y) in [("inner", 0.425f32), ("outer", 0.565)] {
        b.rides(&format!("{n} headlamp ~"), turned(l(y), Vec3::new(0.0, -0.25, -1.0), &[[-0.050, 0.0], [-0.045, 0.030], [0.0, 0.066], [0.008, 0.070], [0.012, 0.066], [0.018, 0.0]], 48), Finish::Mirror, 0.8, "headlamp door ~");
    }
    b.rides("headlamp motor ~", turned(c(0.36, 0.665, 0.560), -Vec3::X, &[[0.0, 0.0], [0.0, 0.032], [0.10, 0.032], [0.11, 0.0]], 28), Finish::Black, 1.2, "nose panel");
    for y in [0.350, 0.640] {
        b.bolt("headlamp door ~", "nose panel", FORM.front(y, 0.560, -0.01), 7.0);
    }
    b.weld("headlamp door ~", "front wing ~", 0.03, 0.10, 3.0);

    // round clear lamps under the ends of the bumper
    let p = FORM.front(0.700, 0.402, 0.0);
    let d = Vec3::new(0.22, 0.0, 1.0).normalize();
    b.rides("turn lamp bowl ~", turned(p - d * 0.040, d, &[[0.0, 0.0], [0.004, 0.024], [0.036, 0.041]], 48).flipped(), Finish::Mirror, 0.1, "nose panel");
    b.rides("turn lamp bulb ~", blob(Vec3::splat(0.010)).moved(p - d * 0.014), Finish::Amber, 0.02, "nose panel");
    b.rides("turn lamp lens ~", turned(p, d, &[[0.0, 0.0400], [0.010, 0.0380], [0.014, 0.0300], [0.0125, 0.0230], [0.0155, 0.0150], [0.0160, 0.0]], 60), Finish::LampGlass, 0.1, "nose panel");
    b.rides("turn lamp ring ~", turned(p - d * 0.006, d, &[[0.0, 0.0475], [0.012, 0.0470], [0.016, 0.0440], [0.012, 0.0400], [0.0, 0.0385]], 60), Finish::Chrome, 0.1, "nose panel");

    // mouth: a black box with three thin bright bars and a frame round each half
    b.stage = 8;
    let rim = rim_of(&nose.keep(mouth).both(), 420);
    b.sheet("grille box", funnel(&rim, c(0.0, 0.0, 0.42), [0.04, 0.06], Vec3::NEG_Z, 0.003, 0.080), Finish::Black, 1.2, 1.3, &plastic());
    let deep = |y: f32| 0.150 + 0.070 * (y / 0.70).powi(2) + 0.055 * ease(0.60, 0.84, y.abs());
    b.sheet("grille back", Mesh::grid(14, 80, |s, t| { let y = 0.600 * (2.0 * t - 1.0); c(deep(y) + 0.030, y, 0.360 + 0.125 * s) }), Finish::Black, 1.5, 1.0, &plastic());
    let mut bars = Mesh::default();
    for (z, a) in [(0.376f32, 0.555f32), (0.397, 0.590), (0.418, 0.604), (0.439, 0.608), (0.460, 0.608)] {
        bars.add(&Mesh::sweep(&(0..=60).map(|i| { let y = a * (i as f32 / 30.0 - 1.0); c(deep(y) - 0.018, y, z) }).collect::<Vec<_>>(), &ellipse(0.0050, 0.0036, 12), true, false, |_| Vec3::Y, bullet));
    }
    b.rides("grille bars", bars, Finish::Brushed, 1.0, "grille back");
    let frame: Vec<Vec3> = rim.iter().map(|p| *p + Vec3::Z * 0.0015).collect();
    b.rides("grille moulding", bead(&frame, 0.0042, 0.0042, true), Finish::Chrome, 0.4, "nose panel");

    // a blade each side: from the wing round the corner, then down beside the plate as a guard
    let line = |rear: bool| {
        let (z, o, d) = if rear { (0.482f32, c(3.70, 0.0, 0.482), -1.0f32) } else { (0.468, c(0.80, 0.0, 0.468), 1.0) };
        let mut l: Vec<Vec3> = vec![];
        let (turned_in, last) = if rear { (0.355, 1.02f32) } else { (0.250, 1.10) };
        for i in 0..=40 {
            let a = last * (1.0 - i as f32 / 40.0);
            let p = FORM.from(o, Vec3::new(a.sin(), 0.0, d * a.cos()));
            if p.x < turned_in + 0.045 { break; }
            let n = FORM.out(p);
            let n = Vec3::new(n.x, 0.0, n.z).normalize();
            let off = 0.016 + 0.040 * ease(0.86, 0.72, p.x);
            // under the prow the face lies far back; the blade does not follow it there
            let q = p + n * off;
            let far = if rear { -FORM.back(p.x.min(0.70), 0.62, 0.0).z + 0.024 } else { FORM.front(p.x.min(0.68), 0.592, 0.0).z - 0.028 };
            let zz = if rear { q.z.min(-far) } else { q.z.max(far) };
            l.push(Vec3::new(q.x, z + if rear { 0.0 } else { 0.012 * ease(0.70, 0.30, p.x) }, if p.x < 0.70 { zz } else { q.z }));
        }
        let e = l[l.len() - 1];
        let drop = if rear { 0.105 } else { 0.135 };
        l.extend([[0.024f32, 0.006f32, 0.0], [0.043, 0.030, -0.002], [0.052, 0.070, -0.010], [0.056, drop, -0.030]].map(|[y, h, back]| e + Vec3::new(-y, -h, d * back)));
        path(&l.iter().step_by(1).copied().collect::<Vec<_>>(), 0.012)
    };
    // the section: flat behind, a soft ridge ahead
    let section: Vec<Vec2> = (0..28).map(|i| { let (s, k) = (i as f32 / 28.0 * TAU).sin_cos(); Vec2::new(0.030 * k.signum() * k.abs().powf(0.8), 0.014 * s.signum() * s.abs().powf(0.75)) }).collect();
    for (n, rear) in [("front bumper ~", false), ("rear bumper ~", true)] {
        let l = line(rear);
        let m = Mesh::sweep(&l, &section, true, false, |i| {
            // the broad side faces out, also where the bar turns down
            let (a, z) = (l[i.saturating_sub(1)], l[(i + 1).min(l.len() - 1)]);
            let t = (z - a).normalize();
            let out = Vec3::new(0.5 * ease(0.70, 0.86, l[i].x) * 2.0, 0.0, if rear { -1.0 } else { 1.0 });
            t.cross(out).normalize()
        }, |t| if t < 0.05 { 0.30 + 0.70 * (t / 0.05).sqrt() } else if t > 0.97 { (1.0 - ((t - 0.97) / 0.03).powi(2)).max(0.04).sqrt() } else { 1.0 });
        b.sheet(n, m, Finish::Chrome, 2.2, 4.4, &hot());
        b.weld(n, if rear { "rear bumper bracket ~" } else { "front bumper bracket ~" }, 0.12, 0.04, 14.0);
        b.weld(n, if rear { "tail panel" } else { "front wing ~" }, if rear { 0.09 } else { 0.05 }, 0.05, 5.0);
    }
    b.sheet("radiator cover", Mesh::grid(14, 60, |s, t| { let y = 0.330 * (2.0 * t - 1.0); let x0 = 0.220 + 0.05 * y * y; let p = FORM.top(x0, y.abs(), -0.035); c(x0 + (0.350 - x0) * s, y, p.y + (0.645 - p.y) * s) }), Finish::Black, 1.2, 1.4, &mild());
    for (x, y, reach, kn) in [("nose panel", "front wing ~", 0.04, 6.0), ("nose panel", "radiator support", 0.22, 9.0), ("grille box", "nose panel", 0.05, 3.0), ("grille back", "grille box", 0.07, 3.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "nose panel", 0.06, 5.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    // a small round badge of nobody's at the point of the spear
    let p = FORM.top(0.470, 0.0, 0.0);
    let n = FORM.out(p);
    b.rides("nose badge", turned(p, n, &[[0.0, 0.030], [0.004, 0.029], [0.006, 0.024], [0.0045, 0.020], [0.0055, 0.0]], 40), Finish::Chrome, 0.05, "nose panel");
    // the ribbed plates sunk in the hood
    let plate = all.keep(|p| { let q = r(p); (sunk(q.x, q.y) + 0.010).max(0.7 - q.z) }).refine(0.006).map(|p| { let q = r(p); p + Vec3::Y * (0.0015 + 0.0032 * ((q.y - 0.10 * q.x) * TAU / 0.0135).sin().max(-0.6)) });
    b.rides("hood plate ~", plate, Finish::Brushed, 0.4, "hood");
    let _ = k;
}

fn stern_parts(b: &mut Bench, tail: &Mesh) {
    let shell = grp();
    let eyes = [0.598f32, 0.742];
    let hole = |p: Vec3| { let q = r(p); eyes.iter().map(|y| Vec2::new(q.y - y, q.z - 0.580).length() - 0.0535).fold(1.0, f32::min) };
    let pipe = |p: Vec3| { let q = r(p); (Vec2::new(q.y - 0.400, (q.z - 0.325) * 1.1).length() - 0.050).max(4.0 - q.x) };
    b.stage = 7;
    b.sheet("tail panel", fold(tail.drop(hole).drop(pipe), 0.002, 0.012).both(), Finish::Paint, 2.8, 5.0, &shell);
    for (i, y) in eyes.iter().enumerate() {
        let p = FORM.back(*y, 0.580, 0.0);
        let d = Vec3::new(0.10, 0.02, -1.0).normalize();
        let n = if i == 0 { "inner tail lamp" } else { "outer tail lamp" };
        b.rides(&format!("{n} bowl ~"), turned(p - d * 0.050, d, &[[0.0, 0.0], [0.004, 0.030], [0.030, 0.048], [0.046, 0.051]], 60).flipped(), Finish::Mirror, 0.2, "tail panel");
        let lens = Mesh::grid(40, 96, |s, t| {
            let (sn, cs) = (t * TAU).sin_cos();
            let q = 0.0505 * s;
            // rings outside, a plain eye in the middle
            let rings = 0.0011 * (q * 1500.0).sin() * ease(0.014, 0.020, q) * ease(0.0505, 0.046, q);
            Vec3::new(0.020 - 5.0 * q * q + rings, q * cs, q * sn)
        }).turned(bevy_math::Quat::from_rotation_arc(Vec3::X, d)).moved(p);
        b.rides(&format!("{n} lens ~"), lens, Finish::RedLens, 0.2, "tail panel");
        b.rides(&format!("{n} bulb ~"), blob(Vec3::new(0.009, 0.009, 0.013)).moved(p - d * 0.018), Finish::White, 0.02, "tail panel");
        b.rides(&format!("{n} ring ~"), turned(p - d * 0.008, d, &[[0.0, 0.0610], [0.010, 0.0605], [0.0170, 0.0570], [0.0180, 0.0530], [0.0120, 0.0500], [0.0, 0.0490]], 72), Finish::Chrome, 0.2, "tail panel");
    }
    let p = FORM.back(0.0, 0.500, 0.0);
    b.rides("rear plate", boxed(p - Vec3::Z * 0.012, [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "tail panel");
    let rim = ring(&[[-0.172, -0.094], [0.172, -0.094], [0.172, 0.094], [-0.172, 0.094]], 0.012, 0.010);
    b.rides("rear plate frame", bead(&rim.iter().map(|q| p + Vec3::new(q.x, q.y, -0.008)).collect::<Vec<_>>(), 0.006, 0.006, true), Finish::Chrome, 0.3, "tail panel");
    b.rides("plate lamp ~", boxed(p + Vec3::new(0.09, 0.106, -0.018), [0.022, 0.007, 0.012], 0.004), Finish::Chrome, 0.1, "tail panel");
    // the round cap on the slope of the deck, over the filler
    let p = FORM.top(3.935, 0.0, 0.0);
    let n = FORM.out(p);
    b.rides("fuel door", turned(p - n * 0.004, n, &[[0.0, 0.086], [0.010, 0.085], [0.013, 0.078], [0.010, 0.072], [0.009, 0.066]], 80), Finish::Chrome, 0.4, "deck panel");
    b.rides("fuel door face", turned(p, n, &[[0.0055, 0.067], [0.0070, 0.040], [0.0072, 0.0]], 64), Finish::Black, 0.2, "deck panel");
    b.rides("fuel door ring", turned(p, n, &[[0.006, 0.046], [0.0095, 0.0445], [0.0095, 0.0405], [0.006, 0.039]], 64), Finish::Chrome, 0.05, "deck panel");
    let a = FORM.top(3.790, 0.700, 0.0);
    b.rides("aerial", turned(a - Vec3::Y * 0.004, Vec3::new(0.0, 1.0, -0.04), &[[0.0, 0.018], [0.010, 0.013], [0.022, 0.004], [0.36, 0.0022], [0.72, 0.0012], [0.73, 0.0]], 16), Finish::Chrome, 0.1, "rear wing left");
    b.weld("tail panel", "rear wing ~", 0.04, 0.05, 6.0);
    b.weld("tail panel", "boot floor", 0.22, 0.05, 6.0);
}

fn trim(b: &mut Bench, k: &Coat) {
    let s = screen();
    s.fit(b, "scuttle panel", 9.5);
    b.stage = 6;
    // the little window ahead of the door glass, on a post of its own
    let pane = [[1.990f32, 0.892f32], [2.318, 0.890], [2.392, 1.182], [2.352, 1.196]];
    let lay = |x: f32, z: f32| c(x, 0.672 - (z - 0.885) * 0.43 - 0.05 * ease(2.0, 1.7, x), z);
    let rim: Vec<Vec3> = ring(&pane, 0.010, 0.010).iter().map(|q| lay(q.x, q.y)).collect();
    b.rides("vent window ~", Mesh::plate(&rim).refine(0.03), Finish::Pane, 0.9, "door ~");
    b.rides("vent window frame ~", bead(&rim, 0.0055, 0.0070, true).with(&rod(lay(2.318, 0.900), lay(2.300, 0.800), 0.007)), Finish::Chrome, 0.7, "door ~");
    // handle: a slim grip on two feet with a push button
    let at = |x: f32, z: f32, off: f32| FORM.side(x, z, off);
    let grip: Vec<Vec3> = [[2.655f32, 0.004f32], [2.668, 0.020], [2.72, 0.027], [2.775, 0.023], [2.800, 0.012]].iter().map(|q| at(q[0], 0.752, q[1])).collect();
    let button = at(2.822, 0.750, 0.0);
    b.rides("door handle ~", Mesh::sweep(&path(&grip, 0.004), &ellipse(0.0055, 0.0105, 16), true, false, |_| Vec3::Y, |t| 0.85 + 0.35 * (t * PI).sin()).with(&turned(button, FORM.out(button), &[[0.0, 0.0190], [0.010, 0.0180], [0.013, 0.0130], [0.020, 0.0125], [0.022, 0.0]], 32)).with(&bead(&[at(2.645, 0.752, 0.002), at(2.84, 0.751, 0.002)], 0.004, 0.018, false)), Finish::Chrome, 0.5, "door ~");
    // round mirror on a bent stalk, on the driver's door
    let foot = at(2.130, 0.862, 0.0);
    let head = foot + Vec3::new(0.045, 0.105, -0.020);
    b.rides("door mirror", turned(head, Vec3::new(-0.25, 0.05, -1.0), &[[-0.030, 0.0], [-0.026, 0.028], [-0.012, 0.050], [0.004, 0.056], [0.008, 0.055], [0.007, 0.051]], 56).with(&Mesh::tube(&path(&[foot, foot + Vec3::new(0.030, 0.045, 0.0), head + Vec3::new(-0.004, -0.03, 0.022)], 0.006), 0.0055, 14)).with(&turned(foot - Vec3::Y * 0.004, Vec3::new(0.5, 1.0, 0.0), &[[0.0, 0.026], [0.007, 0.022], [0.010, 0.0]], 28)), Finish::Chrome, 0.7, "door left");
    b.rides("door mirror face", turned(head, Vec3::new(-0.25, 0.05, -1.0), &[[0.0065, 0.0515], [0.0068, 0.0]], 56), Finish::Mirror, 0.05, "door left");
    // ribbed bright sills
    b.stage = 7;
    let (x0, x1) = (1.238f32, 2.940f32);
    let sill = Mesh::grid(90, 60, |s, t| {
        let x = x0 + (x1 - x0) * s + 0.020 * t * (1.0 - 2.0 * s);
        let z = 0.224 + 0.112 * t;
        let ribs = 0.0028 * ((t * 7.0 * TAU).sin() * 1.8).clamp(-1.0, 1.0) * ease(0.02, 0.08, t) * ease(0.98, 0.92, t);
        FORM.side(x, z, 0.0085 + ribs - 0.006 * ease(0.03, 0.0, t.min(1.0 - t)))
    });
    b.sheet("sill moulding ~", sill.hem(0.002, 0.008, |_| true), Finish::Brushed, 1.2, 1.4, &alloy());
    b.weld("sill moulding ~", "front wing ~", 0.03, 0.08, 3.0);
    b.weld("sill moulding ~", "rear wing ~", 0.03, 0.05, 3.0);
    // scuttle: a grid each side for the air, and two arms
    let mut vents = Mesh::default();
    for i in 0..26 {
        let y = 0.170 + 0.0155 * i as f32;
        let x = 1.555 + 0.115 * (y / 0.60).powi(2);
        let deep = 0.050 - 0.020 * ease(0.40, 0.56, y);
        vents.add(&bead(&[FORM.top(x, y, 0.0006), FORM.top(x + 0.5 * deep, y, 0.0006), FORM.top(x + deep, y, 0.0006)], 0.0042, 0.0008, false));
    }
    b.rides("scuttle vents ~", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.38, -0.03], [-0.10, 0.10]], [[-0.22, -0.03], [-0.60, 0.16]]], |y, h| if h < 0.0 { let p = FORM.top(1.565 + 0.16 * y * y, y.abs(), 0.004); Vec3::new(y, p.y, p.z) } else { s.at(y / 0.60, h) + Vec3::new(0.0, 0.004, 0.010) }, "scuttle panel");
    // a strip along the edge of the cockpit
    let rim = |x0: f32, x1: f32| (0..=60).map(|i| { let x = x0 + (x1 - x0) * i as f32 / 60.0; c(x, 0.676, 0.0) + Vec3::Y * (FORM.top(x, 0.676, 0.0).y + 0.0025) }).collect::<Vec<_>>();
    b.rides("door top strip ~", bead(&rim(1.875, 2.750), 0.0075, 0.0030, false), Finish::Chrome, 0.3, "door ~");
    let _ = k;
}

/// The disc behind the spokes: bright, cut into thin fins, with a three-eared nut.
fn cover() -> (Mesh, Mesh) {
    let line = Curve::new(&[[0.010, 0.030], [0.014, 0.060], [0.006, 0.076], [0.000, 0.095], [0.004, 0.130], [0.018, 0.158], [0.030, 0.168], [0.040, 0.176], [0.043, 0.184], [0.038, 0.1905], [0.028, 0.193]]);
    let n = 480;
    let plate = Mesh::grid(64, n, |s, t| {
        let [x, q] = line.at(line.len() * s);
        let (sn, cs) = (t * TAU).sin_cos();
        let fin = ease(0.45, 0.70, crate::spider::teeth(t * TAU, 60.0)) * ease(0.076, 0.086, q) * ease(0.162, 0.150, q);
        Vec3::new(x + 0.032 + 0.0095 * fin, q * cs, q * sn)
    }).weld(1e-6);
    let mut nut = turned(Vec3::X * 0.040, Vec3::X, &[[0.0, 0.048], [0.010, 0.047], [0.020, 0.040], [0.030, 0.030], [0.036, 0.026], [0.040, 0.018], [0.041, 0.0]], 48);
    for i in 0..3 {
        let (s, k) = (i as f32 / 3.0 * TAU).sin_cos();
        let d = Vec3::new(0.0, k, s);
        nut.add(&Mesh::sweep(&path(&[Vec3::X * 0.055 + d * 0.020, Vec3::X * 0.066 + d * 0.050, Vec3::X * 0.070 + d * 0.078], 0.004), &ellipse(0.011, 0.0055, 18), true, false, |_| Vec3::X, |t| (1.15 - 0.45 * t) * if t > 0.85 { (1.0 - ((t - 0.85) / 0.15).powi(2)).max(0.03).sqrt() } else { 1.0 }));
    }
    (plate, nut)
}

fn wheels(b: &mut Bench, s: &Spider) {
    b.stage = 6;
    let (plate, nut) = cover();
    for (axle, group, x, track) in [("front", "front ~ corner", FORM.axle, s.track[0]), ("rear", "rear axle", FORM.rear, s.track[1])] {
        let rim = barrel(0.1905, 0.070);
        let white = TYRE.band(0.2380, 0.2600);
        shoe(b, axle, group, c(x, track * 0.5, TYRE.hub), TYRE, (rim, Finish::Steel), vec![("cover", plate.clone(), Finish::Brushed), ("spinner", nut.clone(), Finish::Chrome), ("white band", white, Finish::White)], [10.5, 9.0]);
    }
    let q = bevy_math::Quat::from_rotation_z(PI * 0.5);
    b.lump("spare wheel", Tyre { hub: 0.336, ..TYRE }.mesh().with(&barrel(0.1905, 0.070)).turned(q).map(|p| Vec3::new(p.x * 0.90, p.y * 0.85, p.z * 0.90)).moved(c(3.990, 0.0, 0.330)), Finish::Rubber, 14.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.990, 0.18, 0.420), 7.0);
}

const HOOD_AT: f32 = 0.365;

/// One of the two arches on the dash: its outline from the middle, in the plane of the board.
fn arch_line() -> Vec<Vec2> {
    let v: Vec<[f32; 2]> = (0..=14).map(|i| { let (s, k) = (PI * i as f32 / 14.0).sin_cos(); [0.262 * k.signum() * k.abs().powf(0.82), -0.095 + 0.215 * s.max(0.0).powf(0.80)] }).collect();
    ring(&v, 0.006, 0.010)
}

/// A tube swept along steps of `[toward the people, in from the edge]` round an outline.
fn hoop(on: Face, line: &[Vec2], steps: &[[f32; 2]], drop: impl Fn(f32) -> f32) -> Mesh {
    let n = line.len();
    let spine = Curve::new(steps);
    let mid = Vec2::new(0.0, 0.010);
    Mesh::grid(steps.len() * 6, n, |s, t| {
        let p = line[(t * n as f32).round() as usize % n];
        let [d, i] = spine.at(spine.len() * s);
        let q = p - mid;
        let q = mid + q * (1.0 - i / q.length().max(0.05));
        on.at(q.x, q.y - drop(d), d)
    }).weld(1e-5)
}

fn cabin(b: &mut Bench, s: &Spider, toe: Vec3) {
    b.stage = 5;
    let fl = s.floor;
    let seat = Bucket { front: c(2.030, HOOD_AT, 0.402), wide: 0.248, tall: 0.495, lean: 0.205, sewn: Sewn::Along, rest: Rest::None, hug: 0.034, kg: 15.0 };
    bucket(b, &seat, fl + 0.012);
    seat_back(b, &seat);
    for x in [2.14, 2.42] {
        for y in [0.24, 0.50] {
            b.bolt("seat shell ~", "floor", c(x, y, fl + 0.02), 8.0);
        }
    }
    b.rides("heater box", boxed(c(1.600, -0.40, 0.640), [0.150, 0.095, 0.070], 0.02), Finish::Black, 7.5, "bulkhead");
    b.rides("wiring loom", bead(&path(&[c(1.560, -0.55, 0.76), c(1.560, 0.0, 0.775), c(1.560, 0.55, 0.76)], 0.02), 0.011, 0.011, false), Finish::Black, 6.0, "scuttle beam");
    let on = |x: f32, y: f32, up: f32| c(x, y, s.floor_at(x, y) + up);
    b.rides("carpet", Mesh::grid(70, 80, |a, t| { let x = 1.530 + 1.400 * a; let y = (s.edge(x.max(1.6), fl + 0.06, 0.110).x) * (2.0 * t - 1.0); on(x, y, 0.014) }), Finish::Carpet, 7.0, "floor");
    b.rides("toe board", Mesh::grid(20, 60, |a, t| { let y = 0.66 * (2.0 * t - 1.0); c(1.530 - 0.012 * a, y, s.floor_at(1.53, y) + 0.014 + 0.30 * a) }), Finish::Carpet, 2.0, "bulkhead");
    b.rides("rear carpet", Mesh::grid(30, 60, |a, t| { let z = fl + 0.02 + 0.560 * a; let y = 0.660 * (2.0 * t - 1.0); c(2.935 + 0.085 * a, y, z.max(s.floor_at(2.94, y) + 0.01)) }), Finish::Carpet, 3.0, "seat wall");
    b.rides("sill plate ~", Mesh::grid(60, 8, |a, t| { let x = 1.860 + 0.990 * a; let y = s.edge(x, fl + 0.12, 0.030).x; c(x, y - 0.085 * (1.0 - t), fl + 0.118 + 0.0015 * (t * 40.0).sin()) }).flipped(), Finish::Brushed, 0.6, "sill ~");
    b.rides("kick panel ~", Mesh::grid(20, 24, |a, t| s.edge(1.525 + 0.235 * a, fl + 0.05 + 0.46 * t, 0.125)).flipped(), Finish::Leather, 0.8, "hinge post ~");
    b.rides("rear side trim ~", Mesh::grid(12, 24, |a, t| s.edge(2.905 + 0.060 * a, fl + 0.06 + 0.52 * t, 0.135)).flipped(), Finish::Leather, 0.5, "lock post ~");
    // padding round the back of the cockpit
    let roll: Vec<Vec3> = [[2.780f32, 0.668f32], [2.920, 0.634], [3.000, 0.520], [3.014, 0.25], [3.014, 0.0], [3.014, -0.25], [3.000, -0.520], [2.920, -0.634], [2.780, -0.668]].iter().map(|q| { let p = FORM.top(q[0], q[1].abs(), 0.0); c(q[0], q[1], p.y - 0.010) }).collect();
    b.rides("cockpit roll", bead(&path(&roll, 0.02), 0.013, 0.013, false), Finish::Leather, 0.8, "deck beam");

    // dash: a shelf under the glass, two arched hoods, and a post of dials down to the console
    let shelf = Curve::new(&[[1.625, 0.862], [1.720, 0.872], [1.830, 0.868], [1.900, 0.850], [1.915, 0.810], [1.900, 0.740], [1.880, 0.680], [1.840, 0.655], [1.760, 0.650]]);
    b.sheet("dash", Mesh::grid(60, 120, |a, t| { let [x, z] = shelf.at(shelf.len() * a); let y = 0.655 * (2.0 * t - 1.0); c(x + 0.10 * ease(1.76, 1.62, x) * (y / 0.655).powi(2), y, z) }), Finish::Leather, 1.6, 6.5, &grp());
    b.weld("dash", "scuttle beam", 0.16, 0.10, 6.0);
    b.weld("dash", "hinge post ~", 0.22, 0.05, 7.0);
    let line = arch_line();
    for (n, y, d) in [("driver's", HOOD_AT, 0.0f32), ("passenger's", -HOOD_AT, 0.004)] {
        let on = Face { o: c(1.985 + d, y, 0.795), lean: 0.12 };
        b.rides(&format!("{n} hood"), hoop(on, &line, &[[-0.260, 0.012], [-0.150, 0.004], [-0.050, 0.0], [0.004, 0.0], [0.015, 0.004], [0.019, 0.011], [0.016, 0.019], [0.006, 0.0225], [-0.030, 0.0235]], |d| 0.030 * ease(-0.05, -0.26, d)), Finish::Leather, 1.4, "dash");
        b.rides(&format!("{n} hood throat"), hoop(on, &line, &[[-0.028, 0.0236], [-0.050, 0.0240], [-0.052, 0.050]], |_| 0.0), Finish::Black, 0.3, "dash");
        // the board stands back under the arch
        let board: Vec<Vec3> = line.iter().map(|p| { let q = *p - Vec2::new(0.0, 0.010); let q = Vec2::new(0.0, 0.010) + q * (1.0 - 0.023 / q.length().max(0.05)); on.at(q.x, q.y, -0.051) }).collect();
        b.rides(&format!("{n} board"), Mesh::plate(&board), Finish::Black, 0.8, "dash");
    }
    let on = Face { o: c(1.985, HOOD_AT, 0.795), lean: 0.12 };
    let mut k = Board::default();
    let turn = 2.35;
    let digits: Vec<String> = (0..=16).map(|i| if i == 0 { String::new() } else { (i * 10).to_string() }).collect();
    let says: Vec<&str> = digits.iter().map(String::as_str).collect();
    k.dial(&Dial { x: -0.072, y: 0.022, r: 0.066, sweep: [-turn, turn], marks: 17, steps: 2, says: &says, needle: 0.0, red: 2.0 });
    k.dial(&Dial { x: 0.074, y: 0.022, r: 0.066, sweep: [-turn, turn], marks: 8, steps: 5, says: &["0", "10", "20", "30", "40", "50", "60", "70"], needle: 0.0, red: 0.80 });
    for (x, y, l, z, at) in [(-0.182f32, -0.022f32, "E", "F", 0.55f32), (-0.142, -0.080, "-", "", 0.5), (0.184, -0.022, "C", "H", 0.3), (0.142, -0.080, "0", "60", 0.1)] {
        k.dial(&Dial { x, y, r: 0.030, sweep: [-1.15, 1.15], marks: 3, steps: 2, says: &[l, "", z], needle: at, red: 2.0 });
    }
    k.fit(b, "instruments", on.at(0.0, 0.0, -0.0495), on.out(), "dash");
    let mut rims = Mesh::default();
    for (x, y, q) in [(-0.072f32, 0.022f32, 0.0705f32), (0.074, 0.022, 0.0705), (-0.182, -0.022, 0.0325), (-0.142, -0.080, 0.0325), (0.184, -0.022, 0.0325), (0.142, -0.080, 0.0325)] {
        rims.add(&turned(on.at(x, y, -0.050), on.out(), &[[0.0, q * 1.055], [0.013, q * 1.045], [0.017, q * 1.0], [0.014, q * 0.965], [0.004, q * 0.955]], 64));
    }
    b.rides("instrument rims", rims, Finish::Chrome, 0.4, "dash");
    // a turned bright eye in the middle of the two big ones
    let eyes = [-0.072f32, 0.074].iter().fold(Mesh::default(), |m, x| m.with(&turned(on.at(*x, 0.022, -0.0478), on.out(), &[[0.0, 0.0285], [0.0006, 0.0], ], 48)));
    b.rides("instrument eyes", eyes, Finish::Brushed, 0.05, "dash");
    let knob = |p: Vec3, d: Vec3, q: f32| turned(p, d, &[[0.0, q * 1.35], [0.003, q * 1.3], [0.004, q * 0.55], [0.014, q * 0.5], [0.016, q * 0.95], [0.022, q], [0.027, q * 0.9], [0.026, q * 0.6], [0.028, 0.0]], 28);
    let knobs = [[-0.196f32, -0.082f32], [-0.082, -0.084], [0.082, -0.084], [0.200, -0.082]].iter().fold(Mesh::default(), |m, q| m.with(&knob(on.at(q[0], q[1] + 0.012 * ease(0.15, 0.19, q[0].abs()), -0.050), on.out(), 0.0105)));
    b.rides("dash knobs", knobs, Finish::Chrome, 0.2, "dash");

    // the glove box: a silver face in its black hood
    let on = Face { o: c(1.989, -HOOD_AT, 0.795), lean: 0.12 };
    let lid: Vec<Vec3> = ring(&(0..=12).map(|i| { let (s, k) = (PI * i as f32 / 12.0).sin_cos(); [0.196 * k.signum() * k.abs().powf(0.8), -0.052 + 0.118 * s.max(0.0).powf(0.8)] }).collect::<Vec<_>>(), 0.006, 0.010).iter().map(|p| on.at(p.x, p.y, -0.044)).collect();
    b.rides("glove box lid", Mesh::plate(&lid), Finish::Brushed, 0.7, "dash");
    b.rides("glove box edge", bead(&lid, 0.0022, 0.0022, true).with(&turned(on.at(0.0, 0.078, -0.050), on.out(), &[[0.0, 0.0125], [0.010, 0.012], [0.013, 0.009], [0.012, 0.0]], 28)), Finish::Chrome, 0.1, "dash");

    // the post between them
    let ridge = Curve::new(&[[1.900, 0.862], [1.940, 0.846], [1.952, 0.800], [1.946, 0.700], [1.935, 0.560], [1.930, 0.440]]);
    let half = |a: f32| 0.100 - 0.026 * a;
    let post = Mesh::grid(60, 50, |a, t| {
        let [x, z] = ridge.at(ridge.len() * a);
        let q = 2.0 * t - 1.0;
        // front face, a round edge, then a side going forward
        let u = q.abs() * 1.8;
        let (y, back) = if u < 0.8 { (half(a) * u / 0.8, 0.0) } else { (half(a) + 0.012 * ease(0.8, 1.0, u), 0.17 * (u - 0.8).max(0.0).powf(1.2)) };
        c(x - back, y * q.signum(), z)
    });
    b.rides("console post", post, Finish::Leather, 1.4, "dash");
    let up = |z: f32| { let (mut a, mut b) = (0.2f32, 1.0f32); for _ in 0..24 { let m = 0.5 * (a + b); if ridge.at(ridge.len() * m)[1] > z { a = m } else { b = m } } ridge.at(ridge.len() * a)[0] };
    let on = Face { o: c(up(0.780), 0.0, 0.780), lean: -0.04 };
    let mut k = Board::default();
    k.dial(&Dial { x: 0.0, y: 0.0, r: 0.043, sweep: [0.0, TAU * 0.9999], marks: 13, steps: 5, says: &["12", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"], needle: 0.36, red: 2.0 });
    k.fit(b, "clock", on.at(0.0, 0.0, 0.0015), on.out(), "dash");
    b.rides("clock rim", turned(on.at(0.0, 0.0, 0.001), on.out(), &[[0.0, 0.0490], [0.012, 0.0480], [0.016, 0.0455], [0.013, 0.0435], [0.004, 0.0430]], 64), Finish::Chrome, 0.1, "dash");
    let on = Face { o: c(up(0.690) + 0.001, 0.0, 0.690), lean: -0.07 };
    let four = [[-0.050f32, 0.020f32], [0.050, 0.020], [-0.032, -0.018], [0.032, -0.018]].iter().fold(Mesh::default(), |m, q| m.with(&knob(on.at(q[0], q[1], 0.0), on.out(), 0.0110)));
    b.rides("console knobs", four, Finish::Chrome, 0.2, "dash");
    // a wireless standing on end, its scale a tall window
    let on = Face { o: c(up(0.575) + 0.002, 0.0, 0.575), lean: -0.07 };
    b.rides("wireless", on.slab([0.0, 0.0, 0.001], [0.036, 0.075, 0.005], 0.003), Finish::Black, 1.5, "dash");
    b.rides("wireless frame", bead(&ring(&[[-0.036, -0.075], [0.036, -0.075], [0.036, 0.075], [-0.036, 0.075]], 0.005, 0.006).iter().map(|p| on.at(p.x, p.y, 0.005)).collect::<Vec<_>>(), 0.0028, 0.0028, true).with(&on.slab([-0.010, 0.0, 0.006], [0.0012, 0.044, 0.0012], 0.0006)).with(&(0..5).fold(Mesh::default(), |m, i| m.with(&on.slab([0.020, -0.034 + 0.017 * i as f32, 0.007], [0.009, 0.0062, 0.003], 0.0015)))).with(&knob(on.at(0.0, 0.060, 0.004), on.out(), 0.0085)).with(&knob(on.at(0.0, -0.060, 0.004), on.out(), 0.0085)), Finish::Chrome, 0.2, "dash");
    b.rides("wireless scale", on.slab([-0.018, 0.0, 0.0062], [0.007, 0.042, 0.0010], 0.0006).with(&on.slab([-0.002, 0.0, 0.0062], [0.007, 0.042, 0.0010], 0.0006)), Finish::White, 0.05, "dash");

    // the tunnel between the seats: a bright plate with the lever, then a padded lid
    let top = |x: f32| glide(&[[1.90, 0.452], [2.06, 0.446], [2.36, 0.442], [2.50, 0.452], [2.90, 0.462]], x);
    let wide = |x: f32| glide(&[[1.90, 0.096], [2.10, 0.112], [2.34, 0.094], [2.50, 0.080], [2.90, 0.080]], x);
    b.rides("tunnel cover", Mesh::grid(60, 60, |a, t| {
        let x = 1.560 + 1.370 * a;
        let q = 2.0 * t - 1.0;
        let h = if x < 1.90 { s.floor_at(x, 0.0) + 0.020 } else { top(x) - 0.006 };
        let u = q.abs() * 2.0;
        if u < 1.0 { c(x, wide(x.max(1.9)) * q * 2.0, h) } else { let v = u - 1.0; let y = wide(x.max(1.9)) + 0.075 * v; c(x, y * q.signum(), h + (s.floor_at(x, y) + 0.016 - h) * v.powf(0.8)) }
    }), Finish::Carpet, 2.5, "floor");
    let plate: Vec<Vec3> = { let mut l: Vec<Vec3> = (0..=20).map(|i| { let x = 1.925 + 0.475 * i as f32 / 20.0; c(x, wide(x) - 0.004, top(x)) }).collect(); l.extend((0..=20).rev().map(|i| { let x = 1.925 + 0.475 * i as f32 / 20.0; c(x, 0.004 - wide(x), top(x)) })); l };
    b.rides("console plate", Mesh::grid(30, 20, |a, t| { let x = 1.925 + 0.475 * a; c(x, (wide(x) - 0.004) * (2.0 * t - 1.0), top(x) + 0.001) }).with(&bead(&plate, 0.0040, 0.0040, true)), Finish::Brushed, 0.7, "floor");
    b.rides("shift pattern", Face { o: c(2.330, 0.0, top(2.33) + 0.003), lean: 1.55 }.slab([0.0, 0.0, 0.0], [0.030, 0.022, 0.0008], 0.0006), Finish::Black, 0.02, "floor");
    b.lump("console lid", Mesh::block(Vec3::new(0.074, 0.030, 0.215), 0.024).moved(c(2.640, 0.0, 0.470)), Finish::Leather, 1.4, "console lid");
    b.bolt_once("console lid", "floor", c(2.64, 0.0, 0.425), 5.0);
    stick(b, c(2.110, 0.0, 0.448), 0.170, (0.021, Finish::Chrome), true, "floor");

    // wheel: thin black rim, three slotted arms of brushed steel
    let axis = Vec3::new(0.0, 0.30, -1.0).normalize();
    let hub = c(2.090, HOOD_AT, 0.772);
    let foot = c(1.515, HOOD_AT - 0.01, 0.600);
    helm(b, &Helm { at: hub, axis, r: 0.203, grip: 0.0118, spokes: &[0.0, 1.95, -1.95], broad: 0.025, slot: true, flat: 0.0, rim: Finish::Black, arms: Finish::Brushed, pad: 0.040 }, foot, toe);
    b.inner("horn ring", turned(hub - axis * 0.020, axis, &[[0.0, 0.0470], [0.012, 0.0465], [0.017, 0.0430], [0.014, 0.0390], [0.010, 0.0385]], 56), Finish::Chrome, 0.1, "steering wheel");
    b.bolt_once("steering column", "bulkhead", foot, 9.0);
    b.bolt_once("steering column", "dash", hub - axis * 0.22, 9.0);
    pedals(b, c(1.660, HOOD_AT - 0.105, fl + 0.110), 3, 0.110, "bulkhead");
    // winder, lock and strip on the doors
    let inner = |x: f32, z: f32, d: f32| FORM.side(x, z, -0.050) - Vec3::X * (casing(Vec3::new(x, 0.8, z)) + d);
    let w = inner(2.060, 0.690, 0.002);
    b.rides("window winder ~", turned(w, Vec3::NEG_X, &[[0.0, 0.020], [0.012, 0.018], [0.016, 0.0]], 28).with(&rod(w - Vec3::X * 0.014, w + Vec3::new(-0.022, 0.055, -0.060), 0.0055)).with(&turned(w + Vec3::new(-0.020, 0.055, -0.060), Vec3::NEG_X, &[[0.0, 0.0], [0.0, 0.010], [0.020, 0.012], [0.026, 0.008], [0.027, 0.0]], 20)), Finish::Chrome, 0.3, "door casing ~");
    let w = inner(2.350, 0.735, 0.002);
    b.rides("inner door handle ~", turned(w, Vec3::NEG_X, &[[0.0, 0.017], [0.010, 0.015], [0.013, 0.0]], 24).with(&beam(&[w - Vec3::X * 0.012, w + Vec3::new(-0.018, 0.002, 0.070)], 0.0035, 0.008)), Finish::Chrome, 0.2, "door casing ~");
    b.rides("casing strip ~", bead(&(0..=40).map(|i| inner(1.900 + 0.900 * i as f32 / 40.0, 0.600, 0.0015)).collect::<Vec<_>>(), 0.002, 0.0040, false), Finish::Chrome, 0.1, "door casing ~");
    // mirror on the header
    let m = screen().at(0.0, 0.93) + Vec3::new(0.0, -0.020, -0.050);
    b.rides("mirror", boxed(m, [0.105, 0.026, 0.009], 0.010).with(&rod(m, m + Vec3::new(0.0, 0.034, 0.030), 0.006)), Finish::Chrome, 0.4, "screen header");
    b.rides("mirror face", boxed(m - Vec3::Z * 0.0092, [0.100, 0.021, 0.001], 0.001), Finish::Mirror, 0.05, "screen header");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = coat();
    let s = &k.on;
    s.build(&mut b);
    let crank = [0.300, 0.400];
    s.power(&mut b, crank, 0.92, 0.86, &[], |n, f| if n.contains("rocker cover") { Finish::Alloy } else if f == Finish::Paint { Finish::Iron } else { f });
    s.bay(&mut b, 0.300);
    let toe = s.front_legs(&mut b, 0.140);
    s.free_axle(&mut b, crank[1], 0.140);
    s.exhausts(&mut b, crank, 0.330, [4.400, 0.400, 0.325]);
    folded_roof(&mut b, s, 3.220, 0.52, 21.0);
    s.tank(&mut b, c(3.860, 0.0, 0.590), [0.340, 0.075, 0.130], FORM.top(3.935, 0.0, -0.03), 60.0, "boot floor");
    wheels(&mut b, s);
    let m = k.dress(&mut b);
    // what is left between lid and tail is one panel across the car
    face(&mut b, &k, &m.all, &m.nose);
    stern_parts(&mut b, &m.tail);
    trim(&mut b, &k);
    cabin(&mut b, s, toe);
    hang(&mut b, s);
    b.done()
}

/// Hood hinged at the nose, the deck lid at its rear edge.
fn hang(b: &mut Bench, s: &Spider) {
    b.bolt("hood frame", "radiator support", FORM.top(0.600, 0.30, -0.10), 14.0);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.490, 0.42, -0.020), 10.0);
    b.bolt("boot lid frame", "deck panel", FORM.top(3.730, 0.40, -0.020), 12.0);
    b.bolt("boot lid frame", "deck beam", FORM.top(3.075, 0.30, -0.020), 9.0);
    b.weld("deck panel", "tail panel", 0.05, 0.05, 6.0);
    let _ = s;
}
