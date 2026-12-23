// SPDX-License-Identifier: MPL-2.0
//! Chiffon: a pyramid on wheels from the year 1980. Glass on all four slopes up to a roof hardly
//! bigger than a sheet of paper, doors that rise like wings, the driver in the middle and two
//! people at their shoulders, the engine lying ahead of the front wheels, gas for springs.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::wedge::{Cage, Drape, Legs, Mill, alloy, dots, glaze, grp, half_shaft, helm, hot, mild, plastic, poly, radiator, settle, shell_seat, silencer, square};
use crate::works::{bead, beam};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "chiffon",
    trim: Trim { paint: [0.255, 0.098, 0.044], second: [0.10, 0.26, 0.17], metal: 0.55, seats: [0.50, 0.38, 0.23], carpet: [0.150, 0.070, 0.030] },
    weighs: 1100.0,
    drives: Drives { low: true, top_speed: 53.0, to_sixty: 10.0, grip: 0.90, front_drive: 1.0, redline_rpm: 6000.0, drag_area: 0.46, spring: 24_000.0 },
    make,
};

const AXLE: f32 = 0.685;
const REAR: f32 = 3.190;
const TRACK: f32 = 1.560;
const REAR_TRACK: f32 = 1.500;
const TYRE: Tyre = Tyre { r: 0.2990, wide: 0.186, bead: 0.1840, hub: 0.289, blocks: false };

pub(crate) fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Middle, edge of the pyramid, shoulder, widest line, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[0.0, 0.0, 0.612, 0.0], [0.20, 0.0, 0.655, 0.0], [0.50, 0.0, 0.708, 0.0], [0.86, 0.0, 0.770, 0.0], [1.50, 0.0, 0.903, 0.0], [2.16, 0.0, 1.034, 0.0], [2.40, 0.0, 1.061, 0.0], [2.62, 0.0, 1.071, 0.0], [2.79, 0.0, 1.073, 1.0], [3.65, 0.0, 0.722, 0.0]],
        &[[0.0, 0.790, 0.598, 0.0], [0.20, 0.772, 0.643, 0.0], [0.50, 0.730, 0.697, 0.0], [0.86, 0.660, 0.757, 0.0], [2.38, 0.232, 1.052, 1.0], [2.79, 0.232, 1.065, 1.0], [3.65, 0.815, 0.712, 0.0]],
        &[[0.0, 0.826, 0.545, 0.0], [0.25, 0.862, 0.602, 0.0], [0.70, 0.898, 0.656, 0.0], [1.25, 0.922, 0.676, 0.0], [2.00, 0.934, 0.680, 0.0], [2.80, 0.934, 0.680, 0.0], [3.65, 0.896, 0.676, 0.0]],
        &[[0.0, 0.840, 0.450, 0.0], [0.35, 0.898, 0.468, 0.0], [0.90, 0.930, 0.476, 0.0], [1.80, 0.947, 0.476, 0.0], [2.80, 0.947, 0.476, 0.0], [3.65, 0.915, 0.476, 0.0]],
        &[[0.0, 0.770, 0.250, 0.0], [0.35, 0.850, 0.200, 0.0], [0.90, 0.892, 0.158, 0.0], [1.60, 0.900, 0.150, 0.0], [2.60, 0.900, 0.150, 0.0], [3.10, 0.892, 0.215, 0.0], [3.65, 0.862, 0.262, 0.0]],
    ],
    round: &[0.0, 0.020, 0.060, 0.040, 0.0],
    crown: &[0.006, 0.003, 0.005, 0.022],
    cells: &[64, 44, 20, 30],
    from: 0.0,
    to: 3.65,
    soft: 0.030,
    nose,
    tail,
    fade: [0.62, 0.35],
    brim: [0.022, 0.022],
};

fn nose(y: f32, z: f32) -> f32 {
    0.155 * (y / 0.84).powf(2.6) + 0.070 * ease(0.47, 0.66, z) + 0.085 * ease(0.42, 0.20, z).powf(1.5)
}
fn tail(y: f32, z: f32) -> f32 {
    0.028 * (y / 0.9).powi(2) + 0.016 * ease(0.60, 0.72, z) + 0.030 * ease(0.36, 0.25, z)
}

fn edge(x: f32) -> Vec2 {
    SKIN.line(1, x.clamp(0.0, 3.65))
}
fn top(x: f32, y: f32) -> Vec3 {
    c(x, y, SKIN.top(x, y))
}
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    c(x, SKIN.side(x, z) + out, z)
}
fn face(y: f32, z: f32, out: f32) -> Vec3 {
    c(SKIN.end(y, z, false) - out, y, z)
}
fn stern(y: f32, z: f32, out: f32) -> Vec3 {
    c(SKIN.end(y, z, true) + out + if z < BELT { LEDGE } else { 0.0 }, y, z)
}
/// How far the rear bumper stands out under the lamps.
const LEDGE: f32 = 0.046;

const GAP: f32 = 0.0022;
const BELT: f32 = 0.476;

/// Glass and metal of the slopes, each negative inside.
fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.60 { return 1.0; }
    (q.x - 0.862).max(0.095 - q.x + 0.155 * (q.y / 0.84).powf(2.6)).max(q.y - edge(q.x).x + 0.010)
}
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.74 { return 1.0; }
    (0.900 - q.x).max(q.x - 2.372).max(q.y - edge(q.x).x + 0.026)
}
fn upper(p: Vec3) -> f32 {
    // above the fold of the pyramid
    let q = r(p);
    q.y - edge(q.x).x
}
/// Where the door begins, slanting back and down.
fn door_front(z: f32) -> f32 {
    1.030 + (0.800 - z) * 1.36 - 0.45 * (0.690 - z).max(0.0)
}
fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.15 { return 1.0; }
    (door_front(q.z) - q.x).max(q.x - 2.632).max(BELT + 0.004 - q.z).max(edge(q.x).x - q.y + 0.004)
}
fn window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.15 { return 1.0; }
    (door_front(q.z) + 0.040 - q.x).max(q.x - 2.606).max(0.704 - q.z).max((edge(q.x).x - q.y + 0.018).max(q.z - edge(q.x).y + 0.012))
}
fn flap(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 || q.z < 0.60 { return 1.0; }
    (0.885 + (0.76 - q.z) * 0.55 - q.x).max(q.x - door_front(q.z) + 0.030).max(0.690 - q.z).max(edge(q.x).x - q.y + 0.020)
}
fn band(p: Vec3) -> f32 {
    let q = r(p);
    (2.632 - q.x).max(q.x - 2.796).max(BELT + 0.004 - q.z)
}
fn rear_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.68 { return 1.0; }
    (2.822 - q.x).max(q.x - 3.588).max(q.y - edge(q.x).x - 0.004)
}
fn rear_side_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.2 || q.z < 0.68 { return 1.0; }
    (2.822 - q.x).max(q.x - 3.588).max(0.704 - q.z).max(edge(q.x).x - q.y + 0.005)
}
fn lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.40 || q.y < 0.05 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.098, 0.500], [0.765, 0.500], [0.775, 0.592], [0.215, 0.592], [0.160, 0.572]], 0.006)
}
fn tail_panel(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.45 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.835, 0.506], [0.835, 0.662], 0.008)
}
fn front_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 1.0; }
    let d = Vec2::new(q.x - AXLE, q.z - 0.290);
    if d.y > 0.0 { d.length() - 0.338 } else { d.x.abs() - 0.338 + 0.10 * d.y.abs() }
}
fn rear_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 || q.x < 2.7 || q.x > 3.6 { return 1.0; }
    // only the lower half of the wheel shows
    let lid = 0.268 + 0.105 * (q.x - 2.92);
    (q.z - lid).max((q.x - REAR + 0.010).abs() - 0.300 - 0.35 * (0.27 - q.z).max(-0.1))
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0095, c);
    let low = |p: Vec3| r(p).z - BELT - 0.0015;
    let mask = |p: Vec3| hood(p).min(screen(p)).min(rear_glass(p)).min(rear_side_glass(p)).min(lamp(p)).min(tail_panel(p));
    let whole = skin.drop(|p| mask(p) - GAP);
    let above = whole.clone().drop(low);
    b.stage = 3;
    let front = above.keep(|p| r(p).x - 1.9).drop(|p| door(p) - GAP).drop(front_arch).drop(|p| flap(p) - GAP).keep(|p| r(p).x - 1.6);
    b.sheet("front body", fold(front, 0.002, 0.012).both(), Finish::Paint, 0.9, 17.0, &mild);
    let hoop = above.keep(|p| band(p) + GAP);
    let roof = above.keep(|p| (2.374 - r(p).x).max(r(p).x - 2.632 + GAP).max(upper(p) - 0.002));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 0.9, 3.0, &mild);
    b.sheet("roof hoop", fold(hoop, 0.002, 0.014).both(), Finish::Paint, 1.0, 8.0, &mild);
    let back = above.keep(|p| 2.796 + GAP - r(p).x).drop(rear_arch);
    b.sheet("rear body", fold(back, 0.002, 0.012).both(), Finish::Paint, 0.9, 19.0, &mild);
    // below the line
    let under = whole.keep(|p| r(p).z - BELT + 0.0015).drop(front_arch).drop(rear_arch);
    b.sheet("sill panel ~", fold(under.keep(|p| (0.75 - r(p).x).max(r(p).x - 3.05)).keep(|p| 0.5 - r(p).y), 0.002, 0.012), Finish::Paint, 0.9, 8.0, &mild);
    b.stage = 9;
    b.sheet("front bumper cover", fold(under.keep(|p| r(p).x - 0.72), 0.003, 0.010).both(), Finish::Paint, 3.2, 8.0, &plastic());
    b.sheet("rear bumper cover", under.keep(|p| 3.0530 - r(p).x).map(|p| p - Vec3::Z * LEDGE * ease(3.30, 3.60, r(p).x)).hem(0.004, 0.012, |p| p.x.abs() > 1e-4 && (r(p).z < BELT - 0.004 || r(p).x < 3.45)).hem(0.005, 0.052, |p| r(p).z > BELT - 0.004 && r(p).x >= 3.45).both(), Finish::Paint, 3.2, 9.0, &plastic());
    // doors rise on a hinge at the foot of the screen
    b.stage = 6;
    let leaf = above.keep(|p| door(p) + GAP).drop(window);
    b.sheet("door ~", fold(leaf, 0.002, 0.018), Finish::Paint, 0.9, 12.0, &mild);
    glaze(b, "door glass ~", skin.keep(|p| window(p) + 0.001), "door ~", 4.0, 7.0, 0.010, &toughened());
    b.stage = 8;
    b.sheet("hood", fold(skin.keep(|p| hood(p) + GAP), 0.002, 0.014).both(), Finish::Paint, 1.1, 11.0, &alloy());
    b.sheet("hood frame", skin.keep(|p| hood(p) + 0.012).offset(-0.016).keep(|p| {
        let q = r(p);
        (-(hood(p) + 0.075)).min((q.y - 0.55 * ((q.x - 0.45) / 0.4).abs()).abs() - 0.030)
    }).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 4.0, &alloy());
    b.rides("hood hinge ~", boxed(top(0.858, 0.300) + Vec3::Y * 0.004, [0.052, 0.005, 0.030], 0.004), Finish::Paint, 0.3, "hood");
    b.sheet("fuel flap ~", fold(skin.keep(|p| flap(p) + GAP), 0.0015, 0.008), Finish::Paint, 0.9, 0.5, &mild);
    b.stage = 5;
    glaze(b, "windscreen", skin.keep(screen).both(), "front body", 6.0, 24.0, 0.013, &laminated());
    glaze(b, "rear window", skin.keep(rear_glass).both(), "rear body", 4.0, 13.0, 0.012, &toughened());
    glaze(b, "rear quarter glass ~", skin.keep(rear_side_glass), "rear body", 4.0, 3.5, 0.009, &toughened());
    // five fine grooves run right round the car
    b.stage = 9;
    let z = |i: usize| 0.352 + 0.0215 * i as f32;
    let runs = |from: f32, to: f32, i: usize| {
        let n = ((to - from) / 0.03) as usize;
        bead(&(0..=n).map(|k| side(from + (to - from) * k as f32 / n as f32, z(i), 0.0004)).collect::<Vec<_>>(), 0.0014, 0.0028, false)
    };
    let mut sill = Mesh::default();
    let mut tail = Mesh::default();
    let mut chin = Mesh::default();
    for i in 0..5 {
        sill.add(&runs(1.075 + 0.035 * i as f32, 3.045, i));
        tail.add(&runs(3.060, 3.60, i)).add(&bead(&(0..=30).map(|k| stern(0.86 * k as f32 / 30.0, z(i), 0.0004)).collect::<Vec<_>>(), 0.0028, 0.0028, false));
        chin.add(&bead(&(0..=30).map(|k| face((0.62 - 0.02 * i as f32) * k as f32 / 30.0, 0.340 + 0.016 * i as f32, 0.0006)).collect::<Vec<_>>(), 0.0034, 0.0034, false));
    }
    b.rides("sill grooves ~", sill, Finish::Black, 0.1, "sill panel ~");
    b.rides("rear bumper grooves ~", tail, Finish::Black, 0.1, "rear bumper cover");
    b.rides("front bumper grooves ~", chin, Finish::Black, 0.1, "front bumper cover");
    ends(b, &skin);
}

/// C, H, I, F, F, O, N in dots.
pub(crate) const SIGN: [[u8; 7]; 7] = [[14, 17, 16, 16, 16, 17, 14], [17, 17, 17, 31, 17, 17, 17], [14, 4, 4, 4, 4, 4, 14], [31, 16, 16, 30, 16, 16, 16], [31, 16, 16, 30, 16, 16, 16], [14, 17, 17, 17, 17, 17, 14], [17, 25, 25, 21, 19, 19, 17]];

fn ends(b: &mut Bench, skin: &Mesh) {
    b.stage = 8;
    // three reflectors a side behind one long fluted glass, the turn signal in its outer end
    let glass = skin.keep(|p| lamp(p) + 0.001);
    b.sheet("headlamp housing ~", glass.clone().offset(-0.075).hem(0.004, 0.055, |_| true), Finish::Mirror, 2.0, 1.6, &plastic());
    let mut bowls = Mesh::default();
    for y in [0.265f32, 0.435, 0.600] {
        let o = face(y, 0.546, -0.010);
        bowls.add(&Mesh::grid(20, 48, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let e = (s.abs().powi(4) + k.abs().powi(4)).powf(-0.25);
            o + Vec3::new(0.078 * a * k * e, 0.039 * a * s * e, -0.052 * (1.0 - a * a))
        })).add(&blob(Vec3::new(0.012, 0.012, 0.020)).moved(o - Vec3::Z * 0.034));
        bowls.add(&bead(&[o + Vec3::new(0.083, -0.040, 0.0), o + Vec3::new(0.083, 0.040, -0.012)], 0.0016, 0.0016, false));
    }
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.6, "headlamp housing ~");
    b.rides("front turn lamp ~", glass.keep(|p| 0.668 - r(p).y).offset(-0.012), Finish::Amber, 0.2, "headlamp housing ~");
    let flute = |p: Vec3| 0.0008 * (p.x * 420.0).sin();
    b.sheet("headlamp ~", crate::wedge::pressed(glass.clone(), flute), Finish::Fluted, 3.0, 1.4, &plastic());
    b.rides("headlamp rim ~", bead(&crate::works::rim_of(&glass, 220), 0.0030, 0.0030, true), Finish::Chrome, 0.2, "headlamp housing ~");
    b.sheet("front bumper bar", beam(&[c(0.190, -0.58, 0.390), c(0.105, -0.35, 0.390), c(0.085, 0.0, 0.390), c(0.105, 0.35, 0.390), c(0.190, 0.58, 0.390)], 0.020, 0.040), Finish::Under, 2.0, 6.5, &hot());
    b.rides("tow eye", turned(c(0.030, 0.0, 0.300), Vec3::Z, &[[0.0, 0.0], [0.0, 0.011], [0.010, 0.011], [0.012, 0.0]], 24), Finish::Black, 0.1, "front bumper cover");
    // tail: lamps at the sides, a sign of small lights between them
    let end = skin.keep(|p| tail_panel(p) + 0.0015);
    let span = |lo: f32, hi: f32, rib: f32| Mesh::grid(((hi - lo) * 900.0) as usize, 24, |s, t| {
        let (y, z) = (lo + (hi - lo) * s, 0.5075 + 0.153 * t);
        stern(y.max(0.0), z, 0.0008 * (y * rib).sin() * ease(0.0, 0.03, t.min(1.0 - t)))
    });
    b.sheet("tail panel", end.clone().offset(-0.012).hem(0.003, 0.020, |p| p.x.abs() > 1e-4).both(), Finish::Black, 2.5, 3.0, &plastic());
    b.rides("tail lamp ~", span(0.600, 0.832, 420.0), Finish::Red, 0.6, "tail panel");
    b.rides("inner tail lamp ~", span(0.498, 0.597, 420.0), Finish::RedLens, 0.3, "tail panel");
    b.rides("reversing lamp ~", span(0.438, 0.495, 700.0), Finish::White, 0.2, "tail panel");
    b.rides("sign glass", span(0.0, 0.434, 0.0).offset(-0.004).both(), Finish::Black, 0.8, "tail panel");
    let mut sign = dots(&SIGN, 0.0098, 0.0030, |a, h| stern(a.abs(), 0.584 + h, -0.001).with_x(-a));
    for s in [-1.0f32, 1.0] {
        for i in 0..18 {
            for h in [-0.029f32, 0.029] {
                sign.add(&Mesh::block(Vec3::new(0.003, 0.003, 0.0015), 0.001).moved(stern(0.236 + 0.0098 * i as f32, 0.584 + h, -0.001) * Vec3::new(s, 1.0, 1.0)));
            }
        }
    }
    b.rides("sign lights", sign, Finish::White, 0.1, "tail panel");
    b.sheet("rear bumper bar", beam(&[c(3.590, -0.62, 0.400), c(3.625, -0.35, 0.400), c(3.635, 0.0, 0.400), c(3.625, 0.35, 0.400), c(3.590, 0.62, 0.400)], 0.018, 0.040), Finish::Under, 2.0, 6.0, &hot());
    // one long wiper, a mirror let in behind the screen
    let on = |x: f32, y: f32| top(x, y) + Vec3::Y * 0.010;
    b.rides("wiper", rod(top(0.888, 0.05) + Vec3::Y * 0.006, on(1.42, -0.28), 0.0045).with(&Mesh::tube(&path(&[on(1.02, -0.36), on(1.42, -0.28), on(1.80, -0.17)], 0.02), 0.0045, 8)).with(&blob(Vec3::new(0.018, 0.012, 0.018)).moved(top(0.888, 0.05))), Finish::Black, 0.9, "front body");
    b.rides("mirror", boxed(c(2.300, 0.0, 0.975), [0.105, 0.030, 0.014], 0.012).with(&rod(c(2.310, 0.0, 0.990), c(2.390, 0.0, 1.040), 0.007)), Finish::Black, 0.4, "roof");
    b.rides("mirror glass", boxed(c(2.315, 0.0, 0.975), [0.096, 0.024, 0.0012], 0.001), Finish::Mirror, 0.1, "roof");
    b.rides("door handle ~", boxed(side(2.545, 0.600, 0.0015), [0.004, 0.011, 0.046], 0.004), Finish::Black, 0.2, "door ~");
}

/// A flat painted dish with a ring of holes near its edge, and the bright rim outside it.
fn wheel() -> (Mesh, Mesh) {
    let k = 0.184;
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let rim = Mesh::lathe(&v(&[
        [0.078, k - 0.022], [0.084, k - 0.018], [0.086, k - 0.008], [0.088, k + 0.004], [0.088, k + 0.010], [0.083, k + 0.012], [0.074, k + 0.000], [0.050, k - 0.004], [0.020, k - 0.020], [-0.040, k - 0.020], [-0.070, k - 0.004], [-0.083, k + 0.010], [-0.088, k + 0.008], [-0.078, k - 0.010], [-0.040, k - 0.026], [0.020, k - 0.028], [0.060, k - 0.026], [0.078, k - 0.022],
    ]), 120);
    let face = Curve::new(&[[0.0790, k - 0.007], [0.0835, k - 0.012], [0.0845, k - 0.030], [0.0850, 0.090], [0.0870, 0.040], [0.0875, 0.0005]]);
    let disc = Mesh::grid(70, 420, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, q * c, q * s)
    }).weld(1e-6).drop(|p| {
        let a = ((p.z.atan2(p.y) / (TAU / 28.0)).rem_euclid(1.0) - 0.5) * TAU / 28.0;
        let q = p.y.hypot(p.z);
        square(Vec2::new(a * q, q), [-0.0095, k - 0.0360], [0.0095, k - 0.0240], 0.003)
    }).hem(0.0015, 0.010, |p| (0.10..k - 0.018).contains(&p.y.hypot(p.z)));
    (rim, disc)
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.215, tail: 3.540,
    high: [0.500, 0.560, 0.520, 0.500], low: [0.330, 0.250, 0.300, 0.330], rail: [0.440, 0.460],
    scuttle: 1.180, wall: 2.830, scuttle_top: [1.120, 0.700, 0.640], wall_top: [2.860, 0.800, 0.560],
    sill: [0.800, 0.225, 0.052], floor: 0.150, tub: [0.330, 0.315], hub: [0.290, 0.290], mass: 95.0,
};

fn legs<'a>(wheel: &'a (Mesh, Mesh)) -> [Legs<'a>; 2] {
    let one = |axle, x: f32, track, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track, tyre: TYRE, inner, arms, top, gas: true, wheel: &wheel.0, nuts: &wheel.1, rim: Finish::Steel, cap: Finish::Paint };
    [one("front", AXLE, TRACK, 0.470, [0.420, 0.235], 0.560), one("rear", REAR, REAR_TRACK, 0.480, [0.410, 0.250], 0.480)]
}

/// The frame, wheels, engine and tanks; `edge` is the fold of the pyramid over them.
pub(crate) fn works(b: &mut Bench, edge: impl Fn(f32) -> Vec2, side: impl Fn(f32, f32) -> f32, top: impl Fn(f32, f32) -> f32) {
    CAGE.build(b, side, top);
    let steel = hot();
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, 1.8, kg, &steel);
    // four posts of the pyramid stand just inside its folds
    let along = |x: f32, down: f32, y: f32| [x, edge(x).x - y, edge(x).y - down];
    tube(b, "screen post ~", &[[1.140, 0.660, 0.655], [1.240, 0.560, 0.790], along(1.55, 0.034, 0.018), along(2.0, 0.034, 0.018), along(2.40, 0.036, 0.022)], 0.012, 0.015, 3.6);
    tube(b, "roof bow front", &[[2.400, -0.205, 1.010], [2.400, 0.0, 1.022], [2.400, 0.205, 1.010]], 0.016, 0.010, 0.8);
    tube(b, "roof hoop frame ~", &[[2.712, 0.190, 1.022], [2.712, 0.260, 1.000], [2.712, 0.560, 0.830], [2.712, 0.830, 0.672], [2.712, 0.868, 0.600], [2.720, 0.860, 0.400], [2.730, 0.810, 0.270]], 0.026, 0.012, 4.2);
    tube(b, "roof bow rear", &[[2.715, -0.215, 1.020], [2.715, 0.0, 1.030], [2.715, 0.215, 1.020]], 0.026, 0.010, 1.0);
    tube(b, "tail post of the roof ~", &[along(2.79, 0.040, 0.024), along(3.10, 0.032, 0.020), along(3.40, 0.032, 0.020), along(3.585, 0.036, 0.030)], 0.012, 0.012, 2.4);
    b.sheet("front bumper arm ~", beam(&[c(0.110, 0.350, 0.390), c(0.215, 0.410, 0.385), c(0.320, 0.425, 0.380)], 0.016, 0.026), Finish::Under, 1.8, 0.9, &steel);
    b.sheet("rear bumper arm ~", beam(&[c(3.480, 0.440, 0.400), c(3.560, 0.440, 0.400), c(3.625, 0.430, 0.400)], 0.016, 0.026), Finish::Under, 1.8, 0.8, &steel);
    b.sheet("side beam ~", beam(&[c(1.420, 0.868, 0.560), c(2.0, 0.888, 0.565), c(2.590, 0.888, 0.565)], 0.010, 0.030), Finish::Under, 1.6, 3.2, &steel);
    let w = wheel();
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(0.850, -0.33, 0.330), c(0.850, 0.33, 0.330), 0.019).with(&rod(c(0.850, 0.33, 0.330), c(0.795, 0.690, 0.300), 0.007)).with(&rod(c(0.850, -0.33, 0.330), c(0.795, -0.690, 0.300), 0.007)), Finish::Alloy, 7.0, "steering rack");
    // a four, lying forward across the nose with its gearbox at its left end
    b.stage = 4;
    Mill { place: c(0.560, -0.070, 0.330), turn: Quat::from_rotation_y(PI), row: 4, pitch: 0.092, lean: &[1.02], tall: 0.175, trumpets: false, covers: Finish::Alloy, mass: 125.0 }.build(b);
    b.lump("gearbox", boxed(c(0.610, 0.265, 0.345), [0.110, 0.100, 0.130], 0.03).with(&blob(Vec3::new(0.10, 0.10, 0.11)).moved(c(0.685, 0.200, 0.300))), Finish::Alloy, 34.0, "engine");
    b.inner("drive shaft ~", half_shaft(c(0.690, 0.215, 0.295), c(AXLE, 0.640, 0.289)), Finish::Black, 5.0, "engine");
    let (fins, slab) = radiator(c(0.200, 0.0, 0.415), 0.330, 0.095, 0.25);
    b.caged("radiator", fins, slab, Finish::Black, 1.2, 9.0, &alloy());
    b.rides("radiator fan ~", turned(c(0.232, 0.150, 0.415), -Vec3::Z, &[[0.0, 0.088], [0.03, 0.088], [0.03, 0.082], [0.004, 0.082], [0.004, 0.028], [0.04, 0.028], [0.04, 0.0]], 40), Finish::Black, 1.4, "radiator");
    b.inner("coolant hoses", Mesh::tube(&path(&[c(0.215, 0.29, 0.470), c(0.30, 0.31, 0.530), c(0.42, 0.24, 0.520)], 0.012), 0.016, 14).with(&Mesh::tube(&path(&[c(0.215, -0.29, 0.350), c(0.33, -0.33, 0.300), c(0.47, -0.27, 0.330)], 0.012), 0.016, 14)), Finish::Rubber, 1.6, "engine");
    b.lump("battery", boxed(c(0.985, 0.360, 0.560), [0.085, 0.085, 0.065], 0.008), Finish::Black, 14.0, "battery");
    b.lump("fluid tank", turned(c(0.985, -0.340, 0.490), Vec3::Y, &[[0.0, 0.0], [0.0, 0.070], [0.006, 0.075], [0.120, 0.075], [0.135, 0.060], [0.140, 0.030], [0.156, 0.030], [0.158, 0.0]], 44), Finish::Second, 5.0, "fluid tank");
    b.lump("pressure sphere", blob(Vec3::splat(0.060)).moved(c(0.965, -0.140, 0.585)).with(&rod(c(0.965, -0.14, 0.530), c(0.965, -0.14, 0.470), 0.018)), Finish::Second, 3.0, "pressure sphere");
    b.lump("fuel tank", boxed(c(3.060, 0.0, 0.335), [0.400, 0.085, 0.115], 0.03), Finish::Black, 42.0, "fuel tank");
    b.lump("exhaust pipe", Mesh::tube(&path(&[c(0.65, -0.12, 0.240), c(0.86, -0.06, 0.150), c(1.25, 0.0, 0.205), c(2.70, 0.0, 0.205), c(2.90, -0.05, 0.205), c(3.15, -0.18, 0.200), c(3.36, -0.20, 0.290)], 0.02), 0.021, 16), Finish::Steel, 6.0, "exhaust");
    silencer(b, c(3.400, 0.0, 0.330), 0.330, [0.080, 0.075], &[(-0.300, 0.020)], c(3.670, 0.0, 0.255));
}

/// Three seats in a chevron, a pod for all the controls, brown carpet up the walls.
fn inside(b: &mut Bench) {
    b.stage = 5;
    let pads = |s: f32, q: f32| {
        // five slats in a sunken panel
        let in_ = ease(0.74, 0.66, q.abs()) * ease(0.05, 0.10, s) * ease(0.93, 0.88, s);
        let slat = (s * 15.0).fract();
        0.014 * (1.0 - in_) + in_ * 0.013 * (1.0 - (2.0 * slat - 1.0).abs().powi(6)) + 0.030 * ease(0.70, 0.95, q.abs()) * ease(0.02, 0.2, s) * ease(0.80, 0.70, s)
    };
    // the one in the middle sits higher, over the tunnel
    let mut seat = |n: &str, x: f32, y: f32, lift: f32, kg: f32| {
        let spine = [[1.600, 0.225], [1.640, 0.300], [1.760, 0.336], [1.980, 0.300], [2.190, 0.272], [2.285, 0.300], [2.345, 0.420], [2.420, 0.600], [2.500, 0.770], [2.530, 0.835], [2.556, 0.845]].map(|[a, z]| [a + x, 0.2 + (z - 0.2) * lift + if y == 0.0 { 0.042 } else { 0.0 }]);
        let (pad, shell) = shell_seat(&spine, |s| 0.235 - 0.012 * ease(0.4, 0.6, s) - 0.060 * ease(0.70, 1.0, s), pads, |a, w, z| c(a, y + w, z));
        b.lump(n, pad.with(&shell), Finish::Leather, kg, n);
    };
    seat("driver's seat", 0.0, 0.0, 1.0, 15.0);
    seat("passenger seat ~", 0.215, 0.500, 0.76, 13.0);
    b.lump("seat pedestal", boxed(c(1.960, 0.0, 0.245), [0.150, 0.045, 0.24], 0.02), Finish::Black, 4.0, "driver's seat");
    b.inner("belt buckle", boxed(c(2.215, 0.262, 0.330), [0.010, 0.045, 0.014], 0.006), Finish::Red, 0.2, "driver's seat");
    let hump = |y: f32| 0.112 * ease(0.150, 0.085, y.abs());
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.200 + 1.610 * s, -0.755 + 1.51 * t); c(x, y, 0.180 + hump(y)) }), Finish::Carpet, 9.0, "floor");
    b.rides("sill carpet ~", Mesh::grid(50, 20, |s, t| { let z = 0.180 + 0.330 * t; c(1.230 + 1.560 * s, 0.752 + 0.090 * ease(0.27, 0.31, z), z) }), Finish::Carpet, 1.6, "floor");
    b.rides("footwell carpet", Mesh::grid(20, 40, |s, t| c(1.225 - 0.060 * s, -0.700 + 1.40 * t, 0.180 + 0.370 * s)), Finish::Carpet, 1.5, "front bulkhead");
    // boot: a carpeted deck under the glass
    b.sheet("boot floor", Mesh::grid(50, 60, |s, t| c(2.900 + 0.630 * s, -0.815 + 1.63 * t, 0.600 + 0.004 * ((s * 60.0).sin() * 3.0).clamp(-1.0, 1.0))), Finish::Carpet, 1.2, 9.0, &mild());
    b.sheet("shelf ~", Mesh::grid(16, 24, |s, t| c(2.800 + 0.10 * s, 0.10 + 0.70 * t, 0.660 + 0.012 * (s * PI).sin())), Finish::Leather, 2.5, 1.0, &grp());
    // dash: a low shelf that swells into a pod in front of the driver
    let shelf = Curve::new(&[[0.960, 0.720], [1.050, 0.745], [1.180, 0.735], [1.290, 0.705], [1.320, 0.670], [1.300, 0.600], [1.250, 0.500]]);
    b.sheet("dash", Mesh::grid(50, 120, |s, t| {
        let [x, z] = shelf.at(shelf.len() * s);
        let y = -0.700 + 1.40 * t;
        c(x + 0.10 * (y / 0.70).powi(2) * ease(1.0, 1.25, x), y * (1.0 - 0.16 * ease(1.10, 0.96, x)), z - 0.030 * (y / 0.70).powi(2))
    }), Finish::Leather, 3.0, 9.0, &grp());
    let pod = |s: f32, a: f32| {
        // a horn, narrow at the dash and wide toward the driver
        let (x, z) = (1.180 + 0.440 * s, 0.660 + 0.012 * s);
        let (w, h) = (0.120 + 0.085 * s, 0.062 + 0.040 * s);
        let (k, n) = a.sin_cos();
        let e = (k.abs().powf(2.8) + n.abs().powf(2.8)).powf(-1.0 / 2.8);
        c(x, w * e * n, z + h * e * k)
    };
    b.sheet("control pod", Mesh::grid(40, 90, |s, t| pod(s, t * TAU)), Finish::Leather, 3.0, 4.0, &grp());
    b.rides("pod face", Mesh::grid(16, 90, |s, t| c(1.612, 0.0, 0.672).lerp(pod(0.985, t * TAU), 1.0 - 0.99 * s) + Vec3::Z * 0.018 * s), Finish::Dial, 0.6, "control pod");
    let mut keys = Mesh::default();
    for sgn in [-1.0f32, 1.0] {
        for i in 0..7 {
            let a = 0.62 + 0.21 * i as f32 - 0.62;
            let a = if sgn > 0.0 { a - 0.42 } else { PI - a + 0.42 };
            let p = pod(1.0, a);
            keys.add(&boxed(p - Vec3::Z * 0.012, [0.013, 0.010, 0.016], 0.006));
        }
    }
    b.rides("pod keys", keys, Finish::Second, 0.4, "control pod");
    let (mut warn, mut amber) = (Mesh::default(), Mesh::default());
    for i in 0..4 {
        for j in 0..3 {
            let m = boxed(c(1.606, -0.110 - 0.028 * j as f32, 0.715 - 0.024 * i as f32), [0.012, 0.010, 0.002], 0.001);
            if j == 0 { amber.add(&m) } else { warn.add(&m) };
        }
    }
    b.rides("warning lights", warn, Finish::Red, 0.1, "control pod");
    b.rides("caution lights", amber, Finish::Amber, 0.1, "control pod");
    b.rides("road computer", boxed(c(1.602, 0.095, 0.690), [0.062, 0.042, 0.004], 0.003), Finish::Black, 0.6, "control pod");
    let mut screen = Mesh::default();
    for i in 0..5 {
        screen.add(&boxed(c(1.607, 0.095 - 0.004 * i as f32, 0.716 - 0.013 * i as f32), [0.046 - 0.006 * i as f32, 0.0018, 0.002], 0.001));
    }
    b.rides("road computer lines", screen, Finish::Amber, 0.05, "control pod");
    b.rides("radio", boxed(c(1.560, 0.245, 0.600), [0.046, 0.028, 0.060], 0.010), Finish::Leather, 1.2, "control pod");
    b.rides("radio keys", (0..6).fold(Mesh::default(), |m, i| m.with(&boxed(c(1.622, 0.222 + 0.022 * (i % 3) as f32, 0.588 + 0.018 * (i / 3) as f32), [0.007, 0.006, 0.003], 0.002))), Finish::Black, 0.1, "control pod");
    let vent = (0..7).fold(Mesh::default(), |m, i| m.with(&bead(&[0.24f32, 0.40, 0.60].map(|y| c(1.318 + 0.10 * (y / 0.70).powi(2) - 0.003 * i as f32, y, 0.700 - 0.0095 * i as f32 - 0.030 * (y / 0.70).powi(2))), 0.004, 0.0028, false)));
    b.rides("dash vent ~", vent, Finish::Black, 0.3, "dash");
    let axis = Vec3::new(0.0, 0.30, -0.954);
    helm(b, c(1.700, 0.0, 0.672), axis, 0.178, 0.0150, &[(-0.52, 0.050), (0.52, 0.050)], 0.050, Finish::Leather, Finish::Leather, c(1.290, 0.0, 0.545), c(0.880, 0.080, 0.345));
    let mut pad = Mesh::default();
    for i in 0..9 {
        pad.add(&boxed(c(1.704, -0.022 + 0.022 * (i % 3) as f32, 0.654 + 0.020 * (i / 3) as f32), [0.007, 0.006, 0.004], 0.003));
    }
    b.inner("wheel keypad", pad, Finish::Black, 0.1, "steering wheel");
    b.rides("pedals", [0.095f32, -0.055, -0.150].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.330, y, 0.345), [0.034, 0.036, 0.006], 0.004).turned(Quat::IDENTITY)).with(&rod(c(1.325, y, 0.345), c(1.190, y, 0.520), 0.007))), Finish::Black, 2.0, "front bulkhead");
    b.lump("heater box", boxed(c(1.010, 0.0, 0.640), [0.210, 0.055, 0.060], 0.02), Finish::Black, 11.0, "heater box");
    b.rides("floor bin ~", boxed(c(1.760, 0.330, 0.245), [0.060, 0.060, 0.20], 0.012), Finish::Leather, 1.4, "floor");
    b.stage = 6;
    b.sheet("door casing ~", Mesh::grid(60, 30, |s, t| {
        let z = 0.500 + 0.195 * t;
        let from = door_front(z) + 0.045;
        c(from + (2.600 - from) * s, 0.852 - 0.030 * ease(0.5, 0.62, t) * ease(1.0, 0.8, t), z)
    }), Finish::Leather, 2.0, 5.0, &grp());
    b.rides("door pull ~", boxed(c(2.360, 0.826, 0.605), [0.012, 0.020, 0.075], 0.010), Finish::Leather, 0.4, "door casing ~");
    b.rides("door speaker ~", turned(c(1.560, 0.848, 0.575), -Vec3::X, &[[0.0, 0.062], [0.006, 0.062], [0.007, 0.055], [0.004, 0.0]], 40), Finish::Black, 0.8, "door casing ~");
}

pub(crate) fn joints(b: &mut Bench) {
    for l in legs(&(Mesh::default(), Mesh::default())) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("sill panel ~", "front body", 0.03, 7.0), ("sill panel ~", "rear body", 0.03, 7.0), ("sill panel ~", "sill tube ~", 0.12, 7.0), ("sill panel ~", "roof hoop", 0.03, 7.0),
        ("front body", "hinge post ~", 0.18, 7.0), ("front body", "front wheel tub ~", 0.06, 6.0), ("front body", "front upper tube ~", 0.25, 6.0), ("rear body", "roof hoop", 0.03, 7.0), ("rear body", "rear wheel tub ~", 0.08, 6.0), ("rear body", "tail post of the roof ~", 0.05, 6.0),
        ("roof", "roof hoop", 0.03, 7.0), ("roof", "roof bow front", 0.05, 7.0), ("roof hoop", "roof bow rear", 0.05, 7.0), ("roof hoop", "roof hoop frame ~", 0.06, 7.0),
        ("screen post ~", "scuttle upper tube", 0.08, 26.0), ("screen post ~", "roof bow front", 0.05, 24.0), ("roof bow front", "roof", 0.05, 8.0), ("roof bow rear", "roof hoop frame ~", 0.05, 24.0), ("roof hoop frame ~", "sill tube ~", 0.06, 30.0), ("roof hoop frame ~", "lock post ~", 0.20, 24.0), ("tail post of the roof ~", "roof hoop frame ~", 0.10, 20.0), ("screen post ~", "front body", 0.06, 6.0),
        ("front bumper arm ~", "front upper crossmember", 0.14, 20.0), ("front bumper arm ~", "front post ~", 0.09, 20.0), ("rear bumper arm ~", "tail post ~", 0.06, 20.0), ("side beam ~", "door ~", 0.09, 8.0), ("door casing ~", "door ~", 0.11, 4.0),
        ("hood frame", "hood", 0.03, 2.5), ("boot floor", "rear body", 0.12, 4.0), ("boot floor", "engine bulkhead", 0.10, 4.0), ("shelf ~", "engine bulkhead", 0.14, 2.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach) in [("windscreen", "screen post ~", 0.06), ("windscreen", "roof", 0.04), ("windscreen", "front body", 0.045), ("rear window", "tail post of the roof ~", 0.06), ("rear window", "roof hoop", 0.045), ("rear window", "rear body", 0.045), ("rear quarter glass ~", "tail post of the roof ~", 0.05), ("rear quarter glass ~", "rear body", 0.03), ("door glass ~", "door ~", 0.035)] {
        b.weld(x, y, reach, 0.06, 2.5);
    }
    b.weld("tail panel", "rear body", 0.04, 0.08, 2.5);
    b.weld("headlamp housing ~", "front body", 0.10, 0.08, 1.5);
    b.weld("headlamp ~", "headlamp housing ~", 0.10, 0.08, 1.0);
    b.weld("fuel flap ~", "front body", 0.03, 0.10, 1.0);
    b.weld("front bumper cover", "front body", 0.05, 0.10, 2.5);
    b.weld("rear bumper cover", "rear body", 0.05, 0.10, 2.5);
    b.weld("rear bumper cover", "sill panel ~", 0.03, 0.10, 2.0);
    b.weld("front bumper cover", "front bumper bar", 0.12, 0.10, 4.0);
    b.weld("rear bumper cover", "rear bumper bar", 0.12, 0.10, 4.0);
    b.weld("dash", "scuttle upper tube", 0.16, 0.14, 5.0);
    b.weld("control pod", "dash", 0.09, 0.05, 3.0);
    b.bolt("front bumper bar", "front bumper arm ~", c(0.108, 0.350, 0.390), 20.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(3.625, 0.400, 0.400), 20.0);
    b.bolt("hood frame", "front body", c(0.850, 0.60, 0.740), 15.0);
    b.bolt_once("hood frame", "front upper crossmember", c(0.200, 0.0, 0.620), 5.0);
    b.bolt("door ~", "hinge post ~", c(1.180, 0.700, 0.745), 26.0);
    b.bolt("door ~", "hinge post ~", c(1.360, 0.920, 0.520), 24.0);
    b.bolt("door ~", "roof hoop frame ~", c(2.620, 0.910, 0.580), 16.0);
    b.bolt("steering rack", "front lower tube ~", c(0.850, 0.32, 0.310), 12.0);
    b.bolt_once("engine block", "front lower tube right", c(0.560, -0.34, 0.300), 38.0);
    b.bolt_once("gearbox", "front lower tube left", c(0.610, 0.37, 0.300), 38.0);
    b.bolt("radiator", "front lower crossmember", c(0.200, 0.25, 0.330), 5.0);
    b.bolt("radiator", "front upper crossmember", c(0.220, 0.25, 0.500), 5.0);
    b.bolt_once("battery", "front bulkhead", c(1.060, 0.36, 0.56), 8.0);
    b.bolt_once("fluid tank", "front bulkhead", c(1.060, -0.34, 0.56), 6.0);
    b.bolt_once("pressure sphere", "front bulkhead", c(1.020, -0.14, 0.56), 6.0);
    b.bolt("heater box", "front bulkhead", c(1.070, 0.18, 0.62), 6.0);
    b.bolt("fuel tank", "rear lower tube ~", c(3.060, 0.38, 0.310), 14.0);
    b.bolt("silencer", "rear lower tube ~", c(3.400, 0.30, 0.330), 5.0);
    b.bolt("seat pedestal", "floor", c(1.800, 0.140, 0.200), 9.0);
    b.bolt("seat pedestal", "floor", c(2.150, 0.140, 0.200), 9.0);
    b.bolt("passenger seat ~", "floor", c(1.990, 0.500, 0.220), 9.0);
    b.bolt("passenger seat ~", "floor", c(2.420, 0.500, 0.220), 9.0);
    b.bolt_once("steering column", "dash", c(1.300, 0.0, 0.550), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.170, 0.03, 0.480), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    works(&mut b, edge, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    settle(&mut b.parts, CAR.weighs);
    b.done()
}
