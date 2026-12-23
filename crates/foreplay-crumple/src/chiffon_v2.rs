// SPDX-License-Identifier: MPL-2.0
//! The pyramid of 1980 drawn a second time, from the cameras of five photographs solved together:
//! the nose with its long lamps down to the lip of the bumper, a fold line that is straight from
//! lamp to roof, black borders in the glass; inside a wheel that is open at its foot, a horn with
//! all the switches at the driver's fingers, ribbed chairs and bins in the doors.

use crate::chiffon::{self, SIGN, joints, works};
use crate::fascia::Board;
use crate::kit::{Bench, Car, Finish, Piece, Trim, at, blob, boxed, ellipse, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease};
use crate::wedge::{Drape, alloy, dots, glaze, grp, hot, mild, plastic, poly, settle, shell_seat, square};
use crate::works::{bead, beam, glide};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "chiffon-v2",
    trim: Trim { paint: [0.105, 0.062, 0.034], second: [0.060, 0.056, 0.066], metal: 0.55, seats: [0.37, 0.255, 0.150], carpet: [0.085, 0.040, 0.020] },
    make,
    ..chiffon::CAR
};

/// How far the front axle lies behind the tip of the nose.
const AXLE: f32 = 0.700;
const REAR: f32 = 3.205;

fn c(x: f32, y: f32, z: f32) -> Vec3 { at(x - AXLE, y, z) }
fn r(p: Vec3) -> Vec3 { Vec3::new(AXLE - p.z, p.x.abs(), p.y) }

/// Middle, edge of the pyramid, shoulder, widest line, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[0.0, 0.0, 0.556, 0.0], [0.20, 0.0, 0.612, 0.0], [0.40, 0.0, 0.648, 0.0], [0.62, 0.0, 0.696, 0.0], [0.88, 0.0, 0.761, 0.0], [2.214, 0.0, 1.052, 1.0], [2.805, 0.0, 1.076, 1.0], [3.65, 0.0, 0.734, 0.0]],
        &[[0.0, 0.785, 0.556, 0.0], [0.20, 0.748, 0.614, 0.0], [0.40, 0.718, 0.646, 0.0], [0.62, 0.670, 0.694, 0.0], [0.88, 0.606, 0.761, 0.0], [2.214, 0.230, 1.050, 1.0], [2.805, 0.230, 1.074, 1.0], [3.65, 0.846, 0.712, 0.0]],
        &[[0.0, 0.818, 0.522, 0.0], [0.20, 0.858, 0.578, 0.0], [0.45, 0.886, 0.612, 0.0], [0.90, 0.910, 0.646, 0.0], [1.30, 0.924, 0.676, 0.0], [2.00, 0.934, 0.680, 0.0], [2.80, 0.934, 0.680, 0.0], [3.65, 0.898, 0.676, 0.0]],
        &[[0.0, 0.838, 0.445, 0.0], [0.35, 0.898, 0.462, 0.0], [0.90, 0.930, 0.474, 0.0], [1.80, 0.947, 0.476, 0.0], [2.80, 0.947, 0.476, 0.0], [3.65, 0.915, 0.476, 0.0]],
        &[[0.0, 0.770, 0.190, 0.0], [0.35, 0.850, 0.178, 0.0], [0.90, 0.892, 0.158, 0.0], [1.60, 0.900, 0.150, 0.0], [2.60, 0.900, 0.150, 0.0], [3.10, 0.892, 0.215, 0.0], [3.65, 0.862, 0.262, 0.0]],
    ],
    round: &[0.0, 0.016, 0.060, 0.040, 0.0],
    crown: &[0.0, 0.003, 0.005, 0.022],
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
    0.115 * (y / 0.84).powf(2.6) + glide(&[[0.17, 0.245], [0.20, 0.235], [0.223, 0.180], [0.273, 0.090], [0.323, 0.024], [0.360, 0.006], [0.407, 0.0], [0.440, 0.006], [0.474, 0.034], [0.529, 0.092], [0.560, 0.122], [0.620, 0.165]], z)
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
/// The line round the car that parts body and bumpers; it sinks a little toward the nose.
fn belt(x: f32) -> f32 { BELT - 0.031 * ease(0.62, 0.05, x) }

/// Glass and metal of the slopes, each negative inside.
fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.0 { return 1.0; }
    // the fold runs back with the corner of the nose; the lid ends just above the lip
    (q.x - 0.872).max(belt(q.x) + 0.006 - q.z).max(q.y - fold_at(q.x) + 0.004).max((q.y - 0.300).min(0.5650 - q.z))
}
/// The fold of the pyramid in plan, with the nose drawn back at its corners.
fn fold_at(x: f32) -> f32 { glide(&[[0.10, 0.812], [0.22, 0.788], [0.40, 0.737], [0.60, 0.678], [0.88, 0.606]], x) }
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.74 { return 1.0; }
    (0.886 - q.x).max(q.x - 2.196).max(q.y - edge(q.x).x + 0.020)
}
fn upper(p: Vec3) -> f32 {
    // above the fold of the pyramid
    let q = r(p);
    q.y - edge(q.x).x
}
/// Where the door begins, slanting back and down.
fn door_front(z: f32) -> f32 {
    1.140 + (0.812 - z) * 1.02 - 0.45 * (0.690 - z).max(0.0)
}
fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.15 { return 1.0; }
    (door_front(q.z) - q.x).max(q.x - 2.647).max(BELT + 0.004 - q.z).max(edge(q.x).x - q.y + 0.004)
}
fn window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.15 { return 1.0; }
    (door_front(q.z) + 0.040 - q.x).max(q.x - 2.621).max(0.704 - q.z).max((edge(q.x).x - q.y + 0.018).max(q.z - edge(q.x).y + 0.012))
}
fn flap(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 || q.z < 0.60 { return 1.0; }
    (0.905 + (0.76 - q.z) * 0.55 - q.x).max(q.x - door_front(q.z) + 0.030).max(0.672 - q.z).max(edge(q.x).x - q.y + 0.020)
}
fn band(p: Vec3) -> f32 {
    let q = r(p);
    (2.647 - q.x).max(q.x - 2.811).max(BELT + 0.004 - q.z)
}
fn rear_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.68 { return 1.0; }
    (2.837 - q.x).max(q.x - 3.600).max(q.y - edge(q.x).x - 0.004)
}
fn rear_side_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.2 || q.z < 0.68 { return 1.0; }
    (2.837 - q.x).max(q.x - 3.600).max(0.704 - q.z).max(edge(q.x).x - q.y + 0.005)
}
fn lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.40 || q.y < 0.03 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.058, 0.4600], [0.150, 0.4600], [0.812, 0.4660], [0.792, 0.5560], [0.780, 0.5650], [0.150, 0.5600], [0.108, 0.5480]], 0.005)
}
fn tail_panel(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.45 { return 1.0; }
    square(Vec2::new(q.y, q.z), [-0.848, 0.508], [0.848, 0.668], 0.008)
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
    let low = |p: Vec3| r(p).z - belt(r(p).x) - 0.0015;
    let mask = |p: Vec3| hood(p).min(screen(p)).min(rear_glass(p)).min(rear_side_glass(p)).min(lamp(p)).min(tail_panel(p));
    let whole = skin.drop(|p| mask(p) - GAP);
    let above = whole.clone().drop(low);
    b.stage = 3;
    let front = above.keep(|p| r(p).x - 1.9).drop(|p| door(p) - GAP).drop(front_arch).drop(|p| flap(p) - 0.0038).keep(|p| r(p).x - 1.6);
    b.sheet("front body", fold(front, 0.002, 0.012).both(), Finish::Paint, 0.9, 17.0, &mild);
    let hoop = above.keep(|p| band(p) + GAP);
    let roof = above.keep(|p| (2.198 - r(p).x).max(r(p).x - 2.647 + GAP).max(upper(p) - 0.002));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 0.9, 3.0, &mild);
    b.sheet("roof hoop", fold(hoop, 0.002, 0.014).both(), Finish::Paint, 1.0, 8.0, &mild);
    let back = above.keep(|p| 2.811 + GAP - r(p).x).drop(rear_arch);
    b.sheet("rear body", fold(back, 0.002, 0.012).both(), Finish::Paint, 0.9, 19.0, &mild);
    // below the line
    let under = whole.keep(|p| r(p).z - belt(r(p).x) + 0.0015).drop(front_arch).drop(rear_arch);
    b.sheet("sill panel ~", fold(under.keep(|p| (0.75 - r(p).x).max(r(p).x - 3.05)).keep(|p| 0.5 - r(p).y), 0.002, 0.012), Finish::Paint, 0.9, 8.0, &mild);
    b.stage = 9;
    b.sheet("front bumper cover", under.keep(|p| r(p).x - 0.72).map(|p| p + Vec3::Z * 0.012 * ease(0.42, 0.20, r(p).x) * ease(0.25, 0.36, r(p).y.max(r(p).z))).hem(0.004, 0.022, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 3.2, 8.0, &plastic());
    b.sheet("rear bumper cover", under.keep(|p| 3.0530 - r(p).x).map(|p| p - Vec3::Z * LEDGE * ease(3.30, 3.60, r(p).x)).hem(0.004, 0.012, |p| p.x.abs() > 1e-4 && (r(p).z < BELT - 0.004 || r(p).x < 3.45)).hem(0.005, 0.052, |p| r(p).z > BELT - 0.004 && r(p).x >= 3.45).both(), Finish::Paint, 3.2, 9.0, &plastic());
    // doors rise on a hinge at the foot of the screen
    b.stage = 6;
    let leaf = above.keep(|p| door(p) + GAP).drop(window);
    b.sheet("door ~", fold(leaf, 0.002, 0.018), Finish::Paint, 0.9, 12.0, &mild);
    glaze(b, "door glass ~", skin.keep(|p| window(p) + 0.001), "door ~", 4.0, 7.0, 0.010, &toughened());
    b.stage = 8;
    b.sheet("hood", fold(skin.keep(|p| hood(p) + GAP).drop(|p| lamp(p) - GAP), 0.002, 0.014).both(), Finish::Paint, 1.1, 11.0, &alloy());
    b.sheet("hood frame", skin.keep(|p| hood(p) + 0.012).drop(|p| lamp(p) - 0.012).offset(-0.016).keep(|p| {
        let q = r(p);
        (0.590 - q.z).max((-(hood(p) + 0.075)).min((q.y - 0.55 * ((q.x - 0.45) / 0.4).abs()).abs() - 0.030))
    }).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 4.0, &alloy());
    b.rides("hood hinge ~", boxed(top(0.862, 0.268) + Vec3::Y * 0.004, [0.078, 0.005, 0.022], 0.004), Finish::Paint, 0.3, "hood");
    b.sheet("fuel flap ~", fold(skin.keep(|p| flap(p) + GAP), 0.0015, 0.008), Finish::Paint, 0.9, 0.5, &mild);
    b.stage = 5;
    glaze(b, "windscreen", skin.keep(screen).both(), "front body", 6.0, 24.0, 0.013, &laminated());
    glaze(b, "rear window", skin.keep(rear_glass).both(), "rear body", 4.0, 13.0, 0.012, &toughened());
    glaze(b, "rear quarter glass ~", skin.keep(rear_side_glass), "rear body", 4.0, 3.5, 0.009, &toughened());
    // black borders burnt into the glass from inside
    let mut frit = |n: &str, of: &dyn Fn(Vec3) -> f32, wide: f32, both: bool, on: &str| {
        let m = skin.keep(of).keep(|p| -(of(p) + wide)).offset(-0.0065);
        b.rides(n, if both { m.both() } else { m }, Finish::Black, 0.2, on);
    };
    frit("windscreen border", &screen, 0.050, true, "windscreen");
    frit("rear window border", &rear_glass, 0.030, true, "rear window");
    frit("door glass border ~", &window, 0.026, false, "door glass ~");
    frit("rear quarter glass border ~", &rear_side_glass, 0.024, false, "rear quarter glass ~");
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
        sill.add(&runs(1.090 + 0.035 * i as f32, 3.045, i));
        tail.add(&runs(3.060, 3.60, i)).add(&bead(&(0..=30).map(|k| stern(0.86 * k as f32 / 30.0, z(i), 0.0004)).collect::<Vec<_>>(), 0.0028, 0.0028, false));
        let z = 0.322 + 0.0190 * i as f32;
        chin.add(&bead(&(0..=60).map(|k| face(0.800 * k as f32 / 60.0, z, 0.0130)).collect::<Vec<_>>(), 0.0026, 0.0026, false));
        chin.add(&bead(&(0..=20).map(|k| side(0.255 + (0.335 - 0.255) * k as f32 / 20.0, z, 0.0006)).collect::<Vec<_>>(), 0.0014, 0.0026, false));
    }
    b.rides("sill grooves ~", sill, Finish::Black, 0.1, "sill panel ~");
    b.rides("rear bumper grooves ~", tail, Finish::Black, 0.1, "rear bumper cover");
    b.rides("front bumper grooves ~", chin, Finish::Black, 0.1, "front bumper cover");
    ends(b, &skin);
}

/// The outline of a small rectangle laid on a surface.
fn rounded_frame(put: impl Fn(f32, f32) -> Vec3, o: [f32; 2], h: [f32; 2]) -> Mesh {
    let k = [[-1.0f32, -1.0f32], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let line: Vec<Vec3> = (0..4).flat_map(|i| { let (a, b) = (k[i], k[(i + 1) % 4]); (0..12).map(move |j| { let t = j as f32 / 12.0; [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t] }) }).map(|q| put(o[0] + h[0] * q[0], o[1] + h[1] * q[1])).collect();
    bead(&line, 0.0022, 0.0016, true)
}

fn ends(b: &mut Bench, skin: &Mesh) {
    b.stage = 8;
    // three reflectors a side behind one long fluted glass, the turn signal in its outer end
    let glass = skin.keep(|p| lamp(p) + 0.001);
    b.sheet("headlamp housing ~", glass.clone().offset(-0.075).hem(0.004, 0.055, |_| true), Finish::Mirror, 2.0, 1.6, &plastic());
    let mut bowls = Mesh::default();
    for y in [0.205f32, 0.396, 0.587] {
        let o = face(y, 0.512, -0.022);
        bowls.add(&Mesh::grid(20, 48, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let e = (s.abs().powi(4) + k.abs().powi(4)).powf(-0.25);
            o + Vec3::new(0.090 * a * k * e, 0.043 * a * s * e, -0.052 * (1.0 - a * a) - 0.38 * 0.043 * a * s * e)
        })).add(&blob(Vec3::new(0.012, 0.012, 0.020)).moved(o - Vec3::Z * 0.034));
        bowls.add(&bead(&[o + Vec3::new(0.0955, -0.044, 0.012), o + Vec3::new(0.0955, 0.044, -0.020)], 0.0022, 0.0022, false));
    }
    // bright plate between the bowls
    let plate = glass.keep(|p| r(p).y - 0.694).offset(-0.024).drop(|p| { let q = r(p); [0.205f32, 0.396, 0.587].iter().map(|y| { let (u, v) = ((q.y - y) / 0.088, (q.z - 0.512) / 0.042); (u.powi(4) + v.powi(4)).powf(0.25) - 1.0 }).fold(f32::MAX, f32::min) * 0.05 });
    b.rides("headlamp plate ~", plate, Finish::Silver, 0.2, "headlamp housing ~");
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.6, "headlamp housing ~");
    b.rides("front turn lamp ~", glass.keep(|p| 0.692 - r(p).y).offset(-0.012), Finish::Amber, 0.2, "headlamp housing ~");
    let flute = |p: Vec3| 0.0008 * (p.x * 420.0).sin();
    b.sheet("headlamp ~", crate::wedge::pressed(glass.clone(), flute), Finish::Fluted, 3.0, 1.4, &plastic());
    b.rides("headlamp rim ~", bead(&crate::works::rim_of(&glass, 220), 0.0030, 0.0030, true), Finish::Chrome, 0.2, "headlamp housing ~");
    b.sheet("front bumper bar", beam(&[c(0.190, -0.58, 0.390), c(0.105, -0.35, 0.390), c(0.085, 0.0, 0.390), c(0.105, 0.35, 0.390), c(0.190, 0.58, 0.390)], 0.020, 0.040), Finish::Under, 2.0, 6.5, &hot());
    b.rides("tow eye", turned(c(0.030, 0.0, 0.300), Vec3::Z, &[[0.0, 0.0], [0.0, 0.011], [0.010, 0.011], [0.012, 0.0]], 24), Finish::Black, 0.1, "front bumper cover");
    // tail: lamps at the sides, a sign of small lights between them
    let end = skin.keep(|p| tail_panel(p) + 0.0015);
    let span = |lo: f32, hi: f32, rib: f32| Mesh::grid(((hi - lo) * 900.0) as usize, 24, |s, t| {
        let (y, z) = (lo + (hi - lo) * s, 0.5095 + 0.157 * t);
        stern(y.max(0.0), z, 0.0008 * (y * rib).sin() * ease(0.0, 0.03, t.min(1.0 - t)))
    });
    b.sheet("tail panel", end.clone().offset(-0.012).hem(0.003, 0.020, |p| p.x.abs() > 1e-4).both(), Finish::Black, 2.5, 3.0, &plastic());
    b.rides("tail lamp ~", span(0.692, 0.845, 420.0), Finish::Red, 0.6, "tail panel");
    b.rides("inner tail lamp ~", span(0.424, 0.689, 420.0), Finish::Red, 0.3, "tail panel");
    b.rides("reversing lamp ~", span(0.352, 0.421, 700.0), Finish::White, 0.2, "tail panel");
    b.rides("sign glass", span(0.0, 0.349, 0.0).offset(-0.004).both(), Finish::Black, 0.8, "tail panel");
    let mut sign = dots(&SIGN, 0.0074, 0.0024, |a, h| stern(a.abs(), 0.587 + h, -0.001).with_x(-a));
    for s in [-1.0f32, 1.0] {
        for i in 0..23 {
            for h in [-0.029f32, 0.029] {
                sign.add(&Mesh::block(Vec3::new(0.003, 0.003, 0.0015), 0.001).moved(stern(0.172 + 0.0074 * i as f32, 0.587 + h, -0.001) * Vec3::new(s, 1.0, 1.0)));
            }
        }
    }
    b.rides("sign lights", sign, Finish::White, 0.1, "tail panel");
    // a reflector let into each lamp
    b.rides("rear reflector ~", rounded_frame(|y, z| stern(y, z, 0.0012), [0.560, 0.538], [0.052, 0.013]), Finish::Black, 0.05, "tail panel");
    b.sheet("rear bumper bar", beam(&[c(3.590, -0.62, 0.400), c(3.625, -0.35, 0.400), c(3.635, 0.0, 0.400), c(3.625, 0.35, 0.400), c(3.590, 0.62, 0.400)], 0.018, 0.040), Finish::Under, 2.0, 6.0, &hot());
    // in place of a mirror an eye hangs from the roof
    let hang = |s: f32, t: f32| { let y = (2.0 * t - 1.0) * (0.170 - 0.072 * s); c(2.215 - 0.020 * s, y, 1.030 - 0.095 * s.powf(0.9)) };
    b.rides("roof console", Mesh::grid(20, 24, hang).thick(0.030), Finish::Leather, 0.8, "roof");
    b.rides("periscope", turned(c(2.225, 0.0, 0.978), -Vec3::Z, &[[0.0, 0.030], [0.030, 0.030], [0.032, 0.026], [0.020, 0.022]], 48), Finish::Black, 0.3, "roof");
    b.rides("mirror glass", turned(c(2.239, 0.0, 0.978), -Vec3::Z, &[[0.0, 0.0225], [0.006, 0.013], [0.008, 0.0]], 48).flipped(), Finish::Mirror, 0.1, "roof");
    b.rides("door handle ~", boxed(side(2.560, 0.600, 0.0015), [0.004, 0.011, 0.046], 0.004), Finish::Paint, 0.2, "door ~");
}

/// Three seats in a chevron, all the switches on a horn, brown carpet up the walls.
fn inside(b: &mut Bench) {
    b.stage = 5;
    // ribs of leather that bow forward, sunk in a plain border
    let pads = |s: f32, q: f32| {
        let in_ = ease(0.80, 0.74, q.abs()) * ease(0.05, 0.09, s) * ease(0.94, 0.90, s);
        let rib = (s * 14.0 + 0.42 * (q / 0.8).powi(2) * if s < 0.5 { 1.0 } else { -1.0 } + 0.6).fract();
        0.012 * (1.0 - in_) + in_ * 0.015 * (1.0 - (2.0 * rib - 1.0).abs().powi(9)) + 0.026 * ease(0.72, 0.97, q.abs()) * ease(0.02, 0.2, s) * ease(0.80, 0.70, s)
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
    b.rides("footwell carpet", Mesh::grid(24, 40, |s, t| c(1.232 - 0.075 * s, -0.835 + 1.67 * t, 0.180 + 0.480 * s)), Finish::Carpet, 1.5, "front bulkhead");
    // boot: a carpeted deck under the glass
    b.sheet("boot floor", Mesh::grid(50, 60, |s, t| c(2.900 + 0.630 * s, -0.815 + 1.63 * t, 0.600 + 0.004 * ((s * 60.0).sin() * 3.0).clamp(-1.0, 1.0))), Finish::Carpet, 1.2, 9.0, &mild());
    b.sheet("shelf ~", Mesh::grid(16, 24, |s, t| c(2.800 + 0.10 * s, 0.10 + 0.70 * t, 0.660 + 0.012 * (s * PI).sin())), Finish::Leather, 2.5, 1.0, &grp());
    // dash: a wall right across the car that bends round toward the doors, a long slit of air in it
    let wrap = |y: f32| 0.150 * (y / 0.70).powi(2);
    let shelf = Curve::new(&[[0.970, 0.718], [1.030, 0.738], [1.120, 0.738], [1.195, 0.715], [1.228, 0.675], [1.225, 0.600], [1.205, 0.500]]);
    b.sheet("dash", Mesh::grid(50, 120, |s, t| {
        let [x, z] = shelf.at(shelf.len() * s);
        let y = -0.760 + 1.52 * t;
        c(x + wrap(y) * ease(1.0, 1.25, x), y * (1.0 - 0.18 * ease(1.12, 0.98, x)), z - 0.026 * (y / 0.70).powi(2))
    }), Finish::Leather, 3.0, 9.0, &grp());
    let wall = |y: f32, z: f32, out: f32| c(glide(&[[0.500, 1.205], [0.600, 1.225], [0.655, 1.229], [0.690, 1.222], [0.715, 1.195]], z) + wrap(y) + out, y, z - 0.026 * (y / 0.70).powi(2));
    b.rides("dash slit", Mesh::grid(8, 90, |s, t| { let h = 2.0 * s - 1.0; let y = (2.0 * t - 1.0) * (0.585 - 0.020 * h); wall(y, 0.662 + 0.0230 * h, 0.0035) }).thick(0.002), Finish::Black, 0.3, "dash");
    let slats = (0..7).fold(Mesh::default(), |m, i| m.with(&bead(&(0..=60).map(|k| wall(0.400 * (k as f32 / 30.0 - 1.0), 0.6435 + 0.0062 * i as f32, 0.0055)).collect::<Vec<_>>(), 0.0014, 0.0030, false)));
    b.rides("dash slats", slats, Finish::Second, 0.3, "dash");
    b.rides("dash foot trim", bead(&(0..=60).map(|k| wall(0.740 * (k as f32 / 30.0 - 1.0), 0.506, 0.002)).collect::<Vec<_>>(), 0.012, 0.004, false), Finish::Black, 0.3, "dash");
    for (n, y, says) in [("speed display", 0.485f32, "000"), ("engine speed display", -0.485, "0.000")] {
        let mut k = Board::default();
        k.words(Finish::Red, says, [0.0, 0.0], 0.026, 0.0);
        k.fit(b, n, wall(y, 0.662, 0.0095), Vec3::new(-0.42 * y, 0.03, -1.0), "dash");
    }
    // the horn: narrow at the dash, wide at the driver, round above and flat below
    let pod = |s: f32, a: f32| {
        let (x, z) = (1.185 + 0.605 * s, 0.650 - 0.012 * s);
        let g = ease(0.0, 1.0, s);
        let (k, n) = a.sin_cos();
        let (w, up, down) = (0.135 + 0.057 * g, 0.070 + 0.108 * g, 0.075 + 0.027 * g);
        let p = if k > 0.0 { 2.0 } else { 4.5 };
        let e = (k.abs().powf(p) + n.abs().powf(p)).powf(-1.0 / p);
        c(x, w * e * n, z + if k > 0.0 { up } else { down } * e * k)
    };
    b.sheet("control pod", Mesh::grid(50, 110, |s, t| pod(s, t * TAU)), Finish::Leather, 3.0, 4.0, &grp());
    let rings = (0..6).fold(Mesh::default(), |m, i| m.with(&bead(&(0..=60).map(|k| pod(0.36 + 0.021 * i as f32, -0.10 + (PI + 0.20) * k as f32 / 60.0)).collect::<Vec<_>>(), 0.0038, 0.0045, false)));
    b.rides("pod bellows", rings, Finish::Leather, 0.3, "control pod");
    let split = [0.10f32, PI - 0.10].iter().fold(Mesh::default(), |m, a| m.with(&bead(&(0..=30).map(|k| pod(0.36 + 0.59 * k as f32 / 30.0, if *a < 1.0 { -0.16 } else { PI + 0.16 })).collect::<Vec<_>>(), 0.0030, 0.0010, false)));
    b.rides("pod split line", split, Finish::Black, 0.05, "control pod");
    // the mouth of the horn: a soft lip, a cone going in, a plate at its foot
    b.rides("pod lip", Mesh::tube(&(0..=110).map(|t| pod(0.995, t as f32 / 110.0 * TAU)).collect::<Vec<_>>(), 0.006, 10), Finish::Leather, 0.3, "control pod");
    let mid = c(1.755, 0.0, 0.638);
    b.rides("pod mouth", Mesh::grid(10, 110, |s, t| { let p = pod(1.0, t * TAU); let o = Vec3::new(mid.x, mid.y, p.z); o + (p - o) * (1.0 - 0.17 * s) + Vec3::Z * 0.034 * s }), Finish::Leather, 0.4, "control pod");
    b.rides("pod face", Mesh::grid(12, 110, |s, t| { let p = pod(1.0, t * TAU); let o = Vec3::new(mid.x, mid.y, p.z); o + (p - o) * 0.84 * (1.0 - s) + Vec3::Z * 0.0335 }), Finish::Leather, 0.6, "control pod");
    let mut k = Board::default();
    let cell = |r0: f32, r1: f32, a0: f32, a1: f32| Mesh::grid(3, 8, |s, t| { let (r, a) = (r0 + (r1 - r0) * s, a0 + (a1 - a0) * t); Vec3::new(r * a.sin(), r * a.cos(), 0.004) }).thick(0.003);
    for s in [-1.0f32, 1.0] {
        for (ring, (r0, r1, first)) in [(0.114f32, 0.140f32, 0usize), (0.091, 0.111, 1), (0.070, 0.088, 2)].into_iter().enumerate() {
            for i in first..4 {
                let a = 0.86 + 0.245 * i as f32;
                let f = if i == 3 && ring != 1 { Finish::Black } else if ring == 2 { Finish::Amber } else { Finish::Red };
                k.add(f, &cell(r0, r1, s * a, s * (a + 0.232)));
                let g = a + 0.116;
                k.slab(Finish::White, [s * 0.5 * (r0 + r1) * g.sin(), 0.5 * (r0 + r1) * g.cos()], [0.0045, 0.0012], 0.0068);
            }
        }
    }
    k.slab(Finish::Black, [0.0, 0.074], [0.064, 0.049], 0.008).slab(Finish::Steel, [0.0, 0.074], [0.056, 0.041], 0.0095);
    k.words(Finish::Amber, "92", [-0.036, 0.086], 0.010, 0.0118).words(Finish::Amber, "14", [0.036, 0.086], 0.010, 0.0118);
    k.fit(b, "pod", c(1.790, 0.0, 0.638) + Vec3::Z * 0.0325, Vec3::NEG_Z, "control pod");
    // seven hollow keys on each flank, right behind the rim of the wheel
    let mut keys = Mesh::default();
    for i in 0..7 {
        for left in [true, false] {
            let a = 0.90 - 0.190 * i as f32;
            let a = if left { a } else { PI - a };
            let (p, q) = (pod(0.955, a - 0.01), pod(0.955, a + 0.01));
            let along = (q - p).normalize();
            let out = along.cross(Vec3::Z).normalize();
            let turn = Quat::from_mat3(&bevy_math::Mat3::from_cols(out, along, out.cross(along)));
            let o = 0.5 * (p + q);
            let m = Mesh::grid(10, 10, |s, t| { let (u, v) = (2.0 * s - 1.0, 2.0 * t - 1.0); let d = (1.0 - (u * u + v * v).min(1.0)) * 0.006; Vec3::new(0.0105 - d, 0.0145 * u, 0.0165 * v) });
            keys.add(&boxed(Vec3::ZERO, [0.0100, 0.0155, 0.0180], 0.004).with(&m).turned(turn).moved(o));
        }
    }
    b.rides("pod keys", keys, Finish::Second, 0.4, "control pod");
    // wireless and its sliders on two arms under the horn
    for (n, y) in [("wireless arm", 0.236f32), ("slider arm", -0.236)] {
        b.rides(n, boxed(c(1.745, y, 0.572), [0.026, 0.050, 0.030], 0.010).with(&boxed(c(1.690, y * 0.86, 0.606), [0.044, 0.012, 0.050], 0.008)), Finish::Leather, 0.7, "control pod");
        let mut k = Board::default();
        if y > 0.0 {
            k.slab(Finish::Black, [0.0, 0.028], [0.019, 0.013], 0.003).words(Finish::Red, "921", [0.0, 0.028], 0.013, 0.0045);
        } else {
            for i in 0..4 {
                let x = -0.0165 + 0.011 * i as f32;
                k.slab(Finish::Black, [x, 0.018], [0.0012, 0.023], 0.0025).slab(Finish::Black, [x, 0.012 + 0.011 * (i * 3 % 4) as f32], [0.0040, 0.0030], 0.008);
            }
        }
        for i in 0..6 {
            k.slab(if i == 0 { Finish::Red } else { Finish::Black }, [-0.013 + 0.013 * (i % 3) as f32, -0.022 - 0.013 * (i / 3) as f32], [0.0045, 0.0042], 0.004);
        }
        k.fit(b, n, c(1.7755, y, 0.572), Vec3::NEG_Z, "control pod");
    }
    // the wheel is open at its foot: the rim runs down to two points, and from them two arms climb to the middle
    let hub = c(1.868, 0.0, 0.628);
    let axis = Vec3::new(0.0, 0.26, -0.966).normalize();
    let up = (Vec3::Y - axis * axis.y).normalize();
    let on = |x: f32, y: f32, z: f32| hub + Vec3::X * x + up * y + axis * z;
    let mut rim: Vec<Vec3> = (0..=8).map(|i| { let t = i as f32 / 8.0; on(-0.084 - 0.069 * t, -0.180 + 0.080 * t, 0.0) }).collect();
    rim.extend((1..80).map(|i| { let a = -2.150 + 4.300 * i as f32 / 80.0; on(0.183 * a.sin(), 0.183 * a.cos(), 0.0) }));
    rim.extend((0..=8).rev().map(|i| { let t = i as f32 / 8.0; on(0.084 + 0.069 * t, -0.180 + 0.080 * t, 0.0) }));
    let mut wheel = Mesh::sweep(&rim, &ellipse(0.0150, 0.0175, 18), true, false, |_| axis, |_| 1.0);
    let mut arms = Mesh::default();
    for s in [-1.0f32, 1.0] {
        wheel.add(&blob(Vec3::splat(0.0162)).moved(on(s * 0.084, -0.180, 0.0)));
        arms.add(&Mesh::sweep(&[on(s * 0.084, -0.180, 0.0), on(s * 0.066, -0.120, -0.004), on(s * 0.046, -0.060, -0.010), on(s * 0.026, 0.0, -0.014)], &ellipse(0.0150, 0.0130, 16), true, false, |_| axis, |t| 1.0 + 0.25 * t));
    }
    b.lump("steering wheel", wheel, Finish::Leather, 1.2, "steering wheel");
    let q = Quat::from_mat3(&bevy_math::Mat3::from_cols(up.cross(axis), up, axis));
    b.inner("steering wheel spokes", arms.with(&boxed(Vec3::new(0.0, -0.002, -0.012), [0.046, 0.040, 0.015], 0.010).turned(q).moved(hub)), Finish::Leather, 1.2, "steering wheel");
    let (mut k, mut slots) = (Mesh::default(), Mesh::default());
    for i in 0..9 {
        k.add(&boxed(Vec3::new(-0.020 + 0.020 * (i % 3) as f32, -0.018 + 0.0135 * (i / 3) as f32, 0.004), [0.0062, 0.0045, 0.004], 0.0025));
    }
    for s in [-1.0f32, 1.0] { k.add(&boxed(Vec3::new(s * 0.022, -0.034, 0.003), [0.016, 0.0030, 0.003], 0.002)); }
    for i in 0..11 { slots.add(&boxed(Vec3::new(-0.025 + 0.005 * i as f32, 0.027, 0.0028), [0.0011, 0.0060, 0.0012], 0.0006)); }
    b.inner("wheel keypad", k.with(&slots).turned(q).moved(hub), Finish::Black, 0.1, "steering wheel");
    b.lump("steering column", rod(on(0.0, 0.0, -0.030), c(1.230, 0.0, 0.560), 0.022).with(&rod(c(1.230, 0.0, 0.560), c(0.895, 0.080, 0.345), 0.010)), Finish::Black, 4.5, "steering wheel");
    b.rides("pedals", [0.095f32, -0.055, -0.150].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.330, y, 0.345), [0.034, 0.036, 0.006], 0.004).turned(Quat::IDENTITY)).with(&rod(c(1.325, y, 0.345), c(1.190, y, 0.520), 0.007))), Finish::Black, 2.0, "front bulkhead");
    b.lump("heater box", boxed(c(1.010, 0.0, 0.640), [0.210, 0.055, 0.060], 0.02), Finish::Black, 11.0, "heater box");
    b.stage = 6;
    b.sheet("door casing ~", Mesh::grid(60, 30, |s, t| {
        let z = 0.500 + 0.195 * t;
        let from = door_front(z) + 0.045;
        c(from + (2.615 - from) * s, 0.856 - 0.030 * ease(0.5, 0.62, t) * ease(1.0, 0.8, t), z)
    }), Finish::Leather, 2.0, 5.0, &grp());
    // a three-cornered bin with a row of keys inside, and a slanting loop to pull the door down by
    let bin = [c(1.640, 0.846, 0.560), c(1.985, 0.786, 0.690), c(1.985, 0.786, 0.520)];
    b.rides("door bin ~", Mesh::grid(16, 16, |s, t| bin[0].lerp(bin[1].lerp(bin[2], t), s)).thick(0.007), Finish::Leather, 0.5, "door casing ~");
    let keys = (0..12).fold(Mesh::default(), |m, i| m.with(&boxed(c(1.975, 0.800 + 0.0125 * (i % 3) as f32, 0.545 + 0.0125 * (i / 3) as f32), [0.0045, 0.0045, 0.003], 0.0015)));
    b.rides("door bin keys ~", keys, Finish::Second, 0.05, "door casing ~");
    let lean = |u: f32, z: f32| c(2.052 + u + 0.42 * (z - 0.600), 0.806, z);
    let k = [[-0.036f32, 0.520f32], [0.036, 0.520], [0.036, 0.690], [-0.036, 0.690]];
    let ring: Vec<Vec3> = (0..4).flat_map(|i| { let (a, b, d) = (k[(i + 3) % 4], k[i], k[(i + 1) % 4]); (0..=6).map(move |j| { let t = j as f32 / 6.0; let m = |p: [f32; 2], g: f32| { let l = (p[0] - b[0]).hypot(p[1] - b[1]); [b[0] + (p[0] - b[0]) * g / l, b[1] + (p[1] - b[1]) * g / l] }; let (p, q) = (m(a, 0.022), m(d, 0.022)); [0, 1].map(|c| p[c] * (1.0 - t) * (1.0 - t) + 2.0 * b[c] * t * (1.0 - t) + q[c] * t * t) }) }).map(|q| lean(q[0], q[1])).collect();
    b.rides("door pull ~", Mesh::sweep(&ring, &ellipse(0.013, 0.020, 14), true, true, |_| Vec3::X, |_| 1.0), Finish::Leather, 0.4, "door casing ~");
    b.rides("door speaker ~", turned(c(1.560, 0.848, 0.575), -Vec3::X, &[[0.0, 0.062], [0.006, 0.062], [0.007, 0.055], [0.004, 0.0]], 40), Finish::Black, 0.8, "door casing ~");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    // the frame is laid out from its own nose, a little behind ours
    let off = AXLE - 0.685;
    works(&mut b, |x| edge(x + off), |x, z| SKIN.side(x + off, z), |x, y| SKIN.top(x + off, y));
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    // the nose hangs on the bar behind it and on the backs of the lamps
    for (x, y, reach, kn) in [("front bumper cover", "headlamp housing ~", 0.09, 8.0), ("headlamp housing ~", "front upper crossmember", 0.22, 18.0), ("headlamp housing ~", "front bumper bar", 0.16, 14.0), ("headlamp housing ~", "front body", 0.10, 8.0), ("front bumper cover", "front bumper bar", 0.16, 18.0), ("front bumper cover", "front body", 0.05, 6.0), ("front bumper arm ~", "front upper crossmember", 0.14, 30.0)] {
        b.weld(x, y, reach, 0.06, kn);
    }
    b.bolt("front bumper bar", "front bumper arm ~", c(0.115, 0.350, 0.390), 40.0);
    // the lid is held by its own skin at the hinges, so that it folds instead of flying up
    for y in [0.25, 0.50] {
        b.bolt("hood", "front body", c(0.866, y, 0.750), 22.0);
    }
    settle(&mut b.parts, CAR.weighs);
    b.done()
}
