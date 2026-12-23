// SPDX-License-Identifier: MPL-2.0
//! Buckram: a fire engine of the early 1980s. A tall flat-nosed cab with the crew riding behind,
//! backs to the driver, either side of the engine; a pump amidships with its wall of gauges and
//! valves; five hundred gallons in the tank, hose folded over it, ladders on a rack that swings
//! down.

use crate::cockpit::{Face, Gear, chair, flap, lining};
use crate::heavy::{Gang, beacon, belt, big_wheel, button, diesel_six, elbow, frame, girdle, glaze, handrail, hoop, hot, lens, letters, light, line, mild, pipe, poly, radiator, round_lamp, square, tread_plate, weigh};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, boxed, bullet, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, blade, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "buckram",
    trim: Trim { paint: [0.42, 0.010, 0.008], second: [0.82, 0.81, 0.77], metal: 0.0, seats: [0.020, 0.019, 0.018], carpet: [0.035, 0.035, 0.036] },
    weighs: 12_000.0,
    drives: Drives { low: false, top_speed: 28.0, to_sixty: 48.0, grip: 0.68, front_drive: 0.0, redline_rpm: 2300.0, drag_area: 5.0, spring: 320_000.0 },
    make,
};

/// Axles, behind the face of the front bumper.
const AXLE: f32 = 2.080;
const REAR: f32 = 6.680;
const GANG: Gang = Gang {
    tyre: Tyre { r: 0.525, wide: 0.280, bead: 0.286, hub: 0.506, blocks: false },
    base: REAR - AXLE, track: 2.030, rear_track: 2.060, twin: 0.335, springs: [0.430, 0.500], long: [0.66, 0.78], kg: 1.75,
    rim: Finish::Paint, hub: Finish::Chrome, holes: [10, 10], drive: 1.0,
};
/// Floor of the cab, front and back of the cab, of the pump house, of the body.
const FLOOR: f32 = 1.120;
const CAB: [f32; 2] = [0.520, 3.300];
const PUMP: [f32; 2] = [3.360, 4.330];
const BODY: [f32; 2] = [4.370, 8.440];
/// Half the width of everything.
const WIDE: f32 = 1.200;
/// Top of the lockers.
const SHELF: f32 = 1.480;

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// The cab: a tall box with softened corners, the screens bent back a little toward the sides.
fn cabin(p: Vec3) -> f32 {
    let q = r(p);
    let f = glide(&[[0.70, 0.545], [1.20, 0.522], [1.62, 0.530], [1.70, 0.545], [2.42, 0.690], [2.62, 0.780], [2.76, 1.05]], q.z) + 0.115 * (q.y / 1.15).abs().powf(3.0) - q.x;
    let t = q.x - CAB[1];
    let side = q.y - (1.185 - 0.045 * ease(1.62, 2.60, q.z));
    let walls = smooth_max(f, side, 0.20).max(t);
    smooth_max(walls, q.z - (2.735 - 0.050 * (q.y / 1.0).powi(2) - 0.05 * ease(1.3, 0.6, q.x)), 0.20).max(0.70 - q.z)
}

const HULL: Hull = Hull { skin: cabin, nose: 0.520 - AXLE, tail: 3.302 - AXLE, wide: 1.188, low: 0.760, high: 2.737 };

fn on_side(x: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.side(x - AXLE, z);
    p + HULL.out(p) * out
}

fn front(y: f32, z: f32, out: f32) -> (Vec3, Vec3) {
    let p = HULL.end(y.abs(), z, false);
    let o = HULL.out(p);
    let p = p + o * out;
    (Vec3::new(p.x.copysign(y), p.y, p.z), Vec3::new(o.x.copysign(y), o.y, o.z))
}

const GAP: f32 = 0.003;

/// The screen of the first engine: two flat panes.
fn two_panes(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.0 || q.z < 1.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.026, 1.690], [1.060, 1.690], [1.030, 2.440], [0.026, 2.470]], 0.070)
}

/// One bent pane from corner to corner.
fn one_pane(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.0 || q.z < 1.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.200, 1.660], [1.045, 1.660], [1.020, 2.440], [-0.200, 2.475]], 0.100)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.790, 1.020], [1.378, 1.020], [1.390, 1.120], [1.560, 1.340], [1.560, 2.520], [0.870, 2.520], [0.790, 1.660]], 0.050)
}

fn door_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.865, 1.690], [1.495, 1.690], [1.495, 2.440], [0.930, 2.440]], 0.050)
}

fn crew_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    square(q.x, q.z, [1.710, 1.690], [2.530, 2.440], 0.055)
}

/// Where the crew climb in, open to the weather.
fn crew_way(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    square(q.x, q.z, [2.720, 0.960], [3.215, 2.520], 0.060)
}

fn arch(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    GANG.arch(q.x - AXLE, q.z, rear, 0.625, 0.560)
}

fn cab(b: &mut Bench, second: bool) {
    let screen = if second { one_pane } else { two_panes };
    let mild = mild();
    let hem = |m: Mesh| m.hem(0.003, 0.016, |p| p.x.abs() > 1e-4);
    // the back of the cab is open: only walls, nose and roof are kept
    let skin = HULL.half(0.021, |p| 0.012 * ease(0.050, 0.010, arch(p, false).abs())).keep(|p| r(p).x - (CAB[1] - 0.012));
    b.stage = 6;
    let shell = skin.drop(door).drop(screen).drop(crew_glass).drop(crew_way).drop(|p| arch(p, false));
    let (upper, lower) = shell.cut(|p| 1.600 - p.y);
    b.sheet("roof", hem(upper.clone()).both(), Finish::Second, 1.6, 0.0, &mild);
    b.rides("headlining", upper.keep(|p| 2.560 - p.y).offset(-0.055).both(), Finish::Lining, 12.0, "roof");
    b.sheet("cab shell", hem(lower).both(), Finish::Paint, 1.8, 0.0, &mild);
    if second {
        glaze(b, &HULL, "windscreen", skin.keep(screen).both(), "roof", true, true);
    } else {
        glaze(b, &HULL, "windscreen ~", skin.keep(screen), "roof", true, true);
    }
    glaze(b, &HULL, "crew glass ~", skin.keep(crew_glass), "roof", false, true);
    let leaf = skin.keep(|p| door(p) + GAP);
    b.sheet("front door ~", leaf.drop(door_glass).hem(0.003, 0.026, |_| true), Finish::Paint, 1.5, 0.0, &mild);
    b.rides("front door white ~", leaf.drop(door_glass).keep(|p| 1.600 - p.y).offset(0.0014), Finish::Second, 0.4, "front door ~");
    glaze(b, &HULL, "front door glass ~", skin.keep(door_glass), "front door ~", false, true);
    b.stage = 8;
    let run = |a: f32, z: f32, h: f32, o: f32| { let n = ((z - a) / 0.04) as usize; (0..=n).map(|i| on_side(a + (z - a) * i as f32 / n as f32, h, o)).collect::<Vec<_>>() };
    b.rides("belt moulding ~", bead(&run(1.575, 2.700, 1.600, 0.004), 0.005, 0.012, false), Finish::Chrome, 1.0, "cab shell");
    b.rides("door moulding ~", bead(&run(0.805, 1.545, 1.600, 0.005), 0.005, 0.012, false), Finish::Chrome, 0.6, "front door ~");
    let lip: Vec<Vec3> = (0..=70).filter_map(|i| { let (n, k) = (PI * i as f32 / 70.0).sin_cos(); let (u, z) = (0.622 * k.signum() * k.abs().powf(0.8), GANG.tyre.hub + 0.557 * n.max(0.0).powf(0.8)); (z > 0.77).then(|| on_side(AXLE + u, z, 0.010)) }).collect();
    b.rides("wheel lip ~", bead(&lip, 0.020, 0.012, false), Finish::Chrome, 3.0, "cab shell");
    // under the door the corner is plated, and there is a step to climb by
    b.rides("corner plate ~", skin.keep(|p| { let q = r(p); (q.z - 1.004).max(0.880 - q.y).max(q.x - 1.420).max(-arch(p, false) + 0.022) }).offset(0.003).hem(0.002, 0.004, |_| true), Finish::Brushed, 2.4, "cab shell");
    let step = |z: f32| tread_plate(0.300, 0.105, |u, w| on_side(0.990 + u, z, 0.0) + Vec3::X * (0.108 - w)).thick(0.004);
    b.rides("cab step ~", step(0.800).with(&boxed(on_side(1.140, 0.785, 0.054), [0.052, 0.010, 0.150], 0.004)), Finish::Brushed, 3.0, "cab shell");
    let k = on_side(1.470, 1.500, 0.0);
    b.rides("door handle ~", handrail(k, k + Vec3::Z * 0.15, Vec3::X * 0.042, 0.010), Finish::Chrome, 0.7, "front door ~");
    b.rides("inner door handle ~", handrail(on_side(1.40, 1.54, -0.066), on_side(1.12, 1.54, -0.066), -Vec3::X * 0.045, 0.010), Finish::Chrome, 0.7, "front door ~");
    let hinge = |z: f32| rod(on_side(0.780, z - 0.05, 0.010), on_side(0.780, z + 0.05, 0.010), 0.012);
    b.rides("door hinges ~", hinge(1.09).with(&hinge(1.55)).with(&hinge(2.30)), Finish::Chrome, 1.6, "cab shell");
    let rail = |x: f32, a: f32, z: f32| handrail(on_side(x, a, 0.0), on_side(x, z, 0.0), Vec3::X * 0.070, 0.016);
    b.rides("grab rails ~", rail(1.640, 1.68, 2.36).with(&rail(2.625, 1.30, 2.30)), Finish::Chrome, 5.0, "roof");
    // whose engine it is
    let word = |s: f32, text: &str, z0: f32, tall: f32, bold: f32| letters(text, tall, bold, |x, z| { let p = on_side(1.150 + s * x, z0 + z, 0.004); (Vec3::new(p.x * s, p.y, p.z), Vec3::X * s) });
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        b.rides(&format!("door letters {n}"), word(s, "BOBBIN BAY", 1.450, 0.075, 0.012).with(&word(s, "FIRE DEPT", 1.345, 0.060, 0.010)), Finish::Yellow, 0.1, &format!("front door {n}"));
    }
    if second { nose(b) } else { plain_nose(b) }
    face(b, second);
}

/// Nose and lamps of the first engine: a ribbed plate, wider above, and twin lamps in bright squares.
fn plain_nose(b: &mut Bench) {
    b.stage = 8;
    // a ribbed plate, wider above than below
    let half = |z: f32| 0.480 + 0.35 * (z - 0.98);
    let plate = Mesh::grid(120, 70, |s, t| { let z = 0.980 + 0.540 * s; let y = half(z) * (2.0 * t - 1.0); front(y, z, 0.006 + 0.0045 * ((z - 0.98) / 0.030 * TAU).sin().max(-0.4) * ease(1.0, 0.97, (2.0 * t - 1.0).abs())).0 });
    b.rides("nose plate", plate, Finish::Steel, 7.0, "cab shell");
    let edge: Vec<Vec3> = (0..=100).map(|i| { let t = i as f32 / 25.0; let (a, z) = match i { 0..25 => (-1.0 + 2.0 * t, 0.98), 25..50 => (1.0, 0.98 + 0.54 * (t - 1.0)), 50..75 => (1.0 - 2.0 * (t - 2.0), 1.52), _ => (-1.0, 1.52 - 0.54 * (t - 3.0)) }; front(a * half(z), z, 0.008).0 }).collect();
    b.rides("nose plate rim", bead(&edge, 0.008, 0.008, false), Finish::Chrome, 1.0, "cab shell");
    b.rides("engine number", letters("ENGINE 4", 0.115, 0.018, |x, z| { let (p, o) = front(x, 1.200 + z, 0.016); (p, o) }), Finish::Paint, 0.3, "cab shell");
    // twin lamps each side, in a bright square
    for (n, y) in [("headlamp", 0.905f32), ("inner headlamp", 0.700)] {
        let (p, _) = front(y, 1.215, 0.0);
        b.rides(&format!("{n} plate ~"), boxed(p + Vec3::Z * 0.004, [0.100, 0.100, 0.014], 0.010), Finish::Chrome, 0.8, "cab shell");
        round_lamp(b, n, p + Vec3::Z * 0.020, Vec3::Z, 0.078, "cab shell");
    }
    let (p, o) = front(0.900, 1.055, 0.004);
    b.rides("turn signal ~", lens(p, (o + Vec3::Z).normalize(), [0.095, 0.036, 0.022]), Finish::Amber, 0.3, "cab shell");
    let (p, o) = front(0.800, 1.430, 0.004);
    let (l, k) = button(p, (o + Vec3::Z).normalize(), 0.078, 0.052);
    b.rides("front warning lamp ~", l, Finish::RedLens, 0.6, "cab shell");
    b.rides("front warning rim ~", k, Finish::Chrome, 0.4, "cab shell");
    let mut fins = Mesh::default();
    for i in 0..6 {
        let z = 0.830 + 0.026 * i as f32;
        fins.add(&bead(&(0..=30).map(|k| front(0.42 * (k as f32 / 15.0 - 1.0), z, 0.004).0).collect::<Vec<_>>(), 0.008, 0.007, false));
    }
    b.rides("air slots", fins, Finish::Chrome, 1.5, "cab shell");
}

/// Nose and lamps after the real thing: the plate wide below, a tall bezel of lamps in each corner.
fn nose(b: &mut Bench) {
    b.stage = 8;
    // an engine-turned plate, wide below and drawn in above
    let half = |z: f32| 0.740 - 0.320 * ((z - 1.160) / 0.380).clamp(0.0, 1.0);
    let (low, high) = (0.890f32, 1.540f32);
    let plate = Mesh::grid(150, 300, |s, t| { let z = low + (high - low) * s; let y = half(z) * (2.0 * t - 1.0); let chequer = (y / 0.0125 * PI).sin() * (z / 0.0125 * PI).sin(); front(y, z, 0.007 + 0.0007 * chequer * ease(1.0, 0.97, (2.0 * t - 1.0).abs())).0 });
    b.rides("nose plate", plate, Finish::Brushed, 7.0, "cab shell");
    let corner = [[-0.740, low], [0.740, low], [0.740, 1.160], [0.420, high], [-0.420, high], [-0.740, 1.160], [-0.740, low]];
    let edge: Vec<Vec3> = corner.windows(2).flat_map(|w| (0..24).map(move |i| { let t = i as f32 / 24.0; front(w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t, 0.009).0 })).collect();
    b.rides("nose plate rim", bead(&edge, 0.011, 0.007, true), Finish::Chrome, 1.0, "cab shell");
    b.rides("engine number", letters("ENGINE 4", 0.115, 0.018, |x, z| { let (p, o) = front(x, 1.255 + z, 0.012); (p, o) }), Finish::Paint, 0.3, "cab shell");
    // one tall bright bezel in each corner: warning lamp, headlamp, amber square
    let (p, o) = front(0.905, 1.230, 0.0);
    let o = Vec3::new(o.x * 0.45, 0.0, o.z).normalize();
    let bezel = Face { at: Vec3::new(p.x, 0.0, p.z) + o * 0.012, across: Vec3::Y.cross(o), up: Vec3::Y, out: o };
    b.rides("lamp bezel ~", bezel.slab([-0.105, 1.012], [0.105, 1.562], -0.060, 0.012, 0.026).with(&bezel.border([-0.105, 1.012], [0.105, 1.562], 0.012, 0.0, 0.020)), Finish::Chrome, 3.0, "cab shell");
    round_lamp(b, "headlamp", bezel.p(0.0, 1.265, 0.020), o, 0.082, "cab shell");
    b.rides("turn signal ~", lens(bezel.p(0.0, 1.085, 0.010), o, [0.074, 0.046, 0.024]), Finish::Amber, 0.3, "cab shell");
    let (l, k) = button(bezel.p(0.0, 1.462, 0.010), o, 0.072, 0.050);
    b.rides("front warning lamp ~", l, Finish::RedLens, 0.6, "cab shell");
    b.rides("front warning rim ~", k, Finish::Chrome, 0.4, "cab shell");
}

/// Wipers, mirrors, what stands on the roof, and all that a fire engine carries on its bumper.
fn face(b: &mut Bench, second: bool) {
    let wipe = |y0: f32, y1: f32| {
        let (p, o) = front(y0, 1.665, 0.0);
        let l: Vec<Vec3> = (0..=16).map(|i| { let t = i as f32 / 16.0; front(y1 + 0.05 * (t - 0.5), 1.750 + 0.46 * t, 0.017).0 }).collect();
        turned(p, o, &[[-0.01, 0.020], [0.022, 0.018], [0.028, 0.0]], 24).with(&pipe(&[p + o * 0.018, p.lerp(l[8], 0.5) + o * 0.034, l[8] + o * 0.008], 0.0050)).with(&Mesh::tube(&l, 0.0065, 8))
    };
    b.rides("wipers", wipe(0.62, 0.42).with(&wipe(-0.42, -0.62)), Finish::Black, 2.0, "cab shell");
    let (p, q) = (on_side(0.800, 2.440, 0.0), on_side(0.780, 1.600, 0.0));
    let m = c(0.560, 1.420, 2.010);
    b.rides("mirror ~", pipe(&[p, Vec3::new(m.x, p.y + 0.01, m.z), m, Vec3::new(m.x, q.y, m.z), q], 0.010).with(&boxed(m, [0.085, 0.205, 0.022], 0.014)), Finish::Chrome, 5.0, "roof");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0225, [0.076, 0.196, 0.001], 0.0008), Finish::Mirror, 0.8, "roof");
    // on the roof
    b.stage = 9;
    let top = |x: f32, y: f32| c(x, y, crate::heavy::roof_at(&HULL, x - AXLE, y, 0.0));
    for (n, y) in [("beacon left", 0.62f32), ("beacon right", -0.62)] {
        beacon(b, n, top(1.150, y), 0.105, 0.185, Finish::RedLens, "roof");
    }
    let bar = |y: f32| { let p = top(1.150, y); turned(p + Vec3::new(0.0, 0.075, -0.10), Vec3::Z, &[[0.0, 0.0], [0.0, 0.045], [0.10, 0.050], [0.16, 0.075], [0.22, 0.105], [0.225, 0.100], [0.17, 0.066], [0.12, 0.0]], 40) };
    b.rides("loud hailers", bar(0.23).with(&bar(-0.23)), Finish::Chrome, 6.0, "roof");
    let horn = |y: f32, long: f32| { let p = top(1.75, y) + Vec3::Y * 0.075; turned(p, Vec3::Z, &[[0.0, 0.0], [0.0, 0.032], [0.04, 0.034], [0.06, 0.016], [0.6 * long, 0.022], [0.85 * long, 0.036], [long, 0.068], [long + 0.004, 0.066], [0.86 * long, 0.032], [0.6 * long, 0.0]], 40).with(&rod(p + Vec3::Z * 0.10, p + Vec3::new(0.0, -0.08, 0.10), 0.010)).with(&rod(p + Vec3::Z * 0.36, p + Vec3::new(0.0, -0.08, 0.36), 0.010)) };
    b.rides("air horns", horn(0.93, 0.62).with(&horn(-0.93, 0.62)), Finish::Chrome, 6.0, "roof");
    let mut marks = Mesh::default();
    for y in [-0.90f32, -0.15, 0.0, 0.15, 0.90] {
        let (p, o) = front(y, 2.600, 0.0);
        marks.add(&lens(p, (o + Vec3::Y * 0.4).normalize(), [0.036, 0.022, 0.026]));
    }
    b.rides("roof markers", marks, Finish::Amber, 0.5, "roof");

    // the long bumper and its deck
    let bar = metal(2.9e8, 4.4e8, 0.4);
    let plan: Vec<[f32; 2]> = [[0.004, 0.0], [0.006, 0.60], [0.040, 0.92], [0.130, 1.120], [0.300, 1.195], [0.700, 1.200]].iter().map(|p| [p[0] - AXLE, p[1]]).collect();
    let rib: &[[f32; 2]] = if second {
        &[[-0.045, 0.640], [-0.010, 0.642], [0.002, 0.656], [0.005, 0.680], [0.002, 0.704], [-0.012, 0.713], [0.002, 0.722], [0.005, 0.752], [0.002, 0.783], [-0.012, 0.792], [0.002, 0.801], [0.005, 0.826], [0.002, 0.850], [-0.010, 0.864], [-0.045, 0.866]]
    } else {
        &[[-0.045, 0.640], [-0.010, 0.642], [0.000, 0.655], [0.004, 0.700], [-0.004, 0.735], [0.004, 0.770], [0.000, 0.850], [-0.010, 0.864], [-0.045, 0.866]]
    };
    b.sheet("front bumper", blade(&plan, rib, 1.0).both().hem(0.004, 0.010, |_| true), Finish::Chrome, 4.0, 0.0, &bar);
    b.sheet("bumper deck", tread_plate(0.500, 2.300, |a, w| c(0.022 + a, w - 1.150, 0.868)).keep(|p| { let q = r(p); 0.030 + 0.30 * ease(0.85, 1.18, q.y).powi(2) - q.x }), Finish::Steel, 3.0, 0.0, &light());
    let m = c(0.235, 0.620, 0.870);
    b.rides("siren", turned(m + Vec3::new(0.0, 0.150, -0.10), Vec3::Z, &[[0.0, 0.0], [0.0, 0.080], [0.10, 0.092], [0.13, 0.130], [0.21, 0.138], [0.235, 0.120], [0.245, 0.060], [0.27, 0.050], [0.28, 0.0]], 48).with(&rod(m, m + Vec3::Y * 0.10, 0.035)).with(&turned(m, Vec3::Y, &[[0.0, 0.075], [0.012, 0.072], [0.016, 0.0]], 36)), Finish::Chrome, 16.0, "front bumper");
    let mut slots = Mesh::default();
    for i in 0..18 {
        let (n, k) = (TAU * i as f32 / 18.0).sin_cos();
        slots.add(&boxed(m + Vec3::new(0.137 * k, 0.150 + 0.137 * n, 0.075), [0.006, 0.006, 0.030], 0.003));
    }
    b.rides("siren slots", slots, Finish::Black, 0.2, "front bumper");
    let m = c(0.250, -0.620, 0.870);
    b.rides("bell", turned(m + Vec3::Y * 0.090, Vec3::Y, &[[0.0, 0.150], [0.012, 0.150], [0.030, 0.124], [0.090, 0.104], [0.150, 0.086], [0.182, 0.050], [0.192, 0.0]], 56).with(&turned(m + Vec3::Y * 0.090, Vec3::Y, &[[0.004, 0.142], [0.030, 0.118], [0.15, 0.080], [0.18, 0.0]], 56).flipped()).with(&elbow(&[m + Vec3::X * 0.175, m + Vec3::new(0.175, 0.200, 0.0), m + Vec3::new(0.02, 0.292, 0.0), m + Vec3::new(-0.02, 0.292, 0.0), m + Vec3::new(-0.175, 0.200, 0.0), m - Vec3::X * 0.175], 0.013, 0.05)).with(&rod(m + Vec3::Y * 0.27, m + Vec3::Y * 0.30, 0.020)).with(&crate::kit::blob(Vec3::splat(0.022)).moved(m + Vec3::Y * 0.30)), Finish::Chrome, 14.0, "front bumper");
    b.rides("bumper grips ~", elbow(&[c(0.075, 1.040, 0.865), c(0.075, 1.040, 1.010), c(0.420, 1.110, 1.010), c(0.420, 1.110, 0.865)], 0.014, 0.05), Finish::Chrome, 2.0, "front bumper");
}

/// Hose lying in folds: `n` runs across, `m` layers up, from `a` to `z` along the truck.
fn folds(a: f32, z: f32, y: [f32; 2], h: f32, n: usize, m: usize) -> Mesh {
    let mut g = Mesh::default();
    let wide = (y[1] - y[0]) / n as f32;
    let thick = 0.034;
    for j in 0..n {
        for i in 0..m {
            let o = 0.030 * (((i * 7 + j * 3) % 5) as f32 / 5.0);
            let (p, q) = (a + 0.02 + o, z - 0.02 - 0.030 * (((i * 3 + j * 5) % 7) as f32 / 7.0));
            let k = Vec3::X * (y[0] + wide * (j as f32 + 0.5));
            let sway = |t: f32| 0.004 * (t * 17.0 + i as f32 * 1.7 + j as f32).sin();
            let mut l: Vec<Vec3> = (0..=44).map(|s| { let t = s as f32 / 44.0; c(p + (q - p) * t, 0.0, h + thick * (i as f32 + 0.5) + sway(t)) + k }).collect();
            if i + 1 < m {
                // up and round into the next layer, at one end or the other
                let (e, s) = if i % 2 == 0 { (q, 1.0) } else { l.reverse(); (p, -1.0) };
                l.extend((1..=5).map(|w| { let t = PI * w as f32 / 6.0; c(e + s * 0.018 * t.sin(), 0.0, h + thick * (i as f32 + 1.0) - 0.5 * thick * t.cos()) + k }));
            }
            g.add(&Mesh::sweep(&l, &ellipse(wide * 0.47, thick * 0.47, 12), true, false, |_| Vec3::X, |_| 1.0));
        }
    }
    g
}

/// A ladder `long` metres: two rails and its rungs, drawn along x from 0, across y, flat in z.
fn ladder(long: f32, half: f32, rail: [f32; 2]) -> Mesh {
    let mut m = Mesh::default();
    for s in [-1.0f32, 1.0] {
        m.add(&boxed(Vec3::new(0.0, s * half, -0.5 * long), [rail[1], rail[0], 0.5 * long], 0.005));
    }
    let n = (long / 0.3556) as usize;
    for i in 0..n {
        let z = -(0.18 + 0.3556 * i as f32);
        m.add(&rod(Vec3::new(0.0, -half, z), Vec3::new(0.0, half, z), 0.0165));
    }
    m
}

fn cap(p: Vec3, d: Vec3, q: f32) -> Mesh {
    let mut m = turned(p, d, &[[0.0, q * 1.18], [0.020, q * 1.20], [0.026, q * 1.05], [0.060, q * 1.05], [0.070, q * 0.90], [0.076, 0.0]], 40);
    let u = d.any_orthonormal_vector();
    for i in 0..3 {
        let a = Quat::from_axis_angle(d, TAU * i as f32 / 3.0 + 0.4) * u;
        m.add(&boxed(p + d * 0.044 + a * q * 1.12, [0.010, 0.010, 0.016], 0.004));
    }
    m
}

/// The pump, its panel on either side, and what sits on top.
fn pump(b: &mut Bench, k: f32) {
    let (hot, soft) = (hot(), light());
    let [a, z] = PUMP;
    let m = 0.5 * (a + z);
    b.stage = 2;
    b.lump("pump", turned(c(m + 0.26, 0.0, 0.900), Vec3::Z, &[[0.0, 0.0], [0.0, 0.130], [0.06, 0.190], [0.14, 0.250], [0.20, 0.270], [0.28, 0.260], [0.36, 0.200], [0.46, 0.170], [0.52, 0.0]], 48).with(&rod(c(m - 0.02, -1.05, 0.980), c(m - 0.02, 1.05, 0.980), 0.082)).with(&boxed(c(m + 0.05, 0.0, 1.180), [0.34, 0.060, 0.060], 0.03)), Finish::Iron, 420.0, "pump");
    let mut runs = Mesh::default();
    for s in [-1.0f32, 1.0] {
        for (x, h) in [(m - 0.30, 1.120), (m + 0.30, 1.120)] {
            runs.add(&pipe(&[c(m + 0.05, s * 0.25, 1.180), c(x, s * 0.45, 1.185), c(x, s * 0.80, h), c(x, s * 1.10, h)], 0.036));
        }
        runs.add(&pipe(&[c(m + 0.05, s * 0.10, 1.200), c(m + 0.05, s * 0.12, 1.70), c(m + 0.05, s * 0.10, 2.10)], 0.034));
    }
    b.lump("pump pipes", runs, Finish::Steel, 74.0, "pump");
    b.stage = 7;
    let flat = |y: f32, z0: f32, z1: f32| Mesh::grid(30, 36, |s, t| c(a + (z - a) * t, y, z0 + (z1 - z0) * s));
    b.sheet("pump panel ~", flat(1.180, 0.800, 2.080).flipped().hem(0.004, 0.030, |_| true), Finish::Brushed, 2.5, 0.0, &mild());
    b.sheet("pump house top", tread_plate(z - a, 2.340, |u, w| c(a + u, w - 1.170, 2.090)).hem(0.004, 0.030, |_| true), Finish::Brushed, 3.0, 0.0, &soft);
    for (i, x) in [a + 0.030, z - 0.030].into_iter().enumerate() {
        b.sheet(&format!("pump frame {}", i + 1), beam(&[c(x, 1.120, 0.740), c(x, 1.120, 1.40), c(x, 1.120, 2.040)], 0.022, 0.022).both().with(&beam(&[c(x, -1.130, 0.760), c(x, 0.0, 0.760), c(x, 1.130, 0.760)], 0.022, 0.035)).with(&beam(&[c(x, -1.130, 2.045), c(x, 0.0, 2.045), c(x, 1.130, 2.045)], 0.020, 0.022)), Finish::Black, 4.0, 0.0, &hot);
    }
    b.stage = 9;
    let on = |x: f32, h: f32, d: f32| c(x, 1.184 + d, h);
    let mut caps = cap(on(m - 0.02, 0.980, 0.0), Vec3::X, 0.092);
    for x in [m - 0.30, m + 0.30] {
        caps.add(&cap(on(x, 1.120, 0.0), Vec3::X, 0.046));
    }
    caps.add(&cap(on(m - 0.34, 0.920, 0.0), Vec3::X, 0.040));
    for x in [m - 0.30, m + 0.30] {
        // a chain keeps each cap
        caps.add(&Mesh::tube(&path(&[on(x, 1.060, 0.040), on(x + 0.05, 0.985, 0.016), on(x + 0.10, 1.045, 0.006)], 0.01), 0.003, 6));
    }
    b.rides("pump caps ~", caps, Finish::Chrome, 16.0, "pump panel ~");
    let mut rims = Mesh::default();
    let mut dials = Mesh::default();
    let mut dial = |x: f32, h: f32, q: f32, a: f32| {
        let p = on(x, h, 0.0);
        rims.add(&turned(p, Vec3::X, &[[0.0, q * 1.14], [0.020, q * 1.12], [0.026, q * 1.04], [0.020, q * 0.96]], 48)).add(&rod(p + Vec3::X * 0.018, p + Vec3::X * 0.018 + Vec3::new(0.0, a.sin(), -a.cos()) * q * 0.78, 0.0018));
        dials.add(&turned(p, Vec3::X, &[[0.012, q * 0.98], [0.012, 0.0]], 48));
    };
    dial(m - 0.150, 1.850, 0.094, 2.3);
    dial(m + 0.090, 1.850, 0.094, 1.1);
    for i in 0..6 {
        dial(m - 0.350 + 0.140 * i as f32, 1.625, 0.044, 0.6 + 0.4 * i as f32);
    }
    dial(m + 0.300, 1.900, 0.040, 1.0);
    dial(m + 0.300, 1.790, 0.040, 1.9);
    b.rides("gauge rims ~", rims, Finish::Chrome, 4.0, "pump panel ~");
    b.rides("gauges ~", dials, Finish::Dial, 3.0, "pump panel ~");
    let mut pulls = Mesh::default();
    let mut tags = Mesh::default();
    for i in 0..6 {
        let x = m - 0.350 + 0.140 * i as f32;
        let out = if i < 3 { 0.050 + 0.060 * k } else { 0.050 };
        pulls.add(&rod(on(x, 1.450, -0.02), on(x, 1.450, out), 0.008)).add(&rod(on(x, 1.450, out) - Vec3::Z * 0.034, on(x, 1.450, out) + Vec3::Z * 0.034, 0.010)).add(&turned(on(x, 1.450, 0.0), Vec3::X, &[[0.0, 0.020], [0.008, 0.018], [0.010, 0.0]], 20));
        tags.add(&boxed(on(x, 1.520, 0.002), [0.0015, 0.013, 0.042], 0.001));
    }
    b.rides("valve pulls ~", pulls, Finish::Chrome, 5.0, "pump panel ~");
    b.rides("valve labels ~", tags, Finish::Paint, 0.4, "pump panel ~");
    let p = on(m + 0.100, 1.310, 0.0);
    b.rides("throttle ~", rod(p, p + Vec3::X * 0.055, 0.010).with(&turned(p + Vec3::X * 0.050, Vec3::X, &[[0.0, 0.0], [0.0, 0.050], [0.012, 0.054], [0.018, 0.046], [0.012, 0.0]], 40)).with(&turned(p - Vec3::Z * 0.180, Vec3::X, &[[0.0, 0.026], [0.012, 0.024], [0.020, 0.010], [0.022, 0.0]], 28)).with(&turned(p + Vec3::Z * 0.180, Vec3::X, &[[0.0, 0.026], [0.012, 0.024], [0.020, 0.010], [0.022, 0.0]], 28)), Finish::Black, 1.0, "pump panel ~");
    b.rides("panel lamp ~", boxed(on(m, 2.030, 0.050), [0.045, 0.012, 0.440], 0.008), Finish::Chrome, 1.4, "pump panel ~");
    b.rides("pump step ~", tread_plate(z - a, 0.260, |u, w| c(a + u, 0.960 + w, 0.640)).thick(0.004), Finish::Steel, 12.0, "pump panel ~");
    b.rides("pump step arms ~", [a + 0.12, z - 0.12].iter().fold(Mesh::default(), |g, x| g.with(&boxed(c(*x, 1.080, 0.700), [0.125, 0.060, 0.012], 0.003))), Finish::Black, 4.0, "pump panel ~");

    // attack lines lie across, ready to be pulled from either side
    b.stage = 9;
    let mut lay = Mesh::default();
    for j in 0..2 {
        for i in 0..5 {
            let (x, h) = (a + 0.120 + 0.110 * j as f32, 2.120 + 0.036 * (i as f32 + 0.5));
            lay.add(&Mesh::sweep(&(0..=40).map(|s| c(x, 1.080 * (s as f32 / 20.0 - 1.0), h + 0.002 * (s as f32 * 0.8 + i as f32).sin())).collect::<Vec<_>>(), &ellipse(0.045, 0.0165, 12), true, false, |_| Vec3::Z, |_| 1.0));
        }
    }
    b.rides("cross lay hose", lay, Finish::Second, 46.0, "pump house top");
    b.rides("cross lay walls", [a + 0.055, a + 0.175, a + 0.300].iter().fold(Mesh::default(), |g, x| g.with(&boxed(c(*x, 0.0, 2.200), [1.120, 0.105, 0.003], 0.002))), Finish::Steel, 12.0, "pump house top");
    // the reel of thin red hose
    let m3 = c(a + 0.640, 0.0, 2.420);
    let mut reel = Mesh::default();
    for s in [-1.0f32, 1.0] {
        reel.add(&turned(m3 + Vec3::X * s * 0.330, Vec3::X * s, &[[-0.006, 0.0], [-0.006, 0.285], [0.0, 0.292], [0.010, 0.292], [0.014, 0.280], [0.006, 0.260], [0.006, 0.120], [0.022, 0.090], [0.024, 0.0]], 64));
        reel.add(&boxed(m3 + Vec3::new(s * 0.375, -0.165, 0.0), [0.010, 0.170, 0.080], 0.006));
    }
    b.lump("hose reel", reel, Finish::Paint, 58.0, "hose reel");
    let mut wound = Mesh::default();
    for i in 0..17 {
        for (q, o) in [(0.200f32, 0.0f32), (0.232, 0.018)] {
            wound.add(&turned(m3 + Vec3::X * (-0.312 + 0.036 * i as f32 + o), Vec3::X, &[[0.0, q - 0.004], [0.004, q + 0.010], [0.018, q + 0.0165], [0.032, q + 0.010], [0.036, q - 0.004]], 56));
        }
    }
    b.lump("reel hose", wound, Finish::Rubber, 44.0, "hose reel");
    // a gun on top
    let g = c(m + 0.0, 0.0, 2.09);
    let g = Vec3::new(0.720, g.y, g.z - 0.10);
    let lift = Quat::from_rotation_x(-(0.10 + 0.70 * k));
    let aim = |v: Vec3| g + Vec3::Y * 0.300 + lift * v;
    b.rides("deck gun", rod(g, g + Vec3::Y * 0.20, 0.052).with(&turned(g, Vec3::Y, &[[0.0, 0.100], [0.016, 0.098], [0.020, 0.0]], 36)).with(&pipe(&[g + Vec3::Y * 0.20, g + Vec3::new(0.13, 0.25, 0.0), g + Vec3::new(0.13, 0.35, 0.0), aim(Vec3::new(0.0, 0.08, 0.04)), aim(Vec3::new(0.0, 0.06, 0.20))], 0.040)).with(&turned(aim(Vec3::new(0.0, 0.06, 0.18)), lift * Vec3::Z, &[[0.0, 0.045], [0.30, 0.036], [0.52, 0.026], [0.56, 0.040], [0.66, 0.044], [0.67, 0.030], [0.60, 0.0]], 36)), Finish::Chrome, 32.0, "pump house top");
}

/// The lockers low down, tank and hose between, ladders on one side, stiff hose on the other.
fn body(b: &mut Bench, k: f32) {
    let (mild, hot, soft) = (mild(), hot(), light());
    let [a, z] = BODY;
    b.stage = 7;
    let skin = Mesh::grid(190, 44, |s, t| c(a + (z - a) * s, WIDE, 0.660 + (SHELF - 0.660) * t)).flipped().drop(|p| arch(p, true));
    let locker = |i: usize, p: Vec3| { let q = r(p); let v = LOCKERS[i]; square(q.x, q.z, v[0], v[1], 0.030) };
    let holes = |p: Vec3| (0..LOCKERS.len()).map(|i| locker(i, p)).fold(1.0, f32::min);
    b.sheet("body side ~", skin.drop(holes).hem(0.004, 0.022, |_| true), Finish::Paint, 2.4, 0.0, &mild);
    for (i, [la, lz]) in LOCKERS.into_iter().enumerate() {
        let n = format!("locker door {} ~", i + 1);
        // doors swing on their forward edge; the low one over the wheel falls down
        let turn = Quat::from_rotation_y(-1.9 * k);
        let hinge = c(la[0], WIDE, 0.8);
        let swing = |m: Mesh| m.map(|p| hinge + turn * (p - hinge));
        b.sheet(&n, swing(skin.keep(|p| locker(i, p) + GAP).hem(0.004, 0.026, |_| true)), Finish::Paint, 1.8, 0.0, &mild);
        let edge = |o: f32| { let m = [0.5 * (la[0] + lz[0]), 0.5 * (la[1] + lz[1])]; let h = [m[0] - la[0] - 0.022, m[1] - la[1] - 0.022]; (0..120).map(|i| { let (n, k) = (TAU * i as f32 / 120.0).sin_cos(); let e = (n.abs().powi(12) + k.abs().powi(12)).powf(-1.0 / 12.0); c(m[0] + h[0] * k * e, WIDE + o, m[1] + h[1] * n * e) }).collect::<Vec<_>>() };
        b.rides(&format!("locker edge {} ~", i + 1), swing(Mesh::sweep(&edge(0.0012), &ellipse(0.0012, 0.0045, 8), true, true, |_| Vec3::X, |_| 1.0)), Finish::Yellow, 0.2, &n);
        // lined inside, hung on one long hinge, shut against rubber
        b.rides(&format!("locker lining {} ~", i + 1), swing(skin.keep(|p| locker(i, p) + 0.030).offset(-0.024).flipped()), Finish::Brushed, 1.6, &n);
        let mut piano = Mesh::default();
        for j in 0..((lz[1] - la[1] - 0.06) / 0.030) as usize {
            let h = la[1] + 0.045 + 0.030 * j as f32;
            piano.add(&rod(c(la[0], WIDE + 0.004, h - 0.0135), c(la[0], WIDE + 0.004, h + 0.0135), 0.0065));
        }
        b.rides(&format!("locker hinge {} ~", i + 1), piano, Finish::Brushed, 0.8, "body side ~");
        let rim: Vec<Vec3> = edge(0.0).iter().map(|p| { let q = r(*p); let m = [0.5 * (la[0] + lz[0]), 0.5 * (la[1] + lz[1])]; let g = |v: f32, h: f32| v * (h + 0.004) / (h - 0.022); c(m[0] + g(q.x - m[0], m[0] - la[0]), WIDE - 0.012, m[1] + g(q.z - m[1], m[1] - la[1])) }).collect();
        b.rides(&format!("locker rubber {} ~", i + 1), Mesh::sweep(&rim, &ellipse(0.008, 0.007, 8), true, true, |_| Vec3::X, |_| 1.0), Finish::Rubber, 0.4, "body side ~");
        let p = c(lz[0] - 0.080, WIDE + 0.004, 0.5 * (la[1] + lz[1]));
        b.rides(&format!("locker latch {} ~", i + 1), swing(turned(p, Vec3::X, &[[0.0, 0.052], [0.006, 0.050], [0.010, 0.040], [0.006, 0.0]], 32).with(&elbow(&[p + Vec3::new(0.008, 0.030, 0.0), p + Vec3::new(0.030, 0.026, 0.0), p + Vec3::new(0.030, -0.026, 0.0), p + Vec3::new(0.008, -0.030, 0.0)], 0.005, 0.010))), Finish::Chrome, 0.8, &n);
        let (xa, xz) = (la[0] - 0.045, lz[0] + 0.045);
        let floor = |h: f32| Mesh::grid(24, 16, |s, t| c(xa + (xz - xa) * s, 0.640 + 0.530 * t, h));
        let wall = |x: f32| Mesh::grid(16, 16, |s, t| c(x, 0.640 + 0.530 * t, la[1] - 0.015 + (lz[1] - la[1] + 0.05) * s));
        b.sheet(&format!("locker {} ~", i + 1), floor(la[1] - 0.015).with(&floor(lz[1] + 0.035)).with(&wall(xa)).with(&wall(xz)).with(&Mesh::grid(24, 18, |s, t| c(xa + (xz - xa) * s, 0.640, la[1] - 0.015 + (lz[1] - la[1] + 0.05) * t))), Finish::Brushed, 1.6, 0.0, &mild);
    }
    // what is in them
    let bottle = |x: f32, y: f32, h: f32, q: f32, tall: f32| turned(c(x, y, h), Vec3::Y, &[[0.0, 0.0], [0.0, q * 0.8], [0.02, q], [tall * 0.80, q], [tall * 0.92, q * 0.55], [tall * 0.95, q * 0.3], [tall, q * 0.3], [tall, 0.0]], 36);
    b.rides("air bottles ~", (0..4).fold(Mesh::default(), |m, i| m.with(&bottle(4.560 + 0.200 * i as f32, 0.900, 0.700, 0.082, 0.560))), Finish::AmberLens, 32.0, "locker 1 ~");
    b.rides("extinguishers ~", bottle(5.480, 0.900, 0.700, 0.085, 0.60).with(&bottle(5.700, 0.900, 0.700, 0.085, 0.60)), Finish::Steel, 22.0, "locker 2 ~");
    let mut coil = Mesh::default();
    for i in 0..5 {
        for j in 0..3 {
            let q = 0.080 + 0.036 * i as f32;
            coil.add(&Mesh::sweep(&(0..56).map(|k| { let (n, c0) = (TAU * k as f32 / 56.0).sin_cos(); c(7.800 + q * c0, 0.880 + 0.055 * j as f32, 0.960 + q * n) }).collect::<Vec<_>>(), &ellipse(0.0165, 0.0165, 10), true, true, |_| Vec3::X, |_| 1.0));
        }
    }
    b.rides("rolled hose ~", coil, Finish::Second, 24.0, "locker 3 ~");
    b.rides("tools ~", rod(c(7.480, 1.060, 0.720), c(7.480, 1.060, 1.360), 0.016).with(&boxed(c(7.480, 1.060, 1.350), [0.012, 0.030, 0.090], 0.004)).with(&rod(c(8.12, 1.060, 0.72), c(8.12, 1.060, 1.36), 0.016)).with(&boxed(c(8.140, 1.060, 1.345), [0.010, 0.050, 0.080], 0.004)), Finish::Wood, 8.0, "locker 3 ~");

    b.sheet("locker top ~", tread_plate(z - a, 0.300, |u, w| c(a + u, WIDE - w, SHELF + 0.002)).flipped().hem(0.004, 0.024, |_| true), Finish::Brushed, 3.0, 0.0, &soft);
    b.sheet("hose bed side ~", Mesh::grid(180, 34, |s, t| c(a + (z - a) * s, 0.895, SHELF - 0.02 + (2.160 - SHELF) * t)).flipped().hem(0.010, 0.030, |_| true), Finish::Paint, 2.2, 0.0, &mild);
    b.sheet("bed front", Mesh::grid(50, 60, |s, t| c(a + 0.012, WIDE * 0.985 * (2.0 * t - 1.0), 0.680 + (SHELF - 0.69) * s)).with(&Mesh::grid(30, 50, |s, t| c(a + 0.012, 0.890 * (2.0 * t - 1.0), SHELF - 0.010 + 0.660 * s))), Finish::Paint, 2.0, 0.0, &mild);
    b.sheet("tail plate", Mesh::grid(50, 60, |s, t| c(z - 0.010, WIDE * 0.985 * (2.0 * t - 1.0), 0.680 + (SHELF - 0.69) * s)).flipped().with(&Mesh::grid(20, 50, |s, t| c(z - 0.010, 0.890 * (2.0 * t - 1.0), SHELF - 0.010 + 0.24 * s)).flipped()), Finish::Brushed, 2.4, 0.0, &mild);
    for (i, x) in BEARERS.into_iter().enumerate() {
        let half = if (x - REAR).abs() < 0.70 { 0.62 } else { 1.170 };
        b.sheet(&format!("bearer {}", i + 1), beam(&[c(x, -half, 0.960), c(x, 0.0, 0.960), c(x, half, 0.960)], 0.030, 0.045), Finish::Under, 5.0, 0.0, &hot);
    }
    b.sheet("body floor", Mesh::grid(180, 40, |s, t| c(a + (z - a) * s, 0.900 * (2.0 * t - 1.0) * if (a + (z - a) * s - REAR).abs() < 0.66 { 0.68 } else { 1.0 }, 1.012)), Finish::Under, 3.0, 0.0, &mild);
    b.sheet("rear wheel tub ~", Mesh::grid(60, 26, |s, t| {
        let (n, m) = (s * PI).sin_cos();
        let x = REAR - 0.640 * m.signum() * m.abs().powf(0.8);
        let h = 0.660 + 0.445 * n.max(0.0).powf(0.55);
        if t < 0.65 { c(x, 1.190 - 0.590 * t / 0.65, h) } else { c(x, 0.600, h - (h - 0.66) * (t - 0.65) / 0.35 * 0.85) }
    }), Finish::Black, 2.0, 0.0, &mild);
    // the arches wear a bright lip
    let lip: Vec<Vec3> = (0..=70).filter_map(|i| { let (n, k) = (PI * i as f32 / 70.0).sin_cos(); let (u, h) = (0.622 * k.signum() * k.abs().powf(0.8), GANG.tyre.hub + 0.557 * n.max(0.0).powf(0.8)); (h > 0.67).then(|| c(REAR + u, WIDE + 0.008, h)) }).collect();
    // bright rails along the bottom, plates on the corners, flaps behind the wheels
    let bar = |s: f32, e: f32| (0..3).fold(Mesh::default(), |g, i| g.with(&boxed(c(0.5 * (s + e), WIDE + 0.004, 0.672 + 0.013 * i as f32), [0.009, 0.0052, 0.5 * (e - s)], 0.004)));
    b.rides("rub rail ~", bar(a + 0.005, REAR - 0.660).with(&bar(REAR + 0.660, z - 0.005)), Finish::Brushed, 5.0, "body side ~");
    let plate = |s: f32, e: f32| Mesh::grid(3, 40, |u, t| c(s + (e - s) * u, WIDE + 0.0022, 0.715 + 0.760 * t)).flipped().hem(0.002, 0.004, |_| true);
    b.rides("corner strips ~", plate(a + 0.002, 4.418).with(&plate(8.374, z - 0.002)), Finish::Brushed, 2.0, "body side ~");
    b.rides("corner markers ~", lens(c(4.395, WIDE + 0.004, 0.800), Vec3::X, [0.017, 0.032, 0.014]), Finish::Amber, 0.1, "body side ~");
    b.rides("tail markers ~", lens(c(8.407, WIDE + 0.004, 0.800), Vec3::X, [0.022, 0.032, 0.014]), Finish::Red, 0.1, "body side ~");
    b.rides("mud flaps ~", boxed(c(7.355, 0.885, 0.430), [0.300, 0.235, 0.006], 0.004), Finish::Rubber, 5.0, "body floor");
    b.rides("rear wheel lip ~", bead(&lip, 0.020, 0.012, false), Finish::Chrome, 3.0, "body side ~");
    let tape = |s: f32, z: f32| Mesh::grid(60, 3, |u, t| c(s + (z - s) * u, WIDE + 0.0016, 1.405 + 0.050 * t)).flipped();
    b.rides("stripe ~", tape(a, z), Finish::Second, 0.5, "body side ~");
    let band = |s: f32, e: f32| Mesh::grid(60, 4, |u, t| on_side(s + (e - s) * u, 1.215 + 0.075 * t, 0.0022)).flipped();
    b.rides("door stripe ~", band(0.80, 1.440).keep(|p| door(p) + 0.006), Finish::Second, 0.2, "front door ~");
    b.rides("cab stripe ~", band(1.500, 2.700).drop(|p| door(p) - 0.006), Finish::Second, 0.3, "cab shell");
    b.lump("water tank", boxed(c(5.780, 0.0, 1.420), [0.560, 0.375, 1.330], 0.03), Finish::Steel, 2250.0, "water tank");

    // folded hose over the tank, held by a slatted floor and two dividers
    b.rides("hose bed", folds(4.52, 8.36, [-0.850, -0.330], 1.815, 5, 7).with(&folds(4.52, 8.36, [-0.290, 0.290], 1.815, 6, 6)).with(&folds(4.52, 8.36, [0.330, 0.850], 1.815, 5, 7)), Finish::Second, 330.0, "body floor");
    b.rides("hose dividers", boxed(c(6.44, 0.310, 1.965), [0.004, 0.170, 1.950], 0.002).with(&boxed(c(6.44, -0.310, 1.965), [0.004, 0.170, 1.950], 0.002)).with(&(0..16).fold(Mesh::default(), |g, i| g.with(&boxed(c(6.44, -0.830 + 0.1107 * i as f32, 1.804), [0.030, 0.008, 1.950], 0.003)))), Finish::Steel, 34.0, "body floor");
    b.stage = 9;
    b.rides("bed rail ~", elbow(&[c(4.45, 0.895, 2.140), c(4.45, 0.895, 2.310), c(8.36, 0.895, 2.310), c(8.36, 0.895, 2.140)], 0.019, 0.08).with(&(1..5).fold(Mesh::default(), |g, i| g.with(&rod(c(4.45 + 0.782 * i as f32, 0.895, 2.14), c(4.45 + 0.782 * i as f32, 0.895, 2.31), 0.012)))), Finish::Chrome, 12.0, "hose bed side ~");

    b.rides("bed cap ~", boxed(c(0.5 * (a + z), 0.895, 2.163), [0.014, 0.010, 0.5 * (z - a)], 0.007), Finish::Brushed, 5.0, "hose bed side ~");

    // stiff hose for drawing from a pond, on the left
    let mut stiff = Mesh::default();
    let mut ends = Mesh::default();
    for h in [1.640f32, 1.860] {
        stiff.add(&Mesh::sweep(&(0..=400).map(|i| c(4.72 + 3.05 * i as f32 / 400.0, 1.035, h)).collect::<Vec<_>>(), &ellipse(0.070, 0.070, 24), true, false, |_| Vec3::Y, |t| 1.0 + 0.035 * (t * 400.0 * 0.55).sin()));
        for (x, d) in [(4.73f32, Vec3::Z), (7.76, -Vec3::Z)] {
            ends.add(&turned(c(x, 1.035, h), d, &[[-0.04, 0.074], [0.0, 0.080], [0.05, 0.080], [0.055, 0.094], [0.10, 0.094], [0.105, 0.070], [0.105, 0.0]], 40));
        }
        for x in [5.30f32, 7.20] {
            ends.add(&boxed(c(x, 0.945, h - 0.080), [0.045, 0.008, 0.030], 0.003)).add(&boxed(c(x, 1.035, h + 0.001), [0.0745, 0.0745, 0.018], 0.030));
        }
    }
    b.lump("suction hose", stiff, Finish::Rubber, 46.0, "suction hose");
    b.inner("suction couplings", ends, Finish::Chrome, 17.0, "suction hose");

    // ladders on the right, on a rack that swings out and down
    let axis = c(0.0, -1.180, SHELF + 0.060);
    let turn = Quat::from_rotation_z(1.50 * k);
    let put = |m: Mesh, x: f32, o: f32, h: f32| m.map(|p| { let p = Vec3::new(p.x, p.y, AXLE + p.z - x); let v = Vec3::new(o + p.x, h + p.y, 0.0); let v = turn * v; Vec3::new(axis.x + v.x, axis.y + v.y, p.z) });
    b.lump("extension ladder", put(ladder(4.27, 0.235, [0.038, 0.015]), 4.080, 0.070, 0.320).with(&put(ladder(4.10, 0.195, [0.034, 0.014]), 4.180, 0.120, 0.320)), Finish::Alloy, 58.0, "ladders");
    let hook = |s: f32| { let l = [[0.0f32, 0.0f32], [0.10, 0.0], [0.17, 0.05], [0.18, 0.14]].map(|p| Vec3::new(0.0, s * (0.205 - p[1]), -(4.27 - 0.02 + p[0]))); pipe(&l, 0.011) };
    b.lump("roof ladder", put(ladder(4.27, 0.205, [0.034, 0.013]).with(&hook(1.0)).with(&hook(-1.0)), 4.000, 0.020, 0.320), Finish::Alloy, 30.0, "ladders");
    let arm = |x: f32| put(boxed(Vec3::new(0.0, 0.330, -0.02), [0.010, 0.330, 0.028], 0.004).moved(Vec3::X * 0.155).with(&boxed(Vec3::new(0.070, 0.035, -0.02), [0.095, 0.012, 0.028], 0.004)).with(&boxed(Vec3::new(0.070, 0.600, -0.02), [0.095, 0.012, 0.028], 0.004)), x, 0.0, 0.0);
    b.lump("ladder rack", arm(4.90).with(&arm(7.55)).with(&rod(Vec3::new(axis.x + 0.02, axis.y, AXLE - 4.80), Vec3::new(axis.x + 0.02, axis.y, AXLE - 7.68), 0.018)), Finish::Chrome, 30.0, "ladders");
    b.rides("pike poles", rod(c(4.55, -0.935, 2.02), c(8.10, -0.935, 2.02), 0.016).with(&rod(c(4.55, -0.935, 1.94), c(7.60, -0.935, 1.94), 0.016)), Finish::Wood, 6.0, "hose bed side right");

    let mut heads = Mesh::default();
    for (x, h) in [(4.55f32, 2.02f32), (4.55, 1.94)] {
        let o = c(x, -0.935, h);
        heads.add(&turned(o - Vec3::Z * 0.10, Vec3::Z, &[[0.0, 0.0165], [0.02, 0.021], [0.12, 0.020], [0.15, 0.013], [0.25, 0.006], [0.28, 0.0]], 20)).add(&pipe(&[o + Vec3::Z * 0.02, o + Vec3::new(-0.045, 0.0, 0.055), o + Vec3::new(-0.060, 0.0, 0.010), o + Vec3::new(-0.050, 0.0, -0.030)], 0.0065));
    }
    b.rides("pike heads", heads, Finish::Iron, 2.0, "hose bed side right");
    b.rides("pike brackets", [4.95f32, 6.35, 7.50].iter().fold(Mesh::default(), |g, x| [2.02f32, 1.94].iter().fold(g, |g, h| g.with(&boxed(c(*x, -0.912, *h), [0.018, 0.008, 0.022], 0.003)).with(&turned(c(x - 0.016, -0.935, *h), -Vec3::Z, &[[0.0, 0.017], [0.0, 0.022], [0.032, 0.022], [0.032, 0.017]], 24)))), Finish::Chrome, 2.0, "hose bed side right");
    let shoe = |x: f32, o: f32, half: f32| [-1.0f32, 1.0].iter().fold(Mesh::default(), |g, s| g.with(&put(boxed(Vec3::new(0.0, s * half, -4.245), [0.021, 0.043, 0.045], 0.008), x, o, 0.320)));
    b.inner("ladder shoes", shoe(4.080, 0.070, 0.235).with(&shoe(4.000 - 4.23, 0.070, 0.235)), Finish::Rubber, 3.0, "ladders");

    // the step at the tail
    b.sheet("tail step", tread_plate(0.420, 2.300, |u, w| c(z + u, w - 1.150, 0.600)).hem(0.012, 0.060, |_| true), Finish::Brushed, 4.0, 0.0, &soft);
    let grip = |y: f32| handrail(c(z - 0.010, y, 0.95), c(z - 0.010, y, 1.62), -Vec3::Z * 0.080, 0.016);
    b.rides("tail grips", grip(0.780).with(&grip(-0.780)).with(&handrail(c(z - 0.010, -0.70, 1.660), c(z - 0.010, 0.70, 1.660), -Vec3::Z * 0.080, 0.016)), Finish::Chrome, 9.0, "tail plate");
    b.rides("tail lamp panel ~", boxed(c(z - 0.006, 1.060, 1.120), [0.098, 0.360, 0.004], 0.003).with(&boxed(c(z - 0.002, 1.060, 0.860), [0.076, 0.076, 0.006], 0.004)).with(&boxed(c(z - 0.002, 1.060, 1.020), [0.076, 0.076, 0.006], 0.004)).with(&boxed(c(z - 0.002, 1.060, 1.180), [0.076, 0.076, 0.006], 0.004)), Finish::Chrome, 2.4, "tail plate");
    let fold = |y: f32, h: f32| { let m = c(z - 0.002, y, h); boxed(m, [0.078, 0.052, 0.005], 0.004).with(&boxed(m + Vec3::new(0.0, 0.022, -0.060), [0.066, 0.007, 0.058], 0.004)).with(&(0..5).fold(Mesh::default(), |g, i| g.with(&boxed(m + Vec3::new(0.0, 0.030, -0.022 - 0.019 * i as f32), [0.058, 0.0025, 0.004], 0.002)))) };
    b.rides("folding steps", [0.610f32, -0.610].iter().fold(Mesh::default(), |g, y| g.with(&fold(*y, 0.930)).with(&fold(*y, 1.520))), Finish::Brushed, 6.0, "tail plate");
    let eye = |y: f32| Mesh::sweep(&(0..40).map(|i| { let (n, k) = (TAU * i as f32 / 40.0).sin_cos(); c(8.760 + 0.050 * k, y, 0.525 + 0.050 * n) }).collect::<Vec<_>>(), &ellipse(0.013, 0.013, 12), true, true, |_| Vec3::X, |_| 1.0);
    b.rides("tow eyes", eye(0.430).with(&eye(-0.430)), Finish::Chrome, 5.0, "tail step");
    for (n, h, f) in [("tail lamp ~", 0.860f32, Finish::Red), ("tail turn signal ~", 1.020, Finish::Amber), ("reversing lamp ~", 1.160, Finish::LampGlass)] {
        let (l, q) = button(c(z - 0.008, 1.060, h), -Vec3::Z, 0.062, 0.032);
        b.rides(n, l, f, 0.4, "tail plate");
        b.rides(&format!("{} rim ~", n.trim_end_matches(" ~")), q, Finish::Chrome, 0.2, "tail plate");
    }
    let (l, q) = button(c(z - 0.008, 1.050, 1.360), -Vec3::Z, 0.085, 0.060);
    b.rides("rear warning lamp ~", l, Finish::RedLens, 0.8, "tail plate");
    b.rides("rear warning rim ~", q, Finish::Chrome, 0.4, "tail plate");
    b.rides("tail caps", cap(c(z - 0.008, 0.420, 1.080), -Vec3::Z, 0.046).with(&cap(c(z - 0.008, -0.420, 1.080), -Vec3::Z, 0.046)), Finish::Chrome, 5.0, "tail plate");
    b.rides("tail letters", letters("KEEP BACK 500 FT", 0.085, 0.014, |x, h| (c(z - 0.003, -x, 1.260 + h), -Vec3::Z)), Finish::Paint, 0.1, "tail plate");
    b.rides("rear plate", boxed(c(z + 0.002, 0.0, 0.830), [0.155, 0.078, 0.002], 0.001), Finish::White, 0.3, "tail plate");
    b.rides("rear plate letters", letters("FD 1712", 0.070, 0.011, |x, h| (c(z + 0.006, -x, 0.795 + h), -Vec3::Z)), Finish::Black, 0.0, "tail plate");
    for (n, y) in [("tail beacon left", 1.045f32), ("tail beacon right", -1.045)] {
        beacon(b, n, c(8.260, y, SHELF + 0.004), 0.080, 0.150, Finish::RedLens, &format!("locker top {}", if y > 0.0 { "left" } else { "right" }));
    }

    if k > 0.5 {
        // the line in use: from the discharge, out over the road and back past the truck
        let m = 0.5 * (PUMP[0] + PUMP[1]) + 0.30;
        let l = path(&[c(m, 1.210, 1.120), c(m, 1.40, 1.080), c(m - 0.02, 1.62, 0.55), c(m - 0.10, 1.85, 0.06), c(m - 0.70, 2.25, 0.034), c(m - 1.70, 2.35, 0.034), c(m - 2.40, 2.90, 0.034), c(m - 2.00, 3.55, 0.034), c(m - 1.00, 3.45, 0.034), c(m - 0.10, 2.95, 0.034), c(m + 0.90, 2.75, 0.034), c(m + 1.90, 2.95, 0.034), c(m + 2.55, 2.95, 0.040)], 0.03);
        let e = l[l.len() - 1];
        let d = (e - l[l.len() - 6]).normalize();
        b.rides("attack line", Mesh::sweep(&l, &ellipse(0.032, 0.032, 14), true, false, |_| Vec3::Y, |_| 1.0), Finish::Second, 9.0, "pump panel left");
        b.rides("nozzle", turned(e, d, &[[-0.05, 0.030], [-0.04, 0.042], [0.02, 0.042], [0.03, 0.030], [0.10, 0.028], [0.14, 0.030], [0.26, 0.038], [0.36, 0.052], [0.38, 0.050], [0.36, 0.0]], 36).with(&elbow(&[e + d * 0.08 + Vec3::Y * 0.02, e + d * 0.06 + Vec3::Y * 0.085, e + d * 0.16 + Vec3::Y * 0.085, e + d * 0.15 + Vec3::Y * 0.02], 0.008, 0.02)), Finish::Chrome, 2.4, "pump panel left");
    }
}

const LOCKERS: [[[f32; 2]; 2]; 3] = [[[4.460, 0.710], [5.300, 1.340]], [[5.380, 0.710], [5.920, 1.340]], [[7.420, 0.710], [8.330, 1.340]]];
const BEARERS: [f32; 6] = [4.480, 5.340, 5.960, 6.680, 7.400, 8.350];

fn chassis(b: &mut Bench, second: bool) {
    let (hot, frame) = (hot(), frame());
    let mild = mild();
    b.stage = 0;
    let rail = line(c, &[[0.170, 0.420, 0.740], [0.80, 0.420, 0.740], [1.45, 0.425, 0.850], [2.08, 0.430, 0.870], [3.00, 0.430, 0.810], [5.40, 0.430, 0.800], [6.68, 0.430, 0.850], [7.50, 0.430, 0.810], [8.400, 0.430, 0.800]]);
    b.sheet("frame rail ~", beam(&rail, 0.042, 0.115), Finish::Under, 8.5, 0.0, &frame);
    for (i, (x, z)) in [(0.260f32, 0.740f32), (1.150, 0.770), (2.900, 0.740), (4.500, 0.790), (5.700, 0.800), (7.550, 0.800), (8.340, 0.790)].into_iter().enumerate() {
        b.sheet(&format!("crossmember {}", i + 1), beam(&[c(x, -0.42, z), c(x, 0.0, z), c(x, 0.42, z)], 0.040, 0.065), Finish::Under, 6.0, 0.0, &frame);
    }
    b.sheet("bumper bracket ~", beam(&[c(0.050, 0.420, 0.750), c(0.20, 0.420, 0.750), c(0.42, 0.420, 0.750)], 0.010, 0.075), Finish::Under, 8.0, 0.0, &hot);
    GANG.put(b);
    diesel_six(b, c(2.080, 0.0, 0.930), false, 0.98, 1080.0, true);
    radiator(b, c(1.200, 0.0, 1.180), [0.390, 0.300], 62.0);
    b.stage = 2;
    b.lump("gearbox", turned(c(2.710, 0.0, 0.930), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.230], [0.05, 0.220], [0.20, 0.190], [0.36, 0.170], [0.44, 0.120], [0.52, 0.075], [0.58, 0.055], [0.59, 0.0]], 40), Finish::Iron, 240.0, "engine");
    b.inner("prop shaft", rod(c(3.30, 0.0, 0.925), c(3.60, 0.0, 0.905), 0.055).with(&rod(c(4.10, 0.0, 0.880), c(REAR - 0.42, 0.0, GANG.tyre.hub + 0.02), 0.055)), Finish::Black, 58.0, "rear axle");
    b.lump("fuel tank", Mesh::sweep(&(0..=30).map(|i| c(4.60 + 0.95 * i as f32 / 30.0, -0.0, 0.560)).collect::<Vec<_>>(), &ellipse(0.310, 0.160, 36), true, false, |_| Vec3::X, bullet), Finish::Black, 190.0, "fuel tank");
    let mut tanks = Mesh::default();
    for y in [0.17f32, -0.17] {
        tanks.add(&Mesh::sweep(&(0..=24).map(|i| c(7.62 + 0.62 * i as f32 / 24.0, y, 0.640)).collect::<Vec<_>>(), &ellipse(0.125, 0.125, 28), true, false, |_| Vec3::Y, bullet));
    }
    b.lump("air tanks", tanks, Finish::Black, 50.0, "air tanks");
    b.lump("batteries", boxed(c(3.050, 0.690, 0.820), [0.150, 0.130, 0.200], 0.010).with(&boxed(c(3.050, -0.690, 0.820), [0.150, 0.130, 0.200], 0.010)), Finish::Black, 150.0, "batteries");
    b.lump("silencer", Mesh::sweep(&(0..=20).map(|i| c(3.30 + 0.90 * i as f32 / 20.0, -0.700, 0.500)).collect::<Vec<_>>(), &ellipse(0.130, 0.105, 28), true, false, |_| Vec3::Y, bullet).with(&pipe(&[c(2.40, -0.30, 1.20), c(2.62, -0.52, 0.80), c(3.00, -0.68, 0.52), c(3.34, -0.70, 0.50)], 0.052)).with(&pipe(&[c(4.16, -0.70, 0.50), c(4.60, -0.74, 0.50), c(5.30, -0.80, 0.50), c(5.66, -1.02, 0.48), c(5.76, -1.24, 0.46)], 0.050)), Finish::Steel, 52.0, "silencer");
    b.lump("steering box", boxed(c(1.000, 0.560, 0.850), [0.070, 0.110, 0.105], 0.03).with(&rod(c(1.00, 0.620, 0.83), c(1.02, 0.630, 0.60), 0.022)), Finish::Iron, 36.0, "steering box");
    b.rides("drag link", rod(c(1.02, 0.640, 0.60), c(1.95, 0.680, 0.500), 0.018), Finish::Iron, 9.0, "steering box");

    b.stage = 3;
    // floor in front, boxes over the wheels behind, a hood over the engine between
    b.sheet("cab floor", Mesh::grid(60, 90, |s, t| { let (x, y) = (0.640 + 1.000 * s, 1.120 * (2.0 * t - 1.0)); c(x, y, FLOOR + 0.24 * ease(0.10, 0.0, s)) }).drop(|p| square(r(p).x, p.x, [1.130, -0.450], [2.0, 0.450], 0.03)), Finish::Under, 2.0, 0.0, &mild);
    b.sheet("cab toe board", Mesh::grid(24, 90, |s, t| { let y = 1.090 * (2.0 * t - 1.0); c(0.645 + 0.02 * s + 0.10 * (y / 1.15).abs().powi(3), y, 0.860 + 0.760 * s) }), Finish::Under, 2.0, 0.0, &mild);
    b.sheet("wheel box ~", Mesh::grid(70, 34, |s, t| {
        let x = 1.440 + 1.270 * s;
        let h = FLOOR + 0.180;
        if t < 0.70 { c(x, 1.135 - 0.680 * t / 0.70, h) } else { c(x, 0.455, h - 0.32 * (t - 0.70) / 0.30) }
    }), Finish::Under, 2.0, 0.0, &mild);
    b.sheet("crew floor ~", Mesh::grid(26, 40, |s, t| c(2.700 + 0.590 * s, 1.140 - 0.690 * t, 1.000)).with(&Mesh::grid(16, 40, |s, t| c(2.705, 1.140 - 0.690 * t, 1.000 + 0.298 * s))), Finish::Under, 2.2, 0.0, &mild);
    b.sheet("engine hood", Mesh::grid(90, 60, |s, t| {
        let x = 1.110 + 1.760 * s;
        let l = Curve::new(&[[0.470, 1.000], [0.465, 1.30], [0.450, 1.610], [0.400, 1.665], [0.0, 1.690], [-0.400, 1.665], [-0.450, 1.610], [-0.465, 1.30], [-0.470, 1.000]]);
        let [y, z] = l.at(l.len() * t);
        c(x, y, z)
    }).with(&Mesh::grid(30, 30, |s, t| c(1.112, 0.440 * (2.0 * t - 1.0), 1.12 + 0.54 * s))).with(&Mesh::grid(30, 30, |s, t| c(2.868, 0.440 * (2.0 * t - 1.0), 1.02 + 0.64 * s)).flipped()), Finish::Leather, 2.0, 0.0, &mild);
    let along = |z: f32, a: f32, e: f32| (0..=50).map(|i| on_side(a + (e - a) * i as f32 / 50.0, z, -0.046)).collect::<Vec<_>>();
    b.sheet("belt rail ~", beam(&along(1.640, 1.600, 2.690), 0.018, 0.026), Finish::Enamel, 2.0, 0.0, &hot);
    b.sheet("roof rail ~", beam(&along(2.545, 0.880, 3.270), 0.018, 0.026), Finish::Enamel, 2.0, 0.0, &hot);
    let up = |k: &[[f32; 2]]| k.iter().map(|p| on_side(p[0], p[1], -0.046)).collect::<Vec<_>>();
    let section = [[-0.028, -0.020], [0.028, -0.020], [0.028, 0.020], [-0.028, 0.020]].map(Vec2::from);
    b.sheet("front post ~", Mesh::sweep(&up(&[[0.750, 0.820], [0.748, 1.20], [0.748, 1.62], [0.800, 2.05], [0.850, 2.40], [0.880, 2.555]]), &section, true, false, |_| Vec3::Z, |_| 1.0), Finish::Enamel, 2.2, 0.0, &hot);
    b.sheet("middle hoop", hoop(&HULL, 1.620 - AXLE, 1.260, 0.046, [0.030, 0.020]), Finish::Enamel, 2.2, 0.0, &hot);
    b.sheet("crew hoop", hoop(&HULL, 2.625 - AXLE, 1.120, 0.046, [0.030, 0.020]), Finish::Enamel, 2.2, 0.0, &hot);
    b.sheet("rear hoop", hoop(&HULL, 3.235 - AXLE, 0.800, 0.046, [0.026, 0.020]), Finish::Enamel, 2.2, 0.0, &hot);
    b.sheet("nose rail", belt(&girdle(&HULL, 0.850 - AXLE, 1.625, 0.050, false), [0.020, 0.030]), Finish::Enamel, 2.2, 0.0, &hot);
    b.sheet("header", belt(&girdle(&HULL, 0.930 - AXLE, 2.510, 0.050, false), [0.018, 0.026]), Finish::Enamel, 2.0, 0.0, &hot);
    b.sheet("lower rail", belt(&girdle(&HULL, 0.800 - AXLE, 0.900, 0.050, false), [0.020, 0.040]), Finish::Under, 2.4, 0.0, &hot);
    if !second {
        b.sheet("screen post", Mesh::sweep(&(0..=20).map(|i| front(0.0, 1.62 + 0.91 * i as f32 / 20.0, -0.034).0).collect::<Vec<_>>(), &[[-0.018, -0.015], [0.018, -0.015], [0.018, 0.015], [-0.018, 0.015]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Enamel, 2.0, 0.0, &hot);
    }
    for (i, x) in [1.000f32, 2.950].into_iter().enumerate() {
        b.sheet(&format!("cab bearer {}", i + 1), beam(&[c(x, -1.120, 0.945), c(x, 0.0, 0.945), c(x, 1.120, 0.945)], 0.035, 0.050), Finish::Under, 5.0, 0.0, &hot);
    }
}

fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    b.rides("cab mat", tread_plate(0.420, 2.180, |u, w| c(0.780 + u, w - 1.090, FLOOR + 0.004)), Finish::Rubber, 12.0, "cab floor");
    b.rides("crew mat ~", tread_plate(0.550, 0.640, |u, w| c(2.725 + u, 1.115 - w, 1.004)).flipped(), Finish::Brushed, 9.0, "crew floor ~");
    for (n, y) in [("driver", 0.790f32), ("officer", -0.790)] {
        let (soft, legs, web) = chair(c(1.400, y, FLOOR + 0.180), 0.350, 0.560, 0.265, false);
        b.lump(&format!("{n} seat"), soft, Finish::Leather, 18.0, &format!("{n} seat"));
        b.lump(&format!("{n} seat frame"), legs, Finish::Black, 22.0, &format!("{n} seat"));
        b.inner(&format!("{n} belt"), if y > 0.0 { web } else { web.map(|p| Vec3::new(2.0 * -y * -1.0 - p.x, p.y, p.z)).flipped() }, Finish::Red, 0.6, &format!("{n} seat"));
    }
    // the crew sit with their backs to the front, an air set behind each
    let foot = c(2.300, 0.790, FLOOR + 0.180);
    let about = |m: Mesh| m.map(|p| Vec3::new(2.0 * foot.x - p.x, p.y, 2.0 * foot.z - p.z));
    let (soft, legs, web) = chair(foot, 0.350, 0.560, 0.265, false);
    b.lump("crew seat ~", about(soft), Finish::Leather, 18.0, "crew seat ~");
    b.lump("crew seat frame ~", about(legs), Finish::Black, 14.0, "crew seat ~");
    b.inner("crew belt ~", about(web), Finish::Red, 0.6, "crew seat ~");
    let m = c(1.885, 0.790, 1.780);
    b.rides("air set ~", turned(m, Vec3::Y, &[[0.0, 0.0], [0.0, 0.055], [0.02, 0.070], [0.42, 0.070], [0.48, 0.044], [0.50, 0.024], [0.54, 0.024], [0.54, 0.0]], 36), Finish::Yellow, 11.0, "wheel box ~");
    b.rides("air set straps ~", [0.10f32, 0.34].iter().fold(Mesh::default(), |g, h| g.with(&turned(m + Vec3::Y * *h, Vec3::Y, &[[0.0, 0.071], [0.0, 0.076], [0.035, 0.076], [0.035, 0.071]], 36))).with(&boxed(m - Vec3::Y * 0.225, [0.070, 0.230, 0.030], 0.010)), Finish::Black, 2.0, "wheel box ~");

    // a quilted blanket keeps the heat and the noise of the engine down, bright strips hold it
    let over = Curve::new(&[[0.474, 1.080], [0.470, 1.30], [0.456, 1.612], [0.402, 1.672], [0.0, 1.697], [-0.402, 1.672], [-0.456, 1.612], [-0.470, 1.30], [-0.474, 1.080]]);
    b.rides("engine blanket", Mesh::grid(170, 130, |s, t| {
        let [y, z] = over.at(over.len() * t);
        let (u, v) = (1.70 * s / 0.105, over.len() * t / 0.105);
        let puff = 0.011 * (((u + v) * PI).sin() * ((u - v) * PI).sin()).abs().powf(0.35);
        let o = Vec3::new(y, (z - 1.25).max(0.0) * 1.1, 0.0).normalize();
        c(1.120 + 1.740 * s, y, z) + o * puff
    }), Finish::Leather, 9.0, "engine hood");
    let strip = |x: f32| Mesh::sweep(&(0..=60).map(|i| { let [y, z] = over.at(over.len() * i as f32 / 60.0); c(x, y, z + 0.004) }).collect::<Vec<_>>(), &ellipse(0.016, 0.004, 12), true, false, |_| Vec3::Z, |_| 1.0);
    b.rides("blanket strips", strip(1.118).with(&strip(2.862)), Finish::Chrome, 2.0, "engine hood");
    b.rides("hood grips", handrail(c(1.98, 0.30, 1.690), c(1.98, -0.30, 1.690), Vec3::Y * 0.07, 0.013).with(&handrail(c(2.78, 0.30, 1.690), c(2.78, -0.30, 1.690), Vec3::Y * 0.07, 0.013)), Finish::Chrome, 2.0, "engine hood");
    let hat = |x: f32, y: f32| { let m = c(x, y, 1.712); turned(m, Vec3::Y, &[[0.0, 0.135], [0.004, 0.168], [0.012, 0.166], [0.020, 0.124], [0.070, 0.114], [0.118, 0.080], [0.140, 0.030], [0.142, 0.0]], 44).with(&(0..4).fold(Mesh::default(), |g, i| { let a = Quat::from_rotation_y(PI * 0.25 * i as f32); g.with(&pipe(&[-0.115f32, -0.080, 0.0, 0.080, 0.115].map(|d| m + a * Vec3::new(d, 0.150 - 5.6 * d * d, 0.0)), 0.006)) })).map(|p| { let q = p - m; m + Vec3::new(q.x * 0.84, q.y, q.z * 1.12) }) };
    b.rides("helmets", hat(2.40, 0.24), Finish::Yellow, 1.3, "engine hood");
    b.rides("officer helmet", hat(2.42, -0.20), Finish::Red, 1.3, "engine hood");
    let mut lamps = Mesh::default();
    let mut glass = Mesh::default();
    for y in [0.17f32, -0.17] {
        let m = c(1.800, y, 1.770);
        lamps.add(&boxed(m, [0.052, 0.062, 0.070], 0.014)).add(&handrail(m + Vec3::new(0.0, 0.055, 0.05), m + Vec3::new(0.0, 0.055, -0.05), Vec3::Y * 0.045, 0.009)).add(&turned(m - Vec3::Z * 0.060, -Vec3::Z, &[[0.0, 0.040], [0.035, 0.056], [0.040, 0.054], [0.036, 0.048]], 32));
        glass.add(&turned(m - Vec3::Z * 0.094, -Vec3::Z, &[[0.0, 0.050], [0.003, 0.030], [0.004, 0.0]], 32));
    }
    b.rides("lanterns", lamps, Finish::Yellow, 3.0, "engine hood");
    b.rides("lantern glasses", glass, Finish::LampGlass, 0.3, "engine hood");

    let bow = |y: f32| 0.545 + 0.115 * (y / 1.15).abs().powi(3);
    let prof = Curve::new(&[[0.030, 1.640], [0.120, 1.650], [0.250, 1.630], [0.285, 1.590], [0.280, 1.480], [0.230, 1.390], [0.160, 1.360]]);
    b.sheet("dash", Mesh::grid(34, 110, |s, t| { let [x, z] = prof.at(prof.len() * s); let y = 1.050 * (2.0 * t - 1.0); c(bow(y) + x, y, z) }), Finish::Black, 1.8, 0.0, &mild);
    // three bright panels: clocks for the driver, switches in the middle, lamps and siren on the right
    let driver = Face::ahead(c(0.935, 0.760, 1.535), 0.26);
    let middle = Face::ahead(c(0.890, 0.0, 1.520), 0.26);
    let officer = Face::ahead(c(0.935, -0.760, 1.535), 0.26);
    let mut plates = Mesh::default();
    let mut g = Gear::default();
    for (f, half) in [(&driver, 0.325f32), (&middle, 0.415), (&officer, 0.325)] {
        g.black.add(&f.slab([-half, -0.108], [half, 0.112], -0.095, -0.001, 0.012));
        plates.add(&f.slab([-half + 0.006, -0.102], [half - 0.006, 0.106], -0.004, 0.002, 0.002));
        for x in [-half + 0.018, half - 0.018] {
            for y in [-0.090f32, 0.094] {
                g.bright.add(&f.knob(x, y, &[[0.0, 0.0055], [0.004, 0.0045], [0.005, 0.0]]));
            }
        }
    }
    let f = Face { at: driver.p(0.0, 0.0, 0.002), ..driver };
    for (x, y, q, v) in [(-0.105f32, 0.022f32, 0.056f32, 0.02f32), (0.045, 0.022, 0.056, 0.22), (-0.205, 0.058, 0.027, 0.6), (-0.205, -0.016, 0.027, 0.45), (-0.274, 0.058, 0.027, 0.7), (-0.274, -0.016, 0.027, 0.3), (0.145, 0.058, 0.027, 0.55), (0.145, -0.016, 0.027, 0.5), (0.214, 0.058, 0.027, 0.8), (0.214, -0.016, 0.027, 0.4), (0.283, 0.058, 0.027, 0.35), (0.283, -0.016, 0.027, 0.65)] {
        g.clock(&f, x, y, q, v);
    }
    for i in 0..12 {
        g.toggle(&f, -0.285 + 0.052 * i as f32, -0.076, i % 4 == 1);
    }
    for i in 0..6 {
        g.tale(&f, -0.080 + 0.020 * i as f32, 0.092, [0, 1, 0, 3, 0, 2][i]);
    }
    let f = Face { at: middle.p(0.0, 0.0, 0.002), ..middle };
    g.vent(&f, [-0.385, 0.000], [-0.245, 0.080]);
    g.vent(&f, [0.245, 0.000], [0.385, 0.080]);
    for i in 0..9 {
        let x = -0.200 + 0.050 * i as f32;
        g.rocker(&f, x, 0.040, i % 3 == 0);
        g.tale(&f, x, 0.080, [1, 0, 0, 2, 0, 0, 1, 0, 3][i]);
        g.mark.add(&f.slab([x - 0.017, 0.004], [x + 0.017, 0.012], 0.0, 0.0012, 0.0004));
        g.toggle(&f, x, -0.045, i % 2 == 0);
        g.mark.add(&f.slab([x - 0.017, -0.080], [x + 0.017, -0.072], 0.0, 0.0012, 0.0004));
    }
    for x in [-0.350f32, -0.280, 0.280, 0.350] {
        g.dialknob(&f, x, -0.050, 0.016);
    }
    let f = Face { at: officer.p(0.0, 0.0, 0.002), ..officer };
    g.radio(&f, -0.195, 0.045, 0.200, 0.062);
    g.radio(&f, -0.195, -0.040, 0.200, 0.062);
    g.microphone(&f, -0.045, 0.010, f.p(-0.110, -0.095, 0.0));
    // a cupboard for papers with its button, and a bar to hang on by
    g.black.add(&f.border([0.015, -0.070], [0.305, 0.080], 0.004, 0.0, 0.0025));
    g.bright.add(&f.knob(0.160, 0.052, &[[0.0, 0.013], [0.008, 0.012], [0.011, 0.0]])).add(&handrail(f.p(0.050, -0.030, 0.0), f.p(0.270, -0.030, 0.0), f.out * 0.050, 0.010));
    crate::cockpit::fan(&mut g, c(0.790, 0.340, 1.645));
    // the console over the engine: two wireless sets side by side, their microphones, the papers
    let m = c(1.330, 0.0, 1.700);
    let top = Face::ahead(c(1.360, 0.0, 1.800), 0.95);
    g.black.add(&boxed(m + Vec3::Y * 0.030, [0.215, 0.045, 0.130], 0.012)).add(&top.slab([-0.215, -0.098], [0.215, 0.100], -0.060, 0.0, 0.010));
    g.radio(&top, -0.100, 0.045, 0.200, 0.064);
    g.radio(&top, 0.108, 0.045, 0.190, 0.064);
    for i in 0..8 {
        g.rocker(&top, -0.180 + 0.036 * i as f32, -0.045, i % 3 == 1);
    }
    g.clock(&top, 0.165, -0.045, 0.026, 0.4);
    g.microphone(&Face { at: top.p(-0.218, 0.0, -0.030), across: top.up, up: Vec3::Y, out: -top.across }, 0.020, -0.010, c(1.240, 0.225, 1.710));
    g.microphone(&Face { at: top.p(0.218, 0.0, -0.030), across: -top.up, up: Vec3::Y, out: top.across }, 0.020, -0.010, c(1.240, -0.225, 1.710));
    crate::cockpit::binders(&mut g, &Face::ahead(c(1.590, 0.0, 1.705), 0.0), 0.0, 0.0);
    g.put(b, "dash", "dash");
    b.rides("dash plates", plates, Finish::Brushed, 3.0, "dash");

    // over the screen: more switches, a lamp to read maps by
    let above = Face::ahead(c(1.010, 0.0, 2.490), -0.42);
    let mut g = Gear::default();
    g.black.add(&above.slab([-0.300, -0.050], [0.300, 0.050], -0.080, 0.0, 0.010));
    for i in 0..9 {
        g.rocker(&above, -0.200 + 0.050 * i as f32, 0.004, i % 4 == 0);
        g.tale(&above, -0.200 + 0.050 * i as f32, 0.037, [1, 0, 2, 0, 1, 0, 0, 3, 0][i]);
    }
    g.bright.add(&pipe(&[above.p(0.285, -0.02, 0.0), above.p(0.330, -0.05, 0.05), above.p(0.400, -0.10, 0.06), above.p(0.430, -0.16, 0.05)], 0.006)).add(&turned(above.p(0.430, -0.150, 0.050), Vec3::NEG_Y, &[[0.0, 0.0], [0.0, 0.012], [0.02, 0.016], [0.045, 0.028], [0.046, 0.025], [0.02, 0.0]], 24));
    g.put(b, "overhead", "roof");
    big_wheel(b, c(1.060, 0.790, 1.830), Vec3::new(0.0, 0.94, -0.34).normalize(), 0.245, c(0.900, 0.790, 1.180), c(0.990, 0.600, 0.950));
    b.rides("pedals", [0.930f32, 0.680].iter().fold(Mesh::default(), |g, y| g.with(&boxed(c(0.830, *y, 1.230), [0.045, 0.055, 0.007], 0.005)).with(&rod(c(0.82, *y, 1.23), c(0.76, *y, 1.13), 0.009))), Finish::Rubber, 3.0, "cab floor");
    b.rides("shift box", boxed(c(1.250, 0.330, 1.755), [0.050, 0.055, 0.100], 0.012).with(&rod(c(1.25, 0.33, 1.80), c(1.22, 0.33, 1.90), 0.007)).with(&crate::kit::blob(Vec3::new(0.020, 0.026, 0.020)).moved(c(1.22, 0.33, 1.91))), Finish::Black, 3.0, "engine hood");
    b.rides("shift gate", boxed(c(1.270, 0.330, 1.8105), [0.034, 0.0015, 0.070], 0.001), Finish::Brushed, 0.1, "engine hood");
    b.rides("sun visor ~", flap(c(0.985, 0.650, 2.440), [0.270, 0.080]), Finish::Leather, 1.0, "roof");
    let light = |x: f32, y: f32| c(x, y, crate::heavy::roof_at(&HULL, x - AXLE, y, 0.060));
    b.rides("ceiling lamps", [1.45f32, 2.65].iter().fold(Mesh::default(), |g, x| g.with(&lens(light(*x, 0.0), Vec3::NEG_Y, [0.055, 0.105, 0.020]))), Finish::Lit, 1.0, "roof");
    b.rides("ceiling lamp rims", [1.45f32, 2.65].iter().fold(Mesh::default(), |g, x| g.with(&boxed(light(*x, 0.0), [0.066, 0.006, 0.116], 0.005))), Finish::Chrome, 0.6, "roof");
    // the doors, lined
    let f = Face::left(c(1.140, 1.122, 0.0));
    let mut g = Gear::default();
    let soft = lining(&mut g, &f, [-0.215, 1.085], [0.245, 1.625]);
    g.black.add(&f.border([-0.222, 1.078], [0.252, 1.632], 0.012, -0.050, 0.004));
    let soft = [soft, soft_side(&f)].into_iter().fold(Mesh::default(), |a, m| a.with(&m));
    b.rides("door card ~", soft, Finish::Leather, 5.0, "front door ~");
    g.put(b, "door ~", "front door ~");
}

/// Fills in between a door's lining and its skin along the forward edge.
fn soft_side(f: &Face) -> Mesh {
    f.slab([-0.215, 1.085], [0.245, 1.625], -0.050, 0.003, 0.010)
}

fn joints(b: &mut Bench, second: bool) {
    for i in 1..=7 {
        b.weld(&format!("crossmember {i}"), "frame rail ~", 0.10, 0.045, 32.0);
    }
    for i in 1..=BEARERS.len() {
        b.weld(&format!("bearer {i}"), "frame rail ~", 0.12, 0.045, 36.0);
        b.weld("body floor", &format!("bearer {i}"), 0.05, 0.06, 12.0);
        if i != 4 {
            b.weld(&format!("bearer {i}"), "body side ~", 0.10, 0.03, 14.0);
        }
    }
    for i in 1..=LOCKERS.len() {
        b.weld(&format!("locker {i} ~"), "body side ~", 0.075, 0.06, 7.0);
    }
    for (x, y, reach, kn) in [
        ("locker top ~", "body side ~", 0.035, 9.0), ("locker top ~", "hose bed side ~", 0.06, 9.0), ("body side ~", "bed front", 0.06, 9.0), ("body side ~", "tail plate", 0.06, 9.0), ("hose bed side ~", "bed front", 0.06, 9.0), ("hose bed side ~", "tail plate", 0.06, 9.0), ("body floor", "bed front", 0.05, 9.0), ("body floor", "tail plate", 0.05, 9.0),
        ("rear wheel tub ~", "body side ~", 0.06, 8.0), ("rear wheel tub ~", "body floor", 0.12, 8.0), ("tail step", "tail plate", 0.12, 9.0),
        ("pump frame 1", "pump panel ~", 0.075, 9.0), ("pump frame 2", "pump panel ~", 0.075, 9.0), ("pump house top", "pump frame 1", 0.06, 9.0), ("pump house top", "pump frame 2", 0.06, 9.0), ("pump frame 1", "frame rail ~", 0.10, 30.0), ("pump frame 2", "frame rail ~", 0.10, 30.0),
        ("cab bearer 1", "frame rail ~", 0.14, 34.0), ("cab bearer 2", "frame rail ~", 0.12, 34.0), ("cab bearer 1", "cab floor", 0.15, 10.0), ("cab bearer 2", "crew floor ~", 0.07, 10.0),
        ("cab floor", "cab toe board", 0.09, 9.0), ("cab floor", "engine hood", 0.07, 9.0), ("cab floor", "wheel box ~", 0.20, 9.0), ("wheel box ~", "crew floor ~", 0.06, 9.0), ("wheel box ~", "engine hood", 0.05, 9.0), ("crew floor ~", "engine hood", 0.10, 9.0), ("wheel box ~", "cab shell", 0.09, 8.0), ("crew floor ~", "cab shell", 0.09, 8.0), ("cab floor", "cab shell", 0.12, 8.0), ("cab toe board", "cab shell", 0.14, 8.0),
        ("front post ~", "cab shell", 0.09, 9.0), ("front post ~", "roof", 0.09, 9.0), ("front post ~", "nose rail", 0.12, 12.0), ("front post ~", "header", 0.12, 12.0), ("front post ~", "lower rail", 0.12, 12.0), ("front post ~", "roof rail ~", 0.10, 12.0),
        ("nose rail", "cab shell", 0.09, 9.0), ("header", "roof", 0.09, 9.0), ("lower rail", "cab shell", 0.09, 9.0), ("lower rail", "cab bearer 1", 0.30, 14.0),
        ("middle hoop", "cab shell", 0.09, 9.0), ("middle hoop", "roof", 0.09, 8.0), ("middle hoop", "wheel box ~", 0.10, 12.0), ("middle hoop", "belt rail ~", 0.08, 10.0), ("middle hoop", "roof rail ~", 0.08, 10.0),
        ("crew hoop", "cab shell", 0.09, 9.0), ("crew hoop", "roof", 0.09, 8.0), ("crew hoop", "belt rail ~", 0.09, 10.0), ("crew hoop", "roof rail ~", 0.08, 10.0), ("rear hoop", "roof", 0.09, 8.0), ("rear hoop", "cab shell", 0.09, 9.0), ("rear hoop", "crew floor ~", 0.09, 12.0), ("rear hoop", "roof rail ~", 0.08, 10.0),
        ("belt rail ~", "cab shell", 0.09, 7.0), ("roof rail ~", "roof", 0.08, 7.0), ("roof", "cab shell", 0.035, 9.0), ("dash", "nose rail", 0.14, 6.0), ("bumper deck", "front bumper", 0.09, 8.0),
    ] {
        b.weld(x, y, reach, 0.06, kn);
    }
    if second {
        b.weld("windscreen", "roof", 0.035, 0.06, 1.8);
    } else {
        b.weld("windscreen ~", "roof", 0.035, 0.06, 1.8);
        b.weld("screen post", "nose rail", 0.08, 0.06, 9.0);
        b.weld("screen post", "header", 0.08, 0.06, 9.0);
    }
    b.weld("crew glass ~", "roof", 0.035, 0.06, 1.6);
    b.weld("front door glass ~", "front door ~", 0.035, 0.06, 1.6);
    for z in [1.09, 1.55, 2.30] {
        b.bolt("front door ~", "front post ~", c(0.810 + 0.06 * ease(1.7, 2.4, z), 1.150, z), 22.0);
    }
    b.bolt("front door ~", "middle hoop", c(1.550, 1.170, 1.550), 14.0);
    for (i, [la, lz]) in LOCKERS.into_iter().enumerate() {
        for h in [la[1] + 0.08, lz[1] - 0.08] {
            b.bolt(&format!("locker door {} ~", i + 1), "body side ~", c(la[0], WIDE, h), 8.0);
        }
        b.bolt(&format!("locker door {} ~", i + 1), "body side ~", c(lz[0], WIDE, 0.5 * (la[1] + lz[1])), 5.0);
    }
    for d in [-0.035, 0.035] {
        b.bolt("bumper bracket ~", "front bumper", c(0.052, 0.420, 0.750 + d), 45.0);
        b.bolt("bumper bracket ~", "frame rail ~", c(0.400, 0.420, 0.750 + d), 70.0);
    }
    GANG.hang(b, "frame rail ~");
    b.bolt("engine block", "frame rail ~", c(1.800, 0.170, 0.950), 220.0);
    b.bolt("gearbox", "crossmember 3", c(2.900, 0.120, 0.800), 170.0);
    b.bolt("radiator", "crossmember 2", c(1.200, 0.300, 0.830), 40.0);
    for x in [3.62, 4.08] {
        b.bolt("pump", "frame rail ~", c(x, 0.250, 0.900), 150.0);
    }
    for x in [4.80, 5.40, 6.60] {
        b.bolt("water tank", "body floor", c(x, 0.500, 1.030), 280.0);
    }
    b.bolt("fuel tank", "frame rail ~", c(4.90, 0.290, 0.620), 70.0);
    b.bolt("fuel tank", "frame rail ~", c(5.40, 0.290, 0.620), 70.0);
    b.bolt("air tanks", "crossmember 6", c(7.640, 0.170, 0.720), 20.0);
    b.bolt("air tanks", "crossmember 7", c(8.220, 0.170, 0.720), 20.0);
    b.bolt("batteries", "crew floor ~", c(3.050, 0.690, 0.950), 50.0);
    b.bolt_once("silencer", "pump frame 1", c(3.400, -0.700, 0.600), 18.0);
    b.bolt_once("silencer", "pump frame 2", c(4.180, -0.700, 0.570), 18.0);
    b.bolt_once("steering box", "frame rail left", c(1.00, 0.500, 0.820), 50.0);
    for n in ["driver", "officer"] {
        let y = if n == "driver" { 0.790 } else { -0.790 };
        b.bolt_once(&format!("{n} seat frame"), if y > 0.0 { "wheel box left" } else { "wheel box right" }, c(1.550, y, FLOOR + 0.180), 24.0);
        b.bolt_once(&format!("{n} seat frame"), "cab floor", c(1.330, y, FLOOR + 0.180), 24.0);
    }
    for x in [2.10, 2.42] {
        b.bolt("crew seat frame ~", "wheel box ~", c(x, 0.900, FLOOR + 0.180), 22.0);
    }
    b.bolt_once("steering column", "cab floor", c(0.900, 0.790, 1.180), 24.0);
    b.bolt_once("steering column", "dash", c(0.950, 0.790, 1.440), 18.0);
    b.bolt("hose reel", "pump house top", c(PUMP[0] + 0.640, 0.375, 2.100), 30.0);
    for x in [5.30, 7.20] {
        b.bolt_once("suction hose", "hose bed side left", c(x, 0.965, 1.640), 16.0);
        b.bolt_once("suction hose", "hose bed side left", c(x, 0.965, 1.860), 16.0);
    }
    for x in [4.90, 7.55] {
        b.bolt_once("ladder rack", "locker top right", c(x, -1.160, SHELF + 0.05), 26.0);
        b.bolt_once("ladder rack", "hose bed side right", c(x, -1.020, 2.000), 14.0);
    }
}

/// The whole engine; `k` = 0 on the road, 1 at a fire: lockers open, ladders down, a line laid.
/// `second` draws the front from the real parts.
pub(crate) fn assemble(k: f32, second: bool) -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    chassis(&mut b, second);
    inside(&mut b);
    cab(&mut b, second);
    pump(&mut b, k);
    body(&mut b, k);
    joints(&mut b, second);
    weigh(&mut b);
    b.done()
}

pub(crate) fn build(k: f32) -> (Vec<Piece>, Vec<Fix>) {
    assemble(k, false)
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    build(0.0)
}
