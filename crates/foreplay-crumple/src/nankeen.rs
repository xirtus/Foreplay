// SPDX-License-Identifier: MPL-2.0
//! Nankeen: a school bus of the 1990s with its engine out in front. Eleven rows of high-backed
//! benches for seventy-one children, a glazed door in two leaves that the driver folds with a
//! lever, a stop sign that swings out from the side and a yellow gate from the bumper.

use crate::heavy::{Gang, beacon, belt, big_wheel, button, diesel_six, fibre, frame, girdle, glaze, handrail, hoop, hot, lens, letters, line, mild, pew, pipe, poly, radiator, square, square_lamp, tread_plate, weigh};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, boxed, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease};
use crate::works::{Hull, bead, beam, blade, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "nankeen",
    trim: Trim { paint: [0.78, 0.32, 0.008], second: [0.80, 0.80, 0.78], metal: 0.0, seats: [0.030, 0.085, 0.060], carpet: [0.035, 0.035, 0.037] },
    weighs: 8100.0,
    drives: Drives { low: false, top_speed: 29.0, to_sixty: 45.0, grip: 0.70, front_drive: 0.0, redline_rpm: 2600.0, drag_area: 5.4, spring: 220_000.0 },
    make,
};

/// Axles, behind the face of the front bumper.
const AXLE: f32 = 1.020;
const REAR: f32 = 7.980;
const GANG: Gang = Gang {
    tyre: Tyre { r: 0.505, wide: 0.255, bead: 0.286, hub: 0.488, blocks: false },
    base: REAR - AXLE, track: 2.020, rear_track: 2.110, twin: 0.310, springs: [0.430, 0.500], long: [0.60, 0.74], kg: 1.40,
    rim: Finish::Black, hub: Finish::Black, holes: [5, 10], drive: 1.0,
};
const FLOOR: f32 = 1.030;
/// The middle of the first window, and how far on to the next.
const FIRST: f32 = 3.260;
const PITCH: f32 = 0.700;
const WINDOWS: usize = 11;

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

fn face(z: f32) -> f32 {
    glide(&[[0.60, 1.860], [1.50, 1.860], [1.62, 1.880], [2.42, 2.030], [2.54, 2.060], [2.80, 2.190], [2.96, 2.380], [3.10, 2.75]], z)
}

/// The box: straight sides, a round roof, both ends blunt.
fn body(p: Vec3) -> f32 {
    let q = r(p);
    let f = face(q.z) + 0.060 * (q.y / 1.2).powi(4) - q.x;
    let t = q.x - (glide(&[[0.60, 10.980], [2.40, 10.960], [2.75, 10.880], [3.00, 10.660], [3.12, 10.35]], q.z) - 0.040 * (q.y / 1.2).powi(4));
    let side = q.y - (1.219 - 0.030 * ease(1.62, 2.45, q.z));
    let walls = smooth_max(f.max(t), side, 0.16);
    smooth_max(walls, q.z - (3.095 - 0.235 * (q.y / 1.05).abs().powf(2.1)), 0.42).max(0.60 - q.z)
}

const HULL: Hull = Hull { skin: body, nose: 1.858 - AXLE, tail: 10.984 - AXLE, wide: 1.222, low: 0.660, high: 3.097 };

/// The nose that tips forward: a round lid between two swelling wings.
fn bonnet(p: Vec3) -> f32 {
    let q = r(p);
    let lid = {
        let top = glide(&[[0.24, 1.300], [0.40, 1.420], [0.70, 1.485], [1.20, 1.555], [1.90, 1.640]], q.x) - 0.075 * (q.y / 0.70).abs().powf(2.6);
        let half = glide(&[[0.24, 0.560], [0.60, 0.640], [1.20, 0.750], [1.90, 0.900]], q.x);
        smooth_max(smooth_max(q.z - top, q.y - half, 0.20), 0.225 + 0.060 * (q.y / 0.6).powi(4) + 0.10 * ease(1.05, 1.45, q.z) - q.x, 0.14)
    };
    let wing = {
        let top = glide(&[[0.22, 0.930], [0.42, 1.080], [0.70, 1.165], [1.10, 1.190], [1.50, 1.170], [1.90, 1.130]], q.x) - 0.050 * ease(0.80, 1.19, q.y);
        smooth_max(smooth_max(q.z - top, q.y - 1.175, 0.13), 0.235 + 0.150 * (q.y / 1.15).powi(6) - q.x, 0.15)
    };
    // the two run into one another
    let k = (0.5 + 0.5 * (wing - lid) / 0.16).clamp(0.0, 1.0);
    let both = wing + (lid - wing) * k - 0.16 * k * (1.0 - k);
    both.max(0.60 - q.z).max(q.x - 2.70)
}

const NOSE: Hull = Hull { skin: bonnet, nose: 0.222 - AXLE, tail: 2.700 - AXLE, wide: 1.178, low: 0.660, high: 1.645 };

fn on_side(x: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.side(x - AXLE, z);
    p + HULL.out(p) * out
}

/// Either side: `s` = 1 for the left.
fn side(s: f32, x: f32, z: f32, out: f32) -> Vec3 {
    let p = on_side(x, z, out);
    Vec3::new(p.x * s, p.y, p.z)
}

fn end(y: f32, z: f32, tail: bool, out: f32) -> (Vec3, Vec3) {
    let p = HULL.end(y.abs(), z, tail);
    let o = HULL.out(p);
    let p = p + o * out;
    (Vec3::new(p.x.copysign(y), p.y, p.z), Vec3::new(o.x.copysign(y), o.y, o.z))
}

fn on_nose(y: f32, z: f32, out: f32) -> Vec3 {
    let p = NOSE.end(y.abs(), z, false);
    let p = p + NOSE.out(p) * out;
    Vec3::new(p.x.copysign(y), p.y, p.z)
}

const GAP: f32 = 0.003;

fn window(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    let m = FIRST + PITCH * i as f32;
    square(q.x, q.z, [m - 0.312, 1.700], [m + 0.312, 2.400], 0.030)
}

fn drivers_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    square(q.x, q.z, [2.180, 1.600], [2.840, 2.390], 0.040)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 2.3 || q.z < 1.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.020, 1.690], [1.080, 1.690], [1.050, 2.430], [0.020, 2.430]], 0.055)
}

/// The way in, on the right.
const DOOR: [[f32; 2]; 2] = [[2.120, 0.720], [2.850, 2.440]];

fn doorway(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    square(q.x, q.z, DOOR[0], DOOR[1], 0.020)
}

fn way_out(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 10.0 { return 1.0; }
    square(q.y, q.z, [-0.310, 1.030], [0.310, 2.480], 0.040)
}

fn way_out_glass(p: Vec3, low: bool) -> f32 {
    let q = r(p);
    if q.x < 10.0 { return 1.0; }
    let (a, b) = if low { (1.180, 1.560) } else { (1.740, 2.380) };
    square(q.y, q.z, [-0.225, a], [0.225, b], 0.040)
}

fn back_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 10.0 { return 1.0; }
    square(q.y, q.z, [0.420, 1.720], [1.060, 2.330], 0.045)
}

fn arch(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    if q.y < 0.5 { return 1.0; }
    GANG.arch(q.x - AXLE, q.z, rear, 0.615, 0.560)
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.6 { return 1.0; }
    square(q.y, q.z, [-0.430, 0.985], [0.430, 1.330], 0.055)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let skin = HULL.half(0.024, |p| {
        let q = r(p);
        // seams run over the roof between the windows
        let k = ((q.x - FIRST) / PITCH).rem_euclid(1.0) - 0.5;
        0.0035 * (-(k * PITCH / 0.022).powi(2)).exp() * ease(2.46, 2.50, q.z) * ease(2.7, 2.8, q.x) * ease(10.7, 10.5, q.x)
    });
    // the brow over the screens is of one piece with the front
    let ahead = |p: Vec3| r(p).x - 2.070 - 0.480 * ease(2.400, 2.500, p.y);
    let behind = |p: Vec3| 10.860 - 0.420 * ease(2.400, 2.500, p.y) - r(p).x;
    let above = |p: Vec3| 2.480 - p.y;
    let mid = skin.drop(ahead).drop(behind);
    let (roof, wall) = mid.cut(above);
    b.stage = 7;
    let hem = |m: Mesh| m.hem(0.003, 0.016, |p| p.x.abs() > 1e-4);
    // two hatches let the heat out
    b.sheet("roof", hem(roof.clone()).both(), Finish::Second, 1.1, 0.0, &mild);
    b.rides("headlining", roof.offset(-0.066).both(), Finish::Lining, 60.0, "roof");
    for (i, x) in [4.6f32, 8.8].into_iter().enumerate() {
        let lid = Mesh::grid(24, 24, |s, t| { let y = 0.31 * (2.0 * t - 1.0); c(x + 0.62 * s, y, 3.128 - 0.235 * (y.abs() / 1.05).powf(2.1)) });
        b.rides(&format!("roof hatch {}", i + 1), lid.hem(0.010, 0.040, |_| true), Finish::Second, 11.0, "roof");
    }
    let front = skin.keep(ahead).drop(screen).drop(doorway);
    b.sheet("cowl", hem(front).both(), Finish::Paint, 1.6, 0.0, &mild);
    b.rides("brow lining", skin.keep(ahead).keep(|p| 2.450 - p.y).offset(-0.030).both(), Finish::Lining, 5.0, "cowl");
    glaze(b, &HULL, "windscreen ~", skin.keep(screen), "cowl", true, false);
    b.stage = 6;
    let open = |p: Vec3| (0..WINDOWS).map(|i| window(i, p)).fold(1.0, f32::min);
    let wall = wall.drop(open).drop(|p| arch(p, true));
    b.sheet("side panel left", hem(wall.drop(drivers_window)), Finish::Paint, 1.4, 0.0, &mild);
    b.sheet("side panel right", hem(wall.drop(doorway)).mirrored(), Finish::Paint, 1.4, 0.0, &mild);
    let whole = skin.cut(above).1;
    for i in 0..WINDOWS {
        sash(b, &whole.keep(|p| window(i, p)), &format!("side glass {} ~", i + 1), FIRST + PITCH * i as f32, 0.312, [1.700, 2.400], "side panel ~", true);
    }
    sash(b, &whole.keep(drivers_window), "front door glass left", 2.510, 0.330, [1.600, 2.390], "side panel left", false);
    b.stage = 7;
    let back = skin.keep(behind).drop(way_out).drop(back_glass);
    b.sheet("tail panel", hem(back).both(), Finish::Paint, 1.6, 0.0, &mild);
    glaze(b, &HULL, "rear window ~", skin.keep(back_glass), "tail panel", false, false);
    let leaf = skin.keep(|p| way_out(p) + GAP).drop(|p| way_out_glass(p, true)).drop(|p| way_out_glass(p, false));
    b.sheet("emergency door", hem(leaf).both(), Finish::Paint, 1.4, 0.0, &mild);
    for (n, low) in [("emergency door glass", false), ("emergency door lower glass", true)] {
        glaze(b, &HULL, n, skin.keep(|p| way_out_glass(p, low)).both(), "emergency door", false, false);
    }

    b.stage = 8;
    let shell = NOSE.half(0.018, |p| { let q = r(p); 0.014 * ease(0.050, 0.010, arch(p, false).abs()) - 0.010 * ease(0.020, 0.0, mouth(p).abs()) - 0.5 * (q.x * 0.0) })
        .keep(|p| r(p).x - 1.835).drop(|p| p.y - 0.665).drop(|p| arch(p, false)).drop(mouth)
        .drop(|p| { let q = r(p); if q.x > 0.6 { 1.0 } else { square(q.y, q.z, [0.588, 0.812], [0.792, 0.948], 0.018) } });
    b.sheet("hood", shell.hem(0.004, 0.022, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 5.0, 0.0, &fibre());
}

/// A window in two halves, the upper one dropping behind the lower, in a frame of dull metal.
#[allow(clippy::too_many_arguments)]
fn sash(b: &mut Bench, pane: &Mesh, name: &str, m: f32, half: f32, z: [f32; 2], on: &str, both: bool) {
    let h = 0.5 * (z[0] + z[1]);
    b.sheet(name, pane.clone().offset(-0.012), Finish::Pane, 4.0, 0.0, &crate::kit::toughened());
    let l = |a: f32, za: f32, e: f32, ze: f32, o: f32| (0..=12).map(|i| { let t = i as f32 / 12.0; on_side(a + (e - a) * t, za + (ze - za) * t, o) }).collect::<Vec<_>>();
    let (a, e) = (m - half + 0.012, m + half - 0.012);
    let mut f = Mesh::default();
    for k in [l(a, z[0] + 0.012, e, z[0] + 0.012, -0.006), l(a, h, e, h, -0.004), l(a, z[1] - 0.012, e, z[1] - 0.012, -0.006), l(a, z[0], a, z[1], -0.006), l(e, z[0], e, z[1], -0.006)] {
        f.add(&bead(&k, 0.010, 0.012, false));
    }
    // two catches to squeeze
    for x in [m - 0.17, m + 0.17] {
        f.add(&boxed(on_side(x, h + 0.02, -0.030), [0.012, 0.010, 0.030], 0.004));
    }
    let _ = both;
    b.rides(&format!("{} frame{}", name.trim_end_matches([' ', '~']), if name.ends_with('~') { " ~" } else { "" }), f, Finish::Alloy, 2.2, on);
}

/// The two leaves of the door, folding out about the front jamb; `k` from shut to open.
fn entry(b: &mut Bench, k: f32) {
    let mild = mild();
    b.stage = 8;
    let [a, z] = DOOR;
    let wide = 0.5 * (z[0] - a[0]) - 0.004;
    let turn = k * 1.42;
    let y = 1.196;
    let place = |leaf: usize, s: f32, h: f32, d: f32| {
        // along the leaf, up, and out of its face
        let (n, m) = turn.sin_cos();
        let (x, o) = if leaf == 0 { (s * m - d * n, s * n + d * m) } else { (wide * m + s * m + d * n, wide * n - s * n + d * m) };
        c(a[0] + 0.004 + x, -(y + o - 0.022 * ease(1.62, 2.45, h)), h)
    };
    for leaf in 0..2 {
        let n = if leaf == 0 { "entry door front leaf" } else { "entry door rear leaf" };
        let flat = |d: f32| Mesh::grid(20, 90, |s, t| Vec3::new(s * wide, a[1] + 0.006 + (z[1] - a[1] - 0.012) * t, d));
        let hole = |p: Vec3| square(p.x, p.y, [0.052, 0.850], [wide - 0.052, 1.490], 0.035).min(square(p.x, p.y, [0.052, 1.610], [wide - 0.052, 2.360], 0.035));
        let to = |m: Mesh| m.map(|p| place(leaf, p.x, p.y, p.z)).flipped();
        let panel = to(flat(0.0).drop(hole)).hem(0.004, 0.030, |_| true);
        // the hem must turn inward, whichever way the sheet was drawn
        b.sheet(n, panel, Finish::Paint, 1.4, 0.0, &mild);
        b.rides(&format!("{n} glass"), to(flat(-0.010).keep(hole)), Finish::Pane, 6.0, n);
        let edge = if leaf == 0 { wide } else { 0.0 };
        b.rides(&format!("{n} seal"), rod(place(leaf, edge, a[1] + 0.02, 0.002), place(leaf, edge, z[1] - 0.02, 0.002), 0.011), Finish::Rubber, 1.0, n);
    }
    // the arm from the driver's lever
    let foot = c(2.10, -0.30, 1.76);
    b.rides("door control rod", rod(foot, place(0, wide, 1.76, -0.03), 0.010), Finish::Steel, 2.0, "cowl");
    let grip = c(2.36, 0.080, 1.700);
    b.rides("door lever", pipe(&[foot, foot.lerp(grip, 0.4) + Vec3::Y * 0.02, grip], 0.011).with(&rod(grip, grip + Vec3::new(0.0, 0.0, -0.11), 0.016)), Finish::Steel, 2.0, "dash");
}

/// The stop sign on the left, flat to the side or square out from it; the gate on the bumper.
fn signs(b: &mut Bench, k: f32) {
    b.stage = 9;
    let post = side(1.0, 3.010, 1.360, 0.022);
    let q = Quat::from_rotation_y(-0.5 * PI * k);
    // drawn lying along the side, its hinge ahead
    let put = |m: Mesh| m.turned(q).moved(post);
    let mid = Vec3::new(0.030, 0.0, -0.290);
    let ngon = |r: f32, d: f32| Mesh::grid(8, 8 * 8, |s, t| { let a = t * TAU; let w = TAU / 8.0; let e = (PI / 8.0).cos() / (((a.rem_euclid(w)) - w * 0.5).cos()); mid + Vec3::new(d, r * s * e * (a + w * 0.5).sin() * 1.0, r * s * e * (a + w * 0.5).cos()) });
    let rr = 0.228 / (PI / 8.0).cos();
    let plate = |r: f32, d: f32| { let m = ngon(r, d); m.clone().with(&ngon(r, -d).flipped()) };
    b.rides("stop sign edge", put(plate(rr, 0.004)), Finish::White, 2.6, "side panel left");
    b.rides("stop sign", put(plate(rr * 0.935, 0.0048)), Finish::Red, 0.4, "side panel left");
    let word = |s: f32| letters("STOP", 0.118, 0.022, |x, z| (mid + Vec3::new(s * 0.0056, z - 0.059, -s * x), Vec3::X * s));
    b.rides("stop sign letters", put(word(1.0).with(&word(-1.0))), Finish::White, 0.1, "side panel left");
    let mut lamps = Mesh::default();
    for h in [-0.165f32, 0.165] {
        for s in [-1.0f32, 1.0] {
            lamps.add(&button(mid + Vec3::new(s * 0.004, h, 0.0), Vec3::X * s, 0.038, 0.024).0);
        }
    }
    b.rides("stop sign lamps", put(lamps), Finish::RedLens, 0.6, "side panel left");
    b.rides("stop sign arm", put(boxed(Vec3::new(0.012, 0.0, -0.030), [0.010, 0.155, 0.030], 0.004).with(&rod(Vec3::new(0.012, -0.17, 0.0), Vec3::new(0.012, 0.17, 0.0), 0.014))).with(&boxed(side(1.0, 2.990, 1.360, 0.018), [0.020, 0.060, 0.070], 0.006)), Finish::Black, 7.0, "side panel left");

    let hinge = c(-0.012, -1.020, 0.610);
    let turn = Quat::from_rotation_y(-0.5 * PI * k);
    let rail = |h: f32| rod(Vec3::new(0.0, h, 0.0), Vec3::new(1.90, h, 0.0), 0.012);
    let gate = rail(-0.045).with(&rail(0.045)).with(&rod(Vec3::new(1.90, -0.057, 0.0), Vec3::new(1.90, 0.057, 0.0), 0.012)).with(&rod(Vec3::new(0.95, -0.05, 0.0), Vec3::new(0.95, 0.05, 0.0), 0.008));
    b.rides("crossing gate", gate.moved(Vec3::Z * 0.022).turned(turn).moved(hinge), Finish::Paint, 3.5, "front bumper");
    b.rides("crossing gate motor", boxed(hinge - Vec3::X * 0.02, [0.035, 0.075, 0.020], 0.006), Finish::Black, 3.0, "front bumper");
}

fn trim(b: &mut Bench) {
    b.stage = 9;
    // black rails along the sides, pressed with ribs
    let rib = |half: f32| {
        let n = 3;
        let mut v = vec![[-half, 0.000f32], [-half + 0.004, 0.012]];
        for i in 0..n {
            let a = -half + 0.010 + (2.0 * half - 0.020) * i as f32 / n as f32;
            let w = (2.0 * half - 0.020) / n as f32;
            v.extend([[a + 0.2 * w, 0.019], [a + 0.8 * w, 0.019], [a + w, 0.011]]);
        }
        v.extend([[half - 0.004, 0.012], [half, 0.000]]);
        v.iter().map(|p| Vec2::new(p[1], p[0])).collect::<Vec<_>>()
    };
    let run = |a: f32, z: f32, h: f32| { let n = ((z - a) / 0.05) as usize; (0..=n).map(|i| on_side(a + (z - a) * i as f32 / n as f32, h, 0.0)).collect::<Vec<_>>() };
    let strip = |a: f32, z: f32, h: f32, half: f32| Mesh::sweep(&run(a, z, h), &rib(half), true, false, |_| Vec3::Y, |_| 1.0);
    let ends = [2.900, 10.840];
    let gap = |h: f32| { let w = (((h - GANG.tyre.hub).max(0.0) / 0.56).powf(2.5)).min(1.0); 0.655 * (1.0 - w).powf(0.4) };
    for (n, h, half) in [("window rail ~", 1.640f32, 0.024f32), ("seat rail ~", 1.300, 0.050), ("floor rail ~", 1.010, 0.034), ("skirt rail ~", 0.735, 0.034)] {
        let m = if h < 1.05 { let g = gap(h) + 0.02; strip(ends[0], REAR - g, h, half).with(&strip(REAR + g, ends[1], h, half)) } else { strip(ends[0], ends[1], h, half) };
        b.rides(n, m, Finish::Black, 9.0, "side panel ~");
    }
    // whose bus it is
    let name = |s: f32| letters("SELVEDGE COUNTY SCHOOLS", 0.140, 0.022, |x, z| { let p = side(s, 6.80 + s * x, 1.440 + z, 0.004); (p, Vec3::X * s) });
    b.rides("district name left", name(1.0), Finish::Black, 0.2, "side panel left");
    b.rides("district name right", name(-1.0), Finish::Black, 0.2, "side panel right");
    let no = |s: f32| letters("42", 0.150, 0.026, |x, z| (side(s, 2.99 + s * x + 6.9, 1.085 + z, 0.004), Vec3::X * s));
    b.rides("fleet number left", no(1.0), Finish::Black, 0.1, "side panel left");
    b.rides("fleet number right", no(-1.0), Finish::Black, 0.1, "side panel right");

    // the brow and its twin behind: a plate that says what it is, between black ends with lamps
    for (tail, on, tag) in [(false, "cowl", "front"), (true, "tail panel", "rear")] {
        let z0 = 2.720;
        let flip = if tail { -1.0 } else { 1.0 };
        let card = |half: f32, tall: f32, m: f32, o: f32| Mesh::grid(8, 60, |s, t| end((m + half * (2.0 * t - 1.0)).max(-1.2), z0 + tall * (2.0 * s - 1.0) * (1.0 - 0.0 * m), tail, o).0);
        let turned_out = |m: Mesh| if tail { m.flipped() } else { m };
        b.rides(&format!("{tag} sign"), turned_out(card(0.480, 0.082, 0.0, 0.004)).both(), Finish::Paint, 1.0, on);
        b.rides(&format!("{tag} sign letters"), letters("SCHOOL BUS", 0.125, 0.022, |x, z| { let (p, o) = end(flip * x, z0 - 0.0625 + z, tail, 0.008); (p, o) }), Finish::Black, 0.1, on);
        b.rides(&format!("{tag} lamp plate ~"), turned_out(card(0.195, 0.100, 0.715, 0.004)), Finish::Black, 0.8, on);
        for (y, f, n) in [(0.620f32, Finish::AmberLens, "amber"), (0.815, Finish::RedLens, "red")] {
            let (p, o) = end(y, z0 - 0.01, tail, 0.006);
            let d = (o + Vec3::Z * flip * 1.5).normalize();
            let (l, _) = button(p + d * 0.018, d, 0.080, 0.030);
            b.rides(&format!("{tag} {n} warning lamp ~"), l, f, 0.5, on);
            b.rides(&format!("{tag} {n} lamp hood ~"), turned(p - d * 0.01, d, &[[0.0, 0.088], [0.045, 0.090], [0.046, 0.086], [0.0, 0.084]], 48).drop(|q| 0.10 - (q.y - p.y) / 0.088 - 1.0 + if (q - p).dot(d) > 0.03 { 0.9 } else { 0.0 }), Finish::Black, 0.3, on);
        }
        let mut mark = Mesh::default();
        for y in [-1.0f32, -0.16, 0.0, 0.16, 1.0] {
            let (p, o) = end(y * if y.abs() > 0.5 { 0.86 } else { 1.0 }, if y.abs() > 0.5 { 2.850 } else { 2.905 }, tail, 0.0);
            mark.add(&lens(p, o, [0.040, 0.016, 0.022]));
        }
        b.rides(&format!("{tag} marker lamps"), mark, if tail { Finish::Red } else { Finish::Amber }, 0.5, on);
    }
    beacon(b, "roof strobe", c(9.95, 0.0, 3.085), 0.065, 0.120, Finish::LampGlass, "roof");

    // at the tail: brake lamps in twos, plate, handle of the way out
    let (mut red, mut amber, mut rims) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q, k) in [(0.880f32, 1.390f32, 0.090f32, 0), (0.660, 1.390, 0.050, 0), (1.070, 1.390, 0.050, 1), (0.880, 1.130, 0.050, 0)] {
        let (p, o) = end(y, z, true, 0.0);
        let (l, w) = button(p, o, q, 0.030);
        if k == 0 { red.add(&l); } else { amber.add(&l); }
        rims.add(&w);
    }
    b.rides("tail lamp ~", red, Finish::Red, 0.8, "tail panel");
    b.rides("tail turn signal ~", amber, Finish::Amber, 0.3, "tail panel");
    b.rides("tail lamp rims ~", rims, Finish::Black, 0.4, "tail panel");
    b.rides("emergency door letters", letters("EMERGENCY DOOR", 0.050, 0.009, |x, z| end(-x, 2.540 + z, true, 0.004)), Finish::Black, 0.1, "tail panel");
    let (p, _) = end(0.24, 1.640, true, 0.0);
    b.rides("emergency door handle", handrail(p, p + Vec3::new(0.0, -0.14, 0.0), -Vec3::Z * 0.045, 0.010), Finish::Chrome, 0.6, "emergency door");
    let hinge = |z: f32| rod(end(-0.319, z - 0.05, true, 0.010).0, end(-0.319, z + 0.05, true, 0.010).0, 0.012);
    b.rides("emergency door hinges", hinge(1.20).with(&hinge(1.75)).with(&hinge(2.30)), Finish::Black, 1.4, "tail panel");
    let (p, _) = end(0.60, 0.930, true, 0.004);
    b.rides("rear plate", boxed(p, [0.155, 0.078, 0.002], 0.001), Finish::White, 0.3, "tail panel");
    b.rides("rear plate letters", letters("SC 4207", 0.070, 0.011, |x, z| (Vec3::new(p.x - x, p.y - 0.035 + z, p.z - 0.004), -Vec3::Z)), Finish::Black, 0.0, "tail panel");

    // the nose: slats in the mouth, square lamps low in the wings
    let mut slats = Mesh::default();
    for i in 0..8 {
        let z = 1.005 + 0.0435 * i as f32;
        slats.add(&bead(&(0..=40).map(|k| { let y = 0.445 * (k as f32 / 20.0 - 1.0); on_nose(y, z, -0.016) }).collect::<Vec<_>>(), 0.012, 0.0125, false));
    }
    b.rides("grille", slats, Finish::Paint, 2.5, "hood");
    b.rides("grille screen", Mesh::grid(12, 40, |s, t| on_nose(0.45 * (2.0 * t - 1.0), 0.97 + 0.38 * s, -0.050)), Finish::Black, 1.5, "hood");
    let m = on_nose(0.690, 0.880, 0.0);
    square_lamp(b, "headlamp", m + Vec3::Z * 0.008, Vec3::Z, [0.100, 0.066], "hood");
    let m = on_nose(0.905, 0.880, 0.0);
    b.rides("turn signal ~", lens(m, (NOSE.out(m) + Vec3::Z).normalize(), [0.092, 0.070, 0.024]), Finish::Amber, 0.4, "hood");
    let mut wing = Mesh::default();
    let p = NOSE.side(0.55 - AXLE, 1.02);
    wing.add(&lens(p, Vec3::X, [0.045, 0.030, 0.022]));
    b.rides("wing marker ~", wing, Finish::Amber, 0.1, "hood");
    let k = NOSE.side(1.70 - AXLE, 1.34);
    b.rides("hood latch ~", boxed(k, [0.018, 0.045, 0.030], 0.010).with(&boxed(k + Vec3::new(0.012, 0.0, 0.045), [0.012, 0.012, 0.040], 0.006)), Finish::Rubber, 0.6, "hood");

    // round mirrors on three legs, so that the driver sees who stands at the bumper
    let foot = |x: f32, y: f32| { let p = Vec3::new(y, 0.0, AXLE - x); let mut h = 1.70; while bonnet(Vec3::new(p.x, h, p.z)) > 0.0 && h > 0.6 { h -= 0.004; } Vec3::new(p.x, h, p.z) };
    let top = c(0.420, 1.040, 1.720);
    let mut legs = Mesh::default();
    for (x, y) in [(0.42f32, 1.03f32), (0.78, 1.02), (0.58, 0.66)] {
        legs.add(&rod(foot(x, y), top, 0.009)).add(&turned(foot(x, y), Vec3::Y, &[[-0.004, 0.026], [0.006, 0.024], [0.008, 0.0]], 20));
    }
    let look = Vec3::new(-0.30, 0.02, -1.0).normalize();
    let bowl = |m: Vec3, r: f32| turned(m, -look, &[[0.0, r], [0.012, r * 1.02], [0.040, r * 0.85], [0.062, r * 0.4], [0.066, 0.0]], 44);
    let (m1, m2) = (top + Vec3::new(0.125, 0.09, 0.03), top + Vec3::new(-0.125, 0.09, 0.03));
    legs.add(&rod(top, m1, 0.009)).add(&rod(top, m2, 0.009)).add(&bowl(m1, 0.110)).add(&bowl(m2, 0.110));
    b.rides("crossview mirror ~", legs, Finish::Black, 3.5, "hood");
    let dome = |m: Vec3, r: f32| turned(m, look, &(0..=10).map(|i| { let t = i as f32 / 10.0; [0.002 + 0.042 * (1.0 - (1.0 - t).powi(2)), r * 0.97 * (1.0 - t * t).max(0.0).sqrt()] }).collect::<Vec<_>>(), 44);
    b.rides("crossview mirror glass ~", dome(m1, 0.110).with(&dome(m2, 0.110)), Finish::Mirror, 0.8, "hood");
    // the long ones beside the screen
    let (p, q) = (end(1.135, 2.50, false, 0.0).0, end(1.140, 1.74, false, 0.0).0);
    let m = c(1.640, 1.400, 2.130);
    b.rides("mirror ~", pipe(&[p, p + Vec3::new(0.14, 0.01, 0.12), Vec3::new(m.x, p.y - 0.02, m.z), m, Vec3::new(m.x, q.y + 0.04, m.z), q + Vec3::new(0.14, 0.0, 0.10), q], 0.011).with(&boxed(m + Vec3::Y * 0.115, [0.088, 0.150, 0.030], 0.012)).with(&boxed(m - Vec3::Y * 0.160, [0.088, 0.100, 0.030], 0.012)), Finish::Black, 5.0, "cowl");
    b.rides("mirror glass ~", boxed(m + Vec3::new(0.0, 0.115, -0.0305), [0.078, 0.138, 0.001], 0.0008).with(&boxed(m + Vec3::new(0.0, -0.160, -0.0305), [0.078, 0.090, 0.001], 0.0008)), Finish::Mirror, 0.8, "cowl");
    let wipe = |y0: f32, y1: f32| {
        let (p, o) = end(y0, 1.672, false, 0.0);
        let blade: Vec<Vec3> = (0..=16).map(|i| { let t = i as f32 / 16.0; end(y1 - 0.04 + 0.08 * t, 1.735 + 0.50 * t, false, 0.016).0 }).collect();
        turned(p, o, &[[-0.01, 0.020], [0.022, 0.018], [0.028, 0.0]], 24).with(&pipe(&[p + o * 0.018, p.lerp(blade[8], 0.5) + o * 0.034, blade[8] + o * 0.008], 0.0050)).with(&Mesh::tube(&blade, 0.0065, 8))
    };
    b.rides("wipers", wipe(0.72, 0.42).with(&wipe(-0.35, -0.65)), Finish::Black, 2.0, "cowl");

    let bar = metal(3.2e8, 4.8e8, 0.35);
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    let shape = |z: f32, h: f32| [[-0.060, z - h], [-0.012, z - h], [0.0, z - h + 0.012], [0.0, z + h - 0.012], [-0.012, z + h], [-0.060, z + h]];
    b.sheet("front bumper", blade(&plan(&[[0.004, 0.0], [0.004, 0.40], [0.012, 0.80], [0.050, 1.05], [0.120, 1.190]]), &shape(0.630, 0.125), 1.0).both().hem(0.004, 0.010, |_| true), Finish::Black, 6.0, 0.0, &bar);
    b.sheet("rear bumper", blade(&plan(&[[11.085, 0.0], [11.080, 0.70], [11.060, 1.05], [10.980, 1.200], [10.700, 1.228]]), &shape(0.730, 0.115), -1.0).flipped().both().hem(0.004, 0.010, |_| true), Finish::Black, 5.0, 0.0, &bar);
    for (n, x) in [("front tow eye ~", 0.02f32), ("rear tow eye ~", 11.09)] {
        b.rides(n, pipe(&[c(x, 0.36, 0.60), c(if x < 1.0 { x - 0.06 } else { x + 0.06 }, 0.39, 0.60), c(x, 0.42, 0.60)], 0.014), Finish::Black, 1.5, if x < 1.0 { "front bumper" } else { "rear bumper" });
    }
}

fn shell(b: &mut Bench) {
    let (mild, hot, frame) = (mild(), hot(), frame());
    b.stage = 0;
    let rail = line(c, &[[0.300, 0.420, 0.700], [0.90, 0.420, 0.700], [1.55, 0.425, 0.735], [2.60, 0.430, 0.800], [4.60, 0.430, 0.800], [7.10, 0.430, 0.800], [7.98, 0.430, 0.835], [8.90, 0.430, 0.800], [10.84, 0.430, 0.780]]);
    b.sheet("frame rail ~", beam(&rail, 0.040, 0.110), Finish::Under, 7.0, 0.0, &frame);
    for (i, x) in [0.420f32, 1.900, 3.300, 4.900, 6.500, 7.300, 8.700, 10.700].into_iter().enumerate() {
        b.sheet(&format!("crossmember {}", i + 1), beam(&[c(x, -0.42, 0.785 - if i == 0 { 0.10 } else { 0.0 }), c(x, 0.0, 0.785 - if i == 0 { 0.10 } else { 0.0 }), c(x, 0.42, 0.785 - if i == 0 { 0.10 } else { 0.0 })], 0.036, 0.070), Finish::Under, 4.5, 0.0, &frame);
    }
    b.stage = 3;
    for (i, x) in OUTRIGGERS.into_iter().enumerate() {
        b.sheet(&format!("floor beam {}", i + 1), beam(&[c(x, -1.165, 0.968), c(x, 0.0, 0.968), c(x, 1.165, 0.968)], 0.024, 0.038), Finish::Under, 3.0, 0.0, &hot);
    }
    b.sheet("floor", Mesh::grid(230, 64, |s, t| {
        let x = 1.900 + 9.030 * s;
        c(x, 1.172 * (2.0 * t - 1.0), FLOOR)
    }).drop(|p| { let q = r(p); if p.x < 0.0 { square(q.x, -p.x, [2.080, 0.560], [2.860, 1.30], 0.02) } else { 1.0 } }), Finish::Under, 2.4, 0.0, &mild);
    // the well of the steps
    let step = |z: f32, a: f32, e: f32| (z, a, e);
    let mut well = Mesh::default();
    let k = [step(0.735, 1.185, 0.980), step(0.905, 0.980, 0.770), step(FLOOR, 0.770, 0.560)];
    for (i, (z, a, e)) in k.into_iter().enumerate() {
        if i < 2 {
            well.add(&Mesh::grid(16, 34, |s, t| c(2.090 + 0.760 * t, -(a + (e - a) * s), z)));
        }
        let up = if i < 2 { k[i + 1].0 } else { FLOOR };
        if i < 2 { well.add(&Mesh::grid(10, 34, |s, t| c(2.090 + 0.760 * t, -e, z + (up - z) * s))); }
    }
    for x in [2.090f32, 2.850] {
        well.add(&Mesh::grid(20, 14, |s, t| { let y = 1.185 - 0.615 * s; let low = if y > 0.98 { 0.735 } else if y > 0.77 { 0.905 } else { FLOOR - 0.01 }; c(x, -y, low + (FLOOR - low) * t) }));
    }
    b.sheet("step well", well, Finish::Under, 2.0, 0.0, &mild);
    b.rides("step treads", tread_plate(0.72, 0.185, |a, w| c(2.110 + a, -1.175 + w, 0.739)).with(&tread_plate(0.72, 0.185, |a, w| c(2.110 + a, -0.970 + w, 0.909))), Finish::Rubber, 6.0, "step well");
    b.sheet("rear wheel tub ~", Mesh::grid(60, 28, |s, t| {
        let (k, h) = ((s * PI).cos(), (s * PI).sin().max(0.0));
        let u = REAR - 0.650 * k.signum() * k.abs().powf(0.6);
        let z = 0.620 + 0.500 * h.powf(0.4);
        if t < 0.6 { c(u, 1.196 + (0.600 - 1.196) * t / 0.6, z) } else { c(u, 0.600, z - (z - 0.62) * (t - 0.6) / 0.4 * 0.8) }
    }), Finish::Under, 1.8, 0.0, &mild);
    for i in 0..=WINDOWS {
        b.sheet(&format!("hoop {}", i + 1), hoop(&HULL, FIRST + PITCH * (i as f32 - 0.5) - AXLE, if i == 7 { 1.060 } else { 0.700 }, 0.040, [0.026, 0.020]), Finish::Lining, 2.2, 0.0, &hot);
    }
    b.sheet("front hoop", hoop(&HULL, 2.030 + 0.045 - AXLE, 0.700, 0.042, [0.022, 0.018]).drop(|p| 2.44 - p.y - 10.0 * ease(0.0, 0.1, 1.0 - p.x.abs())), Finish::Lining, 2.2, 0.0, &hot);
    let along = |z: f32, a: f32, e: f32, deep: f32| (0..=60).map(|i| on_side(a + (e - a) * i as f32 / 60.0, z, -deep)).collect::<Vec<_>>();
    b.sheet("waist rail ~", beam(&along(1.655, 2.90, 10.80, 0.036), 0.013, 0.022), Finish::Lining, 1.8, 0.0, &hot);
    b.sheet("roof rail ~", beam(&along(2.440, 2.10, 10.80, 0.036), 0.013, 0.022), Finish::Lining, 1.8, 0.0, &hot);
    b.sheet("sill ~", beam(&along(0.720, 8.70, 10.80, 0.036), 0.013, 0.024), Finish::Under, 2.0, 0.0, &hot);
    b.sheet("front sill ~", beam(&along(0.720, 2.92, 7.25, 0.036), 0.013, 0.024), Finish::Under, 2.0, 0.0, &hot);
    b.sheet("cowl rail", belt(&girdle(&HULL, 2.040 - AXLE, 1.640, 0.040, false), [0.018, 0.026]), Finish::Lining, 2.0, 0.0, &hot);
    b.sheet("header", belt(&girdle(&HULL, 2.110 - AXLE, 2.475, 0.040, false), [0.018, 0.024]), Finish::Lining, 2.0, 0.0, &hot);
    b.sheet("tail rail", belt(&girdle(&HULL, 10.780 - AXLE, 0.985, 0.040, true), [0.018, 0.030]), Finish::Under, 2.0, 0.0, &hot);
    let post = |y: f32, z: [f32; 2], tail: bool| Mesh::sweep(&(0..=20).map(|i| end(y, z[0] + (z[1] - z[0]) * i as f32 / 20.0, tail, -0.032).0).collect::<Vec<_>>(), &[[-0.018, -0.015], [0.018, -0.015], [0.018, 0.015], [-0.018, 0.015]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0);
    b.sheet("screen post", post(0.0, [1.62, 2.50], false), Finish::Lining, 2.0, 0.0, &hot);
    b.sheet("tail post ~", post(0.360, [0.95, 2.62], true), Finish::Lining, 2.0, 0.0, &hot);
    b.sheet("firewall", Mesh::grid(34, 80, |s, t| { let y = 1.10 * (2.0 * t - 1.0); c(1.905 + 0.0 * s, y, 0.90 + 0.70 * s) }), Finish::Under, 1.8, 0.0, &mild);
    b.stage = 2;
    b.sheet("front bumper bracket ~", beam(&[c(0.066, 0.420, 0.650), c(0.20, 0.420, 0.660), c(0.46, 0.420, 0.690)], 0.010, 0.060), Finish::Under, 8.0, 0.0, &hot);
    b.sheet("rear bumper bracket ~", beam(&[c(11.024, 0.420, 0.740), c(10.92, 0.425, 0.750), c(10.68, 0.430, 0.775)], 0.010, 0.060), Finish::Under, 7.0, 0.0, &hot);
}

const OUTRIGGERS: [f32; 10] = [1.960, 2.980, 3.960, 4.960, 5.960, 6.960, 8.900, 9.550, 10.200, 10.800];

fn works(b: &mut Bench) {
    GANG.put(b);
    diesel_six(b, c(1.180, 0.0, 0.850), false, 0.88, 640.0, true);
    radiator(b, c(0.440, 0.0, 1.060), [0.360, 0.260], 46.0);
    b.stage = 2;
    b.lump("gearbox", turned(c(1.735, 0.0, 0.850), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.205], [0.05, 0.195], [0.22, 0.165], [0.42, 0.150], [0.50, 0.120], [0.62, 0.080], [0.68, 0.055], [0.69, 0.0]], 40).with(&boxed(c(2.02, 0.0, 0.695), [0.16, 0.055, 0.20], 0.02)), Finish::Alloy, 170.0, "engine");
    b.inner("prop shaft", rod(c(2.43, 0.0, 0.845), c(5.00, 0.0, 0.730), 0.048).with(&rod(c(5.08, 0.0, 0.726), c(REAR - 0.40, 0.0, GANG.tyre.hub), 0.048)).with(&turned(c(5.00, 0.0, 0.730), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.085], [0.05, 0.085], [0.05, 0.0]], 30)), Finish::Black, 62.0, "rear axle");
    b.lump("fuel tank", boxed(c(5.950, -0.790, 0.700), [0.270, 0.190, 0.760], 0.05), Finish::Black, 215.0, "fuel tank");
    b.lump("batteries", boxed(c(3.600, 0.800, 0.760), [0.240, 0.140, 0.300], 0.012), Finish::Black, 95.0, "batteries");
    let mut tanks = Mesh::default();
    for y in [0.18f32, -0.18] {
        tanks.add(&Mesh::sweep(&(0..=24).map(|i| c(3.62 + 0.86 * i as f32 / 24.0, y, 0.640)).collect::<Vec<_>>(), &ellipse(0.120, 0.120, 28), true, false, |_| Vec3::Y, crate::kit::bullet));
    }
    b.lump("air tanks", tanks, Finish::Black, 44.0, "air tanks");
    b.lump("silencer", Mesh::sweep(&(0..=24).map(|i| c(4.90 + 1.20 * i as f32 / 24.0, 0.720, 0.700)).collect::<Vec<_>>(), &ellipse(0.120, 0.120, 28), true, false, |_| Vec3::Y, crate::kit::bullet).with(&pipe(&[c(1.60, 0.26, 1.05), c(1.88, 0.30, 0.66), c(3.10, 0.30, 0.60), c(4.40, 0.60, 0.66), c(4.95, 0.72, 0.70)], 0.045)).with(&pipe(&[c(6.05, 0.72, 0.70), c(6.90, 0.70, 0.66), c(7.60, 0.30, 0.98), c(8.40, 0.30, 0.94), c(9.10, 0.60, 0.62), c(11.05, 0.66, 0.56)], 0.045)), Finish::Steel, 48.0, "silencer");
    b.lump("steering box", boxed(c(0.780, 0.520, 0.760), [0.060, 0.100, 0.095], 0.03).with(&rod(c(0.78, 0.570, 0.74), c(0.80, 0.580, 0.56), 0.020)), Finish::Iron, 28.0, "steering box");
    b.lump("air cleaner", turned(c(1.300, -0.560, 1.250), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.120], [0.02, 0.135], [0.38, 0.135], [0.40, 0.115], [0.40, 0.0]], 40).with(&pipe(&[c(1.35, -0.56, 1.35), c(1.20, -0.45, 1.44), c(1.16, -0.32, 1.33)], 0.045)), Finish::Black, 12.0, "air cleaner");
    b.lump("brake reservoir", boxed(c(1.80, 0.560, 1.300), [0.055, 0.060, 0.080], 0.015), Finish::White, 4.0, "brake reservoir");
}

fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    b.rides("floor mat", Mesh::grid(260, 40, |s, t| c(2.90 + 7.98 * s, 1.150 * (2.0 * t - 1.0), FLOOR + 0.004)).drop(|p| (r(p).x - REAR).abs() - 0.68 + if r(p).y < 0.58 { 9.0 } else { 0.0 }), Finish::Carpet, 200.0, "floor");
    b.rides("aisle mat", Mesh::grid(200, 60, |s, t| c(1.98 + 8.90 * s, 0.170 * (2.0 * t - 1.0), FLOOR + 0.008 + 0.0018 * (t * 90.0).sin())), Finish::Rubber, 26.0, "floor");
    for i in 0..WINDOWS {
        let x = 3.420 + 0.695 * i as f32;
        let (soft, legs) = pew(c(x, 0.665, FLOOR + 0.004), 0.480, 0.400, 0.440, 0.640, 0.0);
        b.lump(&format!("seat {} ~", i + 1), soft, Finish::Leather, 21.0, &format!("seat {} ~", i + 1));
        b.lump(&format!("seat frame {} ~", i + 1), legs, Finish::Black, 12.0, &format!("seat {} ~", i + 1));
    }
    let lining = |s: f32, a: f32, e: f32| { let m = Mesh::grid(140, 14, |u, t| { let (x, z) = (a + (e - a) * u, FLOOR + 0.01 + 0.625 * t); let near = (x - REAR).abs() < 0.68 && z < 1.14; side(s, x, z, if near { -0.030 } else { -0.064 }) }); if s > 0.0 { m.flipped() } else { m } };
    b.rides("wall lining left", lining(1.0, 2.10, 10.80), Finish::Lining, 38.0, "side panel left");
    b.rides("wall lining right", lining(-1.0, 2.92, 10.80), Finish::Lining, 36.0, "side panel right");
    // padded boards ahead of the first row
    for (n, s) in [("barrier left", 1.0f32), ("barrier right", -1.0)] {
        let m = c(2.960, s * 0.665, FLOOR + 0.56);
        b.rides(n, boxed(m, [0.475, 0.300, 0.030], 0.022), Finish::Leather, 9.0, "floor");
        b.rides(&format!("{n} rail"), pipe(&[c(2.960, s * 0.190, FLOOR), c(2.960, s * 0.180, FLOOR + 0.90), c(2.950, s * 0.24, FLOOR + 1.02), c(2.950, s * 1.12, FLOOR + 1.02)], 0.015), Finish::Steel, 5.0, "floor");
    }
    b.rides("entry rail", pipe(&[c(2.88, -0.600, FLOOR), c(2.88, -0.600, FLOOR + 0.75), c(2.86, -0.90, FLOOR + 0.55), c(2.86, -1.130, FLOOR + 0.20)], 0.015).with(&pipe(&[c(2.075, -0.60, FLOOR + 0.02), c(2.075, -0.62, FLOOR + 0.70), c(2.075, -1.08, FLOOR + 0.35)], 0.015)), Finish::Steel, 5.0, "floor");

    // a plain steel dash, a box of switches under the driver's window
    let prof = crate::shape::Curve::new(&[[0.000, 1.655], [0.080, 1.665], [0.260, 1.640], [0.300, 1.600], [0.300, 1.470], [0.260, 1.380], [0.240, 1.300]]);
    b.sheet("dash", Mesh::grid(30, 90, |s, t| { let [x, z] = prof.at(prof.len() * s); c(1.935 + x * if t > 0.45 { 1.0 } else { 0.55 + 0.45 * ease(0.38, 0.45, t) }, 1.090 * (2.0 * t - 1.0), z) }), Finish::Lining, 1.4, 0.0, &mild);
    let on = |y: f32, z: f32, d: f32| c(2.236 + d, y, z);
    let (mut rims, mut dials, mut knobs) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.680f32, 1.535f32, 0.055f32), (0.550, 1.535, 0.055), (0.445, 1.560, 0.028), (0.445, 1.500, 0.028), (0.790, 1.560, 0.028), (0.790, 1.500, 0.028)] {
        let k = on(y, z, 0.004);
        rims.add(&turned(k, -Vec3::Z, &[[-0.010, q + 0.005], [0.006, q + 0.004], [0.009, q], [0.006, q * 0.92]], 40)).add(&rod(k - Vec3::Z * 0.006, k - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * q * 0.8, 0.0011));
        dials.add(&turned(k, -Vec3::Z, &[[0.003, q * 0.94], [0.003, 0.0]], 40));
    }
    b.rides("dash rims", rims, Finish::Black, 0.8, "dash");
    b.rides("dials", dials, Finish::Dial, 1.6, "dash");
    b.rides("switch box", boxed(c(2.300, 1.020, 1.440), [0.120, 0.150, 0.200], 0.010), Finish::Black, 9.0, "dash");
    for i in 0..18 {
        let (k, j) = ((i % 6) as f32, (i / 6) as f32);
        let p = c(2.505, 0.940 + 0.032 * k, 1.545 - 0.055 * j);
        knobs.add(&rod(p, p - Vec3::Z * 0.020 + Vec3::Y * 0.006, 0.005)).add(&turned(p, -Vec3::Z, &[[0.0, 0.010], [0.004, 0.009], [0.005, 0.0]], 14));
    }
    b.rides("switches", knobs, Finish::Chrome, 0.6, "dash");
    b.rides("heater ~", boxed(c(2.060, 0.200, 1.300), [0.170, 0.120, 0.100], 0.015), Finish::Black, 9.0, "firewall");
    big_wheel(b, c(2.440, 0.620, 1.665), Vec3::new(0.0, 0.84, -0.54).normalize(), 0.235, c(2.090, 0.620, 1.120), c(1.000, 0.560, 0.860));
    b.rides("pedals", [0.730f32, 0.560].iter().fold(Mesh::default(), |g, y| g.with(&boxed(c(2.110, *y, 1.150), [0.045, 0.055, 0.007], 0.005)).with(&rod(c(2.10, *y, 1.15), c(2.03, *y, 1.045), 0.009))), Finish::Rubber, 3.0, "floor");
    b.rides("shift lever", pipe(&[c(2.260, 0.270, FLOOR), c(2.270, 0.270, 1.38), c(2.310, 0.290, 1.500)], 0.009).with(&boxed(c(2.260, 0.270, 1.075), [0.075, 0.050, 0.110], 0.015)).with(&boxed(c(2.315, 0.292, 1.515), [0.020, 0.020, 0.035], 0.010)), Finish::Black, 5.0, "floor");
    let (soft, legs) = pew(c(2.690, 0.620, FLOOR), 0.250, 0.460, 0.500, 0.680, 0.10);
    b.lump("driver seat", soft, Finish::Cloth, 18.0, "driver seat");
    b.lump("driver seat frame", legs.with(&boxed(c(2.69, 0.62, FLOOR + 0.17), [0.15, 0.17, 0.17], 0.02)), Finish::Black, 24.0, "driver seat");
    b.rides("driver belt", Mesh::sweep(&crate::shape::path(&[c(2.92, 0.86, 2.20), c(2.90, 0.80, 1.80), c(2.72, 0.50, 1.585)], 0.03), &ellipse(0.0012, 0.024, 10), true, false, |_| Vec3::X, |_| 1.0), Finish::Rubber, 0.4, "side panel left");
    // seen from the wheel: a wide mirror over the screen
    b.rides("inside mirror", boxed(c(2.260, 0.10, 2.560), [0.380, 0.085, 0.010], 0.008).with(&rod(c(2.250, 0.36, 2.58), c(2.20, 0.36, 2.66), 0.007)).with(&rod(c(2.250, -0.16, 2.58), c(2.20, -0.16, 2.70), 0.007)), Finish::Chrome, 2.4, "cowl");
    b.rides("first aid box", boxed(c(2.190, -0.420, 2.600), [0.130, 0.090, 0.040], 0.010), Finish::White, 2.0, "cowl");
    b.rides("fire extinguisher", turned(c(2.140, 0.160, FLOOR + 0.03), Vec3::Y, &[[0.0, 0.0], [0.0, 0.052], [0.27, 0.052], [0.31, 0.030], [0.33, 0.014], [0.36, 0.014], [0.36, 0.0]], 32), Finish::Red, 4.5, "floor");
    let mut domes = Mesh::default();
    for i in 0..6 {
        let x = 3.6 + 1.30 * i as f32;
        for y in [-0.36f32, 0.36] {
            domes.add(&lens(c(x, y, crate::heavy::roof_at(&HULL, x - AXLE, y, 0.068)), Vec3::NEG_Y, [0.045, 0.110, 0.030]));
        }
    }
    b.rides("ceiling lamps", domes, Finish::White, 4.0, "roof");
    b.rides("speakers", [4.2f32, 7.0, 9.8].iter().fold(Mesh::default(), |m, x| m.with(&turned(c(*x, 0.0, crate::heavy::roof_at(&HULL, x - AXLE, 0.0, 0.066)), Vec3::NEG_Y, &[[0.0, 0.080], [0.010, 0.078], [0.012, 0.060], [0.006, 0.0]], 32))), Finish::Black, 2.0, "roof");
}

fn joints(b: &mut Bench) {
    for i in 1..=8 {
        b.weld(&format!("crossmember {i}"), "frame rail ~", 0.09, 0.045, 26.0);
    }
    for i in 1..=OUTRIGGERS.len() {
        b.weld(&format!("floor beam {i}"), "frame rail ~", 0.10, 0.045, 20.0);
        b.weld("floor", &format!("floor beam {i}"), 0.05, 0.06, 9.0);
        b.weld(&format!("floor beam {i}"), if i == 1 { "cowl" } else { "side panel ~" }, 0.075, 0.03, 12.0);
    }
    for i in 1..=WINDOWS + 1 {
        for (o, reach, kn) in [("side panel ~", 0.07, 8.0), (if i > WINDOWS { "tail panel" } else { "roof" }, 0.07, 6.0), ("waist rail ~", 0.06, 9.0), ("roof rail ~", 0.06, 9.0), ("floor", 0.09, 9.0)] {
            b.weld(&format!("hoop {i}"), o, reach, 0.06, kn);
        }
    }
    for (x, y, reach, kn) in [
        ("floor", "side panel ~", 0.07, 7.0), ("floor", "cowl", 0.09, 8.0), ("floor", "tail panel", 0.09, 7.0), ("floor", "step well", 0.05, 7.0), ("step well", "side panel right", 0.09, 6.0), ("step well", "cowl", 0.09, 6.0),
        ("rear wheel tub ~", "side panel ~", 0.05, 7.0), ("rear wheel tub ~", "floor", 0.12, 7.0),
        ("front hoop", "cowl", 0.08, 8.0), ("front hoop", "header", 0.09, 9.0), ("header", "cowl", 0.07, 8.0), ("header", "roof rail ~", 0.15, 9.0), ("header", "screen post", 0.08, 8.0), ("cowl rail", "screen post", 0.08, 8.0), ("cowl rail", "cowl", 0.07, 8.0),
        ("firewall", "cowl", 0.09, 8.0), ("firewall", "floor beam 1", 0.09, 9.0), ("firewall", "cowl rail", 0.09, 8.0),
        ("waist rail ~", "side panel ~", 0.05, 6.0), ("roof rail ~", "side panel ~", 0.06, 6.0), ("sill ~", "side panel ~", 0.06, 7.0), ("front sill ~", "side panel ~", 0.06, 7.0),
        ("roof", "side panel ~", 0.035, 7.0), ("roof", "cowl", 0.035, 7.0), ("roof", "tail panel", 0.035, 7.0), ("cowl", "side panel ~", 0.035, 8.0), ("tail panel", "side panel ~", 0.035, 8.0),
        ("tail rail", "tail panel", 0.07, 8.0), ("tail rail", "floor", 0.10, 8.0), ("tail post ~", "tail panel", 0.06, 7.0), ("tail post ~", "tail rail", 0.09, 8.0), ("dash", "cowl rail", 0.12, 5.0),
    ] {
        b.weld(x, y, reach, 0.06, kn);
    }
    b.weld("windscreen ~", "cowl", 0.035, 0.06, 1.8);
    b.weld("rear window ~", "tail panel", 0.035, 0.06, 1.6);
    b.weld("front door glass left", "side panel left", 0.035, 0.06, 1.6);
    b.weld("emergency door glass", "emergency door", 0.035, 0.06, 1.6);
    b.weld("emergency door lower glass", "emergency door", 0.035, 0.06, 1.6);
    for i in 1..=WINDOWS {
        b.weld(&format!("side glass {i} ~"), "side panel ~", 0.035, 0.06, 1.6);
    }
    for z in [1.20, 1.75, 2.30] {
        b.bolt_once("emergency door", "tail panel", c(10.97, -0.31, z), 14.0);
    }
    b.bolt_once("emergency door", "tail panel", c(10.97, 0.31, 1.57), 9.0);
    for z in [0.90, 1.60, 2.30] {
        b.bolt_once("entry door front leaf", "cowl", c(2.124, -1.19, z), 12.0);
        b.bolt_once("entry door rear leaf", "entry door front leaf", c(2.488, -1.19, z), 9.0);
    }
    b.bolt_once("entry door rear leaf", "side panel right", c(2.845, -1.19, 1.60), 5.0);
    b.bolt("hood", "crossmember 1", c(0.300, 0.360, 0.740), 16.0);
    b.bolt("hood", "cowl", c(1.825, 0.850, 1.340), 9.0);
    b.bolt("hood", "cowl", c(1.825, 1.120, 0.900), 9.0);
    for (n, bumper, x, far) in [("front bumper bracket ~", "front bumper", 0.066, 0.420), ("rear bumper bracket ~", "rear bumper", 11.022, 10.700)] {
        for d in [-0.03, 0.03] {
            b.bolt(n, bumper, c(x, 0.420, 0.695 + d), 34.0);
            b.bolt(n, "frame rail ~", c(far, 0.425, 0.735 + d), 45.0);
        }
    }
    GANG.hang(b, "frame rail ~");
    b.bolt("engine block", "frame rail ~", c(0.880, 0.190, 0.900), 130.0);
    b.bolt("gearbox", "crossmember 2", c(1.900, 0.120, 0.800), 110.0);
    b.bolt("radiator", "crossmember 1", c(0.440, 0.280, 0.760), 30.0);
    for x in [5.40, 6.50] {
        b.bolt_once("fuel tank", "frame rail right", c(x, -0.540, 0.780), 90.0);
    }
    b.bolt_once("batteries", "frame rail left", c(3.40, 0.580, 0.780), 32.0);
    b.bolt_once("batteries", "frame rail left", c(3.80, 0.580, 0.780), 32.0);
    b.bolt("air tanks", "crossmember 3", c(3.70, 0.180, 0.720), 18.0);
    b.bolt("air tanks", "crossmember 3", c(3.68, 0.120, 0.700), 18.0);
    b.bolt("air tanks", "floor beam 3", c(3.96, 0.180, 0.760), 18.0);
    b.bolt_once("silencer", "frame rail left", c(5.20, 0.610, 0.740), 18.0);
    b.bolt_once("silencer", "frame rail left", c(5.90, 0.610, 0.740), 18.0);
    b.bolt_once("silencer", "frame rail left", c(9.10, 0.560, 0.660), 8.0);
    b.bolt_once("steering box", "frame rail left", c(0.780, 0.470, 0.760), 40.0);
    b.bolt_once("air cleaner", "firewall", c(1.70, -0.56, 1.250), 9.0);
    b.bolt_once("brake reservoir", "firewall", c(1.88, 0.56, 1.300), 6.0);
    for i in 0..WINDOWS {
        let x = 3.420 + 0.695 * i as f32;
        for (dx, y) in [(-0.16, 0.255), (0.176, 0.255), (-0.16, 1.075), (0.176, 1.075)] {
            b.bolt(&format!("seat frame {} ~", i + 1), "floor", c(x + dx, y, FLOOR), 12.0);
        }
    }
    for x in [2.55, 2.83] {
        b.bolt_once("driver seat frame", "floor", c(x, 0.62, FLOOR), 20.0);
    }
    b.bolt_once("steering column", "floor", c(2.060, 0.620, 1.060), 20.0);
    b.bolt_once("steering column", "dash", c(2.230, 0.620, 1.360), 16.0);
}

/// The whole bus; `k` = 0 on the road, 1 with its door open, the sign out and the gate across.
pub(crate) fn build(k: f32) -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    entry(&mut b, k);
    signs(&mut b, k);
    trim(&mut b);
    joints(&mut b);
    weigh(&mut b);
    b.done()
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    build(0.0)
}
