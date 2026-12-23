// SPDX-License-Identifier: MPL-2.0
//! Kersey: a small three-door for bad roads, of the early eighties. The body of a town car,
//! drawn short and stood on tall wheels, all four driven all the time: arms and coils in front,
//! a live axle behind, two big round lamps in a black face and its spare wheel over the engine.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, rod, turned};
use crate::outfit::{Dials, Sprung, arms, battery, casing, corners, exhaust, helm, pedals, radiator, round_lamp, servo, settle, skin_of, smooth_min, steering_gear, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, lever, pair_of_seats, pane, slats, square_lamp, straight, support};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, blade, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "kersey",
    trim: Trim { paint: [0.560, 0.500, 0.370], second: [0.030, 0.031, 0.033], metal: 0.0, seats: [0.034, 0.034, 0.036], carpet: [0.036, 0.036, 0.038] },
    weighs: 1170.0,
    drives: Drives { low: false, top_speed: 37.0, to_sixty: 20.0, grip: 0.78, front_drive: 0.5, redline_rpm: 5800.0, drag_area: 1.05, spring: 30_000.0 },
    make,
};

const REAR: f32 = 2.200;
const TRACK: [f32; 2] = [1.430, 1.400];
const TYRE: Tyre = Tyre { r: 0.343, wide: 0.172, bead: 0.2032, hub: 0.330, blocks: true };
const GAP: f32 = 0.0030;
/// Under the windows, and where the roof meets the sides.
const BELT: f32 = 1.035;
const GUTTER: f32 = 1.535;
const HEM: f32 = 0.398;

const LADDER: Ladder = Ladder {
    rail: &[[-0.560, 0.400, 0.480], [-0.30, 0.400, 0.490], [0.05, 0.395, 0.490], [0.42, 0.410, 0.410], [0.72, 0.430, 0.335], [1.45, 0.430, 0.335], [1.78, 0.420, 0.440], [2.20, 0.410, 0.500], [2.55, 0.410, 0.490], [2.820, 0.410, 0.480]],
    half: [0.028, 0.040],
    mm: 1.8,
    kg: 27.0,
    horn: [0.220, 1.5],
    cross: &[("nose crossmember", -0.520, 0.0), ("front crossmember", 0.040, 0.180), ("gearbox crossmember", 1.050, 0.010), ("axle crossmember", 1.880, 0.0), ("tail crossmember", 2.780, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: TRACK,
    gear: [0.130, 0.0],
    discs: [true, false],
    sprung: [Sprung::Arms, Sprung::Coils { y: 0.480, top: 0.590 }],
    axle_kg: [24.0, 52.0],
    transfer: [1.120, 0.340],
    portal: 0.0,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.560, 1.880, 0.710, 0.372],
    hump: 0.150,
    bulkhead: [0.550, 0.735, 0.390, 0.985],
    sill: [0.742, 0.425],
    sill_run: [0.600, 1.790],
    posts: &[
        ("hinge post", 0.036, &[[0.735, 0.425], [0.735, 1.000]]),
        ("screen post", 0.018, &[[0.760, 0.965], [0.805, 1.075], [0.975, 1.300], [1.120, 1.520]]),
        ("centre post", 0.034, &[[1.690, 0.425], [1.690, 1.020], [1.655, 1.525]]),
        ("tail post", 0.030, &[[2.750, 0.660], [2.745, 1.020], [2.470, 1.515]]),
    ],
    rail: &[[1.095, 1.528], [1.800, 1.540], [2.490, 1.526]],
    bows: &[("screen header", 1.110, 0.540), ("roof bow 1", 1.660, 0.550), ("rear header", 2.450, 0.540)],
    roof: 1.636,
    deep: [0.040, 0.017],
    steel: [2.7e8, 4.0e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

fn top(u: f32, y: f32) -> f32 {
    let wing = glide(&[[-0.68, 0.900], [-0.50, 0.922], [0.0, 0.962], [0.50, 0.998], [0.66, BELT], [4.0, BELT]], u);
    let hood = glide(&[[-0.68, 0.905], [-0.50, 0.940], [0.0, 0.990], [0.54, 1.030], [0.68, 1.046], [4.0, 1.046]], u) - 0.014 * (y / 0.6).powi(2);
    wing + (hood - wing).max(0.0) * ease(0.660, 0.560, y)
}

fn side(h: f32) -> f32 {
    // a pressed line runs from lamp to lamp under the handles
    glide(&[[0.33, 0.776], [0.45, 0.804], [0.62, 0.822], [0.80, 0.820], [0.90, 0.808], [1.00, 0.790], [1.06, 0.772]], h) - 0.0045 * ease(0.014, 0.004, (h - 0.835).abs())
}

/// How far the body draws in toward its ends.
fn draw(u: f32) -> f32 {
    glide(&[[-0.70, 0.052], [-0.45, 0.020], [-0.10, 0.004], [0.4, 0.0], [2.2, 0.0], [2.6, 0.010], [2.95, 0.040]], u)
}

fn nose(h: f32) -> f32 {
    glide(&[[0.40, -0.610], [0.58, -0.632], [0.84, -0.628], [0.92, -0.606], [1.05, -0.550]], h)
}

fn tail(h: f32) -> f32 {
    glide(&[[0.40, 2.890], [0.55, 2.905], [0.78, 2.902], [0.92, 2.882], [1.04, 2.852], [1.10, 2.830]], h)
}

/// Out from the edge of the nearer wheel opening.
fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.45 { return 0.3; }
    let ring = |c: Vec2, r: f32| {
        let d = Vec2::new(v.x, v.z) - c;
        if d.y > 0.0 { d.length() - r } else { d.x.abs() - r }
    };
    ring(Vec2::new(0.0, 0.372), 0.374).min(ring(Vec2::new(REAR, 0.366), 0.366))
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    // a soft lip swells out round each wheel
    let lip = 0.021 * ease(0.092, 0.018, arch(p).abs());
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope).sqrt(), v.y - side(v.z) + draw(v.x) - lip, 0.045);
    smooth_max(smooth_max(lid, nose(v.z) - v.x + 0.030 * (v.y / 0.78).powi(6), 0.030), v.x - tail(v.z) + 0.018 * (v.y / 0.78).powi(4), 0.045)
}

fn screen(y: f32, h: f32) -> f32 {
    0.660 + 0.790 * (h.max(0.94) - BELT) + 0.060 * (y / 0.70).powi(4)
}

fn back(h: f32) -> f32 {
    2.852 - 0.610 * (h.max(0.94) - BELT)
}

fn flank(h: f32) -> f32 {
    0.784 - 0.300 * (h.max(0.94) - BELT)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.90));
    let roof = glide(&[[0.90, 1.520], [1.05, 1.572], [1.30, 1.612], [1.70, 1.634], [2.10, 1.632], [2.40, 1.614], [2.60, 1.580]], u) - 0.030 * (y / 0.60).powf(2.5);
    let lid = smooth_max((v.z - roof) * 0.98, (y - flank(v.z)) * 0.958, 0.055);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.785, 0.034);
    smooth_max(front, (u - back(v.z) + 0.020 * (y / 0.65).powi(4)) * 0.854, 0.038)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 0.90 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.014) }
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.66, 0.500], [-0.40, 0.440], [0.36, 0.350], [1.84, 0.350], [2.56, 0.440], [2.92, 0.520]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.112], [0.622, 1.112], [0.530, 1.482], [-0.5, 1.482]], 0.036).max(v.x - screen(v.y, v.z) - 0.050)
}

fn side_glass(p: Vec3) -> [f32; 2] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    [
        corners(w, &[[0.905, 1.090], [1.180, 1.468], [1.538, 1.468], [1.570, 1.090]], 0.020),
        corners(w, &[[1.775, 1.100], [1.745, 1.450], [2.300, 1.450], [2.480, 1.100]], 0.040),
    ].map(|d| d.max(0.40 - v.y))
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 1.075], [0.580, 1.075], [0.492, 1.440], [-0.4, 1.440]], 0.036).max(2.36 - v.x)
}

/// Where the door starts: upright below the glass, then along the screen.
fn fore(h: f32) -> f32 {
    glide(&[[0.30, 0.682], [1.000, 0.682], [1.045, 0.735], [1.10, 0.812], [1.55, 1.162]], h)
}

fn mid(h: f32) -> f32 {
    glide(&[[0.30, 1.670], [1.00, 1.670], [1.55, 1.630]], h)
}

/// The hood folds over the shoulders, so that its edge runs along the sides.
fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (glide(&[[-0.70, 0.900], [-0.55, 0.905], [0.0, 0.930], [0.60, 0.962]], v.x) - v.z).max(v.x - 0.560)
}

fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 0.812], [0.690, 0.812], [0.690, 1.000], [0.560, 1.500], [-0.5, 1.500]], 0.018).max(2.34 - v.x)
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&whole, at(u, y, h), off)
}

fn mild() -> crate::vehicle::Matter {
    metal(1.9e8, 3.2e8, 0.80)
}

/// Middle of a headlamp: out from the middle, above the road.
const LAMP: [f32; 2] = [0.602, 0.722];

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(whole, at(2.97, 0.0, 0.32), at(-0.70, 0.88, 1.70), 0.016, 0.0005);
    let glass = skin.clone();
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(|p| side_glass(p)[0].min(side_glass(p)[1])).drop(rear_light);

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 11.0, [0.012, 0.007], "screen frame");
    pane(b, "rear window", &glass.keep(|p| rear_light(p) + 0.004), true, false, 6.0, [0.012, 0.007], "tailgate");
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 3.6f32), ("side window ~", "quarter panel ~", 3.6)].into_iter().enumerate() {
        b.stage = 6;
        pane(b, n, &glass.keep(|p| side_glass(p)[i] + 0.004), false, false, kg, [0.010, 0.006], on);
    }
    b.rides("door glass divider ~", beam(&(0..=6).map(|i| 1.085 + 0.385 * i as f32 / 6.0).map(|h| lay(1.130 + 0.075 * (h - 1.085) / 0.385, flank(h), h, 0.001)).collect::<Vec<_>>(), 0.006, 0.008), Finish::Chrome, 0.3, "front door ~");

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (door, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 0.9, 14.0, &mild);
    let ahead = |p: Vec3, d: f32| -p.z - fore(p.y) + d;
    let brow = |p: Vec3| (0.975 - p.y).max(ahead(p, GAP));
    b.sheet("screen frame", fold(s.keep(|p| brow(p).max(0.550 + p.z)), 0.002, 0.012).both(), Finish::Paint, 1.0, 6.0, &mild);
    let s = s.drop(|p| brow(p).max(0.550 + p.z) - GAP * 0.2);
    b.stage = 7;
    let prow = |p: Vec3| (-p.z + 0.575).max(p.x.abs() - 0.738);
    let mask = |p: Vec3| corners(Vec2::new(p.x.abs(), p.y), &[[-0.5, 0.640], [0.695, 0.640], [0.695, 0.806], [-0.5, 0.806]], 0.012);
    let blink = |p: Vec3| ((p.x.abs() - 0.608).abs() - 0.084).max((p.y - 0.856).abs() - 0.026);
    b.sheet("nose panel", fold(s.keep(|p| prow(p) + GAP), 0.002, 0.014).drop(mask).drop(blink).both(), Finish::Paint, 1.0, 4.5, &mild);
    let wing = s.keep(|p| ahead(p, GAP).max(GAP - prow(p)).max(0.45 - p.x.abs()));
    b.sheet("front wing ~", fold(wing, 0.0020, 0.016), Finish::Paint, 0.9, 7.5, &mild);
    b.stage = 6;
    let one = s.keep(|p| (HEM - p.y).max(GAP - ahead(p, 0.0)).max(-p.z - mid(p.y) + GAP).max(0.45 - p.x.abs()));
    b.sheet("front door ~", fold(one, 0.0020, 0.024), Finish::Paint, 0.9, 19.0, &mild);
    b.stage = 2;
    // below the doors the sheet runs on in black
    b.sheet("sill panel ~", fold(s.keep(|p| (p.y - HEM + GAP).max(GAP - ahead(p, 0.0)).max(-p.z - mid(p.y) + GAP).max(0.45 - p.x.abs())), 0.0020, 0.010), Finish::Black, 1.0, 2.5, &mild);
    let behind = s.keep(|p| mid(p.y) + GAP + p.z);
    b.sheet("quarter panel ~", fold(behind.keep(|p| 0.300 - p.x.abs()), 0.0020, 0.016), Finish::Paint, 0.9, 14.0, &mild);
    b.sheet("tail panel", behind.keep(|p| p.x.abs() - 0.304).both(), Finish::Paint, 1.0, 2.5, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    b.sheet("hood", fold(lid.clone(), 0.0020, 0.014).both(), Finish::Paint, 0.9, 14.0, &mild);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.070)).min((v.y - 0.46 * ((v.x + 0.02) / 0.50).abs()).abs() - 0.036).max(hood(p) + 0.016).max(v.y - 0.690)
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 5.0, &mild);
    b.stage = 6;
    b.sheet("tailgate", fold(door.clone(), 0.0020, 0.018).both(), Finish::Paint, 0.9, 10.0, &mild);
    b.sheet("tailgate frame", door.offset(-0.018).keep(|p| (-(gate(p) + 0.062)).max(gate(p) + 0.014)).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 6.0, &mild);

    b.stage = 2;
    // a bright gutter runs down behind the last window
    let drip: Vec<Vec3> = path(&[at(0.770, 0.76, 1.062), at(0.95, 0.72, 1.280), at(1.130, 0.66, 1.510), at(1.24, 0.66, 1.536), at(2.36, 0.66, 1.534), at(2.52, 0.64, 1.490), at(2.700, 0.72, 1.200), at(2.800, 0.77, 1.020)], 0.03).into_iter().map(|p| settle(&whole, p, 0.002)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.005, -0.004], [0.005, -0.004], [0.006, 0.005], [0.003, 0.007], [-0.005, 0.005]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Chrome, 0.6, "roof rail ~");
    let mut slots = Mesh::default();
    for i in 0..3 {
        let h = 1.440 - 0.062 * i as f32;
        slots.add(&Mesh::grid(8, 6, |s, t| { let k = h - 0.024 + 0.048 * s; lay(2.450 + 0.38 * (1.440 - k) + 0.018 * (t - 0.5), flank(k), k, 0.0012) }));
        slots.add(&bead(&crate::kit::resample(&[[-0.024f32, -0.009f32], [-0.024, 0.009], [0.024, 0.009], [0.024, -0.009]].map(|w| lay(2.450 + 0.38 * (1.440 - h - w[0]) + w[1], flank(h + w[0]), h + w[0], 0.001)), 60), 0.0016, 0.0024, true));
    }
    b.rides("cabin vents ~", slots, Finish::Black, 0.2, "quarter panel ~");
}

fn face(b: &mut Bench) {
    let bar = metal(1.6e8, 2.6e8, 0.6);
    b.stage = 8;
    let on = |y: f32, h: f32, d: f32| at(nose(h) + 0.030 * (y / 0.78).powi(6) - d, y, h);
    // a black face from lamp to lamp, thin slats across it
    let mut m = slats(|y, h| on(y, h, 0.002), 0.490, 0.648, 0.800, 9, 0.0042, 0.012);
    m.add(&bead(&crate::kit::resample(&[on(-0.700, 0.636, 0.002), on(0.700, 0.636, 0.002), on(0.700, 0.810, 0.002), on(-0.700, 0.810, 0.002)], 260), 0.008, 0.008, true));
    for s in [-1.0f32, 1.0] {
        m.add(&Mesh::grid(20, 26, |a, t| on(s * (0.492 + 0.206 * t), 0.638 + 0.170 * a, -0.012)).drop(|p| Vec2::new(p.x.abs() - LAMP[0], p.y - LAMP[1]).length() - 0.092));
    }
    b.caged("grille", m, Mesh::grid(8, 50, |s, t| on(0.690 * (2.0 * t - 1.0), 0.640 + 0.166 * s, 0.000)), Finish::Black, 1.4, 2.4, &crate::farm::plastic());
    b.rides("grille screen", Mesh::grid(8, 30, |s, t| on(0.488 * (2.0 * t - 1.0), 0.642 + 0.162 * s, -0.040)), Finish::Black, 0.4, "grille");
    round_lamp(b, "headlamp", on(LAMP[0], LAMP[1], -0.002), Vec3::Z, 0.086, "nose panel");
    square_lamp(b, "front turning lamp", on(0.632, 0.856, 0.002), [0.056, 0.022], 1.0, Finish::AmberLens, "nose panel");
    square_lamp(b, "side lamp", on(0.546, 0.856, 0.002), [0.022, 0.022], 1.0, Finish::LampGlass, "nose panel");
    b.stage = 7;
    b.rides("side repeater ~", boxed(lay(-0.430, 0.80, 0.868, 0.004), [0.007, 0.012, 0.040], 0.005), Finish::Amber, 0.05, "front wing ~");
    // a bright bar with a rubber strip, black ends turned round the corner
    b.stage = 8;
    let plan = [[-0.716, 0.0], [-0.712, 0.40], [-0.702, 0.640], [-0.684, 0.740], [-0.640, 0.800], [-0.560, 0.822]];
    let prof = [[-0.034, 0.572], [-0.006, 0.572], [0.0, 0.564], [0.0, 0.540], [-0.006, 0.534], [-0.006, 0.512], [0.0, 0.506], [0.0, 0.484], [-0.006, 0.476], [-0.034, 0.476]];
    b.sheet("front bumper", blade(&plan, &prof, 1.0).both().hem(0.003, 0.006, |_| true), Finish::Alloy, 2.6, 6.0, &bar);
    let strip: Vec<Vec3> = (-30..=30).map(|i| { let y = 0.720 * i as f32 / 30.0; at(-0.716 + 0.018 * (y / 0.72).powi(4), y, 0.523) }).collect();
    b.rides("front bumper strip", Mesh::sweep(&strip, &[[-0.014, -0.004], [0.014, -0.004], [0.012, 0.007], [-0.012, 0.007]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Rubber, 0.6, "front bumper");
    b.sheet("front bumper bracket ~", beam(&[at(-0.704, 0.400, 0.524), at(-0.62, 0.400, 0.505), at(-0.490, 0.400, 0.485)], 0.010, 0.034), Finish::Under, 3.5, 1.8, &metal(2.6e8, 4.0e8, 0.5));
    b.rides("front plate", boxed(at(-0.724, 0.0, 0.523), [0.150, 0.050, 0.001], 0.001).with(&boxed(at(-0.722, 0.0, 0.523), [0.156, 0.056, 0.002], 0.001)), Finish::White, 0.4, "front bumper");
    b.sheet("skid plate", Mesh::grid(22, 40, |s, t| at(-0.520 + 0.56 * s, 0.32 * (2.0 * t - 1.0), 0.440 - 0.150 * ease(0.0, 0.8, s) + 0.004 * (s * 25.0).sin())), Finish::Under, 2.0, 5.0, &metal(2.6e8, 4.0e8, 0.5));
    b.weld("skid plate", "nose crossmember", 0.09, 0.05, 8.0);
}

fn stern(b: &mut Bench) {
    let bar = metal(1.6e8, 2.6e8, 0.6);
    b.stage = 6;
    let on = |y: f32, h: f32, d: f32| at(tail(h) - 0.018 * (y / 0.78).powi(4) + d, y, h);
    // each lamp is a long box: amber outside, red, and a clear end
    b.rides("tail lamp body ~", boxed(on(0.595, 0.695, 0.004), [0.158, 0.060, 0.020], 0.010), Finish::Black, 0.5, "quarter panel ~");
    for (n, y, w, f) in [("rear turning lamp", 0.700f32, 0.046f32, Finish::AmberLens), ("tail lamp", 0.578, 0.072, Finish::RedLens), ("reversing lamp", 0.474, 0.028, Finish::LampGlass)] {
        square_lamp(b, n, on(y, 0.695, 0.028), [w, 0.050], -1.0, f, "quarter panel ~");
    }
    let plan = [[2.990, 0.0], [2.988, 0.40], [2.980, 0.640], [2.960, 0.740], [2.910, 0.800], [2.820, 0.822]];
    let prof = [[-0.034, 0.572], [-0.006, 0.572], [0.0, 0.564], [0.0, 0.540], [-0.006, 0.534], [-0.006, 0.512], [0.0, 0.506], [0.0, 0.484], [-0.006, 0.476], [-0.034, 0.476]];
    b.sheet("rear bumper", blade(&plan, &prof, -1.0).flipped().both().hem(0.003, 0.006, |_| true), Finish::Alloy, 2.6, 6.0, &bar);
    let strip: Vec<Vec3> = (-30..=30).map(|i| { let y = 0.720 * i as f32 / 30.0; at(2.990 - 0.018 * (y / 0.72).powi(4), y, 0.523) }).collect();
    b.rides("rear bumper strip", Mesh::sweep(&strip, &[[-0.014, -0.004], [0.014, -0.004], [0.012, 0.007], [-0.012, 0.007]].map(Vec2::from), true, false, |_| Vec3::NEG_Z, |_| 1.0), Finish::Rubber, 0.6, "rear bumper");
    b.sheet("rear bumper bracket ~", beam(&[at(2.760, 0.410, 0.484), at(2.88, 0.410, 0.500), at(2.976, 0.410, 0.522)], 0.010, 0.034), Finish::Under, 3.5, 1.8, &metal(2.6e8, 4.0e8, 0.5));
    b.rides("rear plate", boxed(on(0.0, 0.690, 0.010), [0.260, 0.055, 0.001], 0.001).with(&boxed(on(0.0, 0.690, 0.006), [0.266, 0.061, 0.004], 0.002)), Finish::White, 0.4, "tail panel");
    b.rides("tailgate catch", turned(on(0.0, 0.865, 0.0), Vec3::NEG_Z, &[[0.0, 0.026], [0.012, 0.024], [0.016, 0.0]], 28).with(&boxed(on(0.0, 0.865, 0.022), [0.055, 0.010, 0.008], 0.005)), Finish::Chrome, 0.4, "tailgate");
    b.rides("tailgate hinges", [0.34f32, -0.34].iter().fold(Mesh::default(), |m, y| m.with(&boxed(lay(2.490, *y, 1.560, 0.004), [0.040, 0.007, 0.030], 0.004))), Finish::Paint, 0.6, "roof");
    let foot = lay(2.80, -0.240, 1.030, 0.0);
    let l: Vec<Vec3> = (0..=16).map(|i| { let h = 1.090 + 0.300 * i as f32 / 16.0; lay(back(h), -0.160 + 0.10 * i as f32 / 16.0, h, 0.014) }).collect();
    b.rides("rear wiper", turned(foot, Vec3::new(0.0, 0.5, -1.0), &[[0.0, 0.017], [0.020, 0.014], [0.026, 0.0]], 24).with(&Mesh::tube(&l, 0.0042, 6)).with(&Mesh::tube(&path(&[foot - Vec3::Z * 0.020, l[8] - Vec3::Z * 0.010], 0.02), 0.0042, 8)), Finish::Black, 0.5, "tailgate");
    b.stage = 2;
    b.rides("fuel flap", boxed(lay(2.360, -0.81, 0.905, 0.0), [0.003, 0.062, 0.062], 0.004), Finish::Paint, 0.2, "quarter panel right");
    for (n, u, y, on) in [("rear mud flap ~", 2.610f32, 0.600f32, "quarter panel ~"), ("front mud flap ~", 0.395, 0.620, "sill panel ~")] {
        b.rides(n, Mesh::grid(14, 14, move |s, t| at(u + 0.030 * s * s, y + 0.200 * t, 0.460 - 0.270 * s)).thick(0.006), Finish::Rubber, 0.9, on);
    }
}

fn trim(b: &mut Bench) {
    b.stage = 6;
    let c = lay(1.550, 0.80, 0.930, 0.0);
    b.rides("front door handle ~", boxed(c, [0.004, 0.018, 0.062], 0.006).with(&boxed(c + Vec3::new(0.014, 0.004, -0.006), [0.007, 0.010, 0.050], 0.005)).with(&turned(c + Vec3::new(0.002, 0.0, 0.050), Vec3::X, &[[0.0, 0.011], [0.010, 0.010], [0.011, 0.0]], 20)), Finish::Chrome, 0.4, "front door ~");
    let c = at(0.870, 0.930, 1.120);
    b.rides("door mirror ~", boxed(Vec3::ZERO, [0.075, 0.048, 0.022], 0.016).turned(Quat::from_rotation_y(0.18)).moved(c).with(&Mesh::tube(&path(&[at(0.835, 0.775, 1.045), at(0.845, 0.830, 1.075), c + Vec3::new(-0.02, -0.02, 0.012)], 0.01), 0.008, 12)).with(&boxed(at(0.835, 0.784, 1.040), [0.008, 0.016, 0.030], 0.004)), Finish::Chrome, 0.9, "front door ~");
    b.rides("door mirror glass ~", boxed(Vec3::ZERO, [0.068, 0.041, 0.002], 0.002).turned(Quat::from_rotation_y(0.18)).moved(c + Vec3::new(-0.004, 0.0, -0.023)), Finish::Mirror, 0.2, "front door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for foot in [0.440f32, -0.070] {
        let f = lay(0.630, foot, 1.045, 0.0);
        w.add(&turned(f, Vec3::Y, &[[0.0, 0.014], [0.018, 0.012], [0.024, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let (y, h) = (foot + 0.05 - 0.40 * i as f32 / 20.0, 1.118 + 0.0022 * i as f32); at(screen(y, h) - 0.022, y, h) }).collect();
        w.add(&Mesh::tube(&l, 0.0042, 6)).add(&Mesh::tube(&path(&[f + Vec3::Y * 0.018, l[10] + Vec3::new(0.0, 0.006, 0.010)], 0.02), 0.0042, 8));
    }
    b.rides("wipers", w, Finish::Black, 0.8, "screen frame");
    b.rides("cowl louvre", (0..25).fold(Mesh::default(), |m, i| m.with(&boxed(lay(0.592, 0.040 * (i as f32 - 12.0), 1.045, 0.0012), [0.013, 0.002, 0.008], 0.001))), Finish::Black, 0.3, "screen frame");
}

fn deck(s: f32, t: f32) -> Vec3 {
    let u = 1.830 + 1.050 * s;
    let y = 0.700 * (2.0 * t - 1.0);
    at(u, y, 0.372 + 0.210 * ease(1.845, 1.950, u) + 0.004 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(1.96, 2.0, u))
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("cargo floor", Mesh::grid(46, 58, deck), Finish::Under, 0.9, 9.0, &mild);
    b.sheet("apron ~", apron([-0.560, 0.540], [0.430, 0.480], [0.500, 0.880, 0.905], 0.700), Finish::Paint, 1.1, 7.0, &mild);
    b.sheet("front wheelhouse ~", wheel_box(0.0, [0.470, 0.775], 0.385, [0.480, 0.755], 0.75), Finish::Under, 0.9, 3.4, &mild);
    b.sheet("radiator support", support(-0.560, 0.700, [0.440, 0.890], [0.380, 0.500, 0.850]).drop(|p| Vec2::new(p.x.abs() - LAMP[0], p.y - LAMP[1]).length() - 0.080), Finish::Paint, 1.1, 5.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.500, 0.775], 0.378, [0.480, 0.745], 0.75), Finish::Paint, 0.9, 4.6, &mild);
    b.sheet("tail sill", beam(&[at(2.850, -0.690, 0.565), at(2.852, 0.0, 0.565), at(2.850, 0.690, 0.565)], 0.028, 0.026), Finish::Under, 1.2, 4.2, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 3;
    arms(b, TYRE.hub, TRACK[0], [0.460, 0.330], [0.490, 0.290], true);
    steering_gear(b, 0.300, 0.330, 0.500, TYRE.hub, TRACK[0]);
    b.stage = 4;
    let end = straight(b, at(-0.330, 0.0, 0.475), 4, 0.095, 0.340, 118.0, Finish::Iron);
    LADDER.boxes(b, end, 0.475, 58.0);
    radiator(b, at(-0.480, 0.0, 0.680), [0.300, 0.170], 9.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.46, 0.18, 0.82), at(-0.40, 0.16, 0.82), at(-0.24, 0.05, 0.74)], 0.01), 0.018, 16).with(&Mesh::tube(&path(&[at(-0.46, -0.20, 0.54), at(-0.38, -0.17, 0.52), at(-0.26, -0.08, 0.52)], 0.01), 0.019, 16)), Finish::Rubber, 1.4, "radiator");
    battery(b, at(0.380, 0.560, 0.830), 14.0);
    servo(b, at(0.545, 0.330, 0.810), 0.095);
    b.lump("heater box", boxed(at(0.640, 0.0, 0.760), [0.170, 0.110, 0.075], 0.03), Finish::Black, 6.0, "heater box");
    b.rides("washer bottle", boxed(at(-0.300, 0.590, 0.800), [0.060, 0.080, 0.070], 0.020).with(&turned(at(-0.300, 0.590, 0.878), Vec3::Y, &[[0.0, 0.024], [0.016, 0.024], [0.018, 0.0]], 24)), Finish::White, 1.8, "apron left");
    // the spare lies flat over the engine
    let (rim, dome) = steel_wheel(TYRE.bead, 0.064, 14, [0.011, 0.011], 5);
    let turn = Quat::from_rotation_z(PI * 0.5);
    let m = at(0.170, -0.370, 0.868);
    b.lump("spare wheel", Tyre { hub: TYRE.r, wide: 0.152, r: 0.318, ..TYRE }.mesh().turned(turn).moved(m), Finish::Tyre, 10.0, "spare wheel");
    b.inner("spare wheel rim", rim.clone().turned(turn).moved(m), Finish::Silver, 7.5, "spare wheel");
    b.sheet("spare wheel tray", Mesh::grid(10, 14, |s, t| at(0.170 + 0.090 * (2.0 * s - 1.0), -0.060 - 0.640 * t, 0.780 + 0.030 * (2.0 * t - 1.0).powi(6))), Finish::Under, 1.6, 2.0, &metal(2.4e8, 3.8e8, 0.5));
    b.weld("spare wheel tray", "apron right", 0.09, 0.05, 6.0);
    exhaust(b, "left", &[at(0.050, 0.155, 0.470), at(0.150, 0.190, 0.380), at(0.50, 0.250, 0.300), at(1.25, 0.260, 0.290), at(1.80, 0.260, 0.340), at(2.05, 0.250, 0.480), at(2.30, 0.250, 0.480), at(2.50, 0.280, 0.400), at(2.80, 0.420, 0.380), at(2.98, 0.450, 0.375)], [1.25, 1.72], [0.090, 0.050]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(2.590, -0.120, 0.420), [0.250, 0.075, 0.150], 0.03).with(&Mesh::tube(&path(&[at(2.55, -0.34, 0.45), at(2.50, -0.58, 0.60), at(2.36, -0.775, 0.890)], 0.02), 0.022, 16)), Finish::Black, 38.0, "fuel tank");
    b.stage = 9;
    wheels(b, TYRE, REAR, TRACK, ["front ~ corner", "rear axle"], (&rim, Finish::Silver, 7.5), (&dome, Finish::Silver, 0.4), None, 10.5);
}

fn inside(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    HUT.line(b, Finish::Rubber, [1.14, 2.42, 0.490]);
    b.stage = 5;
    b.rides("cargo mat", Mesh::grid(44, 48, |s, t| deck(0.03 + 0.92 * s, 0.13 + 0.74 * t) + Vec3::Y * 0.011), Finish::Rubber, 3.0, "cargo floor");
    pair_of_seats(b, "front seat", 1.300, 0.350, 0.680, 0.372, 0.240, Finish::Leather, 16.0);
    let (c, k) = bench_seat(1.980, 0.700, 0.44, 0.50, 0.480);
    let legs = [-0.40f32, 0.40].iter().fold(c, |m, y| m.with(&boxed(at(1.83, *y, 0.490), [0.014, 0.115, 0.014], 0.003)).with(&boxed(at(2.10, *y, 0.592), [0.014, 0.020, 0.014], 0.003)));
    b.lump("rear seat cushion", legs, Finish::Leather, 11.0, "rear seat");
    b.lump("rear seat back", k, Finish::Leather, 9.0, "rear seat");
    b.stage = 6;
    casing(b, "front door casing", "front door ~", 0.744, [0.770, 1.620], [0.440, 1.035], 3.5);
    b.rides("tailgate casing", Mesh::grid(20, 60, |s, t| { let (y, h) = (0.600 * (2.0 * t - 1.0), 0.840 + 0.180 * s); at(tail(h) - 0.052, y, h) }), Finish::Black, 1.0, "tailgate frame");
    b.rides("quarter casing ~", Mesh::grid(20, 50, |s, t| { let (u, h) = (1.740 + 0.860 * t, 0.780 + 0.265 * s); at(u, side(h) - 0.045, h) }), Finish::Black, 1.6, "rear wheelhouse ~");
    b.stage = 5;
    // black throughout: a hooded box of dials, a flat top, a console that leans to the floor
    let line = Curve::new(&[[0.640, 1.045], [0.740, 1.062], [0.850, 1.060], [0.905, 1.045], [0.925, 1.018], [0.922, 0.960], [0.905, 0.885], [0.885, 0.820], [0.850, 0.780], [0.780, 0.765]]);
    b.sheet("dash", Mesh::grid(60, 104, |s, t| {
        let [u, h] = line.at(line.len() * s);
        let y = 0.715 * (2.0 * t - 1.0);
        // an open shelf for maps on the passenger's side
        let shelf = 0.070 * ease(0.880, 0.870, h) * ease(0.800, 0.812, h) * ease(-0.170, -0.185, y) * ease(-0.690, -0.675, y);
        at(u - shelf, y, h)
    }), Finish::Black, 1.3, 10.0, &steel);
    let hood = |s: f32, t: f32| {
        let (p, k) = (2.0 * t - 1.0, s);
        at(0.800 + 0.165 * k, 0.375 + 0.310 * p, 1.040 + 0.075 * (1.0 - p.powi(12)).max(0.0).powf(0.5) * ease(0.0, 0.35, k))
    };
    b.rides("dial hood", Mesh::grid(30, 60, hood).with(&Mesh::grid(30, 60, |s, t| hood(s, t) - Vec3::Y * 0.007).flipped()), Finish::Black, 0.6, "dash");
    b.rides("dial panel", Mesh::grid(12, 50, |s, t| { let p = 2.0 * t - 1.0; at(0.930, 0.375 + 0.302 * p, 0.905 + 0.202 * s * (1.0 - p.powi(12)).max(0.0).powf(0.5)) }), Finish::Black, 0.5, "dash");
    let mut d = Dials::new();
    for (y, h, r, turn) in [(0.620f32, 1.045f32, 0.030f32, 0.4f32), (0.620, 0.965, 0.030, -0.5), (0.505, 1.010, 0.056, -1.7), (0.370, 1.010, 0.056, -1.9), (0.250, 1.045, 0.030, 0.2), (0.155, 1.045, 0.030, 0.9)] {
        d.add(at(0.935, y, h), Vec3::NEG_Z, r, turn);
    }
    d.fit(b, "dash");
    let mut keys = Mesh::default();
    for i in 0..4 {
        keys.add(&boxed(at(0.935, 0.255 - 0.036 * i as f32, 0.945), [0.013, 0.020, 0.008], 0.003));
    }
    for h in [0.985f32, 0.945] {
        keys.add(&turned(at(0.931, 0.080, h), Vec3::NEG_Z, &[[0.0, 0.012], [0.010, 0.010], [0.012, 0.0]], 20));
    }
    b.rides("switches", keys, Finish::Under, 0.3, "dash");
    b.rides("warning lamps", [0.215f32, 0.180].iter().fold(Mesh::default(), |m, y| m.with(&turned(at(0.931, *y, 0.990), Vec3::NEG_Z, &[[0.0, 0.009], [0.004, 0.008], [0.006, 0.0]], 18))), Finish::Red, 0.05, "dash");
    // two round vents in the top
    let mut vents = Mesh::default();
    for y in [-0.060f32, -0.200] {
        let c = at(0.800, y, 1.064);
        vents.add(&turned(c, Vec3::Y, &[[-0.004, 0.056], [0.006, 0.056], [0.008, 0.050], [0.002, 0.046]], 44));
        for i in 0..5 {
            let d = 0.017 * (i as f32 - 2.0);
            vents.add(&boxed(c + Vec3::new(0.0, 0.002, d), [(0.046f32 * 0.046 - d * d).max(0.0).sqrt(), 0.0025, 0.004], 0.001));
        }
    }
    b.rides("air vents", vents, Finish::Under, 0.4, "dash");
    b.rides("console", boxed(at(0.900, 0.0, 0.700), [0.150, 0.095, 0.045], 0.016).turned(Quat::IDENTITY).with(&boxed(at(0.905, 0.0, 0.565), [0.095, 0.070, 0.040], 0.016)), Finish::Black, 1.6, "dash");
    b.rides("wireless", boxed(at(0.947, 0.0, 0.725), [0.090, 0.026, 0.006], 0.004).with(&turned(at(0.952, 0.072, 0.725), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)).with(&turned(at(0.952, -0.072, 0.725), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)), Finish::Steel, 0.8, "console");
    b.rides("grab handle", Mesh::tube(&path(&[at(0.915, -0.430, 0.985), at(0.960, -0.440, 0.985), at(0.960, -0.640, 0.985), at(0.915, -0.650, 0.985)], 0.01), 0.009, 14), Finish::Black, 0.4, "dash");
    helm(b, at(1.060, 0.350, 0.945), Vec3::new(0.0, 0.42, -0.907), 0.200, 0.0110, &[-1.35, 1.95, PI - 0.15], at(0.640, 0.350, 0.700), at(0.290, 0.330, 0.560), Finish::Black);
    pedals(b, 0.740, 0.540, &[[0.255, 0.028], [0.360, 0.030], [0.470, 0.030]], "bulkhead");
    b.rides("levers", lever(at(1.050, 0.020, 0.530), at(1.110, 0.040, 0.800)).with(&lever(at(1.190, 0.060, 0.530), at(1.215, 0.070, 0.690))).with(&lever(at(1.190, -0.060, 0.530), at(1.215, -0.070, 0.690))), Finish::Black, 1.6, "front floor");
    b.rides("hand brake", rod(at(1.500, 0.0, 0.545), at(1.320, 0.0, 0.640), 0.009).with(&rod(at(1.390, 0.0, 0.603), at(1.290, 0.0, 0.656), 0.015)), Finish::Black, 0.8, "front floor");
    b.stage = 6;
    belt(b, "front belt ~", HUT.within(1.665, 1.380, 0.075), at(1.450, 0.520, 0.760), HUT.within(1.690, 0.560, 0.080), "centre post ~");
    b.rides("mirror", boxed(at(1.090, 0.0, 1.430), [0.105, 0.028, 0.010], 0.009).with(&rod(at(1.075, 0.0, 1.45), at(1.050, 0.0, 1.520), 0.0055)), Finish::Black, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.190, 0.072, 0.009], 0.008).turned(Quat::from_rotation_x(-1.15)).moved(at(1.180, 0.290 * s, 1.520)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.7, "roof");
    b.rides("cabin lamp", blob(Vec3::new(0.045, 0.012, 0.028)).moved(at(1.690, 0.0, 1.572)), Finish::LampGlass, 0.1, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.12, 8.0), ("screen frame", "screen post ~", 0.12, 8.0), ("screen frame", "roof", 0.05, 7.0), ("screen frame", "screen header", 0.12, 6.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "centre post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.07, 7.0), ("quarter panel ~", "rear header", 0.12, 6.0),
        ("sill panel ~", "sill ~", 0.09, 8.0), ("tail post ~", "tail sill", 0.15, 9.0), ("tail sill", "cargo floor", 0.06, 8.0), ("tail sill", "quarter panel ~", 0.12, 7.0), ("tail sill", "tail panel", 0.09, 6.0),
        ("rear wheelhouse ~", "cargo floor", 0.07, 7.0), ("cargo floor", "front floor", 0.07, 9.0), ("rear wheelhouse ~", "tail post ~", 0.25, 5.0),
        ("front wing ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.09, 6.0), ("nose panel", "grille", 0.06, 2.5), ("front wheelhouse ~", "apron ~", 0.07, 7.0), ("front wheelhouse ~", "front wing ~", 0.08, 6.0),
        ("apron ~", "bulkhead", 0.06, 8.0), ("radiator support", "apron ~", 0.07, 7.0), ("hood frame", "hood", 0.03, 4.0), ("tailgate frame", "tailgate", 0.035, 5.0),
        ("front floor", "frame rail ~", 0.05, 13.0), ("cargo floor", "frame rail ~", 0.08, 11.0), ("apron ~", "frame horn ~", 0.07, 10.0), ("bulkhead", "frame rail ~", 0.09, 10.0), ("radiator support", "frame horn ~", 0.06, 9.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("front wing ~", "apron ~", 0.12, 0.15, 7.0);
    b.weld("front wing ~", "screen frame", 0.04, 0.10, 6.0);
    b.bolt("front wing ~", "hinge post ~", at(0.690, 0.790, 0.520), 12.0);
    b.bolt("front wing ~", "hinge post ~", at(0.690, 0.790, 0.900), 12.0);
    for u in [-0.10, 0.12] {
        b.bolt("upper arm ~", "frame horn ~", at(u, 0.440, 0.490), 24.0);
    }
    for u in [-0.05, 0.10] {
        b.bolt("lower arm ~", "front crossmember", at(u, 0.330, 0.320), 26.0);
    }
    b.bolt("steering box", "frame rail ~", at(0.300, 0.370, 0.470), 14.0);
    b.bolt("front axle", "front crossmember", at(0.040, 0.130, 0.330), 26.0);
    for d in [-0.018, 0.018] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.530, 0.400, 0.488 + d), 22.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.706, 0.400, 0.524 + d), 14.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(2.790, 0.410, 0.486 + d), 22.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(2.980, 0.410, 0.522 + d), 14.0);
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.535 + d, 0.48, 1.000), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.560, 0.0, 0.900), 6.0);
    for h in [0.560, 0.880] {
        b.bolt("front door ~", "hinge post ~", at(0.715, 0.790, h), 32.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.660, 0.790, 0.900), 24.0);
    b.bolt("tailgate", "rear header", at(2.485, 0.340, 1.515), 16.0);
    b.bolt("tailgate", "tail panel", at(2.880, 0.250, 0.810), 12.0);
    b.bolt("engine block", "front crossmember", at(0.0, 0.130, 0.400), 46.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.080, 0.0, 0.330), 40.0);
    b.bolt("radiator", "radiator support", at(-0.520, 0.320, 0.800), 5.0);
    b.bolt("radiator", "radiator support", at(-0.520, 0.320, 0.560), 5.0);
    for u in [0.30, 0.46] {
        b.bolt_once("battery", "apron left", at(u, 0.500, 0.760), 8.0);
    }
    for y in [0.27, 0.39] {
        b.bolt_once("brake booster", "bulkhead", at(0.548, y, 0.810), 9.0);
    }
    for y in [-0.12, 0.12] {
        b.bolt_once("heater box", "bulkhead", at(0.560, y, 0.760), 6.0);
    }
    b.bolt_once("spare wheel", "spare wheel tray", at(0.110, -0.370, 0.785), 9.0);
    b.bolt_once("spare wheel", "spare wheel tray", at(0.230, -0.370, 0.785), 9.0);
    b.bolt("fuel tank", "cargo floor", at(2.590, 0.130, 0.540), 14.0);
    b.bolt_once("fuel tank", "frame rail right", at(2.590, -0.380, 0.470), 14.0);
    b.bolt_once("silencer left", "frame rail left", at(1.340, 0.370, 0.310), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.640, 0.370, 0.330), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(2.300, 0.340, 0.480), 2.0);
    for u in [1.830, 2.100] {
        b.bolt("rear seat cushion", "cargo floor", at(u, 0.400, if u < 2.0 { 0.375 } else { 0.580 }), 12.0);
    }
    b.weld("dash", "scuttle box", 0.16, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.770, 0.715, 0.930), 8.0);
    b.bolt_once("steering column", "dash", at(0.920, 0.350, 0.870), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.555, 0.348, 0.660), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    face(&mut b);
    stern(&mut b);
    trim(&mut b);
    joints(&mut b);
    b.done()
}
