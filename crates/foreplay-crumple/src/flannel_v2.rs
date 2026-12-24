// SPDX-License-Identifier: MPL-2.0
//! Flannel: the boxy compact of the late eighties, a hatchback with a big square trunk grown on its
//! back. Engine across the nose, front wheels driven, a twisting beam behind, and thick plastic
//! bumpers for the American market.

use crate::cockpit::{Face, Gauge, Wheel};
use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim as Colours, Tyre, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim};
use crate::shape::{Curve, Mesh, ease, path};
use crate::switchgear::{self as gear, ROUND};
use crate::works::{Hull, bead, glide, rim_of};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "flannel-v2",
    trim: Colours { paint: [0.420, 0.016, 0.018], second: [0.060, 0.062, 0.066], metal: 0.0, seats: [0.070, 0.072, 0.078], carpet: [0.022, 0.022, 0.024] },
    weighs: 1090.0,
    drives: Drives { low: false, top_speed: 48.0, to_sixty: 10.5, grip: 0.90, front_drive: 1.0, redline_rpm: 6200.0, drag_area: 0.69, spring: 24_000.0 },
    make,
};

const AXLE: f32 = 0.855;
const REAR: f32 = 3.325;

const LINES: Lines = Lines {
    axle: AXLE,
    rear: REAR,
    deck: &[[0.14, 0.752], [0.20, 0.768], [0.40, 0.806], [0.70, 0.856], [1.00, 0.906], [1.15, 0.934], [1.30, 0.956], [2.30, 1.000], [3.20, 1.036], [3.55, 1.050], [3.80, 1.054], [4.03, 1.048], [4.14, 1.030], [4.21, 0.990]],
    roof: &[[1.62, 1.332], [1.80, 1.372], [2.10, 1.400], [2.45, 1.412], [2.80, 1.408], [3.05, 1.386], [3.20, 1.344]],
    crown: [0.024, 0.034],
    screen: [[1.168, 0.950], [1.670, 1.354]],
    back: [[3.610, 1.048], [3.120, 1.358]],
    bend: [0.070, 0.040],
    half: &[[0.14, 0.712], [0.28, 0.752], [0.50, 0.792], [0.90, 0.816], [1.80, 0.824], [2.80, 0.822], [3.40, 0.812], [3.90, 0.792], [4.21, 0.764]],
    lean: &[[0.18, -0.070], [0.28, -0.030], [0.42, -0.004], [0.60, 0.002], [0.74, -0.002], [0.84, -0.014], [0.92, -0.034], [1.15, -0.100], [1.40, -0.190]],
    nose: &[[0.18, 0.270], [0.30, 0.205], [0.46, 0.170], [0.58, 0.156], [0.75, 0.150], [0.82, 0.154]],
    tail: &[[0.18, 4.060], [0.30, 4.120], [0.46, 4.155], [0.66, 4.175], [0.88, 4.172], [1.05, 4.150]],
    sweep: [0.062, 0.050],
    round: [0.030, 0.062, 0.026],
    hood: [0.140, 1.120, 0.668, 0.712, 0.754],
    lid: [3.690, 0.650, 0.640],
    door: &[[1.222, 0.372], [1.214, 0.620], [1.214, 0.900], [1.246, 0.930], [1.300, 0.960], [1.742, 1.322], [1.800, 1.342], [2.195, 1.352], [2.176, 0.940], [2.176, 0.800], [2.200, 0.372]],
    glass: &[[1.398, 0.918], [1.788, 1.296], [1.824, 1.306], [2.137, 1.318], [2.143, 0.934]],
    door2: &[[2.210, 0.372], [2.184, 0.800], [2.184, 0.940], [2.203, 1.352], [2.970, 1.342], [3.020, 1.310], [3.215, 0.985], [3.200, 0.900], [3.176, 0.760], [3.020, 0.610], [2.865, 0.500], [2.800, 0.372]],
    glass2: &[[2.318, 0.936], [2.284, 1.320], [2.940, 1.310], [3.150, 0.962]],
    quarter: &[],
    panes: [[0.682, 0.548], [0.640, 0.550]],
    arch: [[0.345, 0.0], [0.352, 0.02]],
    hub: 0.286,
    flare: 0.018,
    crease: [0.712, 0.752, 0.780, 0.010],
    ridge: [0.470, 0.590, 0.005],
    skirt: 0.290,
    gutter: 0.565,
    belt: 0.915,
};

fn skin(p: Vec3) -> f32 {
    LINES.skin(p)
}

const SHAPE: Body = Body {
    hull: Hull { skin, nose: 0.140 - AXLE, tail: 4.186 - AXLE, wide: 0.828, low: 0.205, high: 1.240 },
    axle: AXLE,
    rear: REAR,
    track: [1.430, 1.422],
    tyre: Tyre { r: 0.294, wide: 0.185, bead: 0.1780, hub: 0.286, blocks: false },
};

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    LINES.r(p)
}

const BONES: Frame = Frame {
    rail: [0.140, 0.455, 0.440],
    box_: [0.038, 0.060, 2.2],
    fire: 0.985,
    cowl: [1.140, 0.908],
    floor: 0.225,
    sill: [1.225, 2.900, 0.712, 0.268],
    kick: 2.780,
    bed: 0.445,
    end: 4.080,
    well: [3.620, 0.300, 0.160],
    tunnel: [0.120, 0.120, 0.0],
    seats: [1.740, 2.140],
    tower: [0.880, 0.540, 0.795],
    brace: [0.260, 0.300, 0.740, 0.560],
    hinge: &[[1.262, 0.290], [1.256, 0.620], [1.258, 0.895]],
    centre: &[[2.224, 0.290], [2.222, 0.640], [2.206, 0.925], [2.214, 1.305]],
    back: &[[2.880, 0.420], [3.030, 0.640], [3.262, 0.960], [3.150, 1.120], [3.040, 1.285]],
    pillar: &[[1.300, 0.915], [1.465, 1.060], [1.625, 1.190], [1.750, 1.290]],
    gutter: &[[1.745, 1.286], [2.080, 1.332], [2.400, 1.342], [2.720, 1.322], [2.990, 1.276]],
    bows: &[1.835, 2.380, 3.010],
    bow_wide: 0.545,
    arch: [0.340, 0.336],
    heavy: 0.86,
};

const ENGINE: Four = Four { at: Vec3::new(-0.110, 0.400, 0.075), across: true, lean: 0.24, size: 0.92, cover: Finish::Black, iron: true };

const TRIM: Trim = Trim {
    inner: Finish::Black,
    casing: Finish::Carpet,
    bright: Finish::Paint,
    strip: [0.0, 0.0, 0.0, 0.0],
    strip_: Finish::Black,
    handle: Finish::Black,
    handles: [[2.050, 0.842], [2.990, 0.872]],
    mirror: Some([1.500, 0.985]),
    mirror_: Finish::Black,
    winder: true,
    bars: &[(0, [1.520, 0.922], [1.730, 1.240]), (1, [2.830, 0.950], [2.790, 1.310])],
    kg: 0.86,
    face: [0.700, 0.230],
    stern: [4.010, 0.720],
};

/// Grille and both lamps in one low band.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.40 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.4, 0.576], [0.672, 0.752], 0.016) }
}

/// Lamps from beside the lid round onto the flank.
fn stern(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { return 1.0; }
    square(Vec2::new(q.x + 0.35 * (0.70 - q.y).max(0.0) * 0.0, q.z), [4.045, 0.782], [4.6, 0.975], 0.012).max(0.480 - q.y)
}

fn ends_of_it(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    saloon::tray(b, skin, face, 0.760);
    let on = "lamp tray";
    // seven broad slats between the lamps, all in one black frame
    let bars = (0..7).fold(Mesh::default(), |g, i| { let z = 0.594 + 0.0232 * i as f32; let w = 0.378 - 0.004 * i as f32 * 0.5; g.with(&bead(&(0..=30).map(|j| o.nose(w * (j as f32 / 15.0 - 1.0), z, -0.008)).collect::<Vec<_>>(), 0.0065, 0.0110, false)) });
    b.rides("grille bars", bars, Finish::Black, 0.8, on);
    b.rides("grille ring", crate::kit::turned(o.nose(0.0, 0.664, 0.0), Vec3::Z, &[[-0.004, 0.043], [0.004, 0.044], [0.006, 0.041], [0.004, 0.037], [-0.004, 0.037]], 60), Finish::Chrome, 0.1, on);
    let hoop: Vec<Vec3> = rim_of(&skin.keep(|p| face(p) + 0.006).both(), 260);
    b.rides("grille frame", bead(&hoop, 0.0075, 0.0060, true), Finish::Black, 0.4, on);
    saloon::block_lamp(b, o, "headlamp", on, [[0.366, 0.590], [0.657, 0.588], [0.655, 0.736], [0.382, 0.738]]);

    let lens = skin.keep(|p| stern(p) + 0.004);
    saloon::lens(b, "tail lamp ~", &lens, Vec3::new(-0.6, 0.0, 0.8) * 0.010, Finish::RedLens, &[("body side ~", 0.050), ("tail panel", 0.055)]);
    let part = |y: [f32; 2], z: [f32; 2]| lens.keep(|p| { let q = r(p); (y[0] - q.y).max(q.y - y[1]).max(z[0] - q.z).max(q.z - z[1]) }).offset(0.0045);
    b.rides("tail turn lamp ~", part([0.500, 0.9], [0.905, 0.970]), Finish::AmberLens, 0.1, "tail lamp ~");
    b.rides("reversing lamp ~", part([0.510, 0.600], [0.790, 0.845]), Finish::White, 0.1, "tail lamp ~");
    saloon::plate(b, "rear", o.tail(0.0, 0.865, 0.006), "boot lid");
    b.stage = 10;
    b.rides("third brake lamp", boxed(o.top(3.540, 0.0, 0.0) + Vec3::new(0.0, 0.045, 0.080), [0.100, 0.020, 0.020], 0.008), Finish::RedLens, 0.2, "parcel shelf");

    // bumpers in one grey moulding with a black line round them, lamps let into the front one
    let cut = [[-0.110, 0.070], [-0.034, 0.080], [-0.014, 0.068], [0.002, 0.050], [0.005, 0.040], [0.004, -0.040], [-0.003, -0.062], [-0.020, -0.078], [-0.060, -0.080]];
    let strips = [("line", [0.0036, 0.0030], [0.0040, 0.0460], Finish::Chrome), ("lower line", [0.0012, 0.0011], [0.0016, -0.0520], Finish::Silver)];
    saloon::bar(b, o, "front", &[[0.040, 0.0], [0.050, 0.40], [0.082, 0.62], [0.128, 0.735], [0.200, 0.815], [0.290, 0.842], [0.425, 0.848]], 0.472, &cut, Finish::Second, 3.2, 6.0, &strips);
    saloon::bar(b, o, "rear", &[[4.315, 0.0], [4.305, 0.40], [4.276, 0.64], [4.230, 0.765], [4.140, 0.828], [4.000, 0.846], [3.700, 0.848]], 0.530, &cut, Finish::Second, 3.2, 6.0, &strips);
    let at = |y: f32, x: f32| c(x, y, 0.462);
    b.rides("turn lamp ~", boxed(at(0.565, 0.070), [0.062, 0.023, 0.012], 0.008).map(|p| p - Vec3::Z * 0.17 * (p.x - 0.565)), Finish::Amber, 0.2, "front bumper cover");
    b.rides("turn lamp frame ~", boxed(at(0.565, 0.074), [0.068, 0.029, 0.010], 0.008).map(|p| p - Vec3::Z * 0.17 * (p.x - 0.565)), Finish::Black, 0.1, "front bumper cover");
    b.rides("chin spoiler", Mesh::grid(8, 60, |s, t| { let y = 0.735 * (t * 2.0 - 1.0); o.nose(y, 0.232 + 0.070 * s, 0.022 - 0.016 * s) }).flipped().hem(0.003, 0.010, |_| true), Finish::Black, 1.0, "nose panel");
    saloon::plate(b, "front", c(0.034, 0.0, 0.468), "front bumper cover");
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.106, 0.0], [0.120, 0.36], [0.150, 0.55]], 0.462, [0.025, 0.052], 1.7, -0.042, "front rail ~", [0.140, 0.455]);
    fam::bumper(b, o, "rear", [[4.252, 0.0], [4.240, 0.36], [4.212, 0.54]], 0.500, [0.023, 0.048], 1.5, 0.034, "tail wall", [4.160, 0.430]);
    b.weld("front bumper cover", "front wing ~", 0.12, 0.09, 1.2);
    b.weld("rear bumper cover", "body side ~", 0.12, 0.09, 1.2);

    b.stage = 10;
    b.rides("side marker ~", Mesh::grid(8, 14, |s, t| o.side(0.225 + 0.175 * (1.0 - t), 0.612 + 0.034 * s, 0.004)).hem(0.002, 0.005, |_| true), Finish::Amber, 0.05, "front wing ~");
    b.rides("filler lid", Mesh::grid(20, 24, |s, t| o.side(3.350 + 0.150 * (s - 0.5), 0.862 + 0.115 * (t - 0.5), 0.0022)).mirrored().hem(0.002, 0.004, |_| true), Finish::Paint, 0.3, "body side right");
    // the broad rubber moulding from wheel to wheel, in a piece for every panel, and a drip rail
    for (n, on, x0, x1) in [("wing moulding ~", "front wing ~", 1.120, 1.206), ("door moulding ~", "front door ~", 1.222, 2.186), ("rear door moulding ~", "rear door ~", 2.200, 2.868)] {
        let taper = |x: f32| if x < 1.206 { ease(1.108, 1.150, x) } else { 1.0 };
        let m = Mesh::grid(12, 60, |s, t| {
            let x = x0 + (x1 - x0) * t;
            let v = s * 2.0 - 1.0;
            o.side(x, 0.520 + 0.021 * v * (0.45 + 0.55 * taper(x)), 0.001 + 0.013 * (1.0 - v.abs().powi(5)) * taper(x).max(0.3))
        }).flipped().hem(0.002, 0.004, |_| true);
        b.rides(n, m, Finish::Black, 0.4, on);
    }
    saloon::sundries(b, o, &LINES, 0.955, 0.918, [0.980, 0.730]);
}

const BAY: Bay = Bay {
    radiator: Vec3::new(0.060, 0.510, 0.560),
    half: [0.300, 0.180],
    fans: 1,
    hoses: [Vec3::new(0.100, 0.660, 0.230), Vec3::new(0.050, 0.440, 0.170)],
    battery: Vec3::new(0.540, 0.600, 0.180),
    air: Vec3::new(-0.520, 0.640, 0.300),
    inlet: Vec3::new(-0.270, 0.620, 0.200),
    booster: Vec3::new(0.360, 0.740, -0.230),
    washer: Vec3::new(0.560, 0.540, 0.380),
    coolant: Vec3::new(-0.560, 0.740, -0.100),
    fuses: Vec3::new(0.560, 0.760, -0.080),
};

fn works(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 4;
    fam::four(b, ENGINE);
    fam::transaxle(b, o, ENGINE, 42.0);
    fam::bay(b, &BAY);
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.885, 0.350, 0.215), c(1.090, 0.360, 0.215)], c(1.080, 0.0, 0.300), 0.120);
    fam::cradle(b, o, [0.660, 1.140], 0.205, 0.365);
    fam::mounts(b, o, &BONES, ENGINE, 1.140, 0.205);
    b.stage = 3;
    fam::twist_beam(b, o, c(3.360, 0.560, 0.700), 0.113);
    b.stage = 4;
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(1.120, 0.0, 0.215), c(1.340, 0.0, 0.240), c(2.500, 0.0, 0.236), c(2.880, 0.020, 0.250), c(3.180, 0.110, 0.330), c(3.560, 0.180, 0.300)], 0.022, Some([c(1.440, 0.0, 0.245), c(1.700, 0.0, 0.245)]), [c(3.720, 0.420, 0.300), c(3.740, 0.040, 0.300)], [0.105, 0.070], &[c(3.840, 0.360, 0.300), c(4.060, 0.370, 0.285), c(4.260, 0.370, 0.270)]);
    b.bolt_once("silencer", "rear rail left", c(3.730, 0.420, 0.370), 3.0);
    b.bolt("exhaust pipe", "front floor", c(1.600, 0.0, 0.260), 3.0);
    fam::tank(b, c(2.900, -0.080, 0.300), [0.400, 0.065, 0.150], c(3.700, -0.745, 0.790), 46.0);
    b.bolt("fuel tank", "rear floor", c(2.830, 0.200, 0.350), 12.0);
    let (rim, _) = crate::works::steel_wheel(0.1780, 0.074, 8, [0.0150, 0.0200], 4);
    let cover = fam::wheel_cover(&[[0.0, 0.074], [0.036, 0.074], [0.050, 0.070], [0.090, 0.072], [0.140, 0.070], [0.166, 0.064], [0.180, 0.052]], 14, [0.122, 0.154, 0.40, 0.42]);
    fam::wheels(b, o, "rear axle", &rim, Finish::Black, &[("cover", &cover, Finish::Silver)], [7.5, 6.5]);
    b.stage = 5;
    b.lump("spare wheel", Tyre { r: 0.285, wide: 0.150, bead: 0.1780, hub: 0.285, blocks: false }.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.90, p.y * 0.8, p.z * 0.90)).moved(c(3.620, 0.0, 0.370)), Finish::Tyre, 11.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.620, 0.180, 0.310), 6.0);
}

const ROOM: Room = Room {
    dash: [1.560, 0.915, 0.670],
    binnacle: [0.190, 0.050],
    dials: &[[-0.080, 0.0, 0.044], [0.080, 0.0, 0.044]],
    wood: None,
    dash_: Finish::Carpet,
    chair: Chair { x: 1.930, y: 0.345, h: 0.510, floor: 0.260, wide: 0.250, tall: 0.590, bolster: 0.034, ribs: 0.003, cloth: Finish::Leather },
    bench: [2.700, 0.520, 0.440, 0.430, 0.540],
    wheel: [1.700, 0.850, 0.186, 0.42],
    spokes: &[0.25, PI - 0.25, -0.80, PI + 0.80],
    pad: [0.082, 0.062],
    ladder: false,
    column: false,
    clutch: true,
    cloth: Finish::Leather,
};

/// The dash: one long box from the door past the middle, with dials, switches, radio and warm air
/// in it; the passenger's side lies a step lower and further away.
fn dash(b: &mut Bench) {
    let y0 = 0.345;
    let prof = Curve::new(&[[1.150, 0.905], [1.270, 0.918], [1.440, 0.914], [1.520, 0.902], [1.546, 0.878], [1.550, 0.840], [1.542, 0.822], [1.552, 0.808], [1.548, 0.760], [1.530, 0.715], [1.490, 0.690], [1.500, 0.670], [1.480, 0.625], [1.400, 0.600], [1.330, 0.595]]);
    let hump = |y: f32, x: f32, z: f32| ease(-0.190, -0.130, y) * ease(1.34, 1.50, x) * ease(0.775, 0.835, z);
    b.sheet("dash", Mesh::grid(72, 150, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.670 * (t * 2.0 - 1.0);
        c(x + 0.046 * hump(y, x, z), y, z + 0.048 * hump(y, x, z))
    }), Finish::Carpet, 3.0, 13.0, &fam::plastic());
    b.weld("dash", "scuttle box", 0.17, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.430, 0.670, 0.795), 8.0);

    let front = |u: f32, v: f32| c(1.594, -u, v);
    let on = Face(&front);
    b.rides("dash panel", boxed(c(1.587, 0.210, 0.892), [0.365, 0.056, 0.010], 0.006), Finish::Black, 1.4, "dash");
    b.rides("dash panel frame", on.frame([-0.210, 0.892], [0.372, 0.063], 0.012, 0.0090, 0.0170), Finish::Carpet, 0.5, "dash");
    // the box of dials under its own rim: engine speed, road speed, a small one between
    b.rides("dial hood", on.frame([-0.345, 0.892], [0.150, 0.0530], 0.010, 0.0060, 0.0220), Finish::Black, 0.3, "dash");
    b.rides("dial panel", on.lid([-0.345, 0.892], [0.1430, 0.0460], 0.006, 0.0045), Finish::Dial, 0.6, "dash");
    let face = |u: f32, v: f32| c(1.5988, -u, v);
    let face = Face(&face);
    gear::dials(b, "dash", &face, &[
        Gauge { mid: [-0.412, 0.892], r: 0.0420, sweep: ROUND, marks: 8, fine: 1, words: &["0", "10", "20", "30", "40", "50", "60", "70"], red: 0.86, hand: 0.0 },
        Gauge { mid: [-0.278, 0.892], r: 0.0420, sweep: ROUND, marks: 8, fine: 3, words: &["0", "20", "40", "60", "80", "100", "120", "140"], red: 2.0, hand: 0.0 },
        Gauge { mid: [-0.345, 0.906], r: 0.0190, sweep: [PI * 0.95, PI * 0.05], marks: 3, fine: 1, words: &["0", "", "1"], red: 2.0, hand: 0.65 },
    ]);
    // between dials and radio two stacks of keys
    b.rides("dash switches", gear::row(&on, [-0.166, 0.918], [-0.122, 0.918], 3, [0.0095, 0.0190], 0.0100).with(&gear::row(&on, [-0.166, 0.866], [-0.122, 0.866], 3, [0.0095, 0.0190], 0.0100)), Finish::Black, 0.3, "dash");
    b.rides("hazard switch", on.lid([-0.166, 0.927], [0.0060, 0.0065], 0.001, 0.0108), Finish::Red, 0.02, "dash");
    b.rides("dash switch marks", gear::row(&on, [-0.144, 0.9290], [-0.122, 0.9290], 2, [0.0030, 0.0010], 0.0106).with(&gear::row(&on, [-0.166, 0.8770], [-0.122, 0.8770], 3, [0.0030, 0.0010], 0.0106)), Finish::White, 0.01, "dash");
    b.rides("radio", on.lid([0.024, 0.917], [0.0950, 0.0270], 0.003, 0.0110), Finish::Black, 1.6, "dash");
    b.rides("radio display", on.lid([-0.018, 0.928], [0.0340, 0.0090], 0.001, 0.0118).with(&on.lid([0.066, 0.929], [0.0380, 0.0065], 0.001, 0.0118)), Finish::Dial, 0.05, "dash");
    let round = [-0.0570f32, -0.0330, 0.0950].iter().fold(Mesh::default(), |g, u| { let (p, n) = on.spot(*u, 0.9060); g.with(&turned(p, n, &[[0.008, 0.0085], [0.022, 0.0078], [0.0235, 0.0060], [0.0235, 0.0]], 32)) });
    b.rides("radio keys", gear::row(&on, [0.0000, 0.9075], [0.0720, 0.9075], 6, [0.0055, 0.0045], 0.0145).with(&round), Finish::Steel, 0.2, "dash");
    b.rides("heater panel", on.lid([0.024, 0.863], [0.0950, 0.0230], 0.003, 0.0080), Finish::Black, 0.4, "dash");
    b.rides("heater knobs", on.knob([-0.0520, 0.863], 0.0150, 0.022, PI * 0.75).0, Finish::Black, 0.1, "dash");
    let slots = [0.8755f32, 0.8630, 0.8505].iter().fold(Mesh::default(), |g, v| g.with(&on.lid([0.0440, *v], [0.0640, 0.0022], 0.001, 0.0084)));
    b.rides("heater slots", slots, Finish::Steel, 0.1, "dash");
    b.rides("heater slides", [[0.020f32, 0.8755], [0.075, 0.8630]].iter().fold(Mesh::default(), |g, k| g.with(&on.lid(*k, [0.0060, 0.0045], 0.002, 0.0170))), Finish::Black, 0.1, "dash");
    b.rides("heater warm marks", on.lid([0.1000, 0.8505], [0.0055, 0.0045], 0.002, 0.0160), Finish::Red, 0.02, "dash");

    // under the box: a line right across, two vents side by side, a lid with its lock
    let low = |u: f32, v: f32| c(glide(&[[0.690, 1.492], [0.715, 1.531], [0.760, 1.549], [0.808, 1.553]], v), -u, v);
    let low = Face(&low);
    b.rides("dash strip", low.lid([0.0, 0.812], [0.660, 0.0028], 0.002, 0.005), Finish::Dial, 0.2, "dash");
    b.rides("vent housing", boxed(c(1.550, 0.0, 0.766), [0.104, 0.034, 0.022], 0.010), Finish::Carpet, 0.6, "dash");
    let mid = |u: f32, v: f32| c(1.5726, -u, v);
    let mid = Face(&mid);
    gear::vents(b, "dash", &mid, Finish::Black, &[[-0.0430, 0.766, 0.0370, 0.0230], [0.0430, 0.766, 0.0370, 0.0230]]);
    b.rides("glove lid", low.lid([0.360, 0.764], [0.200, 0.0360], 0.010, 0.006), Finish::Carpet, 1.0, "dash");
    b.rides("glove latch", low.lid([0.300, 0.768], [0.0330, 0.0130], 0.003, 0.0100), Finish::Black, 0.1, "dash");
    let (p, n) = low.spot(0.300, 0.768);
    b.rides("glove lock", turned(p, n, &[[0.008, 0.0085], [0.0125, 0.0080], [0.0130, 0.0]], 28), Finish::Chrome, 0.05, "dash");
    b.rides("knee panel", low.lid([-0.390, 0.758], [0.230, 0.0380], 0.010, 0.005), Finish::Carpet, 0.8, "dash");
    let far = |u: f32, v: f32| c(if u < 0.0 { 1.594 } else { 1.550 }, -u, v);
    let far = Face(&far);
    for (n, u, w) in [("left", -0.616f32, 0.0290), ("right", 0.612, 0.0360)] {
        let v = if u < 0.0 { 0.886 } else { 0.852 };
        let (l, d) = far.vent([u, v], [w, 0.0260], 5);
        b.rides(&format!("end vent {n}"), l, Finish::Black, 0.2, "dash");
        b.rides(&format!("end vent throat {n}"), d, Finish::Dial, 0.05, "dash");
    }

    // a square console with two pockets, open below it, then the gear lever in its gaiter
    b.rides("console box", boxed(c(1.520, 0.0, 0.640), [0.100, 0.082, 0.085], 0.014), Finish::Carpet, 1.2, "dash");
    let box_ = |u: f32, v: f32| c(1.6055, -u, v);
    let box_ = Face(&box_);
    b.rides("console pockets", box_.lid([0.0, 0.677], [0.080, 0.0230], 0.006, 0.0006).with(&box_.lid([0.0, 0.612], [0.080, 0.0300], 0.006, 0.0006)), Finish::Dial, 0.1, "dash");
    b.rides("console pocket frames", box_.frame([0.0, 0.677], [0.0860, 0.0290], 0.008, 0.0060, 0.0070).with(&box_.frame([0.0, 0.612], [0.0860, 0.0350], 0.008, 0.0060, 0.0070)).with(&box_.lid([-0.020, 0.600], [0.0480, 0.0160], 0.003, 0.0050)), Finish::Black, 0.2, "dash");
    b.rides("console", gear::console(c, &[[1.500, 0.560], [1.530, 0.500], [1.580, 0.425], [1.660, 0.395], [1.800, 0.388], [1.960, 0.386], [2.150, 0.388], [2.180, 0.365]], [0.094, 0.082], 0.080), Finish::Carpet, 2.5, "front floor");
    let k = c(1.750, 0.0, 0.388);
    b.rides("gear lever", rod(k, k + Vec3::new(0.0, 0.205, -0.030), 0.0070), Finish::Steel, 0.5, "front floor");
    b.rides("gear knob", blob(Vec3::new(0.0230, 0.0250, 0.0230)).moved(k + Vec3::new(0.0, 0.218, -0.032)), Finish::Black, 0.2, "front floor");
    b.rides("gear gaiter", turned(k - Vec3::Y * 0.002, Vec3::new(0.0, 1.0, -0.14), &[[0.0, 0.058], [0.020, 0.050], [0.040, 0.040], [0.052, 0.040], [0.074, 0.029], [0.086, 0.028], [0.112, 0.013]], 32), Finish::Rubber, 0.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.140, 0.0, 0.390), c(2.080, 0.0, 0.430), c(1.930, 0.0, 0.470)], 0.02), 0.0125, 14), Finish::Black, 0.9, "front floor");

    // a thick rim, four broad spokes, and a pad cut like a gem
    let mid = c(1.700, y0, 0.850);
    let axis = Vec3::new(0.0, 0.42f32.sin(), -0.42f32.cos());
    fam::kick_trim(b, &SHAPE, &BONES);
    gear::steer(b, &gear::Helm {
        mid,
        axis,
        wheel: Wheel { r: 0.186, grip: [0.0150, 0.0160], pad: &[[0.0, 0.046], [0.030, 0.046], [0.053, 0.0455], [0.057, 0.042], [0.068, 0.022], [0.079, 0.001], [0.0795, -0.004], [0.072, -0.026], [0.063, -0.054], [0.059, -0.0585], [0.030, -0.059], [0.0, -0.059]], swell: 0.013, spokes: &[([0.050, 0.020], [0.166, 0.082], [0.036, 0.046]), ([0.040, -0.034], [0.118, -0.143], [0.030, 0.044])] },
        flat: 0.186,
        skins: [Finish::Black, Finish::Black],
        foot: mid - axis * 0.360,
        toe: c(1.045, 0.315, 0.395),
    }, |_, _| ());
    b.bolt_once("steering column", "dash", mid - axis * 0.180, 7.0);
    b.bolt_once("steering column", "bulkhead", c(1.045, 0.315, 0.395), 5.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    works(&mut b);
    saloon::inside_with(&mut b, &SHAPE, &LINES, &BONES, &ROOM, Some(&dash));
    let skin = saloon::panels(&mut b, &SHAPE, &LINES, &TRIM, face, stern, |_| 0.0);
    ends_of_it(&mut b, &skin);
    saloon::joints(&mut b, &SHAPE, &LINES, &BONES, &BAY);
    saloon::weigh(&mut b, CAR.weighs);
    b.done()
}
