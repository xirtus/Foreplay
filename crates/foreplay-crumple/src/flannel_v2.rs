// SPDX-License-Identifier: MPL-2.0
//! Flannel: the boxy compact of the late eighties, a hatchback with a big square trunk grown on its
//! back. Engine across the nose, front wheels driven, a twisting beam behind, and thick plastic
//! bumpers for the American market.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim as Colours, Tyre, boxed};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim};
use crate::shape::{Mesh, ease};
use crate::works::{Hull, bead, rim_of};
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

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    works(&mut b);
    saloon::inside(&mut b, &SHAPE, &LINES, &BONES, &ROOM);
    let skin = saloon::panels(&mut b, &SHAPE, &LINES, &TRIM, face, stern, |_| 0.0);
    ends_of_it(&mut b, &skin);
    saloon::joints(&mut b, &SHAPE, &LINES, &BONES, &BAY);
    saloon::weigh(&mut b, CAR.weighs);
    b.done()
}
