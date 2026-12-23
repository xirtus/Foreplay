// SPDX-License-Identifier: MPL-2.0
//! Tweed: the upright Scandinavian saloon of 1976. Long flat hood, tall glasshouse, round lamps in
//! black surrounds with amber round the corners, and bumpers like railway sleepers. Four cylinders
//! lie along the car and turn a live axle.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, plastic, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim as Colours, Tyre, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim};
use crate::shape::{Mesh, ease};
use crate::works::{Hull, bead, rim_of};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "tweed",
    trim: Colours { paint: [0.560, 0.360, 0.095], second: [0.030, 0.030, 0.032], metal: 0.0, seats: [0.115, 0.062, 0.030], carpet: [0.030, 0.022, 0.016] },
    weighs: 1300.0,
    drives: Drives { low: false, top_speed: 44.0, to_sixty: 13.5, grip: 0.86, front_drive: 0.0, redline_rpm: 6000.0, drag_area: 0.98, spring: 27_000.0 },
    make,
};

const AXLE: f32 = 0.960;
const REAR: f32 = 3.600;

const LINES: Lines = Lines {
    axle: AXLE,
    rear: REAR,
    deck: &[[0.14, 0.826], [0.20, 0.840], [0.40, 0.860], [0.80, 0.895], [1.20, 0.934], [1.45, 0.968], [1.60, 0.984], [2.50, 0.990], [3.60, 0.992], [3.85, 0.980], [4.20, 0.964], [4.55, 0.940], [4.70, 0.922], [4.80, 0.900]],
    roof: &[[1.90, 1.372], [2.10, 1.404], [2.40, 1.430], [2.75, 1.436], [3.05, 1.422], [3.30, 1.388], [3.50, 1.350]],
    crown: [0.022, 0.030],
    screen: [[1.510, 0.985], [2.060, 1.388]],
    back: [[3.800, 0.985], [3.330, 1.372]],
    bend: [0.062, 0.055],
    half: &[[0.10, 0.808], [0.50, 0.834], [1.00, 0.850], [2.00, 0.856], [3.00, 0.856], [3.80, 0.848], [4.40, 0.828], [4.80, 0.802]],
    lean: &[[0.18, -0.080], [0.28, -0.030], [0.42, -0.004], [0.62, 0.002], [0.76, 0.000], [0.86, -0.008], [0.94, -0.024], [1.15, -0.086], [1.42, -0.176]],
    nose: &[[0.20, 0.300], [0.34, 0.215], [0.46, 0.190], [0.52, 0.182], [0.66, 0.172], [0.82, 0.160], [0.88, 0.162]],
    tail: &[[0.20, 4.560], [0.32, 4.660], [0.46, 4.700], [0.62, 4.722], [0.78, 4.728], [0.90, 4.710], [0.98, 4.690]],
    sweep: [0.050, 0.040],
    round: [0.034, 0.046, 0.026],
    hood: [0.162, 1.420, 0.765, 0.765, 0.818],
    lid: [3.880, 0.700, 0.555],
    door: &[[1.640, 0.300], [1.632, 0.930], [1.668, 0.986], [2.130, 1.352], [2.528, 1.378], [2.526, 0.930], [2.522, 0.300]],
    glass: &[[1.735, 0.958], [2.150, 1.316], [2.490, 1.336], [2.490, 0.958]],
    door2: &[[2.532, 0.300], [2.536, 0.930], [2.538, 1.378], [3.1405, 1.352], [3.400, 0.960], [3.385, 0.760], [3.250, 0.560], [3.226, 0.300]],
    glass2: &[[2.578, 0.958], [2.578, 1.336], [3.105, 1.312], [3.335, 0.958]],
    quarter: &[],
    panes: [[0.690, 0.590], [0.670, 0.590]],
    arch: [[0.362, 0.0], [0.358, 0.02]],
    hub: 0.3185,
    flare: 0.0,
    crease: [0.80, 0.80, 0.80, 0.0],
    ridge: [0.40, 0.40, 0.0],
    skirt: 0.31213,
    gutter: 0.600,
    belt: 0.936,
};

fn skin(p: Vec3) -> f32 {
    LINES.skin(p)
}

const SHAPE: Body = Body {
    hull: Hull { skin, nose: 0.150 - AXLE, tail: 4.740 - AXLE, wide: 0.858, low: 0.215, high: 1.260 },
    axle: AXLE,
    rear: REAR,
    track: [1.420, 1.360],
    tyre: Tyre { r: 0.326, wide: 0.178, bead: 0.1800, hub: 0.316, blocks: false },
};

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    LINES.r(p)
}

const BONES: Frame = Frame {
    rail: [0.165, 0.470, 0.470],
    box_: [0.036, 0.056, 1.7],
    fire: 1.330,
    cowl: [1.480, 0.945],
    floor: 0.250,
    sill: [1.640, 3.180, 0.735, 0.290],
    kick: 3.080,
    bed: 0.480,
    end: 4.610,
    well: [4.130, 0.300, 0.160],
    tunnel: [0.130, 0.150, 0.110],
    seats: [2.080, 2.480],
    tower: [1.000, 0.545, 0.850],
    brace: [0.300, 0.330, 0.770, 0.600],
    hinge: &[[1.680, 0.300], [1.675, 0.640], [1.665, 0.930]],
    centre: &[[2.560, 0.300], [2.560, 0.660], [2.552, 0.950], [2.535, 1.340]],
    back: &[[3.200, 0.460], [3.300, 0.660], [3.440, 0.950], [3.330, 1.130], [3.180, 1.320]],
    pillar: &[[1.610, 0.950], [1.760, 1.090], [1.930, 1.220], [2.090, 1.325]],
    gutter: &[[2.070, 1.318], [2.350, 1.362], [2.700, 1.372], [3.050, 1.350], [3.220, 1.310]],
    bows: &[2.110, 2.660, 3.290],
    bow_wide: 0.590,
    arch: [0.372, 0.368],
    heavy: 0.96,
};

const ENGINE: Four = Four { at: Vec3::new(0.0, 0.430, -0.085), across: false, lean: 0.24, size: 1.0, cover: Finish::Alloy, iron: true };

const TRIM: Trim = Trim {
    inner: Finish::Black,
    casing: Finish::Leather,
    bright: Finish::Chrome,
    strip: [0.782, 0.872, 0.850, 0.0070],
    strip_: Finish::Chrome,
    handle: Finish::Black,
    handles: [[2.420, 0.800], [3.225, 0.800]],
    mirror: Some([1.800, 1.030]),
    mirror_: Finish::Chrome,
    winder: true,
    bars: &[],
    kg: 1.0,
    face: [0.790, 0.250],
    stern: [4.560, 0.740],
};

/// The band across the nose that grille and lamps fill, round both corners.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    square(Vec2::new(q.x, q.z), [-0.2, 0.556], [0.300, 0.803], 0.012)
}

fn stern(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [0.462, 0.596], [0.762, 0.782], 0.016) }
}

fn ends_of_it(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    let soft = plastic();
    b.stage = 9;
    // one black tray behind the whole face
    let tray = skin.keep(|p| face(p) - 0.006);
    b.sheet("lamp tray", tray.clone().map(|p| p - Vec3::new(p.x.signum() * 0.020 * ease(0.70, 0.78, p.x.abs()), 0.0, 0.050)).both(), Finish::Black, 2.5, 2.2, &soft);
    b.weld("lamp tray", "nose panel", 0.075, 0.08, 1.5);
    b.weld("lamp tray", "radiator support", 0.16, 0.10, 2.0);
    let on = "lamp tray";
    // grille: bars across a frame that leans with the nose, and the slanted band over it
    let bars = (0..15).fold(Mesh::default(), |g, i| { let z = 0.575 + 0.0152 * i as f32; g.with(&bead(&(0..=40).map(|j| o.nose(0.402 * (j as f32 / 20.0 - 1.0), z, -0.012)).collect::<Vec<_>>(), 0.0026, 0.0090, false)) });
    b.rides("grille bars", bars, Finish::Second, 1.0, on);
    b.rides("grille uprights", (-6..=6).fold(Mesh::default(), |g, i| { let y = 0.062 * i as f32; g.with(&bead(&[o.nose(y, 0.568, -0.020), o.nose(y, 0.680, -0.020), o.nose(y, 0.792, -0.020)], 0.0022, 0.0060, false)) }), Finish::Black, 0.4, on);
    let hoop: Vec<Vec3> = rim_of(&skin.keep(|p| { let q = r(p); if q.x > 0.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.6, 0.562], [0.414, 0.798], 0.008) } }).both(), 260);
    b.rides("grille frame", bead(&hoop, 0.0055, 0.0065, true), Finish::Chrome, 0.6, on);
    let slant = |t: f32, out: f32| o.nose(0.225 - 0.450 * t, 0.570 + 0.220 * t, out);
    b.rides("grille band", bead(&(0..=16).map(|i| slant(i as f32 / 16.0, 0.0015)).collect::<Vec<_>>(), 0.0095, 0.0035, false), Finish::Chrome, 0.2, on);
    // lamps
    let m = o.nose(0.534, 0.680, -0.012);
    let ahead = Vec3::new(0.02, 0.0, 1.0);
    b.rides("headlamp surround ~", Mesh::grid(16, 24, |s, t| o.nose(0.420 + 0.222 * t, 0.564 + 0.232 * s, -0.016)).flipped().drop(|p| Vec2::new(p.x - m.x, p.y - m.y).length() - 0.090).hem(0.002, 0.014, |_| true), Finish::Black, 0.4, on);
    fam::round_lamp(b, "headlamp", on, m, ahead, 0.088, 0.020, Finish::Chrome);
    let wrap = |a: f32, e: f32| skin.keep(|p| (face(p) + 0.004).max(a - r(p).y).max(r(p).y - e));
    let lens = wrap(0.650, 2.0);
    b.sheet("corner lamp ~", lens.clone().offset(0.0025).hem(0.002, 0.014, |_| true), Finish::AmberLens, 3.0, 0.5, &soft);
    b.weld("corner lamp ~", "front wing ~", 0.045, 0.06, 0.8);
    b.weld("corner lamp ~", on, 0.085, 0.08, 0.8);
    b.rides("corner lamp shell ~", lens.clone().map(|p| p + Vec3::new(-0.7, 0.0, -0.7) * 0.022), Finish::Steel, 0.2, "corner lamp ~");
    b.rides("corner lamp rim ~", bead(&rim_of(&lens.offset(0.003), 160), 0.0035, 0.0035, true), Finish::Chrome, 0.1, "corner lamp ~");

    // tail lamps: clear and amber over two reds, in a bright frame
    let glass = |y0: f32, y1: f32, z0: f32, z1: f32, out: f32| skin.keep(|p| { let q = r(p); if q.x < 4.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [y0, z0], [y1, z1], 0.004) } }).offset(out);
    let whole = glass(0.464, 0.760, 0.598, 0.780, 0.0);
    b.sheet("tail lamp ~", whole.clone().map(|p| p + Vec3::Z * 0.030).hem(0.002, 0.010, |_| true), Finish::Steel, 2.0, 1.1, &soft);
    b.weld("tail lamp ~", "tail panel", 0.055, 0.07, 1.5);
    for (n, y0, y1, z0, z1, f) in [("reversing lamp ~", 0.474, 0.594, 0.694, 0.770, Finish::LampGlass), ("tail turn lamp ~", 0.597, 0.750, 0.694, 0.770, Finish::AmberLens), ("tail red lamp ~", 0.474, 0.594, 0.608, 0.691, Finish::RedLens), ("brake lamp ~", 0.597, 0.750, 0.608, 0.691, Finish::RedLens)] {
        b.rides(n, glass(y0, y1, z0, z1, 0.012).hem(0.002, 0.014, |_| true), f, 0.15, "tail lamp ~");
    }
    b.rides("tail lamp frame ~", bead(&rim_of(&whole.offset(0.004), 160), 0.0075, 0.0070, true), Finish::Chrome, 0.3, "tail lamp ~");
    b.rides("lid bright strip", bead(&(0..=40).map(|i| o.tail(0.455 * (i as f32 / 20.0 - 1.0), 0.790, 0.0015)).collect::<Vec<_>>(), 0.0050, 0.0040, false), Finish::Chrome, 0.2, "boot lid");
    b.rides("lid lock", turned(o.tail(0.0, 0.715, 0.0), -Vec3::Z, &[[0.0, 0.017], [0.005, 0.016], [0.007, 0.009], [0.005, 0.0]], 32), Finish::Chrome, 0.1, "boot lid");
    b.rides("rear plate", boxed(o.tail(0.0, 0.650, 0.010), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, "boot lid");
    b.rides("rear plate holder", boxed(o.tail(0.0, 0.650, 0.004), [0.158, 0.082, 0.004], 0.003), Finish::Black, 0.2, "boot lid");
    b.rides("plate lamps", [-0.100f32, 0.100].iter().fold(Mesh::default(), |g, y| g.with(&boxed(o.tail(*y, 0.745, 0.012), [0.030, 0.007, 0.014], 0.004))), Finish::Chrome, 0.1, "boot lid");

    // bumpers: an aluminium blade in a thick black block
    b.stage = 10;
    let cut = [[-0.135, 0.072], [-0.020, 0.078], [0.000, 0.066], [0.004, 0.000], [0.000, -0.064], [-0.018, -0.074], [-0.060, -0.074]];
    let strips = [("upper pad", [0.0015, 0.040], [0.0330, 0.0110], Finish::Black), ("blade", [0.0045, -0.030], [0.0300, 0.0040], Finish::Alloy), ("edge", [0.0010, 0.004], [0.0035, 0.0070], Finish::Chrome)];
    saloon::bar(b, o, "front", &[[0.012, 0.0], [0.022, 0.40], [0.046, 0.70], [0.082, 0.835], [0.160, 0.884], [0.300, 0.892], [0.545, 0.892]], 0.482, &cut, Finish::Black, 3.0, 8.0, &strips);
    saloon::bar(b, o, "rear", &[[4.868, 0.0], [4.860, 0.40], [4.838, 0.70], [4.802, 0.825], [4.720, 0.872], [4.560, 0.882], [4.030, 0.880]], 0.500, &cut, Finish::Black, 3.0, 8.0, &strips);
    b.rides("front plate", boxed(c(-0.002, 0.0, 0.468), [0.152, 0.070, 0.0012], 0.001), Finish::White, 0.2, "front bumper cover");
    b.rides("front plate holder", boxed(c(0.004, 0.0, 0.468), [0.158, 0.076, 0.004], 0.003), Finish::Black, 0.2, "front bumper cover");
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.078, 0.0], [0.090, 0.40], [0.120, 0.62]], 0.475, [0.026, 0.052], 1.8, -0.042, "front rail ~", [0.150, 0.470]);
    fam::bumper(b, o, "rear", [[4.800, 0.0], [4.790, 0.40], [4.765, 0.60]], 0.492, [0.024, 0.048], 1.7, 0.036, "tail wall", [4.700, 0.450]);
    b.weld("front bumper cover", "front wing ~", 0.10, 0.09, 1.2);
    b.weld("rear bumper cover", "body side ~", 0.10, 0.09, 1.2);

    // mud flaps, filler lid, badge plates left blank, aerial
    b.stage = 10;
    for (n, x, on) in [("front mud flap ~", AXLE + 0.395, "front wing ~"), ("rear mud flap ~", REAR + 0.390, "body side ~")] {
        b.rides(n, Mesh::grid(14, 12, |s, t| c(x + 0.030 * s, 0.655 + 0.185 * t, 0.300 - 0.155 * s)).thick(0.005), Finish::Rubber, 0.5, on);
    }
    b.rides("filler lid", Mesh::grid(20, 24, |s, t| o.side(3.985 + 0.145 * (s - 0.5), 0.745 + 0.150 * (t - 0.5), 0.0022)).mirrored().hem(0.002, 0.004, |_| true), Finish::Paint, 0.3, "body side right");
    let foot = o.top(3.960, 0.755, 0.0);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.030, 0.760, -0.120), 0.0022).with(&blob(Vec3::new(0.013, 0.016, 0.013)).moved(foot)), Finish::Steel, 0.2, "body side left");
    b.rides("washer jets", [-0.28f32, 0.28].iter().fold(Mesh::default(), |g, y| g.with(&boxed(o.top(1.340, *y, 0.004), [0.012, 0.006, 0.010], 0.004))), Finish::Black, 0.05, "hood");
    let on = |x: f32, y: f32, out: f32| o.top(x, y, out);
    fam::wipers(b, "cowl louvre", &[
        [on(1.505, 0.420, 0.010), on(1.660, 0.070, 0.022), on(1.625, 0.300, 0.012), on(1.690, -0.110, 0.012)],
        [on(1.500, -0.130, 0.010), on(1.660, -0.450, 0.022), on(1.625, -0.210, 0.012), on(1.735, -0.590, 0.012)],
    ]);
}

const BAY: Bay = Bay {
    radiator: Vec3::new(0.0, 0.580, 0.620),
    half: [0.300, 0.190],
    fans: 1,
    hoses: [Vec3::new(0.110, 0.700, 0.150), Vec3::new(0.100, 0.440, 0.150)],
    battery: Vec3::new(0.590, 0.610, 0.480),
    air: Vec3::new(-0.530, 0.650, 0.400),
    inlet: Vec3::new(0.180, 0.620, 0.130),
    booster: Vec3::new(0.390, 0.760, -0.350),
    washer: Vec3::new(-0.610, 0.560, 0.130),
    coolant: Vec3::new(-0.590, 0.780, -0.180),
    fuses: Vec3::new(0.600, 0.790, -0.180),
};

fn works(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 4;
    fam::four(b, ENGINE);
    saloon::driveline(b, o, Vec3::new(0.0, 0.425, ENGINE.at.z - 0.225), 0.780, 42.0, o.hub(true) * Vec3::new(0.0, 1.0, 1.0) + Vec3::Z * 0.160);
    fam::bay(b, &BAY);
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.985, 0.380, 0.255), c(1.220, 0.410, 0.260)], c(0.820, 0.0, 0.280), 0.132);
    saloon::front_beam(b, o, &BONES, 1.000, 0.250);
    fam::live_axle(b, o, &BONES, 0.140);
    b.stage = 4;
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(1.300, -0.180, 0.225), c(1.600, -0.170, 0.215), c(2.900, -0.200, 0.215), c(3.350, -0.260, 0.300), c(3.700, -0.300, 0.440), c(4.000, -0.420, 0.330)], 0.024, None, [c(4.040, -0.560, 0.315), c(4.420, -0.560, 0.315)], [0.095, 0.070], &[c(4.440, -0.560, 0.315), c(4.640, -0.565, 0.305), c(4.800, -0.565, 0.285)]);
    b.inner("front silencer", turned(c(2.200, -0.185, 0.215), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.055], [0.02, 0.062], [0.42, 0.062], [0.44, 0.055], [0.44, 0.0]], 32), Finish::Steel, 5.0, "exhaust");
    b.bolt_once("silencer", "rear rail right", c(4.200, -0.540, 0.380), 3.0);
    b.bolt_once("exhaust pipe", "front floor", c(1.700, -0.170, 0.240), 3.0);
    fam::tank(b, c(4.120, 0.110, 0.300), [0.350, 0.080, 0.170], c(3.990, -0.780, 0.745), 48.0);
    b.bolt("fuel tank", "boot floor", c(4.120, 0.300, 0.400), 12.0);
    let (rim, dome) = crate::works::steel_wheel(0.1800, 0.070, 10, [0.0150, 0.0230], 5);
    fam::wheels(b, o, "rear axle", &rim, Finish::Silver, &[("cap", &dome, Finish::Chrome)], [8.5, 8.0]);
    b.stage = 5;
    b.lump("spare wheel", Tyre { r: 0.310, wide: 0.150, bead: 0.1800, hub: 0.310, blocks: false }.mesh().with(&rim).turned(bevy_math::Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.84, p.y * 0.8, p.z * 0.84)).moved(c(4.130, 0.0, 0.415)), Finish::Tyre, 13.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(4.130, 0.180, 0.350), 6.0);
}

const ROOM: Room = Room {
    dash: [1.880, 0.950, 0.690],
    binnacle: [0.205, 0.045],
    dials: &[[-0.095, 0.0, 0.046], [0.095, 0.0, 0.046], [0.0, -0.004, 0.034]],
    wood: Some(Finish::Wood),
    dash_: Finish::Carpet,
    chair: Chair { x: 2.270, y: 0.365, h: 0.545, floor: 0.285, wide: 0.262, tall: 0.590, bolster: 0.026, ribs: 0.004, cloth: Finish::Leather },
    bench: [3.030, 0.560, 0.450, 0.420, 0.590],
    wheel: [2.067, 0.885, 0.200, 0.42],
    spokes: &[0.30, PI - 0.30, -0.45, PI + 0.45],
    pad: [0.092, 0.060],
    ladder: true,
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
