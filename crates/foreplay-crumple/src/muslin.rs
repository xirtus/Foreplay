// SPDX-License-Identifier: MPL-2.0
//! Muslin: the small upright saloon of 1970 that put a whole union on wheels. Two round lamps in
//! bright rings, a barred grille between them, thin chrome bumpers, a small iron four along the car
//! and a live axle. Chambray is the same car fifteen years on, with a square face.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim as Colours, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim, patch};
use crate::shape::Mesh;
use crate::works::{Hull, bead, rim_of};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "muslin",
    trim: Colours { paint: [0.205, 0.300, 0.105], second: [0.030, 0.030, 0.032], metal: 0.0, seats: [0.240, 0.120, 0.045], carpet: [0.028, 0.030, 0.034] },
    weighs: 955.0,
    drives: Drives { low: false, top_speed: 39.0, to_sixty: 19.0, grip: 0.80, front_drive: 0.0, redline_rpm: 6000.0, drag_area: 0.98, spring: 22_000.0 },
    make,
};

const AXLE: f32 = 0.660;
const REAR: f32 = 3.084;

pub(crate) const LINES: Lines = Lines {
    axle: AXLE,
    rear: REAR,
    deck: &[[0.06, 0.850], [0.12, 0.862], [0.30, 0.880], [0.60, 0.904], [0.95, 0.930], [1.15, 0.948], [1.30, 0.956], [2.30, 0.956], [3.05, 0.956], [3.25, 0.950], [3.60, 0.932], [3.85, 0.908], [3.95, 0.890], [4.02, 0.870]],
    roof: &[[1.52, 1.378], [1.70, 1.412], [1.95, 1.434], [2.25, 1.440], [2.55, 1.430], [2.78, 1.402], [2.95, 1.362]],
    crown: [0.024, 0.030],
    screen: [[1.185, 0.952], [1.640, 1.392]],
    back: [[3.170, 0.950], [2.850, 1.385]],
    bend: [0.050, 0.045],
    half: &[[0.05, 0.742], [0.40, 0.772], [0.90, 0.794], [1.60, 0.800], [2.50, 0.800], [3.10, 0.792], [3.60, 0.772], [4.00, 0.742]],
    lean: &[[0.20, -0.076], [0.30, -0.030], [0.44, -0.004], [0.62, 0.004], [0.76, 0.000], [0.86, -0.014], [0.92, -0.030], [1.15, -0.090], [1.42, -0.176]],
    nose: &[[0.20, 0.200], [0.34, 0.130], [0.48, 0.105], [0.58, 0.096], [0.82, 0.070], [0.90, 0.074]],
    tail: &[[0.20, 3.880], [0.34, 3.950], [0.50, 3.980], [0.70, 3.995], [0.86, 3.985], [0.95, 3.970]],
    sweep: [0.028, 0.030],
    round: [0.034, 0.050, 0.026],
    hood: [0.074, 1.090, 0.690, 0.690, 0.838],
    lid: [3.255, 0.640, 0.560],
    door: &[[1.300, 0.320], [1.294, 0.895], [1.320, 0.950], [1.705, 1.352], [2.152, 1.378], [2.152, 0.895], [2.150, 0.320]],
    glass: &[[1.390, 0.920], [1.724, 1.312], [2.118, 1.336], [2.118, 0.920]],
    door2: &[[2.158, 0.320], [2.160, 0.895], [2.162, 1.378], [2.680, 1.356], [2.850, 0.930], [2.840, 0.740], [2.775, 0.560], [2.760, 0.320]],
    glass2: &[[2.200, 0.920], [2.200, 1.336], [2.650, 1.316], [2.795, 0.920]],
    quarter: &[],
    panes: [[0.650, 0.560], [0.620, 0.545]],
    arch: [[0.322, 0.0], [0.3185, 0.05]],
    hub: 0.286,
    flare: 0.0,
    crease: [0.80, 0.80, 0.80, 0.0],
    ridge: [0.40, 0.40, 0.0],
    skirt: 0.28028,
    gutter: 0.555,
    belt: 0.900,
};

fn skin(p: Vec3) -> f32 {
    LINES.skin(p)
}

const SHAPE: Body = Body {
    hull: Hull { skin, nose: 0.062 - AXLE, tail: 4.005 - AXLE, wide: 0.806, low: 0.220, high: 1.240 },
    axle: AXLE,
    rear: REAR,
    track: [1.349, 1.305],
    tyre: TYRE,
};

pub(crate) const TYRE: Tyre = Tyre { r: 0.292, wide: 0.157, bead: 0.1650, hub: 0.284, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    LINES.r(p)
}

pub(crate) const BONES: Frame = Frame {
    rail: [0.095, 0.420, 0.450],
    box_: [0.032, 0.050, 1.6],
    fire: 1.010,
    cowl: [1.150, 0.912],
    floor: 0.245,
    sill: [1.310, 2.740, 0.690, 0.290],
    kick: 2.590,
    bed: 0.460,
    end: 3.880,
    well: [3.480, 0.290, 0.150],
    tunnel: [0.130, 0.140, 0.110],
    seats: [1.700, 2.060],
    tower: [0.700, 0.500, 0.820],
    brace: [0.215, 0.330, 0.765, 0.560],
    hinge: &[[1.345, 0.320], [1.340, 0.640], [1.325, 0.892]],
    centre: &[[2.180, 0.320], [2.182, 0.660], [2.176, 0.920], [2.162, 1.340]],
    back: &[[2.720, 0.440], [2.800, 0.640], [2.900, 0.925], [2.830, 1.120], [2.730, 1.320]],
    pillar: &[[1.285, 0.910], [1.400, 1.060], [1.530, 1.200], [1.660, 1.325]],
    gutter: &[[1.645, 1.318], [1.920, 1.364], [2.240, 1.374], [2.540, 1.356], [2.750, 1.312]],
    bows: &[1.690, 2.220, 2.800],
    bow_wide: 0.545,
    arch: [0.332, 0.328],
    heavy: 0.80,
};

const ENGINE: Four = Four { at: Vec3::new(0.0, 0.420, -0.020), across: false, lean: 0.10, size: 0.86, cover: Finish::Alloy, iron: true };

pub(crate) const TRIM: Trim = Trim {
    inner: Finish::Black,
    casing: Finish::Leather,
    bright: Finish::Chrome,
    strip: [0.350, 0.350, 0.350, 0.0070],
    strip_: Finish::Chrome,
    handle: Finish::Chrome,
    handles: [[2.040, 0.800], [2.680, 0.800]],
    mirror: Some([1.480, 0.985]),
    mirror_: Finish::Chrome,
    winder: true,
    bars: &[],
    kg: 0.80,
    face: [0.728, 0.150],
    stern: [3.840, 0.700],
};

const LAMP: Vec2 = Vec2::new(0.628, 0.708);

/// The grille, and a round hole for each lamp at its ends.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.35 { return 1.0; }
    let f = Vec2::new(q.y, q.z);
    square(f, [-0.4, 0.612], [0.560, 0.790], 0.010).min(f.distance(LAMP) - 0.092)
}

fn stern(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.7 { 1.0 } else { square(Vec2::new(q.y, q.z), [0.590, 0.610], [0.694, 0.800], 0.014) }
}

fn ends_of_it(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    saloon::tray(b, skin, face, 0.760);
    let on = "lamp tray";
    let bars = (0..9).fold(Mesh::default(), |g, i| { let z = 0.628 + 0.0184 * i as f32; let w = 0.542; g.with(&bead(&(0..=30).map(|j| o.nose(w * (j as f32 / 15.0 - 1.0), z, -0.006)).collect::<Vec<_>>(), 0.0022, 0.0080, false)) });
    b.rides("grille bars", bars, Finish::Chrome, 0.8, on);
    b.rides("grille uprights", (-4..=4).fold(Mesh::default(), |g, i| { let y = 0.120 * i as f32; g.with(&bead(&[o.nose(y, 0.616, -0.012), o.nose(y, 0.690, -0.012), o.nose(y, 0.784, -0.012)], 0.0030, 0.0060, false)) }), Finish::Black, 0.3, on);
    let hoop: Vec<Vec3> = rim_of(&skin.keep(|p| { let q = r(p); if q.x > 0.35 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.6, 0.614], [0.545, 0.788], 0.008) } }).both(), 240);
    b.rides("grille frame", bead(&hoop, 0.0050, 0.0060, true), Finish::Chrome, 0.5, on);
    b.rides("grille shield", boxed(o.nose(0.0, 0.702, 0.004), [0.024, 0.036, 0.005], 0.004), Finish::Chrome, 0.1, on);
    let m = o.nose(LAMP.x, LAMP.y, 0.004);
    let ahead = Vec3::new(0.02, 0.0, 1.0);
    fam::round_lamp(b, "headlamp", on, m, ahead, 0.086, 0.022, Finish::Chrome);
    b.rides("headlamp rim ~", turned(m - Vec3::Z * 0.004, ahead, &[[-0.020, 0.104], [0.000, 0.106], [0.010, 0.102], [0.015, 0.095], [0.010, 0.089]], 80), Finish::Chrome, 0.4, on);
    b.rides("turn lamp ~", patch(o, false, [0.570, 0.690], [0.546, 0.592], 0.012).hem(0.003, 0.014, |_| true), Finish::AmberLens, 0.1, "nose panel");
    b.rides("turn lamp rim ~", bead(&rim_of(&patch(o, false, [0.566, 0.694], [0.542, 0.596], 0.003), 80), 0.0030, 0.0040, true), Finish::Chrome, 0.1, "nose panel");
    b.rides("side lamp ~", turned(o.side(0.420, 0.735, 0.0), Vec3::X, &[[0.0, 0.020], [0.006, 0.019], [0.013, 0.012], [0.015, 0.0]], 32), Finish::AmberLens, 0.05, "front wing ~");

    let lens = skin.keep(|p| stern(p) + 0.003);
    saloon::lens(b, "tail lamp ~", &lens, Vec3::Z * 0.026, Finish::RedLens, &[("tail panel", 0.050)]);
    b.rides("tail turn lamp ~", patch(o, true, [0.596, 0.688], [0.735, 0.794], 0.0045), Finish::AmberLens, 0.05, "tail lamp ~");
    bright_ends(b, o, [0.004, 4.066], 0.470);
    saloon::plate(b, "rear", o.tail(0.0, 0.650, 0.006), "boot lid");
    saloon::plate(b, "front", c(0.030, 0.0, 0.395), "front bumper cover");
    b.rides("reversing lamp", boxed(o.tail(0.300, 0.585, 0.010), [0.040, 0.020, 0.010], 0.008), Finish::White, 0.1, "boot lid");
    saloon::sundries(b, o, &LINES, 0.780, 0.742, [0.900, 0.710]);
}

/// Thin chrome bumpers with a pair of uprights each.
fn bright_ends(b: &mut Bench, o: &Body, x: [f32; 2], z: f32) {
    b.stage = 10;
    let [f, e] = x;
    let cut = [[-0.030, 0.046], [-0.008, 0.040], [0.002, 0.018], [0.004, 0.000], [0.002, -0.018], [-0.008, -0.040], [-0.030, -0.046]];
    let line = |s: f32, x: f32| [[x, 0.0], [x + 0.008 * s, 0.40], [x + 0.030 * s, 0.64], [x + 0.075 * s, 0.775], [x + 0.150 * s, 0.814], [x + 0.300 * s, 0.822]];
    saloon::bar(b, o, "front", &line(1.0, f + 0.006), z, &cut, Finish::Chrome, 1.6, 4.5, &[]);
    saloon::bar(b, o, "rear", &line(-1.0, e), z + 0.010, &cut, Finish::Chrome, 1.6, 4.5, &[]);
    for (end, s, x) in [("front", 1.0f32, f + 0.010), ("rear", -1.0, e - 0.004)] {
        b.rides(&format!("{end} bumper guard ~"), boxed(o.c(x, 0.350, z) + Vec3::Z * 0.003 * s, [0.020, 0.080, 0.020], 0.014), Finish::Chrome, 0.7, &format!("{end} bumper cover"));
        b.rides(&format!("{end} bumper guard pad ~"), boxed(o.c(x, 0.350, z) + Vec3::Z * 0.016 * s, [0.009, 0.066, 0.012], 0.007), Finish::Black, 0.2, &format!("{end} bumper cover"));
    }
    irons(b, o, x, z);
}

/// The steel behind either pair of bumpers.
pub(crate) fn irons(b: &mut Bench, o: &Body, x: [f32; 2], z: f32) {
    let [f, e] = x;
    b.stage = 8;
    fam::bumper(b, o, "front", [[f + 0.058, 0.0], [f + 0.066, 0.36], [f + 0.092, 0.56]], z - 0.010, [0.020, 0.040], 1.5, -0.034, "front rail ~", [0.095, 0.420]);
    fam::bumper(b, o, "rear", [[e - 0.056, 0.0], [e - 0.064, 0.36], [e - 0.088, 0.54]], z, [0.020, 0.040], 1.4, 0.032, "tail wall", [3.970, 0.420]);
    b.weld("front bumper cover", "front wing ~", 0.12, 0.09, 1.0);
    b.weld("rear bumper cover", "body side ~", 0.12, 0.09, 1.0);
}

pub(crate) const BAY: Bay = Bay {
    radiator: Vec3::new(0.0, 0.570, 0.410),
    half: [0.270, 0.180],
    fans: 1,
    hoses: [Vec3::new(0.095, 0.660, 0.200), Vec3::new(0.090, 0.420, 0.180)],
    battery: Vec3::new(-0.530, 0.620, 0.280),
    air: Vec3::new(-0.440, 0.700, 0.040),
    inlet: Vec3::new(0.150, 0.590, 0.140),
    booster: Vec3::new(0.340, 0.760, -0.330),
    washer: Vec3::new(0.540, 0.600, 0.220),
    coolant: Vec3::new(-0.540, 0.740, -0.180),
    fuses: Vec3::new(0.540, 0.780, -0.200),
};

pub(crate) fn works(b: &mut Bench, o: &Body, cap: bool) {
    b.stage = 4;
    fam::four(b, ENGINE);
    saloon::driveline(b, o, Vec3::new(0.0, 0.415, ENGINE.at.z - 0.195), 0.680, 24.0, o.hub(true) * Vec3::new(0.0, 1.0, 1.0) + Vec3::Z * 0.160);
    fam::bay(b, &BAY);
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.690, 0.330, 0.245), c(0.880, 0.360, 0.250)], c(0.590, 0.0, 0.270), 0.127);
    saloon::front_beam(b, o, &BONES, 0.700, 0.250);
    fam::live_axle(b, o, &BONES, 0.125);
    b.stage = 4;
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(0.980, -0.170, 0.225), c(1.250, -0.170, 0.210), c(2.450, -0.180, 0.210), c(2.840, -0.240, 0.290), c(3.1405, -0.270, 0.410), c(3.380, -0.360, 0.310)], 0.021, None, [c(3.400, -0.480, 0.300), c(3.720, -0.480, 0.300)], [0.085, 0.062], &[c(3.740, -0.480, 0.300), c(3.880, -0.485, 0.290), c(4.010, -0.485, 0.272)]);
    b.inner("front silencer", turned(c(1.750, -0.175, 0.210), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.050], [0.02, 0.056], [0.34, 0.056], [0.36, 0.050], [0.36, 0.0]], 32), Finish::Steel, 4.0, "exhaust");
    b.bolt_once("silencer", "rear rail right", c(3.540, -0.470, 0.360), 3.0);
    b.bolt_once("exhaust pipe", "front floor", c(1.300, -0.170, 0.235), 3.0);
    fam::tank(b, c(3.500, -0.460, 0.560), [0.110, 0.120, 0.210], c(3.360, -0.725, 0.800), 32.0);
    b.bolt_once("fuel tank", "boot floor", c(3.500, -0.440, 0.450), 12.0);
    b.bolt_once("fuel tank", "boot floor", c(3.400, -0.440, 0.450), 12.0);
    let (rim, dome) = crate::works::steel_wheel(0.1650, 0.064, 12, [0.0110, 0.0170], 4);
    let nave = turned(Vec3::X * 0.040, Vec3::X, &[[0.0, 0.036], [0.010, 0.035], [0.014, 0.028], [0.0155, 0.0]], 48);
    fam::wheels(b, o, "rear axle", &rim, Finish::Silver, &[("cap", if cap { &dome } else { &nave }, if cap { Finish::Chrome } else { Finish::Black })], [6.5, 6.0]);
    b.stage = 5;
    b.lump("spare wheel", Tyre { r: 0.285, wide: 0.140, bead: 0.1650, hub: 0.285, blocks: false }.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.88, p.y * 0.8, p.z * 0.88)).moved(c(3.480, 0.0, 0.390)), Finish::Tyre, 10.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.480, 0.150, 0.330), 6.0);
}

pub(crate) const ROOM: Room = Room {
    dash: [1.510, 0.920, 0.650],
    binnacle: [0.180, 0.034],
    dials: &[[-0.085, 0.0, 0.040], [0.085, 0.0, 0.040], [0.0, -0.006, 0.026]],
    wood: Some(Finish::Steel),
    dash_: Finish::Carpet,
    chair: Chair { x: 1.860, y: 0.320, h: 0.530, floor: 0.285, wide: 0.240, tall: 0.480, bolster: 0.010, ribs: 0.006, cloth: Finish::Leather },
    bench: [2.520, 0.540, 0.440, 0.400, 0.540],
    wheel: [1.665, 0.860, 0.200, 0.46],
    spokes: &[-0.12, PI + 0.12],
    pad: [0.052, 0.044],
    ladder: false,
    column: false,
    clutch: true,
    cloth: Finish::Leather,
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    works(&mut b, &SHAPE, true);
    saloon::inside(&mut b, &SHAPE, &LINES, &BONES, &ROOM);
    let skin = saloon::panels(&mut b, &SHAPE, &LINES, &TRIM, face, stern, |_| 0.0);
    ends_of_it(&mut b, &skin);
    saloon::joints(&mut b, &SHAPE, &LINES, &BONES, &BAY);
    saloon::weigh(&mut b, CAR.weighs);
    b.done()
}
