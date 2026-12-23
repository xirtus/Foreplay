// SPDX-License-Identifier: MPL-2.0
//! Gabardine: the big square American saloon of 1990, the last of its shape. Four oblong lamps
//! over amber strips, a bright egg-crate grille, chrome bumpers you could sit on, an iron vee-eight
//! and a live axle under five and a third metres of car.

use crate::family::{self as fam, Bay, Body, Chair, Frame, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim as Colours, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim, patch};
use crate::shape::Mesh;
use crate::works::{Hull, bead, rim_of};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "gabardine",
    trim: Colours { paint: [0.012, 0.034, 0.036], second: [0.020, 0.022, 0.024], metal: 0.45, seats: [0.075, 0.105, 0.115], carpet: [0.022, 0.032, 0.036] },
    weighs: 1740.0,
    drives: Drives { low: false, top_speed: 50.0, to_sixty: 11.0, grip: 0.82, front_drive: 0.0, redline_rpm: 4800.0, drag_area: 1.08, spring: 30_000.0 },
    make,
};

const AXLE: f32 = 1.020;
const REAR: f32 = 3.923;

const LINES: Lines = Lines {
    axle: AXLE,
    rear: REAR,
    deck: &[[0.14, 0.846], [0.24, 0.866], [0.50, 0.886], [1.00, 0.920], [1.50, 0.956], [1.78, 0.982], [1.95, 0.990], [3.00, 0.990], [4.00, 0.992], [4.30, 0.985], [4.70, 0.970], [5.10, 0.946], [5.24, 0.928], [5.32, 0.905]],
    roof: &[[2.22, 1.352], [2.42, 1.386], [2.75, 1.408], [3.20, 1.413], [3.65, 1.404], [3.95, 1.380], [4.15, 1.340]],
    crown: [0.022, 0.028],
    screen: [[1.850, 0.988], [2.350, 1.366]],
    back: [[4.340, 0.986], [4.000, 1.366]],
    bend: [0.080, 0.030],
    half: &[[0.10, 0.930], [0.60, 0.950], [1.20, 0.964], [2.50, 0.970], [3.60, 0.968], [4.40, 0.956], [5.00, 0.936], [5.30, 0.918]],
    lean: &[[0.18, -0.070], [0.30, -0.020], [0.42, 0.002], [0.60, 0.006], [0.76, 0.000], [0.88, -0.012], [0.95, -0.034], [1.15, -0.110], [1.40, -0.205]],
    nose: &[[0.20, 0.290], [0.34, 0.205], [0.50, 0.180], [0.62, 0.170], [0.84, 0.150], [0.92, 0.152]],
    tail: &[[0.20, 5.080], [0.34, 5.180], [0.50, 5.215], [0.70, 5.225], [0.86, 5.218], [0.96, 5.200]],
    sweep: [0.030, 0.026],
    round: [0.030, 0.042, 0.022],
    hood: [0.150, 1.760, 0.860, 0.850, 0.836],
    lid: [4.440, 0.800, 0.660],
    door: &[[1.930, 0.310], [1.925, 0.930], [1.970, 0.990], [2.415, 1.334], [2.905, 1.358], [2.905, 0.930], [2.900, 0.310]],
    glass: &[[2.030, 0.962], [2.430, 1.296], [2.868, 1.314], [2.868, 0.962]],
    door2: &[[2.912, 0.310], [2.916, 0.930], [2.918, 1.358], [3.640, 1.342], [3.780, 0.960], [3.740, 0.760], [3.590, 0.560], [3.560, 0.310]],
    glass2: &[[2.956, 0.962], [2.956, 1.314], [3.602, 1.300], [3.720, 0.962]],
    quarter: &[],
    panes: [[0.790, 0.660], [0.740, 0.640]],
    arch: [[0.372, 0.0], [0.366, 0.06]],
    hub: 0.334,
    flare: 0.0,
    crease: [0.80, 0.80, 0.80, 0.0],
    ridge: [0.40, 0.40, 0.0],
    skirt: 0.32732,
    gutter: 0.680,
    belt: 0.940,
};

fn skin(p: Vec3) -> f32 {
    LINES.skin(p)
}

const SHAPE: Body = Body {
    hull: Hull { skin, nose: 0.145 - AXLE, tail: 5.235 - AXLE, wide: 0.976, low: 0.225, high: 1.260 },
    axle: AXLE,
    rear: REAR,
    track: [1.580, 1.575],
    tyre: Tyre { r: 0.341, wide: 0.215, bead: 0.1905, hub: 0.330, blocks: false },
};

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    LINES.r(p)
}

const BONES: Frame = Frame {
    rail: [0.170, 0.520, 0.480],
    box_: [0.050, 0.078, 3.4],
    fire: 1.690,
    cowl: [1.830, 0.950],
    floor: 0.255,
    sill: [1.950, 3.520, 0.850, 0.295],
    kick: 3.400,
    bed: 0.490,
    end: 5.080,
    well: [4.620, 0.330, 0.160],
    tunnel: [0.140, 0.170, 0.130],
    seats: [2.420, 2.820],
    tower: [1.060, 0.610, 0.850],
    brace: [0.310, 0.340, 0.790, 0.680],
    hinge: &[[1.970, 0.310], [1.965, 0.640], [1.955, 0.930]],
    centre: &[[2.940, 0.310], [2.940, 0.660], [2.932, 0.950], [2.915, 1.320]],
    back: &[[3.530, 0.460], [3.640, 0.660], [3.810, 0.950], [3.790, 1.130], [3.720, 1.300]],
    pillar: &[[1.950, 0.950], [2.120, 1.090], [2.260, 1.205], [2.380, 1.300]],
    gutter: &[[2.370, 1.294], [2.720, 1.338], [3.100, 1.346], [3.500, 1.334], [3.760, 1.296]],
    bows: &[2.400, 3.080, 3.930],
    bow_wide: 0.660,
    arch: [0.382, 0.376],
    heavy: 1.12,
};

const TRIM: Trim = Trim {
    inner: Finish::Black,
    casing: Finish::Leather,
    bright: Finish::Chrome,
    strip: [0.352, 0.352, 0.352, 0.0260],
    strip_: Finish::Alloy,
    handle: Finish::Chrome,
    handles: [[2.790, 0.840], [3.590, 0.840]],
    mirror: Some([2.120, 1.045]),
    mirror_: Finish::Chrome,
    winder: false,
    bars: &[],
    kg: 1.08,
    face: [0.900, 0.250],
    stern: [5.040, 0.900],
};

/// The band across the nose: grille in the middle, lamps outside it, round both corners.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    square(Vec2::new(q.x, q.z), [-0.2, 0.580], [0.300, 0.822], 0.010)
}

fn stern(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.9 { 1.0 } else { square(Vec2::new(q.z, -(q.x - 5.120).max(0.0) + if q.y > 0.725 { 0.0 } else { 0.725 - q.y }), [0.575, -0.3], [0.850, 0.0], 0.010).max(5.120 - q.x) }
}

fn ends_of_it(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    saloon::tray(b, skin, face, 0.930);
    let on = "lamp tray";
    // egg crate
    let w = 0.462;
    let across = (0..11).fold(Mesh::default(), |g, i| { let z = 0.602 + 0.0200 * i as f32; g.with(&bead(&(0..=30).map(|j| o.nose(w * (j as f32 / 15.0 - 1.0), z, -0.008)).collect::<Vec<_>>(), 0.0016, 0.0100, false)) });
    let down = (-22..=22).fold(Mesh::default(), |g, i| { let y = 0.0205 * i as f32; g.with(&bead(&[o.nose(y, 0.590, -0.010), o.nose(y, 0.700, -0.010), o.nose(y, 0.812, -0.010)], 0.0014, 0.0095, false)) });
    b.rides("grille bars", across, Finish::Chrome, 1.0, on);
    b.rides("grille uprights", down, Finish::Chrome, 0.8, on);
    let hoop: Vec<Vec3> = rim_of(&skin.keep(|p| { let q = r(p); if q.x > 0.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.6, 0.586], [w + 0.008, 0.817], 0.006) } }).both(), 280);
    b.rides("grille frame", bead(&hoop, 0.0075, 0.0080, true), Finish::Chrome, 0.8, on);
    b.rides("grille brow", bead(&(0..=30).map(|j| o.nose(0.470 * (j as f32 / 15.0 - 1.0), 0.820, 0.004)).collect::<Vec<_>>(), 0.0110, 0.0090, false), Finish::Chrome, 0.6, on);
    // two lamps a side over an amber strip
    saloon::square_lamp(b, o, "headlamp", on, [0.496, 0.672], [0.684, 0.806]);
    saloon::square_lamp(b, o, "main headlamp", on, [0.686, 0.862], [0.684, 0.806]);
    b.rides("lamp surround ~", patch(o, false, [0.482, 0.876], [0.586, 0.816], -0.016).drop(|p| (square(Vec2::new(p.x, p.y), [0.498, 0.686], [0.670, 0.804], 0.004)).min(square(Vec2::new(p.x, p.y), [0.688, 0.686], [0.860, 0.804], 0.004))), Finish::Steel, 0.5, on);
    b.rides("turn lamp ~", patch(o, false, [0.492, 0.866], [0.600, 0.668], -0.002).hem(0.002, 0.012, |_| true), Finish::AmberLens, 0.3, on);
    b.rides("turn lamp back ~", patch(o, false, [0.494, 0.864], [0.602, 0.666], -0.014), Finish::Steel, 0.1, on);
    let wrap = skin.keep(|p| (face(p) + 0.005).max(0.874 - r(p).y));
    saloon::lens(b, "corner lamp ~", &wrap, Vec3::new(-0.7, 0.0, -0.7) * 0.022, Finish::AmberLens, &[("front wing ~", 0.045), (on, 0.085)]);

    // tail: tall red lamps wrapped round the corners, a bright panel between them
    let red = skin.keep(|p| stern(p) + 0.004);
    saloon::lens(b, "tail lamp ~", &red, Vec3::new(-0.6, 0.0, 0.8) * 0.026, Finish::RedLens, &[("body side ~", 0.050), ("tail panel", 0.050)]);
    b.rides("reversing lamp ~", patch(o, true, [0.752, 0.850], [0.594, 0.654], 0.0045), Finish::White, 0.1, "tail lamp ~");
    b.rides("tail lamp bars ~", (1..5).fold(Mesh::default(), |g, i| { let z = 0.654 + 0.046 * i as f32 - 0.023; g.with(&bead(&(0..=20).map(|j| o.tail(0.735 + 0.135 * j as f32 / 20.0, z, 0.003)).collect::<Vec<_>>(), 0.0020, 0.0030, false)) }), Finish::RedLens, 0.1, "tail lamp ~");
    b.rides("lid bright panel", patch(o, true, [-0.710, 0.710], [0.668, 0.708], 0.0035).hem(0.002, 0.004, |_| true), Finish::Alloy, 0.6, "boot lid");
    b.rides("lid bright strip", bead(&(0..=40).map(|i| o.tail(0.712 * (i as f32 / 20.0 - 1.0), 0.862, 0.0015)).collect::<Vec<_>>(), 0.0050, 0.0040, false), Finish::Chrome, 0.2, "boot lid");
    saloon::plate(b, "rear", o.tail(0.0, 0.782, 0.006), "boot lid");
    b.stage = 10;
    let brake = o.top(4.200, 0.0, 0.0);
    b.rides("third brake lamp", boxed(brake + Vec3::new(0.0, 0.050, 0.030), [0.110, 0.022, 0.020], 0.008), Finish::RedLens, 0.2, "parcel shelf");

    // bumpers: deep chrome with a rubber strip, and two uprights
    let cut = [[-0.115, 0.084], [-0.030, 0.092], [-0.004, 0.078], [0.004, 0.040], [0.002, -0.010], [-0.010, -0.066], [-0.034, -0.090], [-0.080, -0.094]];
    let strips = [("rubber strip", [0.0055, 0.020], [0.0200, 0.0075], Finish::Black)];
    saloon::bar(b, o, "front", &[[0.010, 0.0], [0.018, 0.50], [0.040, 0.80], [0.080, 0.945], [0.170, 0.992], [0.320, 0.998], [0.600, 0.998]], 0.478, &cut, Finish::Chrome, 2.6, 15.0, &strips);
    saloon::bar(b, o, "rear", &[[5.349, 0.0], [5.341, 0.50], [5.322, 0.78], [5.282, 0.920], [5.190, 0.970], [5.040, 0.984], [4.350, 0.990]], 0.488, &cut, Finish::Chrome, 2.6, 15.0, &strips);
    for (end, s, x) in [("front", 1.0f32, 0.018f32), ("rear", -1.0, 5.341)] {
        b.rides(&format!("{end} bumper guard ~"), boxed(c(x, 0.330, 0.480) + Vec3::Z * 0.006 * s, [0.030, 0.092, 0.020], 0.014), Finish::Black, 0.9, &format!("{end} bumper cover"));
    }
    saloon::plate(b, "front", c(0.004, 0.0, 0.462), "front bumper cover");
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.080, 0.0], [0.092, 0.45], [0.125, 0.70]], 0.475, [0.028, 0.056], 2.2, -0.042, "front rail ~", [0.150, 0.520]);
    fam::bumper(b, o, "rear", [[5.280, 0.0], [5.270, 0.45], [5.245, 0.70]], 0.484, [0.026, 0.052], 2.0, 0.036, "tail wall", [5.180, 0.500]);
    b.weld("front bumper cover", "front wing ~", 0.12, 0.09, 1.4);
    b.weld("rear bumper cover", "body side ~", 0.12, 0.09, 1.4);

    b.stage = 10;
    saloon::lips(b, o, &LINES, Finish::Chrome);
    b.rides("belt strip ~", bead(&(0..=60).map(|i| o.side(2.030 + 1.670 * i as f32 / 60.0, 0.946, 0.002)).collect::<Vec<_>>(), 0.0055, 0.0050, false), Finish::Chrome, 0.4, "front door ~");
    let ornament = o.top(0.235, 0.0, 0.0);
    b.rides("hood ornament", boxed(ornament + Vec3::Y * 0.030, [0.004, 0.026, 0.014], 0.0035).with(&boxed(ornament + Vec3::Y * 0.003, [0.010, 0.004, 0.024], 0.0035)), Finish::Chrome, 0.1, "hood");
    b.rides("filler door", Mesh::grid(20, 24, |s, t| o.side(4.480 + 0.150 * (s - 0.5), 0.760 + 0.140 * (t - 0.5), 0.0022)).mirrored().hem(0.002, 0.004, |_| true), Finish::Paint, 0.3, "body side right");
    saloon::sundries(b, o, &LINES, 0.835, 0.866, [1.500, -0.880]);
}

const BAY: Bay = Bay {
    radiator: Vec3::new(0.0, 0.590, 0.640),
    half: [0.360, 0.200],
    fans: 1,
    hoses: [Vec3::new(0.100, 0.690, 0.330), Vec3::new(-0.110, 0.420, 0.330)],
    battery: Vec3::new(-0.680, 0.640, 0.480),
    air: Vec3::new(0.640, 0.660, 0.420),
    inlet: Vec3::new(0.190, 0.740, 0.050),
    booster: Vec3::new(0.440, 0.770, -0.650),
    washer: Vec3::new(0.700, 0.600, 0.120),
    coolant: Vec3::new(-0.690, 0.800, 0.100),
    fuses: Vec3::new(0.690, 0.800, -0.280),
};

fn works(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 4;
    crate::works::vee_eight(b, Vec3::new(0.0, -0.020, -0.090));
    saloon::driveline(b, o, Vec3::new(0.0, 0.415, -0.445), 0.840, 68.0, o.hub(true) * Vec3::new(0.0, 1.0, 1.0) + Vec3::Z * 0.160);
    fam::bay(b, &BAY);
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(1.035, 0.420, 0.260), c(1.290, 0.450, 0.265)], c(0.935, 0.0, 0.290), 0.140);
    saloon::front_beam(b, o, &BONES, 1.060, 0.235);
    fam::live_axle(b, o, &BONES, 0.140);
    b.stage = 4;
    fam::exhaust(b, &[Vec3::new(-0.240, 0.440, -0.440), c(1.640, -0.260, 0.235), c(1.950, -0.230, 0.220), c(3.200, -0.240, 0.220), c(3.660, -0.300, 0.310), c(4.020, -0.340, 0.450), c(4.330, -0.440, 0.340)], 0.027, Some([c(2.050, -0.230, 0.220), c(2.400, -0.230, 0.220)]), [c(4.360, -0.620, 0.320), c(4.800, -0.620, 0.320)], [0.110, 0.074], &[c(4.820, -0.640, 0.320), c(5.060, -0.645, 0.305), c(5.240, -0.645, 0.285)]);
    b.inner("exhaust crossover", Mesh::tube(&crate::shape::path(&[Vec3::new(0.240, 0.440, -0.440), Vec3::new(0.230, 0.280, -0.520), Vec3::new(0.0, 0.235, -0.560), Vec3::new(-0.235, 0.240, -0.620)], 0.015), 0.025, 18), Finish::Steel, 3.0, "exhaust");
    b.bolt_once("silencer", "rear rail right", c(4.500, -0.590, 0.390), 3.0);
    b.bolt_once("exhaust pipe", "front floor", c(2.000, -0.230, 0.245), 3.0);
    fam::tank(b, c(4.520, 0.140, 0.300), [0.400, 0.085, 0.190], c(4.480, -0.880, 0.760), 62.0);
    b.bolt("fuel tank", "boot floor", c(4.520, 0.300, 0.400), 14.0);
    // steel wheels behind bright covers with two dozen fins, and a thin white line on the tyres
    let (rim, _) = crate::works::steel_wheel(0.1905, 0.076, 10, [0.0150, 0.0230], 5);
    let cover = fam::wheel_cover(&[[0.0, 0.082], [0.030, 0.081], [0.046, 0.076], [0.052, 0.062], [0.072, 0.058], [0.150, 0.070], [0.166, 0.079], [0.184, 0.077], [0.192, 0.068]], 28, [0.084, 0.146, 0.52, 0.46]);
    let line = turned(Vec3::X * (0.1075 - 0.006), Vec3::X, &[[0.0, 0.262], [0.002, 0.266], [0.002, 0.281], [0.0, 0.285]], 90);
    fam::wheels(b, o, "rear axle", &rim, Finish::Silver, &[("cover", &cover, Finish::Alloy), ("white line", &line, Finish::White)], [11.5, 9.5]);
    b.stage = 5;
    b.lump("spare wheel", Tyre { r: 0.320, wide: 0.160, bead: 0.1905, hub: 0.320, blocks: false }.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.90, p.y * 0.8, p.z * 0.90)).moved(c(4.640, 0.0, 0.430)), Finish::Tyre, 15.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(4.640, 0.180, 0.350), 6.0);
}

const ROOM: Room = Room {
    dash: [2.260, 0.955, 0.790],
    binnacle: [0.250, 0.035],
    dials: &[[-0.120, 0.0, 0.040], [0.0, 0.0, 0.040], [0.120, 0.0, 0.040]],
    wood: Some(Finish::Wood),
    dash_: Finish::Leather,
    chair: Chair { x: 2.620, y: 0.385, h: 0.540, floor: 0.290, wide: 0.345, tall: 0.560, bolster: 0.012, ribs: 0.006, cloth: Finish::Leather },
    bench: [3.360, 0.560, 0.470, 0.420, 0.690],
    wheel: [2.440, 0.890, 0.198, 0.44],
    spokes: &[0.10, PI - 0.10, -0.62, PI + 0.62],
    pad: [0.095, 0.056],
    ladder: false,
    column: true,
    clutch: false,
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
