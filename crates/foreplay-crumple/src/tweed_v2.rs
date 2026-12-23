// SPDX-License-Identifier: MPL-2.0
//! Tweed: the upright Scandinavian saloon of 1976. Long flat hood, tall glasshouse, round lamps in
//! black surrounds with amber round the corners, and bumpers like railway sleepers. Four cylinders
//! lie along the car and turn a live axle.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, plastic, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim as Colours, Tyre, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::saloon::{self, Lines, Room, Trim};
use crate::shape::{Mesh, ease, path};
use crate::works::{Hull, bead, rim_of};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "tweed-v2",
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
    deck: &[[0.07, 0.846], [0.14, 0.862], [0.40, 0.886], [0.80, 0.921], [1.20, 0.956], [1.45, 0.984], [1.60, 0.995], [2.50, 1.000], [3.60, 1.002], [3.85, 0.996], [4.20, 0.974], [4.55, 0.936], [4.70, 0.908], [4.76, 0.880]],
    roof: &[[1.90, 1.416], [2.10, 1.447], [2.40, 1.469], [2.75, 1.473], [3.05, 1.460], [3.30, 1.434], [3.55, 1.392]],
    crown: [0.022, 0.034],
    screen: [[1.520, 0.988], [1.952, 1.400]],
    back: [[3.900, 0.985], [3.545, 1.385]],
    bend: [0.062, 0.050],
    half: &[[0.06, 0.758], [0.30, 0.788], [0.60, 0.822], [1.00, 0.844], [2.00, 0.853], [3.00, 0.853], [3.80, 0.846], [4.40, 0.815], [4.74, 0.768]],
    lean: &[[0.18, -0.150], [0.25, -0.100], [0.33, -0.052], [0.45, -0.014], [0.62, 0.000], [0.76, 0.000], [0.84, -0.006], [0.90, -0.022], [0.95, -0.046], [0.985, -0.070], [1.15, -0.116], [1.42, -0.200]],
    nose: &[[0.20, 0.250], [0.34, 0.170], [0.46, 0.130], [0.52, 0.116], [0.57, 0.102], [0.68, 0.098], [0.80, 0.090], [0.86, 0.084]],
    tail: &[[0.20, 4.560], [0.32, 4.640], [0.46, 4.684], [0.62, 4.702], [0.76, 4.706], [0.805, 4.712], [0.850, 4.742], [0.90, 4.730], [0.98, 4.700]],
    sweep: [0.014, 0.020],
    round: [0.036, 0.066, 0.020],
    hood: [0.050, 1.400, 0.742, 0.752, 0.812],
    lid: [3.850, 0.700, 0.786],
    door: &[[1.612, 0.336], [1.582, 0.600], [1.580, 0.880], [1.598, 0.945], [1.655, 0.992], [2.005, 1.372], [2.105, 1.396], [2.553, 1.402], [2.531, 0.980], [2.519, 0.900], [2.517, 0.805], [2.522, 0.560], [2.536, 0.336]],
    glass: &[[1.722, 0.984], [2.050, 1.346], [2.115, 1.362], [2.508, 1.366], [2.496, 0.984]],
    door2: &[[2.542, 0.336], [2.528, 0.560], [2.523, 0.805], [2.525, 0.900], [2.537, 0.980], [2.559, 1.402], [3.243, 1.384], [3.350, 0.978], [3.360, 0.900], [3.355, 0.805], [3.345, 0.650], [3.272, 0.555], [3.228, 0.450], [3.223, 0.336]],
    glass2: &[[2.570, 0.984], [2.588, 1.366], [3.196, 1.350], [3.292, 0.984]],
    quarter: &[[3.262, 1.344], [3.318, 1.338], [3.690, 0.984], [3.370, 0.984]],
    panes: [[0.722, 0.606], [0.660, 0.580]],
    arch: [[0.396, 0.0], [0.352, 0.0]],
    hub: 0.305,
    flare: 0.010,
    crease: [0.744, 0.808, 0.776, 0.007],
    ridge: [0.420, 0.520, 0.010],
    skirt: 0.374,
    gutter: 0.585,
    belt: 0.966,
};

fn skin(p: Vec3) -> f32 {
    LINES.skin(p)
}

const SHAPE: Body = Body {
    hull: Hull { skin, nose: 0.075 - AXLE, tail: 4.744 - AXLE, wide: 0.858, low: 0.215, high: 1.290 },
    axle: AXLE,
    rear: REAR,
    track: [1.420, 1.360],
    tyre: Tyre { r: 0.318, wide: 0.178, bead: 0.1800, hub: 0.305, blocks: false },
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
    sill: [1.640, 3.180, 0.715, 0.300],
    kick: 3.080,
    bed: 0.480,
    end: 4.610,
    well: [4.130, 0.300, 0.160],
    tunnel: [0.130, 0.150, 0.110],
    seats: [2.080, 2.480],
    tower: [1.000, 0.545, 0.850],
    brace: [0.260, 0.330, 0.770, 0.600],
    hinge: &[[1.650, 0.330], [1.625, 0.640], [1.640, 0.930]],
    centre: &[[2.560, 0.310], [2.550, 0.660], [2.552, 0.970], [2.556, 1.365]],
    back: &[[3.225, 0.460], [3.330, 0.660], [3.380, 0.950], [3.310, 1.180], [3.270, 1.350]],
    pillar: &[[1.625, 0.960], [1.745, 1.090], [1.885, 1.235], [2.015, 1.345]],
    gutter: &[[2.000, 1.345], [2.350, 1.390], [2.700, 1.398], [3.050, 1.385], [3.400, 1.345]],
    bows: &[2.030, 2.700, 3.440],
    bow_wide: 0.570,
    arch: [0.372, 0.368],
    heavy: 0.96,
};

const ENGINE: Four = Four { at: Vec3::new(0.0, 0.430, -0.085), across: false, lean: 0.24, size: 1.0, cover: Finish::Alloy, iron: true };

const TRIM: Trim = Trim {
    inner: Finish::Black,
    casing: Finish::Leather,
    bright: Finish::Chrome,
    strip: [0.744, 0.808, 0.773, 0.0070],
    strip_: Finish::Chrome,
    handle: Finish::Black,
    handles: [[2.408, 0.872], [3.255, 0.868]],
    mirror: Some([1.800, 1.040]),
    mirror_: Finish::Black,
    winder: true,
    bars: &[],
    kg: 1.0,
    face: [0.760, 0.200],
    stern: [4.600, 0.700],
};

/// The band across the nose that grille and lamps fill, round both corners.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    square(Vec2::new(q.x, q.z), [-0.2, 0.562], [0.246, 0.812], 0.012)
}

fn stern(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [0.436, 0.618], [0.756, 0.780], 0.008) }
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
    // one bright frame round lamps and grille, slats behind it, and the slanted band across them
    let slat = |i: i32| { let z = 0.580 + 0.0205 * i as f32; bead(&(0..=40).map(|j| o.nose(0.396 * (j as f32 / 20.0 - 1.0), z, -0.012)).collect::<Vec<_>>(), 0.0030, 0.0095, false) };
    b.rides("grille bars", (0..11).fold(Mesh::default(), |g, i| g.with(&slat(i))), Finish::Second, 1.0, on);
    b.rides("grille uprights", (-5..=5).fold(Mesh::default(), |g, i| { let y = 0.071 * i as f32; g.with(&bead(&[o.nose(y, 0.572, -0.024), o.nose(y, 0.680, -0.024), o.nose(y, 0.794, -0.024)], 0.0022, 0.0060, false)) }), Finish::Black, 0.4, on);
    let hoop = |y0: f32, y1: f32, z0: f32, z1: f32| rim_of(&skin.keep(|p| { let q = r(p); if q.x > 0.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [y0, z0], [y1, z1], 0.010) } }).both(), 300);
    b.rides("grille frame", bead(&hoop(-0.6, 0.402, 0.567, 0.803), 0.0038, 0.0050, true), Finish::Chrome, 0.5, on);
    b.rides("headlamp frame ~", bead(&hoop(0.411, 0.682, 0.567, 0.803), 0.0038, 0.0050, true), Finish::Chrome, 0.3, on);
    let slant = |t: f32, side: f32, out: f32| o.nose(-0.255 + 0.510 * t + side, 0.574 + 0.222 * t, out);
    let run = |side: f32, out: f32| (0..=16).map(|i| slant(i as f32 / 16.0, side, out)).collect::<Vec<_>>();
    b.rides("grille band", bead(&run(0.0, 0.0005), 0.0125, 0.0030, false), Finish::Black, 0.2, on);
    b.rides("grille band edges", bead(&run(-0.0135, 0.0010), 0.0022, 0.0035, false).with(&bead(&run(0.0135, 0.0010), 0.0022, 0.0035, false)), Finish::Chrome, 0.1, on);
    b.rides("grille plate", boxed(o.nose(0.0, 0.685, 0.006), [0.032, 0.036, 0.004], 0.004), Finish::Chrome, 0.1, on);
    b.rides("grille plate face", boxed(o.nose(0.0, 0.685, 0.0085), [0.027, 0.031, 0.003], 0.002), Finish::Black, 0.05, on);
    // round lamps, each in a dish
    let m = o.nose(0.536, 0.682, -0.030);
    let ahead = Vec3::new(0.0, 0.0, 1.0);
    let dish = |p: Vec3| ease(0.150, 0.100, Vec2::new(p.x - m.x, p.y - m.y).length());
    b.rides("headlamp surround ~", Mesh::grid(40, 44, |s, t| { let p = o.nose(0.411 + 0.271 * t, 0.567 + 0.236 * s, -0.003); p - Vec3::Z * 0.027 * dish(p) }).flipped().drop(|p| Vec2::new(p.x - m.x, p.y - m.y).length() - 0.093).hem(0.002, 0.014, |_| true), Finish::Second, 0.4, on);
    fam::sealed_beam(b, "headlamp", on, m, ahead, 0.091, 0.024);
    let wrap = |a: f32, e: f32, z0: f32, z1: f32| skin.keep(|p| { let q = r(p); (face(p) + 0.004).max(a - q.y).max(q.y - e).max(z0 - q.z).max(q.z - z1) });
    let lens = wrap(0.690, 2.0, 0.0, 2.0);
    b.sheet("corner lamp ~", lens.clone().offset(-0.005).hem(0.002, 0.012, |_| true), Finish::Silver, 2.0, 0.4, &soft);
    b.weld("corner lamp ~", "front wing ~", 0.045, 0.06, 0.8);
    b.weld("corner lamp ~", on, 0.085, 0.08, 0.8);
    b.rides("turn lamp back ~", wrap(0.696, 2.0, 0.0, 0.690).offset(-0.0020), Finish::White, 0.05, "corner lamp ~");
    b.rides("parking lamp ~", wrap(0.692, 2.0, 0.694, 2.0).offset(0.0025).hem(0.002, 0.008, |_| true), Finish::LampGlass, 0.1, "corner lamp ~");
    b.rides("turn lamp ~", wrap(0.692, 2.0, 0.0, 0.691).offset(0.0025).hem(0.002, 0.008, |_| true), Finish::AmberLens, 0.1, "corner lamp ~");
    b.rides("corner lamp rim ~", bead(&rim_of(&lens.offset(0.001), 160), 0.0035, 0.0035, true), Finish::Black, 0.1, "corner lamp ~");

    // tail lamps: clear and amber over two reds, in a bright frame
    let glass = |y0: f32, y1: f32, z0: f32, z1: f32, out: f32| skin.keep(|p| { let q = r(p); if q.x < 4.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [y0, z0], [y1, z1], 0.004) } }).offset(out);
    let whole = glass(0.440, 0.752, 0.621, 0.777, 0.0);
    b.sheet("tail lamp ~", whole.clone().map(|p| p + Vec3::Z * 0.006).hem(0.002, 0.010, |_| true), Finish::White, 2.0, 1.1, &soft);
    b.weld("tail lamp ~", "tail panel", 0.055, 0.07, 1.5);
    for (n, y0, y1, z0, z1, f) in [("reversing lamp ~", 0.449, 0.566, 0.702, 0.769, Finish::LampGlass), ("tail turn lamp ~", 0.569, 0.744, 0.702, 0.769, Finish::AmberLens), ("tail red lamp ~", 0.449, 0.566, 0.629, 0.699, Finish::RedLens), ("brake lamp ~", 0.569, 0.744, 0.629, 0.699, Finish::RedLens)] {
        b.rides(n, glass(y0, y1, z0, z1, 0.012).hem(0.002, 0.014, |_| true), f, 0.15, "tail lamp ~");
    }
    b.rides("tail lamp frame ~", bead(&rim_of(&whole.offset(0.004), 160), 0.0050, 0.0070, true), Finish::Silver, 0.3, "tail lamp ~");
    b.rides("lid bright strip", bead(&(0..=40).map(|i| o.tail(0.434 * (i as f32 / 20.0 - 1.0), 0.793, 0.0020)).collect::<Vec<_>>(), 0.0050, 0.0040, false), Finish::Chrome, 0.2, "boot lid");
    b.rides("lid lock", turned(o.tail(0.0, 0.822, 0.0), -Vec3::Z, &[[0.0, 0.017], [0.005, 0.016], [0.007, 0.009], [0.005, 0.0]], 32), Finish::Chrome, 0.1, "boot lid");
    b.rides("rear plate", boxed(o.tail(0.0, 0.680, 0.012), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, "tail panel");
    b.rides("rear plate holder", boxed(o.tail(0.0, 0.680, 0.006), [0.158, 0.082, 0.004], 0.003), Finish::Black, 0.2, "tail panel");
    b.rides("plate lamps", [-0.100f32, 0.100].iter().fold(Mesh::default(), |g, y| g.with(&boxed(o.tail(*y, 0.768, 0.012), [0.030, 0.007, 0.014], 0.004))), Finish::Chrome, 0.1, "tail panel");

    // bumpers: a deep aluminium beam faced with ribbed rubber, and a rubber fillet above it
    b.stage = 10;
    let cut = [[-0.120, 0.066], [-0.030, 0.071], [-0.006, 0.064], [0.000, 0.050], [0.000, -0.052], [-0.006, -0.064], [-0.030, -0.070], [-0.080, -0.070]];
    let lines: [(&str, &[[f32; 2]], f32, f32, f32); 2] = [
        ("front", &[[0.010, 0.0], [0.018, 0.40], [0.038, 0.66], [0.080, 0.785], [0.150, 0.834], [0.250, 0.846], [0.395, 0.848]], 0.440, 0.278, 1.0),
        ("rear", &[[4.862, 0.0], [4.852, 0.40], [4.832, 0.66], [4.790, 0.785], [4.720, 0.834], [4.620, 0.846], [4.413, 0.848]], 0.449, -0.020, -1.0),
    ];
    // flat rubber with two grooves run along it
    let rib: Vec<Vec2> = [[-0.006, -0.062], [0.008, -0.062], [0.014, -0.056], [0.0145, -0.022], [0.0115, -0.020], [0.0115, -0.017], [0.0150, -0.015], [0.0150, 0.015], [0.0115, 0.017], [0.0115, 0.020], [0.0145, 0.022], [0.014, 0.050], [0.008, 0.058], [-0.006, 0.058]].map(Vec2::from).to_vec();
    for (end, line, z, from, way) in lines {
        saloon::bar(b, o, end, line, z, &cut, Finish::Silver, 3.0, 8.0, &[]);
        let on = format!("{end} bumper cover");
        let half: Vec<Vec3> = path(&line.iter().map(|p| c(p[0], p[1], z)).collect::<Vec<_>>(), 0.015).into_iter().filter(|p| p.x > from + 0.003).collect();
        // square to the line, ribs outward
        let rubber = |l: &[Vec3], k: f32| {
            let n = l.len() - 1;
            let rows: Vec<Vec<Vec3>> = (0..=n).map(|i| {
                let d = (l[(i + 1).min(n)] - l[i.saturating_sub(1)]).normalize();
                let out = Vec3::new(-d.z, 0.0, d.x);
                let out = if out.x + way * out.z * 2.0 < 0.0 { -out } else { out };
                rib.iter().map(|q| l[i] + out * q.x * k + Vec3::Y * q.y * k.min(1.0)).collect()
            }).collect();
            let m = rib.len();
            let g = Mesh::grid(n, m, |s, t| rows[(s * n as f32).round() as usize][(t * m as f32).round() as usize % m]);
            let cap = |i: usize| Mesh::grid(1, m, |s, t| if s < 0.5 { rows[i][(t * m as f32).round() as usize % m] } else { rows[i].iter().sum::<Vec3>() / m as f32 });
            g.with(&cap(0)).with(&cap(n))
        };
        b.rides(&format!("{end} bumper rubber ~"), rubber(&half, 1.0), Finish::Black, 1.4, &on);
        if way < 0.0 {
            let joint: Vec<Vec3> = half.iter().copied().filter(|p| (p.x - 0.372).abs() < 0.030).collect();
            b.rides("rear bumper joint ~", rubber(&joint, 1.25), Finish::Black, 0.1, &on);
        }
        // the fillet: a soft wedge that closes the gap to the body, round the corners too
        let whole = path(&line.iter().rev().map(|p| [p[0], -p[1]]).chain(line.iter().skip(1).copied()).map(|p| c(p[0], p[1], z)).collect::<Vec<_>>(), 0.020);
        let n = whole.len() - 1;
        let top = z + if way > 0.0 { 0.112 } else { 0.116 };
        let rows: Vec<[Vec3; 2]> = (0..=n).map(|i| {
            let d = (whole[(i + 1).min(n)] - whole[i.saturating_sub(1)]).normalize();
            let d = Vec3::new(-d.z, 0.0, d.x);
            let inward = if d.x * whole[i].x + way * d.z * 2.0 > 0.0 { -d } else { d };
            let at = |k: f32, h: f32| Vec3::new(whole[i].x, h, whole[i].z) + inward * k;
            let deep = (0..=70).map(|k| 0.002 * k as f32).find(|k| LINES.skin(at(*k, top)) < -0.001).unwrap_or(0.14);
            [at(deep, top), at((deep * 0.45).min(0.050), z + 0.068)]
        }).collect();
        let gap = Mesh::grid(8, n, |s, t| {
            let [a, l] = rows[(t * n as f32).round() as usize];
            a.lerp(l, s) + Vec3::Y * 0.012 * (s * PI).sin()
        });
        b.rides(&format!("{end} bumper fillet"), gap.thick(0.004), Finish::Black, 0.6, if way > 0.0 { "nose panel" } else { "tail panel" });
    }
    b.rides("front plate", boxed(c(0.000, 0.0, 0.440), [0.152, 0.070, 0.0012], 0.001), Finish::White, 0.2, "front bumper cover");
    b.rides("front plate holder", boxed(c(0.006, 0.0, 0.440), [0.158, 0.076, 0.004], 0.003), Finish::Black, 0.2, "front bumper cover");
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.070, 0.0], [0.080, 0.40], [0.110, 0.62]], 0.440, [0.026, 0.052], 1.8, -0.034, "front rail ~", [0.150, 0.470]);
    fam::bumper(b, o, "rear", [[4.800, 0.0], [4.790, 0.40], [4.765, 0.60]], 0.450, [0.024, 0.048], 1.7, 0.036, "tail wall", [4.680, 0.450]);
    b.weld("front bumper cover", "front wing ~", 0.10, 0.09, 1.2);
    b.weld("rear bumper cover", "body side ~", 0.10, 0.09, 1.2);

    // mud flaps, filler lid, badge plates left blank, aerial
    b.stage = 10;
    for (n, x, on) in [("front mud flap ~", AXLE + 0.430, "front wing ~"), ("rear mud flap ~", REAR + 0.392, "body side ~")] {
        b.rides(n, Mesh::grid(14, 12, |s, t| c(x + 0.030 * s, 0.655 + 0.185 * t, 0.300 - 0.155 * s)).thick(0.005), Finish::Rubber, 0.5, on);
    }
    b.rides("filler lid", Mesh::grid(20, 24, |s, t| o.side(4.054 + 0.166 * (s - 0.5), 0.680 + 0.168 * (t - 0.5), 0.0022)).mirrored().hem(0.002, 0.004, |_| true), Finish::Paint, 0.3, "body side right");
    let foot = o.top(3.960, 0.755, 0.0);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.030, 0.760, -0.120), 0.0022).with(&blob(Vec3::new(0.013, 0.016, 0.013)).moved(foot)), Finish::Steel, 0.2, "body side left");
    b.rides("washer jets", [-0.28f32, 0.28].iter().fold(Mesh::default(), |g, y| g.with(&boxed(o.top(1.340, *y, 0.004), [0.012, 0.006, 0.010], 0.004))), Finish::Black, 0.05, "hood");
    let on = |x: f32, y: f32, out: f32| o.top(x, y, out);
    fam::wipers(b, "cowl louvre", &[
        [on(1.470, 0.420, 0.010), on(1.600, 0.070, 0.022), on(1.575, 0.300, 0.012), on(1.620, -0.110, 0.012)],
        [on(1.465, -0.130, 0.010), on(1.600, -0.450, 0.022), on(1.572, -0.210, 0.012), on(1.665, -0.590, 0.012)],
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
