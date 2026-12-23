// SPDX-License-Identifier: MPL-2.0
//! Shantung: a prototype racer of 2026 in plain red over bare carbon. Four cylinders in a V between
//! two alloy beams, loops of wing on the nose, the flanks and the tail, carbon brakes with their
//! ducts, a long box of an arm and three short pipes on the right.

use super::kit::{Fit, Guard, Head, Tread, Tubes, Tyre, cable, casting, chain, column, disc, fins, hex, hexes, hollow, light_alloy, outward, pipe, pitch_r, plastic, pod, rim, shock, spider, sprocket, tube_steel};
use super::moto::{Fork, Hands, calliper, cast, panel, peg};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, coil, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, polygon, rounded};
use crate::vehicle::Matter;
use crate::works::glide;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

const HEAD: Head = Head::new(23.5, 0.098, 0.030);
const BASE: f32 = 1.445;
const FRONT: Tyre = Tyre { r: 0.302, wide: 0.125, bead: 0.2185, sag: 0.004, tread: Tread::Slick };
const REAR: Tyre = Tyre { r: 0.343, wide: 0.202, bead: 0.2185, sag: 0.005, tread: Tread::Slick };
const PITCH: f32 = 0.015_875;
const PIVOT: [f32; 2] = [0.925, 0.405];
pub(super) const CRANK: [f32; 2] = [0.690, 0.385];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "shantung",
        trim: Trim { paint: [0.50, 0.006, 0.008], second: [0.80, 0.80, 0.78], metal: 0.15, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 172.0,
        drives: Drives { low: true, top_speed: 100.0, to_sixty: 2.5, grip: 1.55, front_drive: 0.0, redline_rpm: 18_000.0, drag_area: 0.28, spring: 30_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.852, -0.965),
        grip: Vec3::new(0.272, 0.893, -0.346),
        peg: Vec3::new(0.205, 0.428, -1.000),
        head: Vec3::new(0.0, 0.88, -0.284_62),
        up: Vec3::new(0.0, 0.917_060, -0.398_749),
        cranks: None,
        springs: [0.130, 0.130],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// Laid-up carbon: stiff, light, and it shatters.
pub(super) fn carbon() -> Matter {
    Matter { density: 1550.0, young: 4.0e10, yield_curve: vec![[0.0, 2.2e8], [0.1, 2.6e8]], fail_strain: 0.10, ..plastic() }
}

/// How far out the fairing stands beside a place.
fn flank(u: f32, h: f32) -> f32 {
    let w = glide(&[[0.10, 0.040], [0.13, 0.085], [0.18, 0.130], [0.26, 0.168], [0.36, 0.206], [0.46, 0.228], [0.56, 0.232], [0.66, 0.222], [0.76, 0.206], [0.88, 0.176]], h);
    // the belly of the wing it makes with the road when leant over
    let bulge = 0.016 * ease(0.24, 0.32, h) * ease(0.50, 0.42, h) * ease(0.32, 0.46, u) * ease(0.86, 0.70, u);
    // a crease that sweeps down from the nose, and the hollow under it
    let line = 0.690 - 0.55 * (u - 0.16) - 0.25 * (u - 0.16) * (u - 0.16);
    let k = h - line;
    let crease = (0.018 * ease(-0.055, 0.0, k) * ease(0.030, 0.0, k) - 0.014 * ease(-0.100, -0.060, k) * ease(-0.004, -0.050, k)) * ease(0.14, 0.24, u) * ease(0.66, 0.44, u);
    w * (1.0 - 0.20 * ease(0.40, 0.08, u) - 0.13 * ease(0.62, 0.90, u)) + bulge + crease
}

/// The nose in level slices: height, how far ahead it reaches, half its width, where it ends.
const NOSE: [[f32; 4]; 9] = [[0.712, -0.030, 0.108, 0.250], [0.735, -0.105, 0.146, 0.270], [0.775, -0.150, 0.170, 0.285], [0.820, -0.146, 0.186, 0.290], [0.880, -0.092, 0.190, 0.290], [0.950, -0.012, 0.182, 0.292], [1.020, 0.070, 0.164, 0.300], [1.080, 0.136, 0.140, 0.3185], [1.212, 0.262, 0.072, 0.362]];

fn nose(h: f32, s: f32) -> Vec3 {
    let c = |i: usize| glide(&NOSE.map(|r| [r[0], r[i]]), h);
    let (sn, cs) = (s * PI * 0.5).sin_cos();
    // a keel down the middle, sharper towards the chin
    let sharp = 1.05 - 0.25 * ease(0.80, 1.00, h);
    at(c(1) + (c(3) - c(1)) * (1.0 - cs.max(0.0).powf(sharp)), c(2) * sn.max(0.0).powf(0.90), h)
}

/// A lifting section along `keys`, its chord along `ahead`; chord at the start and the end.
fn wing(keys: &[Vec3], ahead: Vec3, chord: [f32; 2], thick: f32) -> Mesh {
    let c = chord[0];
    let n = 26;
    let section: Vec<Vec2> = (0..n).map(|i| {
        let (s, k) = (i as f32 / n as f32 * TAU).sin_cos();
        // blunt in front, a knife behind, and hollowed
        let x = 0.5 * k;
        let t = 0.5 * thick * s * (0.35 + 0.65 * ease(-0.5, 0.30, x)) * (1.0 + 0.2 * k);
        Vec2::new(t - 0.05 * c * (1.0 - 4.0 * x * x), c * x)
    }).collect();
    let l = path(keys, 0.006);
    outward(Mesh::sweep(&l, &section, true, false, |_| ahead, |t| 1.0 + (chord[1] / c - 1.0) * t))
}

/// Quarter-turn fasteners standing on the flank.
fn studs(places: &[[f32; 2]], out: impl Fn(f32, f32) -> f32) -> Mesh {
    places.iter().fold(Mesh::default(), |m, p| {
        let c = at(p[0], out(p[0], p[1]), p[1]);
        m.with(&turned(c, Vec3::X, &[[0.0, 0.0], [0.0, 0.0068], [0.0016, 0.0062], [0.0020, 0.0040], [0.0010, 0.0036], [0.0010, 0.0]], 20)).with(&boxed(c + Vec3::X * 0.0014, [0.0008, 0.0008, 0.0044], 0.0004))
    })
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    // two beams of folded and welded sheet from the head to the arm
    let mut t = Tubes::new(Finish::Silver, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.810), HEAD.axis(0.945)], 0.0360, 5.0);
    t.shaped(&mut b, "frame beam ~", &[at(0.300, 0.034, 0.868), at(0.385, 0.092, 0.846), at(0.520, 0.136, 0.782), at(0.700, 0.146, 0.690), at(0.850, 0.140, 0.580), at(0.915, 0.132, 0.470), at(0.920, 0.128, 0.365)], [0.0130, 0.050], 2.6);
    t.put(&mut b, "frame cross tube", &[at(0.860, -0.134, 0.585), at(0.860, 0.134, 0.585)], 0.026, 3.0);
    t.shaped(&mut b, "frame hanger ~", &[at(0.500, 0.128, 0.775), at(0.520, 0.130, 0.660), at(0.545, 0.124, 0.560)], [0.0090, 0.030], 3.0);
    t.braze(&mut b, 30.0);
    b.rides("frame head gussets", panel(&[[0.285, 0.945], [0.255, 0.800], [0.400, 0.795], [0.430, 0.870]], |u, _| 0.030 + 0.55 * (u - 0.27).max(0.0), 0.004).both(), Finish::Silver, 0.5, "head tube");
    // weld beads one can see where the sheets meet
    let bead = |k: &[Vec3]| Mesh::tube(&path(k, 0.002), 0.0022, 6);
    b.rides("frame welds ~", bead(&[at(0.400, 0.108, 0.880), at(0.520, 0.150, 0.822), at(0.700, 0.160, 0.728), at(0.840, 0.154, 0.622)]), Finish::Steel, 0.05, "frame beam ~");
    let mut s = Tubes::new(Finish::Carbon, light_alloy());
    s.shaped(&mut b, "seat frame ~", &[at(0.850, 0.112, 0.640), at(1.00, 0.100, 0.745), at(1.200, 0.082, 0.860), at(1.400, 0.060, 0.955)], [0.0080, 0.026], 1.4);
    s.braze(&mut b, 9.0);
    b.weld("seat frame ~", "frame beam ~", 0.065, 0.02, 10.0);
    b.weld("seat frame ~", "frame cross tube", 0.065, 0.02, 10.0);
    b.stage = 1;
    engine(&mut b);
    b.stage = 2;
    arm(&mut b, pivot, rear);
    b.stage = 3;
    front_end(&mut b, front);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    exhaust(&mut b);
    fairing(&mut b);
    tail(&mut b);
    let base = at(1.000, 0.150, 0.428);
    b.rides("foot peg ~", peg(base, 0.092, 0.0100).with(&casting(&[[0.905, 0.500], [0.900, 0.450], [0.985, 0.405], [1.022, 0.420], [1.015, 0.452], [0.950, 0.512]], 0.143, 0.153, 0.003, 0.0)), Finish::Alloy, 0.40, "frame beam ~");
    b.rides("heel plate ~", casting(&[[0.965, 0.470], [1.030, 0.445], [1.075, 0.520], [1.045, 0.585], [0.985, 0.560]], 0.1475, 0.1500, 0.0008, 0.0), Finish::Carbon, 0.08, "frame beam ~");
    let pedal = |y: f32| Mesh::sweep(&path(&[at(0.990, y, 0.412), at(0.920, y * 1.05, 0.398), at(0.845, y * 1.08, 0.418)], 0.006), &ellipse(0.0042, 0.0082, 14), true, false, |_| Vec3::Y, |_| 1.0);
    let toe = |s: f32| rod(at(0.845, 0.160 * s, 0.418), at(0.845, 0.200 * s, 0.418), 0.0062);
    b.rides("shift pedal", pedal(0.162).with(&toe(1.0)).with(&rod(at(0.930, 0.168, 0.398), at(0.870, 0.160, 0.500), 0.0038)), Finish::Alloy, 0.2, "frame beam left");
    b.rides("brake pedal", pedal(-0.162).with(&toe(-1.0)), Finish::Alloy, 0.2, "frame beam right");
    b.rides("brake pump", casting(&[[1.010, 0.470], [1.035, 0.462], [1.055, 0.530], [1.030, 0.538]], -0.160, -0.178, 0.004, 0.0).with(&cable(&[at(1.045, -0.169, 0.530), at(1.060, -0.150, 0.560), at(1.090, -0.120, 0.500), at(1.300, -0.115, 0.400)], 0.0030)), Finish::Black, 0.25, "frame beam right");
    b.lump("swing arm axle", rod(pivot - x * 0.152, pivot + x * 0.152, 0.0110).with(&hex(pivot + x * 0.150, x, 0.014)).with(&hex(pivot - x * 0.150, -x, 0.014)), Finish::Titanium, 0.7, "swing arm axle");
    b.done()
}

/// The long carbon arm, its axle blocks and chain guards, the spring unit and its link, and the
/// scoop that hangs ahead of the tyre.
fn arm(b: &mut Bench, pivot: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let mut a = Tubes::new(Finish::Carbon, light_alloy());
    a.shaped(b, "swing arm ~", &[pivot + at(-0.010, 0.086, 0.0), at(1.010, 0.108, 0.408), at(1.150, 0.128, 0.392), at(1.300, 0.132, 0.362), rear + at(-0.030, 0.132, 0.006)], [0.0160, 0.050], 1.9);
    a.put(b, "swing arm cross tube", &[pivot - x * 0.104, pivot + x * 0.104], 0.034, 3.0);
    a.shaped(b, "swing arm bridge", &[at(1.012, -0.104, 0.416), at(1.012, 0.104, 0.416)], [0.024, 0.042], 1.8);
    a.braze(b, 34.0);
    // the deep part under the arm
    b.rides("swing arm keel ~", casting(&[[0.975, 0.400], [1.180, 0.372], [1.395, 0.334], [1.400, 0.300], [1.250, 0.286], [1.090, 0.268], [1.010, 0.300]], 0.112, 0.144, 0.012, 0.002), Finish::Carbon, 0.9, "swing arm ~");
    let block = casting(&[[1.385, 0.378], [1.500, 0.366], [1.512, 0.340], [1.500, 0.310], [1.385, 0.302]], 0.116, 0.150, 0.004, 0.0);
    b.rides("swing arm axle block ~", block.with(&hexes(&[at(1.405, 0.150, 0.366), at(1.405, 0.150, 0.314)], x, 0.0040)), Finish::Alloy, 0.45, "swing arm ~");
    b.rides("swing arm adjuster ~", rod(at(1.500, 0.133, 0.338), at(1.530, 0.133, 0.337), 0.0040).with(&turned(at(1.512, 0.133, 0.338), at(1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.0075], [0.006, 0.0075], [0.006, 0.0]], 6)), Finish::Gold, 0.05, "swing arm ~");
    b.bolt("swing arm cross tube", "swing arm axle", pivot + x * 0.090, 55.0);
    b.bolt("frame beam ~", "swing arm axle", pivot + x * 0.132, 55.0);
    let (low, top) = (at(0.990, 0.0, 0.300), at(0.905, 0.0, 0.640));
    shock(b, "shock", low, top, 0.034, 0.0052, 8.0, Finish::Second, 2.6);
    b.lump("shock can", turned(at(0.960, 0.052, 0.590), at(0.10, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.018], [0.004, 0.021], [0.086, 0.021], [0.092, 0.017], [0.096, 0.008], [0.096, 0.0]], 36), Finish::Gold, 0.4, "shock");
    b.lump("shock link", casting(&[[0.880, 0.268], [0.888, 0.300], [0.990, 0.3185], [1.070, 0.330], [1.075, 0.300], [0.990, 0.280]], -0.030, 0.030, 0.005, 0.0), Finish::Alloy, 0.7, "shock");
    b.bolt_once("frame cross tube", "shock damper", at(0.890, 0.0, 0.610), 26.0);
    b.bolt_once("swing arm bridge", "shock damper", at(1.000, 0.0, 0.350), 30.0);
    // scoop: a tray of three planes that feeds the tyre with air and presses it down
    let mut scoop = Mesh::default();
    for (u, h) in [(1.040f32, 0.158f32), (1.075, 0.196), (1.108, 0.234)] {
        scoop.add(&wing(&[at(u, -0.112, h), at(u, 0.0, h - 0.004), at(u, 0.112, h)], at(-1.0, 0.0, 0.32).normalize(), [0.066, 0.066], 0.006));
    }
    let cheek = casting(&[[1.000, 0.270], [0.990, 0.140], [1.080, 0.130], [1.160, 0.228], [1.170, 0.290], [1.090, 0.292]], 0.110, 0.114, 0.0012, 0.0);
    scoop.add(&cheek).add(&outward(cheek.mirrored()));
    b.rides("swing arm scoop", scoop, Finish::Carbon, 0.4, "swing arm left");
    // guards over and under the chain, and the fin ahead of the lower run
    let over = Mesh::sweep(&path(&[at(1.090, 0.150, 0.452), at(1.220, 0.152, 0.450), at(1.360, 0.152, 0.446), at(1.440, 0.152, 0.440)], 0.008), &ellipse(0.016, 0.0024, 18), true, false, |_| Vec3::Y, |t| 0.5 + 0.5 * ease(0.0, 0.2, t));
    let fin = casting(&[[1.340, 0.284], [1.440, 0.232], [1.500, 0.246], [1.420, 0.292]], 0.158, 0.161, 0.001, 0.0);
    b.rides("chain guards", over.with(&fin), Finish::Carbon, 0.15, "swing arm left");
}

fn front_end(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let fork = Fork { head: HEAD, y: 0.108, upper: [0.505, 1.000, 0.0290], lower: [0.322, 0.660, 0.0225], mm: [2.4, 2.6], finish: [Finish::Carbon, Finish::Gold], yokes: [0.785, 0.958], thick: [0.052, 0.030], yoke: Finish::Alloy, neck: [0.825, 0.930] };
    fork.build(b, &light_alloy(), &tube_steel());
    b.rides("fork foot ~", casting(&[[-0.030, 0.266], [-0.036, 0.312], [-0.010, 0.372], [0.022, 0.420], [0.068, 0.424], [0.110, 0.372], [0.112, 0.3185], [0.060, 0.296], [0.026, 0.268]], 0.082, 0.130, 0.008, 0.0), Finish::Alloy, 0.80, "fork slider ~");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.096 + at(0.012, 0.0, 0.045), 70.0);
    // travel sensor on the left leg, gold clamps, adjusters on the caps
    let up = HEAD.up();
    let leg = |h: f32| HEAD.leg(h, 0.108);
    b.rides("fork sensor", rod(leg(0.600) + x * 0.036, leg(0.860) + x * 0.036, 0.0042).with(&rod(leg(0.440) + x * 0.036, leg(0.640) + x * 0.036, 0.0022)).with(&rod(leg(0.440), leg(0.440) + x * 0.036, 0.0040)), Finish::Black, 0.12, "fork tube left");
    b.rides("fork bands ~", [0.516f32, 0.735].iter().fold(Mesh::default(), |m, h| m.with(&turned(leg(*h), up, &[[0.0, 0.029], [0.0, 0.0315], [0.010, 0.0315], [0.010, 0.029]], 40))), Finish::Alloy, 0.10, "fork tube ~");
    b.rides("fork adjuster ~", turned(leg(1.010), up, &[[0.0, 0.0], [0.0, 0.016], [0.010, 0.015], [0.011, 0.008], [0.020, 0.008], [0.021, 0.0]], 6), Finish::Gold, 0.05, "fork tube ~");
    // clip-on bars under the upper yoke
    let c = HEAD.leg(0.918, 0.108);
    let end = at(-c.z + 0.090, 0.336, 0.882);
    let d = (end - c).normalize();
    let mut t = Tubes::new(Finish::Black, light_alloy());
    t.put(b, "handlebar ~", &[c + d * 0.024, end], 0.0112, 3.0);
    b.rides("bar clamp ~", turned(c - up * 0.018, up, &[[0.0, 0.0290], [0.0, 0.0385], [0.036, 0.0385], [0.036, 0.0290]], 40).with(&rod(c + d * 0.030, c + d * 0.062, 0.0160)), Finish::Alloy, 0.22, "handlebar ~");
    b.bolt("handlebar ~", "stem upper yoke", c + d * 0.030, 14.0);
    let ahead = (HEAD.ahead() * 0.95 - Vec3::Y * 0.35).normalize();
    let hands = Hands { inner: c + d * 0.112, outer: end, ahead, r: 0.0158, long: 0.150, finish: Finish::Black, fluid: [false, true], switches: false };
    hands.build(b, "handlebar ~");
    // a bow that keeps a rival's bar off the lever
    let bow = [end + d * 0.004, end + d * 0.010 + ahead * 0.030, end - d * 0.004 + ahead * 0.066, end - d * 0.050 + ahead * 0.082];
    b.rides("bar lever guard ~", Mesh::sweep(&path(&bow, 0.004), &ellipse(0.0035, 0.0100, 16), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(end, d, &[[0.0, 0.0], [0.0, 0.0165], [0.012, 0.0165], [0.014, 0.012], [0.014, 0.0]], 28)), Finish::Carbon, 0.05, "handlebar ~");
    // rows of buttons, and the thumb lever for the rear brake
    let hub = c + d * 0.088;
    let q = d.cross(ahead).normalize() * -1.0;
    let q = if q.y < 0.0 { -q } else { q };
    let pad = boxed(Vec3::ZERO, [0.014, 0.017, 0.015], 0.004).turned(Quat::from_rotation_arc(x, d)).moved(hub - ahead * 0.010 + q * 0.004);
    b.rides("bar button box ~", pad, Finish::Black, 0.08, "handlebar ~");
    let key = |i: f32, j: f32| turned(hub + d * (0.0085 * i) - ahead * 0.024 + q * (0.004 + 0.0105 * j), -ahead, &[[0.0, 0.0], [0.0, 0.0036], [0.0035, 0.0032], [0.004, 0.0]], 16);
    b.rides("bar buttons one ~", key(-0.7, 1.0).with(&key(0.7, -1.0)), Finish::Red, 0.01, "handlebar ~");
    b.rides("bar buttons two ~", key(0.7, 1.0).with(&key(-0.7, 0.0)), Finish::Second, 0.01, "handlebar ~");
    b.rides("bar buttons three ~", key(-0.7, -1.0).with(&key(0.7, 0.0)), Finish::Amber, 0.01, "handlebar ~");
    let thumb = [hub - q * 0.016 - ahead * 0.012, hub + d * 0.030 - q * 0.026 - ahead * 0.026, hub + d * 0.066 - q * 0.022 - ahead * 0.034];
    b.rides("bar thumb brake", Mesh::sweep(&path(&thumb, 0.004), &ellipse(0.0032, 0.0070, 14), true, false, |_| q, |t| 1.2 - 0.4 * t), Finish::Gold, 0.06, "handlebar left");
    // brake lines from the pump to a splitter and down both legs
    let hose = |s: f32| cable(&[HEAD.axis(0.800) + HEAD.ahead() * 0.062, HEAD.leg(0.740, 0.060) + HEAD.ahead() * 0.040, HEAD.leg(0.600, 0.076) + HEAD.ahead() * 0.036, at(0.080, 0.122, 0.470), at(0.112, 0.100, 0.400)], 0.0032).map(|p| Vec3::new(p.x * s, p.y, p.z));
    b.rides("fork hoses", hose(1.0).with(&outward(hose(-1.0))).with(&cable(&[-c * Vec3::X + c * Vec3::new(0.0, 1.0, 1.0) - Vec3::X * 0.045 + HEAD.ahead() * 0.040, HEAD.axis(0.900) + HEAD.ahead() * 0.080 - x * 0.040, HEAD.axis(0.800) + HEAD.ahead() * 0.062], 0.0032)), Finish::Black, 0.25, "fork tube left");
    b.rides("fork hose unions", [1.0f32, -1.0].iter().fold(boxed(HEAD.axis(0.800) + HEAD.ahead() * 0.062, [0.014, 0.008, 0.008], 0.002), |m, s| m.with(&rod(at(0.104, 0.101 * s, 0.412), at(0.116, 0.099 * s, 0.392), 0.0050))), Finish::Red, 0.05, "fork tube left");
    // cables of the left hand and of the wrist
    let w = |k: &[Vec3]| cable(k, 0.0028);
    b.rides("bar cables", w(&[hub - x * 0.020, c + HEAD.ahead() * 0.050 - Vec3::Y * 0.03, HEAD.axis(0.830) + x * 0.060 + HEAD.ahead() * 0.02, at(0.420, 0.070, 0.830)]).with(&w(&[hub - x * 0.030 + Vec3::Y * 0.006, c + HEAD.ahead() * 0.060 - Vec3::Y * 0.008, HEAD.axis(0.850) + x * 0.045 + HEAD.ahead() * 0.03, at(0.440, 0.050, 0.850)])).with(&outward(w(&[hub - x * 0.022, c + HEAD.ahead() * 0.046 - Vec3::Y * 0.02, HEAD.axis(0.835) + x * 0.055 + HEAD.ahead() * 0.02, at(0.430, 0.060, 0.835)]).mirrored())), Finish::Black, 0.12, "stem upper yoke");
    // steering damper across the head
    let (p, r) = (at(0.300, 0.062, 1.004), at(0.352, -0.070, 1.000));
    b.rides("stem damper", rod(p, r, 0.0040).with(&turned(p.lerp(r, 0.36), r - p, &[[0.0, 0.0], [0.0, 0.0115], [0.004, 0.0125], [0.076, 0.0125], [0.080, 0.0115], [0.080, 0.0]], 28)).with(&rod(p - up * 0.022, p + up * 0.006, 0.0060)), Finish::Gold, 0.30, "stem upper yoke");
    // mudguard: a crown in paint, cheeks of carbon that hide the discs
    let guard = Guard { hub: front, from: 2.0, to: 168.0, rows: &[[2.0, 0.326, 0.030, 0.310], [22.0, 0.328, 0.062, 0.296], [60.0, 0.328, 0.075, 0.262], [90.0, 0.328, 0.078, 0.215], [120.0, 0.328, 0.077, 0.235], [168.0, 0.332, 0.066, 0.290]], crown: 0.030 };
    b.sheet("front mudguard", guard.mesh().thick(0.0018), Finish::Paint, 1.8, 0.55, &carbon());
    b.rides("front mudguard sides", outward(guard.sides(0.042).thick(0.0012)), Finish::Carbon, 0.10, "front mudguard");
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.560, 0.084), 3.0);
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let g = "front wheel";
    b.lump("front tyre", FRONT.mesh().moved(front), Finish::Rubber, 3.9, g);
    b.lump("front wheel casting", rim(FRONT.bead, 0.0480, 0.020).with(&cast(7, [0.036, 0.048], FRONT.bead - 0.016, [0.0165, 0.0095], 0.0105, 0.05)).moved(front), Finish::Black, 2.7, g);
    // a fine line of red on the lip
    let lip = |t: Tyre, half: f32, c: Vec3| [1.0f32, -1.0].iter().fold(Mesh::default(), |m, s| m.with(&turned(c + x * (s * half), x * *s, &[[0.0016, t.bead + 0.0060], [0.0030, t.bead + 0.0055], [0.0030, t.bead + 0.0032], [0.0016, t.bead + 0.0030]], 160)));
    b.inner("front wheel line", lip(FRONT, 0.0480, front), Finish::Red, 0.02, g);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        let c = front + x * (s * 0.068);
        // carbon on carbon, thick, with holes through its edge
        let holes = (0..40).fold(Mesh::default(), |m, i| { let (p, q) = (i as f32 / 40.0 * TAU).sin_cos(); let n = Vec3::new(0.0, q, p); m.with(&rod(c + n * 0.1685, c + n * 0.1705, 0.0024)) });
        b.lump(&format!("front wheel disc {side}"), turned(c - x * 0.0038, x, &[[0.0, 0.132], [0.0, 0.1695], [0.0008, 0.170], [0.0068, 0.170], [0.0076, 0.1695], [0.0076, 0.132], [0.0, 0.132]], 200), Finish::Carbon, 0.70, g);
        b.inner(&format!("front wheel disc edge {side}"), holes, Finish::Black, 0.01, g);
        let buttons: Vec<Vec3> = (0..12).map(|i| { let (p, q) = (i as f32 / 12.0 * TAU).sin_cos(); c + Vec3::new(-s * 0.004, 0.1320 * q, 0.1320 * p) }).collect();
        b.inner(&format!("front wheel disc bell {side}"), buttons.iter().fold(spider(0.050, 0.130, 0.006, 12, 0.0065).moved(c), |m, p| m.with(&rod(*p, *p + x * (s * 0.0085), 0.0066))), Finish::Black, 0.35, g);
        let k = Vec3::new(s * 0.068, 0.046, -0.146);
        let on = format!("fork slider {side}");
        calliper(b, &format!("front brake {side}"), front + k, k - x * k.x, 0.058, 2, Finish::Gold, &on);
        // cooling fins on the calliper, and a duct that feeds it
        let slats = (0..5).fold(Mesh::default(), |m, i| m.with(&boxed(front + k + Vec3::new(s * 0.041, -0.036 + 0.018 * i as f32, -0.004), [0.004, 0.0022, 0.020], 0.001)));
        b.rides(&format!("front brake fins {side}"), slats, Finish::Alloy, 0.05, &on);
        let duct = pod(&[[-0.118, s * 0.106, 0.372, 0.021, 0.046, 0.052, 3.2], [-0.090, s * 0.106, 0.370, 0.022, 0.050, 0.056, 3.2], [-0.020, s * 0.116, 0.366, 0.026, 0.058, 0.060, 3.0], [0.060, s * 0.128, 0.366, 0.024, 0.056, 0.058, 2.8], [0.130, s * 0.124, 0.366, 0.014, 0.030, 0.034, 2.4], [0.152, s * 0.116, 0.364, 0.004, 0.010, 0.012, 2.0]], 50, 56);
        b.rides(&format!("fork duct {side}"), duct, Finish::Carbon, 0.18, &on);
        b.rides(&format!("fork duct mouth {side}"), boxed(at(-0.1185, s * 0.106, 0.369), [0.0165, 0.040, 0.0012], 0.0010), Finish::Black, 0.01, &on);
    }
    b.inner("front axle", rod(front - x * 0.132, front + x * 0.132, 0.0125).with(&hex(front + x * 0.130, x, 0.015)).with(&hex(front - x * 0.130, -x, 0.015)), Finish::Titanium, 0.5, g);
    let g = "rear wheel";
    b.lump("rear tyre", REAR.mesh().moved(rear), Finish::Rubber, 6.0, g);
    b.lump("rear wheel casting", rim(REAR.bead, 0.0790, 0.022).with(&cast(7, [0.046, 0.066], REAR.bead - 0.018, [0.0190, 0.0110], 0.0135, 0.17)).moved(rear), Finish::Black, 3.6, g);
    b.inner("rear wheel line", lip(REAR, 0.0790, rear), Finish::Red, 0.02, g);
    b.inner("rear axle", rod(rear - x * 0.158, rear + x * 0.158, 0.0150).with(&hex(rear + x * 0.152, x, 0.019)).with(&hex(rear - x * 0.152, -x, 0.019)), Finish::Titanium, 0.8, g);
    b.inner("rear wheel disc", disc(0.110, 0.074, 0.005, true).with(&spider(0.040, 0.078, 0.005, 6, 0.010)).moved(rear - x * 0.092), Finish::Steel, 0.8, g);
    calliper(b, "rear brake", rear - x * 0.092 + at(0.020, 0.0, -0.100), at(0.020, 0.0, -0.100), 0.034, 1, Finish::Gold, "swing arm right");
    let line = 0.098;
    b.lump("rear sprocket", sprocket(40, PITCH, 0.058, 0.0055, 8).with(&spider(0.036, 0.070, 0.010, 6, 0.012)).moved(rear + x * line), Finish::Gold, 0.6, g);
    let gear = at(0.842, line, 0.418);
    b.inner("engine sprocket", sprocket(16, PITCH, 0.0, 0.006, 0).moved(gear).with(&rod(gear - x * 0.04, gear + x * 0.006, 0.014)), Finish::Steel, 0.3, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(40, PITCH)], [-gear.z, gear.y, pitch_r(16, PITCH)]], line, PITCH, 0.0064), Finish::Gold, 1.1, g);
    for s in [1.0f32, -1.0] {
        let n = if s > 0.0 { "swing arm left" } else { "swing arm right" };
        b.bolt_once(n, "rear wheel casting", rear + Vec3::new(s * 0.118, 0.004, 0.030), 90.0);
        b.bolt_once(n, "rear wheel casting", rear + Vec3::new(s * 0.118, 0.012, 0.055), 60.0);
    }
    let hugger = Guard { hub: rear, from: 28.0, to: 96.0, rows: &[[28.0, 0.364, 0.100, 0.320], [55.0, 0.362, 0.112, 0.306], [80.0, 0.362, 0.110, 0.315], [96.0, 0.366, 0.086, 0.346]], crown: 0.044 };
    b.sheet("rear mudguard", hugger.mesh().thick(0.0018), Finish::Carbon, 1.8, 0.5, &carbon());
    b.bolt_once("rear mudguard", "swing arm left", at(1.130, 0.112, 0.455), 2.0);
    b.bolt_once("rear mudguard", "swing arm right", at(1.130, -0.112, 0.455), 2.0);
}

/// Crankcase and two banks of two, a right angle apart, tipped back; the dry clutch on the right,
/// the airbox above and the radiators in front.
/// The V alone, its crank at `CRANK`.
pub(super) fn vee(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(CRANK[0], 0.0, CRANK[1]);
    let case = [[0.580, 0.310], [0.572, 0.440], [0.620, 0.510], [0.780, 0.525], [0.885, 0.500], [0.945, 0.450], [0.955, 0.350], [0.905, 0.265], [0.800, 0.208], [0.670, 0.204], [0.600, 0.245]];
    b.lump("engine crankcase", casting(&case, -0.110, 0.110, 0.016, 0.0), Finish::Alloy, 40.0, g);
    let cap = |m: Vec3, s: f32, r: f32, from: f32, deep: f32| turned(m + x * (s * from), x * s, &[[0.0, 0.0], [0.0, r], [0.55 * deep, r], [0.82 * deep, 0.965 * r], [deep, 0.88 * r], [deep + 0.003, 0.45 * r], [deep + 0.003, 0.0]], 72);
    let ring = |m: Vec3, s: f32, r: f32, y: f32, n: usize| -> Vec<Vec3> { (0..n).map(|i| { let (p, q) = (i as f32 / n as f32 * TAU).sin_cos(); m + Vec3::new(s * y, r * q, r * p) }).collect() };
    b.lump("engine left cover", cap(c, 1.0, 0.074, 0.106, 0.026).with(&casting(&[[0.600, 0.270], [0.596, 0.430], [0.665, 0.488], [0.790, 0.480], [0.800, 0.330], [0.745, 0.262]], 0.106, 0.122, 0.006, 0.002)), Finish::Black, 1.4, g);
    b.lump("engine sprocket cover", casting(&[[0.790, 0.350], [0.790, 0.480], [0.850, 0.500], [0.905, 0.475], [0.910, 0.370], [0.850, 0.335]], 0.112, 0.120, 0.003, 0.001), Finish::Carbon, 0.12, g);
    let clutch = at(0.828, 0.0, 0.420);
    // the clutch runs dry behind an open cover
    b.lump("engine clutch", turned(clutch - x * 0.104, -x, &[[0.0, 0.0], [0.0, 0.072], [0.034, 0.072], [0.036, 0.064], [0.040, 0.056], [0.040, 0.0]], 60), Finish::Steel, 1.8, g);
    b.inner("engine clutch springs", ring(clutch, -1.0, 0.044, 0.144, 6).iter().fold(Mesh::default(), |m, p| m.with(&turned(*p, -x, &[[-0.004, 0.0], [-0.004, 0.0105], [0.005, 0.0100], [0.007, 0.0065], [0.007, 0.0]], 20))), Finish::Gold, 0.1, g);
    let shield = Mesh::grid(8, 60, |a, k| { let f = -0.6 + 3.9 * k; let r = 0.074 + 0.012 * a; clutch + Vec3::new(-0.116 - 0.036 * (a * PI * 0.5).sin(), r * f.sin(), -r * f.cos()) });
    b.inner("engine clutch cover", outward(shield.thick(0.002)), Finish::Carbon, 0.1, g);
    b.lump("engine side cover", casting(&[[0.602, 0.280], [0.598, 0.425], [0.665, 0.490], [0.760, 0.500], [0.768, 0.350], [0.760, 0.250], [0.67, 0.240]], -0.106, -0.132, 0.010, 0.003), Finish::Black, 1.4, g);
    b.inner("engine cover bolts", hexes(&ring(c, 1.0, 0.067, 0.130, 8), x, 0.0040).with(&hexes(&[at(0.612, -0.132, 0.300), at(0.610, -0.132, 0.410), at(0.670, -0.132, 0.475), at(0.745, -0.132, 0.482), at(0.690, -0.132, 0.258)], -x, 0.0038)), Finish::Titanium, 0.15, g);
    for (name, lean) in [("front", at(-0.94, 0.0, 0.34)), ("rear", at(0.34, 0.0, 0.94))] {
        let d = lean.normalize();
        let foot = c + d * 0.092;
        let mut rows = vec![[0.0, 1.0], [0.012, 1.0], [0.014, 0.0]];
        rows.extend(fins(0.016, 0.070, 3, 0.0030));
        b.lump(&format!("engine {name} cylinders"), column(foot, d, x, &rows, [0.112, 0.052, 5.0], [0.118, 0.060, 5.0]), Finish::Alloy, 4.4, g);
        let head = foot + d * 0.070;
        b.lump(&format!("engine {name} head"), column(head, d, x, &[[0.0, 1.0], [0.034, 1.0], [0.040, 0.85], [0.060, 0.85], [0.066, 1.0], [0.072, 1.0]], [0.112, 0.056, 5.0], [0.124, 0.078, 6.0]), Finish::Alloy, 5.4, g);
        b.lump(&format!("engine {name} head cover"), column(head + d * 0.072, d, x, &[[0.0, 1.0], [0.016, 1.0], [0.026, 0.8], [0.032, 0.3], [0.033, 0.0]], [0.108, 0.058, 5.0], [0.122, 0.077, 6.0]), Finish::Black, 0.8, g);
        let q = d.cross(x);
        let mut bolts = vec![];
        for i in 0..4 {
            for s in [1.0f32, -1.0] {
                bolts.push(head + d * 0.088 + x * (0.066 * (i as f32 - 1.5)) + q * (s * 0.0745));
            }
        }
        b.inner(&format!("engine {name} head bolts"), hexes(&bolts, d, 0.0040), Finish::Titanium, 0.08, g);
    }
    let mut horns = Mesh::default();
    for s in [1.0f32, -1.0] {
        for (a, z) in [(at(0.560, s * 0.052, 0.560), at(0.535, s * 0.052, 0.690)), (at(0.640, s * 0.052, 0.600), at(0.625, s * 0.052, 0.700))] {
            horns.add(&turned(a, z - a, &[[0.0, 0.0], [0.0, 0.027], [0.06, 0.028], [0.065, 0.032], [a.distance(z), 0.036], [a.distance(z), 0.0]], 32));
        }
    }
    b.lump("engine throttle bodies", horns, Finish::Alloy, 1.8, g);
}

fn engine(b: &mut Bench) {
    vee(b);
    let g = "engine";
    b.lump("airbox", casting(&[[0.420, 0.720], [0.415, 0.850], [0.500, 0.900], [0.660, 0.880], [0.730, 0.760], [0.700, 0.700], [0.540, 0.690]], -0.110, 0.110, 0.024, 0.0), Finish::Carbon, 1.5, "airbox");
    b.bolt("airbox", "frame beam ~", at(0.560, 0.125, 0.760), 4.0);
    // radiators: a big one bowed round the wheel, the oil cooler under it
    let core = |h: f32, tall: f32, wide: f32, u: f32, lean: f32| Mesh::grid(56, 18, move |a, v| {
        let y = (a * 2.0 - 1.0) * wide;
        let v = v * 2.0 - 1.0;
        at(u + 0.050 * (y / wide).powi(2) - lean * v, y, h + v * tall)
    }).refine(0.02).thick(0.026);
    let slats = |h: f32, tall: f32, wide: f32, u: f32, lean: f32| {
        let n = (tall * 2.0 / 0.0062) as usize;
        (1..n).fold(Mesh::default(), |mut m, i| {
            let v = i as f32 / n as f32 * 2.0 - 1.0;
            m.add(&cable(&(0..=10).map(|k| { let y = (k as f32 / 5.0 - 1.0) * (wide - 0.004); at(u - 0.0142 + 0.050 * (y / wide).powi(2) - lean * v, y, h + v * tall) }).collect::<Vec<_>>(), 0.0009));
            m
        })
    };
    b.lump("radiator", outward(core(0.560, 0.120, 0.172, 0.355, 0.034)).with(&boxed(at(0.410, 0.180, 0.560), [0.012, 0.118, 0.020], 0.006).both()), Finish::Black, 3.6, "radiator");
    b.inner("radiator fins", slats(0.560, 0.112, 0.166, 0.355, 0.032), Finish::Alloy, 0.4, "radiator");
    b.lump("oil cooler", outward(core(0.335, 0.066, 0.130, 0.392, 0.012)), Finish::Black, 1.4, "oil cooler");
    b.inner("oil cooler fins", slats(0.335, 0.060, 0.126, 0.392, 0.011), Finish::Alloy, 0.2, "oil cooler");
    b.bolt("frame hanger ~", "radiator", at(0.460, 0.150, 0.640), 6.0);
    b.bolt_once("engine crankcase", "oil cooler", at(0.560, 0.0, 0.330), 6.0);
    b.rides("radiator hoses", pipe(&[at(0.420, 0.178, 0.470), at(0.480, 0.165, 0.420), at(0.570, 0.135, 0.360), at(0.630, 0.110, 0.320)], 0.0145).with(&pipe(&[at(0.420, -0.178, 0.650), at(0.480, -0.150, 0.640), at(0.560, -0.090, 0.600)], 0.0145)), Finish::Rubber, 0.5, "engine crankcase");
    b.bolt("frame beam ~", "engine crankcase", at(0.918, 0.118, 0.430), 45.0);
    b.bolt("frame hanger ~", "engine front head", at(0.545, 0.122, 0.565), 34.0);
    b.bolt_once("engine crankcase", "swing arm axle", at(PIVOT[0], 0.0, PIVOT[1]), 50.0);
    // the gearbox oil pan runs into a keel
    b.lump("engine sump", casting(&[[0.620, 0.215], [0.640, 0.150], [0.760, 0.140], [0.860, 0.170], [0.880, 0.250], [0.750, 0.222]], -0.050, 0.050, 0.012, 0.0), Finish::Alloy, 1.6, g);
}

/// The front pair joins under the sump and leaves low on the right; the rear pair climbs under the
/// seat to two tail pipes.
fn exhaust(b: &mut Bench) {
    let metal = Matter { density: 4500.0, young: 1.1e11, ..tube_steel() };
    let low = [at(0.470, -0.054, 0.440), at(0.444, -0.056, 0.370), at(0.462, -0.060, 0.270), at(0.560, -0.070, 0.176), at(0.740, -0.092, 0.152), at(0.880, -0.110, 0.200)];
    b.sheet("exhaust front pipe one", pipe(&low, 0.0205), Finish::Titanium, 1.0, 0.75, &metal);
    let two = [at(0.470, 0.054, 0.440), at(0.446, 0.052, 0.370), at(0.470, 0.044, 0.262), at(0.580, 0.010, 0.158), at(0.740, -0.046, 0.142), at(0.880, -0.090, 0.186)];
    b.sheet("exhaust front pipe two", pipe(&two, 0.0205), Finish::Titanium, 1.0, 0.78, &metal);
    let (a, z) = (at(0.870, -0.104, 0.196), at(1.140, -0.176, 0.262));
    let d = (z - a).normalize();
    let l = a.distance(z);
    b.lump("exhaust lower can", turned(a, d, &[[0.0, 0.0], [0.0, 0.034], [0.050, 0.030], [0.070, 0.032], [0.090, 0.043], [l - 0.050, 0.043], [l - 0.020, 0.034], [l - 0.018, 0.0]], 48), Finish::Titanium, 1.1, "exhaust lower can");
    b.inner("exhaust lower tip", hollow(&[z - d * 0.022, z, z + d * 0.034], 0.0300), Finish::Titanium, 0.1, "exhaust lower can");
    b.lump("exhaust lower shield", casting(&[[0.965, 0.262], [0.960, 0.215], [1.110, 0.246], [1.118, 0.298]], -0.182, -0.186, 0.0015, 0.0).turned(Quat::IDENTITY), Finish::Carbon, 0.1, "exhaust lower can");
    // welds round the pipes
    let welds = |k: &[Vec3], r: f32| { let l = path(k, 0.006); [0.14f32, 0.36, 0.58, 0.80].iter().fold(Mesh::default(), |m, t| { let i = ((l.len() - 2) as f32 * t) as usize; m.with(&turned(l[i], l[i + 1] - l[i], &[[-0.0015, r], [-0.0008, r + 0.0011], [0.0008, r + 0.0011], [0.0015, r]], 40)) }) };
    b.rides("exhaust front welds", welds(&low, 0.0205).with(&welds(&two, 0.0205)), Finish::Steel, 0.02, "exhaust front pipe one");
    let mut top = vec![];
    for (name, y) in [("one", -0.054f32), ("two", 0.054)] {
        let k = [at(0.820, y, 0.606), at(0.872, y - 0.010, 0.610), at(0.915, -0.050 + 0.5 * y, 0.660), at(0.960, -0.092 + 0.24 * y, 0.735), at(1.040, -0.116 + 0.2 * y, 0.806)];
        b.sheet(&format!("exhaust rear pipe {name}"), pipe(&k, 0.0200), Finish::Titanium, 1.0, 0.45, &metal);
        b.rides(&format!("exhaust rear welds {name}"), welds(&k, 0.0200), Finish::Steel, 0.01, &format!("exhaust rear pipe {name}"));
        b.bolt_once(&format!("exhaust rear pipe {name}"), "engine rear head", k[0], 9.0);
        top.push(k[4]);
    }
    let (a, z) = (at(1.020, -0.118, 0.790), at(1.480, -0.112, 0.965));
    let d = (z - a).normalize();
    let l = a.distance(z);
    b.lump("silencer", turned(a, d, &[[0.0, 0.0], [0.0, 0.036], [0.060, 0.032], [0.100, 0.032], [0.120, 0.044], [0.190, 0.046], [0.200, 0.036], [0.300, 0.034], [0.306, 0.043], [l - 0.080, 0.043], [l - 0.078, 0.045], [l - 0.060, 0.045], [l - 0.058, 0.043], [l - 0.020, 0.043], [l - 0.004, 0.036], [l - 0.003, 0.0]], 56), Finish::Titanium, 1.7, "silencer");
    b.inner("silencer tip", hollow(&[z - d * 0.012, z + d * 0.002, z + d * 0.022], 0.0330), Finish::Steel, 0.15, "silencer");
    b.inner("silencer bands", [0.196f32, 0.302].iter().fold(Mesh::default(), |m, s| m.with(&turned(a + d * *s, d, &[[-0.006, 0.046], [-0.006, 0.048], [0.006, 0.048], [0.006, 0.046]], 48))), Finish::Alloy, 0.1, "silencer");
    // a carbon shield keeps the rider's leg off it
    let side = d.cross(Vec3::X).normalize();
    let side = if side.y < 0.0 { -side } else { side };
    let shield = Mesh::grid(40, 22, |i, j| { let f = 0.10 + 2.1 * j; let w = 0.055 * (1.0 - 0.30 * (2.0 * i - 1.0).powi(4)); a + d * (0.030 + 0.330 * i) + side * (w * f.cos()) - Vec3::X * (w * f.sin()) });
    b.rides("silencer shield", outward(shield.thick(0.0016)), Finish::Carbon, 0.15, "silencer");
    b.rides("silencer springs", [0.020f32, 0.110].iter().fold(Mesh::default(), |m, s| m.with(&coil(a + d * *s + side * 0.044, a + d * (s + 0.046) + side * 0.042, 0.0045, 0.0011, 9.0))), Finish::Steel, 0.02, "silencer");
    b.bolt_once("exhaust front pipe one", "engine front head", low[0], 9.0);
    b.bolt_once("exhaust front pipe two", "engine front head", two[0], 9.0);
    b.bolt_once("exhaust front pipe one", "exhaust lower can", low[5], 9.0);
    b.bolt_once("exhaust front pipe two", "exhaust lower can", two[5], 9.0);
    b.bolt_once("engine crankcase", "exhaust lower can", at(0.900, -0.100, 0.250), 9.0);
    b.bolt_once("exhaust rear pipe one", "silencer", top[0], 9.0);
    b.bolt_once("exhaust rear pipe two", "silencer", top[1], 9.0);
    b.bolt_once("seat frame right", "silencer", at(1.30, -0.085, 0.905), 9.0);
}

fn fairing(b: &mut Bench) {
    let x = Vec3::X;
    let shell = carbon();
    let edge = [[0.165, 0.728], [0.245, 0.846], [0.400, 0.858], [0.560, 0.796], [0.720, 0.700], [0.842, 0.560], [0.852, 0.400], [0.905, 0.262], [0.930, 0.170], [0.800, 0.128], [0.460, 0.112], [0.392, 0.150], [0.352, 0.300], [0.322, 0.440], [0.262, 0.560], [0.190, 0.660]];
    // gills along the top behind the shoulder, and the big mouth that lets the hot air out
    let gill = |i: usize| { let k = i as f32; [Vec2::new(0.575 + 0.030 * k, 0.752 - 0.019 * k), Vec2::new(0.586 + 0.030 * k, 0.757 - 0.019 * k), Vec2::new(0.560 + 0.030 * k, 0.680 - 0.022 * k), Vec2::new(0.549 + 0.030 * k, 0.676 - 0.022 * k)] };
    let gills: Vec<[Vec2; 4]> = (0..6).map(gill).collect();
    let mouth = [Vec2::new(0.500, 0.560), Vec2::new(0.590, 0.548), Vec2::new(0.556, 0.446), Vec2::new(0.470, 0.420), Vec2::new(0.448, 0.480)];
    let mut side = panel(&edge, flank, 0.0018).drop(|p| polygon(Vec2::new(-p.z, p.y), &mouth, 0.012));
    for g in &gills {
        side = side.drop(|p| polygon(Vec2::new(-p.z, p.y), g, 0.0015));
    }
    b.sheet("fairing side ~", side, Finish::Paint, 1.8, 1.35, &shell);
    // vanes in the gills lean outward behind
    let vanes = (0..6).fold(Mesh::default(), |m, i| {
        let k = i as f32;
        m.with(&Mesh::grid(3, 10, |a, t| { let (u, h) = (0.592 + 0.030 * k - 0.026 * t - 0.022 * a, 0.755 - 0.019 * k - (0.078 + 0.003 * k) * t); at(u, flank(u, h) + 0.007 - 0.020 * a, h) }).thick(0.0014))
    });
    b.rides("fairing vanes ~", outward(vanes), Finish::Carbon, 0.08, "fairing side ~");
    // the mouth: a duct that runs in and forward
    let duct = Mesh::grid(16, 60, |a, t| {
        let l = mouth.len() as f32 * t;
        let (i, f) = (l as usize % mouth.len(), l.fract());
        let p = mouth[i].lerp(mouth[(i + 1) % mouth.len()], f);
        let mid = Vec2::new(0.514, 0.492);
        let q = mid + (p - mid) * (1.04 - 0.24 * a) - Vec2::new(0.060 * a, 0.0);
        at(q.x, flank(p.x, p.y) - 0.001 - 0.060 * a, q.y)
    });
    b.rides("fairing duct ~", outward(duct.thick(0.0016)), Finish::Carbon, 0.12, "fairing side ~");
    let louvre = (0..3).fold(Mesh::default(), |m, i| { let h = 0.462 + 0.030 * i as f32; m.with(&wing(&[at(0.478 + 0.006 * i as f32, flank(0.48, h) - 0.012, h), at(0.560, flank(0.56, h + 0.008) - 0.012, h + 0.010)], Vec3::new(1.0, -0.10, -0.45).normalize(), [0.026, 0.026], 0.004)) });
    b.rides("fairing louvres ~", louvre, Finish::Carbon, 0.05, "fairing side ~");
    // bare carbon: the flank panel and the keel under a rising line
    let on = |o: &[[f32; 2]]| panel(o, |u, h| flank(u, h) + 0.0012, 0.0010).drop(|p| polygon(Vec2::new(-p.z, p.y), &mouth, 0.012));
    b.rides("fairing panel ~", on(&[[0.350, 0.420], [0.400, 0.300], [0.640, 0.330], [0.838, 0.392], [0.838, 0.500], [0.700, 0.545], [0.610, 0.582], [0.480, 0.592], [0.375, 0.560]]), Finish::Carbon, 0.15, "fairing side ~");
    b.rides("fairing keel ~", on(&[[0.398, 0.160], [0.468, 0.118], [0.800, 0.134], [0.922, 0.176], [0.898, 0.262], [0.700, 0.212]]), Finish::Carbon, 0.10, "fairing side ~");
    b.rides("fairing line ~", on(&[[0.372, 0.252], [0.366, 0.268], [0.680, 0.306], [0.852, 0.372], [0.858, 0.352], [0.690, 0.290]]), Finish::Second, 0.02, "fairing side ~");
    b.rides("fairing studs ~", studs(&[[0.215, 0.735], [0.280, 0.825], [0.520, 0.795], [0.700, 0.695], [0.820, 0.560], [0.835, 0.430], [0.880, 0.262], [0.820, 0.150], [0.600, 0.130], [0.420, 0.150], [0.372, 0.320], [0.340, 0.440], [0.290, 0.560], [0.720, 0.320]], |u, h| flank(u, h) + 0.0008), Finish::Titanium, 0.02, "fairing side ~");
    // the belly joins the two sides
    let belly = Mesh::grid(60, 30, |a, t| { let u = 0.440 + 0.470 * a; let y = (t * 2.0 - 1.0) * 0.066; let low = glide(&[[0.40, 0.136], [0.46, 0.116], [0.80, 0.128], [0.93, 0.165]], u); at(u, y, low - 0.014 * (1.0 - (y / 0.066).powi(2)) + 0.004) });
    b.sheet("fairing belly", outward(belly.thick(0.0018)), Finish::Carbon, 1.8, 0.45, &shell);
    b.weld("fairing belly", "fairing side ~", 0.040, 0.06, 1.2);
    b.bolt("fairing side ~", "frame hanger ~", at(0.530, 0.175, 0.690), 2.5);
    b.bolt("fairing side ~", "engine crankcase", at(0.760, 0.150, 0.330), 2.5);
    b.bolt("fairing side ~", "radiator", at(0.400, 0.185, 0.560), 2.5);
    // the lower loop of wing on each shoulder
    let fwd = at(-1.0, 0.0, 0.10).normalize();
    let y0 = flank(0.270, 0.640) - 0.006;
    let low = [at(0.258, y0, 0.668), at(0.262, 0.236, 0.664), at(0.272, 0.268, 0.644), at(0.284, 0.276, 0.604), at(0.296, 0.262, 0.562), at(0.306, 0.234, 0.542), at(0.312, flank(0.312, 0.540) - 0.006, 0.536)];
    b.rides("fairing wing ~", wing(&low, fwd, [0.108, 0.082], 0.010), Finish::Paint, 0.18, "fairing side ~");
    // nose
    let (ha, hz) = (0.712, 1.212);
    // where the clear screen starts: low in the middle, high at the sides
    let split = |p: Vec3| (p.y - (0.945 + 0.95 * p.x.hypot(0.040) + 0.9 * p.x * p.x)).clamp(-0.02, 0.02);
    let place = |h: f32, y: f32, out: f32| {
        let p = nose(h, y.abs());
        let e = 1e-3;
        let (p1, p2) = (nose(h + e, y.abs()), nose(h, (y.abs() + e).min(1.0)));
        let n = (p1 - p).cross(p2 - p).normalize_or_zero();
        let n = if n.z < 0.0 { -n } else { n };
        let q = p + n * out;
        Vec3::new(if y == 0.0 { 0.0 } else { q.x * y.signum() }, q.y, q.z)
    };
    let skin = |a: f32, z: f32, out: f32| Mesh::grid(84, 100, move |t, s| place(a + (z - a) * t, s * 2.0 - 1.0, out));
    // air for the engine goes in at the tip
    let hole = |p: Vec3| if p.z < -0.02 { 0.02 } else { rounded(Vec2::new(p.x, p.y - 0.782), Vec2::new(0.064 - 0.25 * (p.y - 0.782).max(0.0), 0.032), 0.020).clamp(-0.02, 0.02) };
    b.sheet("cowl", outward(skin(ha, hz, 0.0).keep(split).drop(hole).thick(0.0018)), Finish::Paint, 1.8, 1.0, &shell);
    b.rides("cowl intake lip", outward(skin(0.735, 0.835, 0.0022).drop(hole).keep(|p| hole(p) - 0.010).thick(0.0030)), Finish::Carbon, 0.04, "cowl");
    let tube = Mesh::grid(20, 64, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let q = |x: f32| x.signum() * x.abs().powf(0.45);
        let k = 1.02 - 0.12 * a;
        let (y, h) = (0.064 * k * q(c), 0.782 + 0.032 * k * q(s) + 0.050 * a * a);
        // its rim follows the nose
        let f = (y / 0.176).abs().min(1.0).asin() / (PI * 0.5);
        at((-nose(h, f).z + 0.002) * (1.0 - a) + 0.200 * a, y, h)
    });
    b.rides("cowl intake", outward(tube.thick(0.0014)), Finish::Black, 0.15, "cowl");
    b.rides("cowl intake vane", casting(&[[-0.120, 0.752], [-0.110, 0.812], [0.080, 0.830], [0.080, 0.770]], -0.0018, 0.0018, 0.0012, 0.0), Finish::Carbon, 0.03, "cowl");
    // two fine white lines from the tip up to the screen
    // for the road: a slit on each side of the tip, with a row of small lamps behind clear glass
    let slit = |m: [usize; 2], lift: f32, a: [f32; 2], b: [f32; 2], edge: f32| Mesh::grid(m[0], m[1], move |t, v| {
        // it climbs outwards and comes to a point
        let y = a[0] + (a[1] - a[0]) * t;
        let k = (y - 0.20) / 0.58;
        let mid = 0.848 + 0.040 * k;
        let half = (0.0135 * (1.0 - 0.62 * k) + edge) * (b[0] + (b[1] - b[0]) * v);
        place(mid + half, y, lift)
    });
    let both = |m: Mesh| { let r = m.mirrored(); m.with(&r) };
    b.rides("cowl lamp slits", both(outward(slit([60, 10], 0.0004, [0.185, 0.800], [-1.0, 1.0], 0.0035).thick(0.0016))), Finish::Black, 0.05, "cowl");
    let row = (0..9).fold(Mesh::default(), |m, i| { let y = 0.225 + 0.058 * i as f32; m.with(&slit([8, 6], 0.0022, [y, y + 0.046], [-0.72, 0.30], 0.0)) });
    b.rides("cowl lamp cells", both(outward(row.thick(0.0012))), Finish::Chrome, 0.05, "cowl");
    b.rides("cowl lamp line", both(outward(slit([60, 4], 0.0024, [0.205, 0.775], [0.52, 0.88], 0.0).thick(0.0014))), Finish::White, 0.03, "cowl");
    b.rides("cowl lamp glass", both(outward(slit([60, 10], 0.0048, [0.195, 0.788], [-1.0, 1.0], 0.0012).thick(0.0010))), Finish::LampGlass, 0.06, "cowl");
    b.rides("cowl lines", outward(skin(0.832, 1.052, 0.0008).keep(split).keep(|p| ((p.x.abs() - (0.030 + 0.22 * (p.y - 0.832))).abs() - 0.0042).max(-0.05 - p.z).clamp(-0.02, 0.02)).thick(0.0008)), Finish::Second, 0.02, "cowl");
    // the upper loops
    let fwd = at(-1.0, 0.0, 0.16).normalize();
    let high = [at(0.028, 0.146, 0.846), at(0.034, 0.190, 0.840), at(0.046, 0.244, 0.820), at(0.054, 0.276, 0.794), at(0.062, 0.284, 0.758), at(0.070, 0.268, 0.722), at(0.076, 0.226, 0.708), at(0.078, 0.176, 0.722), at(0.080, 0.136, 0.744)];
    b.rides("cowl wing ~", wing(&high, fwd, [0.150, 0.112], 0.012), Finish::Paint, 0.28, "cowl");
    b.rides("cowl wing plate ~", wing(&[at(0.038, 0.166, 0.776), at(0.048, 0.224, 0.770), at(0.062, 0.281, 0.764)], fwd, [0.100, 0.088], 0.007), Finish::Carbon, 0.06, "cowl");
    b.weld("cowl", "fairing side ~", 0.070, 0.05, 1.0);
    let pane = skin(0.955, 1.212, 0.0).keep(|p| -split(p) - 0.0004);
    // its top is an arch
    let pane = pane.keep(|p| (p.y - (1.208 - 3.2 * p.x * p.x)).clamp(-0.02, 0.02));
    b.sheet("windscreen", outward(pane.thick(0.0018)), Finish::Glass, 1.8, 0.30, &plastic());
    b.weld("windscreen", "cowl", 0.05, 0.05, 0.4);
    b.rides("windscreen studs", [-0.62f32, -0.40, -0.14, 0.14, 0.40, 0.62].iter().fold(Mesh::default(), |m, s| { let h = (0..12).fold(0.98, |h, _| 0.951 + 0.95 * place(h, *s, 0.0).x.hypot(0.040) + 0.9 * place(h, *s, 0.0).x.powi(2)); let p = place(h, *s, 0.0); let q = place(h, *s, 0.01); m.with(&turned(p, q - p, &[[0.0, 0.0], [0.0, 0.0050], [0.0020, 0.0044], [0.0026, 0.0]], 18)) }), Finish::Black, 0.01, "cowl");
    let mut stay = Tubes::new(Finish::Black, light_alloy());
    stay.put(b, "cowl stay ~", &[at(0.262, 0.024, 0.880), at(0.170, 0.055, 0.890), at(0.090, 0.110, 0.900)], 0.0085, 1.6);
    b.bolt("cowl stay ~", "head tube", at(0.272, 0.028, 0.880), 8.0);
    b.bolt("cowl stay ~", "cowl", at(0.085, 0.140, 0.900), 3.0);
    // one screen for the rider, a row of shift lamps over it
    let look = at(0.80, 0.0, 0.60).normalize();
    let turn = Quat::from_rotation_arc(Vec3::Y, look);
    let c = at(0.196, 0.0, 1.010);
    let put = |m: Mesh| m.turned(turn).moved(c);
    b.rides("dash case", put(boxed(Vec3::ZERO, [0.072, 0.010, 0.046], 0.007)), Finish::Carbon, 0.35, "cowl stay left");
    b.rides("dash glass", put(boxed(Vec3::Y * 0.0102, [0.064, 0.0008, 0.034], 0.0006).moved(Vec3::Z * -0.004)), Finish::Dial, 0.05, "cowl stay left");
    let lamp = |i: usize| put(boxed(Vec3::new(-0.0525 + 0.015 * i as f32, 0.0112, 0.0375), [0.0050, 0.0014, 0.0030], 0.0010));
    b.rides("dash lamps low", (0..5).fold(Mesh::default(), |m, i| m.with(&lamp(i))), Finish::Amber, 0.01, "cowl stay left");
    b.rides("dash lamps high", (5..8).fold(Mesh::default(), |m, i| m.with(&lamp(i))), Finish::Red, 0.01, "cowl stay left");
    // inner panels beside the bars
    b.rides("fairing cheek ~", panel(&[[0.300, 0.862], [0.312, 0.905], [0.420, 0.885], [0.540, 0.822], [0.560, 0.792], [0.400, 0.848]], |u, h| flank(u, h.min(0.855)) - 0.6 * (h - 0.850).max(0.0) - 0.002, 0.0014), Finish::Carbon, 0.08, "fairing side ~");
    b.rides("cowl sensor", turned(at(-0.148, 0.0, 0.838), at(-1.0, 0.0, -0.05), &[[-0.02, 0.0], [-0.02, 0.0034], [0.045, 0.0030], [0.052, 0.0018], [0.052, 0.0]], 16), Finish::Steel, 0.02, "cowl");
    b.rides("fairing brace ~", rod(at(0.265, 0.165, 0.800), at(0.330, 0.050, 0.835), 0.0045), Finish::Alloy, 0.04, "cowl stay ~");
    let _ = x;
}

/// Tank cover, seat and the tail with its fins.
fn tail(b: &mut Bench) {
    let x = Vec3::X;
    let shell = carbon();
    let knees = |p: Vec3| { let k = ease(0.52, 0.76, -p.z) * ease(0.960, 0.900, p.y); Vec3::new(p.x * (1.0 - 0.20 * k), p.y, p.z) };
    let hood = pod(&[[0.365, 0.0, 0.890, 0.030, 0.012, 0.020, 2.2], [0.385, 0.0, 0.890, 0.088, 0.042, 0.050, 2.6], [0.450, 0.0, 0.880, 0.128, 0.086, 0.080, 2.9], [0.560, 0.0, 0.862, 0.148, 0.124, 0.110, 3.1], [0.680, 0.0, 0.842, 0.146, 0.138, 0.110, 3.1], [0.780, 0.0, 0.826, 0.128, 0.110, 0.090, 2.9], [0.850, 0.0, 0.814, 0.106, 0.052, 0.070, 2.6], [0.880, 0.0, 0.806, 0.060, 0.016, 0.030, 2.2]], 110, 100).map(knees);
    // slots over the front let the airbox breathe
    let slot = |p: Vec3| (0..4).map(|i| { let u = 0.418 + 0.030 * i as f32; let lean = 0.18 * p.x.abs(); rounded(Vec2::new(-p.z - u - lean, p.x.abs() - 0.064), Vec2::new(0.0062, 0.034), 0.005) }).fold(0.02f32, f32::min).max(0.880 - p.y).clamp(-0.02, 0.02);
    b.sheet("tank", hood.drop(slot), Finish::Paint, 1.6, 17.0, &crate::kit::metal(1.9e8, 3.2e8, 0.30));
    let liner = pod(&[[0.385, 0.0, 0.888, 0.060, 0.020, 0.030, 2.4], [0.450, 0.0, 0.874, 0.120, 0.078, 0.060, 2.9], [0.560, 0.0, 0.856, 0.140, 0.116, 0.080, 3.1], [0.620, 0.0, 0.850, 0.120, 0.100, 0.070, 3.0]], 40, 60);
    b.rides("tank liner", liner, Finish::Black, 0.1, "tank");
    // the rubber the chest and the elbows lie on
    let k = 1.022f32;
    let pad = pod(&[[0.560, 0.0, 0.862, 0.148 * k, 0.127, 0.110, 3.1], [0.680, 0.0, 0.842, 0.146 * k, 0.141, 0.110, 3.1], [0.780, 0.0, 0.826, 0.128 * k, 0.113, 0.090, 2.9], [0.850, 0.0, 0.814, 0.106 * k, 0.055, 0.070, 2.6], [0.883, 0.0, 0.806, 0.062, 0.018, 0.030, 2.2]], 90, 100).map(knees);
    b.rides("tank pad", pad.keep(|p| (0.700 + 0.30 * (0.985 - p.y).max(0.0) + p.z).max(0.800 - p.y).clamp(-0.02, 0.02)), Finish::Rubber, 0.2, "tank");
    b.rides("tank cap", turned(at(0.585, 0.0, 0.984), at(-0.05, 0.0, 1.0), &[[-0.004, 0.0], [-0.004, 0.036], [0.003, 0.035], [0.005, 0.028], [0.005, 0.012], [0.012, 0.010], [0.012, 0.0]], 40), Finish::Gold, 0.15, "tank");
    b.bolt("tank", "frame beam ~", at(0.460, 0.115, 0.815), 8.0);
    b.bolt("tank", "frame beam ~", at(0.760, 0.125, 0.745), 8.0);
    b.rides("side cover ~", panel(&[[0.700, 0.720], [0.690, 0.790], [0.830, 0.780], [0.930, 0.770], [1.010, 0.800], [1.020, 0.735], [0.930, 0.625], [0.870, 0.590], [0.800, 0.650]], |u, h| 0.156 - 0.045 * ease(0.86, 1.02, u) - 0.10 * (h - 0.78).max(0.0), 0.0016), Finish::Carbon, 0.22, "frame beam ~");
    // tail: narrow at the seat, then a box with a blunt end
    let rows = [[0.850, 0.0, 0.812, 0.090, 0.014, 0.030, 2.6], [0.900, 0.0, 0.812, 0.112, 0.024, 0.040, 3.2], [1.000, 0.0, 0.820, 0.124, 0.024, 0.052, 3.6], [1.060, 0.0, 0.834, 0.122, 0.040, 0.066, 3.6], [1.110, 0.0, 0.860, 0.116, 0.116, 0.076, 3.4], [1.170, 0.0, 0.894, 0.112, 0.132, 0.080, 3.3], [1.300, 0.0, 0.946, 0.104, 0.120, 0.084, 3.3], [1.430, 0.0, 0.988, 0.092, 0.104, 0.086, 3.4], [1.505, 0.0, 1.008, 0.080, 0.086, 0.084, 3.6], [1.530, 0.0, 1.012, 0.064, 0.064, 0.066, 3.2]];
    let line = |u: f32| glide(&[[0.85, 0.780], [1.06, 0.800], [1.20, 0.868], [1.35, 0.925], [1.53, 0.978]], u);
    let whole = pod(&rows, 120, 96);
    b.sheet("tail", outward(whole.keep(|p| (line(-p.z) - p.y).clamp(-0.02, 0.02)).thick(0.0018)), Finish::Paint, 1.8, 1.1, &shell);
    b.sheet("tail tray", outward(whole.keep(|p| (p.y - line(-p.z)).max(0.94 + p.z).clamp(-0.02, 0.02)).thick(0.0018)), Finish::Carbon, 1.8, 0.7, &shell);
    b.weld("tail", "tail tray", 0.020, 0.06, 2.5);
    b.bolt("tail tray", "seat frame ~", at(1.080, 0.105, 0.780), 3.5);
    b.bolt("tail tray", "seat frame ~", at(1.350, 0.085, 0.900), 3.5);
    b.bolt("tail", "seat frame ~", at(1.000, 0.115, 0.790), 3.5);
    let pad = pod(&[[0.862, 0.0, 0.826, 0.050, 0.006, 0.010, 2.4], [0.890, 0.0, 0.828, 0.100, 0.020, 0.016, 3.0], [0.970, 0.0, 0.832, 0.122, 0.021, 0.018, 3.6], [1.050, 0.0, 0.846, 0.120, 0.022, 0.022, 3.5], [1.076, 0.0, 0.858, 0.090, 0.018, 0.020, 2.8], [1.084, 0.0, 0.862, 0.040, 0.008, 0.010, 2.2]], 50, 60);
    b.sheet("seat", pad, Finish::Black, 4.0, 0.7, &plastic());
    b.weld("seat", "tail", 0.05, 0.10, 0.8);
    // the stop behind the rider, a block of foam with a row of holes in its foot
    let stop = pod(&[[1.066, 0.0, 0.940, 0.030, 0.020, 0.020, 2.6], [1.076, 0.0, 0.942, 0.078, 0.050, 0.046, 3.2], [1.100, 0.0, 0.952, 0.086, 0.058, 0.060, 3.4], [1.128, 0.0, 0.962, 0.076, 0.052, 0.060, 3.2], [1.140, 0.0, 0.964, 0.030, 0.020, 0.030, 2.6]], 40, 64);
    b.rides("tail stop", stop, Finish::Rubber, 0.25, "tail");
    b.rides("tail stop slots", [0.040f32, 0.060].iter().fold(Mesh::default(), |m, y| m.with(&boxed(at(1.083, *y, 0.880), [0.0045, 0.013, 0.004], 0.003).both())), Finish::Black, 0.01, "tail");
    // four fins: two upright near the middle, two swept outside, and a small wing under each
    let up = at(0.42, 0.24, 1.0).normalize();
    let fin = |foot: Vec3, up: Vec3, tall: f32, c: [f32; 2]| { let l: Vec<Vec3> = (0..=8).map(|i| foot + up * (tall * i as f32 / 8.0)).collect(); wing(&l, at(-0.97, 0.0, 0.20).normalize(), c, 0.0075) };
    b.rides("tail fin ~", fin(at(1.270, 0.048, 1.055), up, 0.118, [0.130, 0.076]), Finish::Paint, 0.10, "tail");
    b.rides("tail wing ~", fin(at(1.420, 0.078, 1.040), at(0.46, 0.62, 0.86).normalize(), 0.138, [0.135, 0.080]), Finish::Paint, 0.10, "tail");
    b.rides("tail blade ~", wing(&[at(1.250, 0.100, 0.960), at(1.300, 0.140, 0.972), at(1.340, 0.158, 0.996)], at(-0.95, 0.0, -0.26).normalize(), [0.150, 0.090], 0.007), Finish::Carbon, 0.08, "tail");
    b.rides("tail studs ~", studs(&[[1.180, 0.900], [1.300, 0.950], [1.440, 0.985], [1.130, 0.850]], |u, _| glide(&[[1.110, 0.1165], [1.170, 0.1125], [1.300, 0.1045], [1.430, 0.0925]], u)), Finish::Titanium, 0.01, "tail");
    // rain lamp, camera and aerials
    let row = (0..7).fold(boxed(at(1.531, 0.0, 1.014), [0.030, 0.012, 0.004], 0.003), |m, i| m.with(&boxed(at(1.535, -0.024 + 0.008 * i as f32, 1.014), [0.0028, 0.008, 0.002], 0.0012)));
    b.rides("tail lamp", row, Finish::RedLens, 0.06, "tail");
    b.rides("tail camera", boxed(at(1.490, 0.0, 1.106), [0.014, 0.012, 0.018], 0.004).with(&turned(at(1.508, 0.0, 1.106), at(1.0, 0.0, 0.0), &[[-0.004, 0.0], [-0.004, 0.0075], [0.004, 0.0075], [0.005, 0.0]], 24)), Finish::Black, 0.10, "tail");
    b.rides("tail aerial", boxed(at(1.220, 0.0, 1.043), [0.022, 0.006, 0.028], 0.005), Finish::Black, 0.08, "tail");
    b.rides("tail strap", Mesh::sweep(&path(&[at(1.150, -0.108, 0.930), at(1.140, -0.080, 1.012), at(1.140, 0.0, 1.032), at(1.140, 0.080, 1.012), at(1.150, 0.108, 0.930)], 0.006), &ellipse(0.0014, 0.0100, 12), true, false, |_| Vec3::Z, |_| 1.0), Finish::Black, 0.03, "tail");
    let _ = x;
}
