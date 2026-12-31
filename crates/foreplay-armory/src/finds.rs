// SPDX-License-Identifier: MPL-2.0
//! Things to find and to pick up, and the machine that hums on a house wall: a jerrycan, a reel of
//! copper wire, a spark plug, scrap steel, a diver's watch, sea glass, a ribbon on a pole, an air
//! conditioner. Metres; each lies or stands on height 0 as one would find it.

use crate::drone::{facing, set, tube};
use crate::guns::{BRASS, BRIGHT, Bench, CORD, Look, STEEL};
use crate::solid::{Way, block, lofted, milled, ring, soft, turned, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// What was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Find {
    /// A steel can for 20 litres of fuel.
    Jerrycan,
    /// A wooden drum of copper wire, on its side.
    Reel,
    SparkPlug,
    /// Pipes, an angle, a gear wheel and a torn plate, rusty.
    Scrap,
    /// Face up, its strap open.
    Watch,
    /// Three pebbles of bottle glass that the sea has ground.
    SeaGlass,
    /// A pole with three streamers that blow to +X.
    Ribbon,
    /// The outer half of an air conditioner on its brackets; the wall is at z = 0.
    Cooler,
}

impl Find {
    pub const ALL: [Find; 8] = [Find::Jerrycan, Find::Reel, Find::SparkPlug, Find::Scrap, Find::Watch, Find::SeaGlass, Find::Ribbon, Find::Cooler];
}

const RED: Look = (Stuff::PaintedSteel, 0.0);
const WHITE: Look = (Stuff::Plaster, 0.0);
const PINE: Look = (Stuff::Timber, 1.0);
const CHALK: Look = (Stuff::PaintedWood, 0.0);
const RUST: Look = (Stuff::CastIron, 0.0);
const COPPER: Look = (Stuff::Bronze, 0.0);
const BLACK: Look = (Stuff::Aluminium, 0.0);
const RUBBER: Look = (Stuff::Dark, 1.0);
const PLASTIC: Look = (Stuff::Dark, 0.0);
const LUME: Look = (Stuff::StainedGlass, 1.0);
const SILK: Look = (Stuff::Leaf, 0.0);

/// `step` 0 is for the hand, 1 for across a street, 2 for the end of it; only the cooler has more than one.
#[must_use]
pub fn find(what: Find, seed: u64, step: usize) -> BuildingModel {
    let mut b = Bench::default();
    let mut r = Rng::new(seed ^ 0xF1_4D5);
    match what {
        Find::Jerrycan => jerrycan(&mut b),
        Find::Reel => reel(&mut b, &mut r),
        Find::SparkPlug => plug(&mut b),
        Find::Scrap => scrap(&mut b, &mut r),
        Find::Watch => watch(&mut b),
        Find::SeaGlass => sea_glass(&mut b, &mut r),
        Find::Ribbon => ribbon(&mut b, &mut r),
        Find::Cooler => cooler(&mut b, step),
    }
    b.finish()
}

fn jerrycan(b: &mut Bench) {
    let body = [[-0.160, 0.006], [0.160, 0.006], [0.166, 0.030], [0.166, 0.290], [0.112, 0.342], [-0.150, 0.342], [-0.166, 0.322]];
    // two pressed halves, a weld between them
    b.put(milled(&soft(&body, 0.022), Way::Across, 0.0015, 0.0790, 0.0130), RED);
    b.put(milled(&soft(&body, 0.022), Way::Across, -0.0790, -0.0015, 0.0130), RED);
    let seam: Vec<[f64; 2]> = body.iter().map(|p| [p[0] * 1.028, 0.174 + (p[1] - 0.174) * 1.028]).collect();
    b.put(milled(&soft(&seam, 0.022), Way::Across, -0.0024, 0.0024, 0.0010), RED);
    for x in [-1.0, 1.0] {
        // the cross and the sunk frame round it
        for a in [0.72, -0.72] {
            let rib = milled(&soft(&[[-0.158, -0.0095], [0.158, -0.0095], [0.158, 0.0095], [-0.158, 0.0095]], 0.0090), Way::Across, 0.0, 0.0072, 0.0050);
            let rib = if x > 0.0 { rib } else { crate::solid::mirrored(rib) };
            b.put(set(rib, v3(x * 0.0765, 0.164, 0.0), DMat3::from_rotation_x(a)), RED);
        }
        let hub = turned(&[[0.0, 0.034], [0.006, 0.033], [0.0086, 0.028], [0.0086, 0.0]], v3(x * 0.0745, 0.164, 0.0), DVec3::X * x, 30);
        b.put(hub, RED);
        for (z, y) in [(0.0, 0.040), (0.0, 0.292)] {
            let bead = milled(&soft(&[[z - 0.105, y - 0.0055], [z + 0.105, y - 0.0055], [z + 0.105, y + 0.0055], [z - 0.105, y + 0.0055]], 0.0052), Way::Across, 0.0, 0.0056, 0.0036);
            let bead = if x > 0.0 { bead } else { crate::solid::mirrored(bead) };
            b.put(set(bead, v3(x * 0.0765, 0.0, 0.0), DMat3::IDENTITY), RED);
        }
    }
    // three handles side by side
    for x in [-0.050, 0.0, 0.050] {
        b.put(tube(&[v3(x, 0.330, -0.140), v3(x, 0.366, -0.134), v3(x, 0.384, -0.108), v3(x, 0.386, -0.030), v3(x, 0.384, 0.040), v3(x, 0.366, 0.066), v3(x, 0.330, 0.070)], 6, 0.0078, 16), RED);
        for z in [-0.140, 0.070] {
            b.put(turned(&[[0.0, 0.0135], [0.004, 0.0130], [0.0075, 0.0100], [0.0085, 0.0078]], v3(x, 0.340, z), DVec3::Y, 18), RED);
        }
    }
    // the mouth on the slope, its lid, clamp and pin
    let up = v3(0.0, 0.054, 0.052).normalize();
    let at = v3(0.0, 0.314, 0.141);
    b.put(turned(&[[-0.010, 0.030], [0.014, 0.030], [0.016, 0.028], [0.016, 0.0]], at, up, 34), RED);
    b.put(turned(&[[0.0165, 0.0320], [0.0175, 0.0335], [0.0235, 0.0335], [0.0265, 0.0310], [0.0280, 0.0230], [0.0280, 0.0]], at, up, 34), BLACK);
    b.put(turned(&[[0.0145, 0.0316], [0.0168, 0.0316]], at, up, 34), RUBBER);
    let across = DMat3::from_cols(DVec3::X, up, DVec3::X.cross(up));
    b.put(set(block(v3(-0.0085, 0.0262, -0.040), v3(0.0085, 0.0305, 0.044), 0.0014), at, across), STEEL);
    b.put(set(block(v3(-0.0150, 0.0050, 0.0380), v3(0.0150, 0.0300, 0.0425), 0.0014), at, across), STEEL);
    for s in [-1.0, 1.0] {
        b.put(set(block(v3(s * 0.0145 - 0.0022, 0.0, -0.046), v3(s * 0.0145 + 0.0022, 0.0320, -0.0300), 0.0012), at, across), STEEL);
    }
    b.put(turned(&[[-0.0190, 0.0], [-0.0190, 0.0034], [0.0190, 0.0034], [0.0190, 0.0]], at + across * v3(0.0, 0.0240, -0.0385), DVec3::X, 14), BRIGHT);
    // the chain that keeps the pin
    b.put(tube(&[at + across * v3(0.0190, 0.024, -0.0385), at + across * v3(0.0300, 0.010, -0.030), at + across * v3(0.0310, -0.006, -0.014)], 6, 0.0012, 6), BRIGHT);
}

/// The part of a round board between two heights, as an outline of (z, y).
fn slat(r: f64, lo: f64, hi: f64) -> Vec<DVec2> {
    let n = 14;
    let (a, b) = ((lo / r).clamp(-0.999, 0.999).asin(), (hi / r).clamp(-0.999, 0.999).asin());
    let side = |k: i32| a + (b - a) * f64::from(k) / f64::from(n);
    (0..=n).map(|k| v2(r * side(k).cos(), r * side(k).sin())).chain((0..=n).rev().map(|k| v2(-r * side(k).cos(), r * side(k).sin()))).collect()
}

fn reel(b: &mut Bench, r: &mut Rng) {
    let mid = v3(0.0, 0.17, 0.0);
    let roll = DMat3::from_rotation_x(0.35);
    for s in [-1.0, 1.0] {
        // five boards, two battens across them, a steel plate round the hole
        for k in 0..5 {
            let lo = -0.17 + 0.068 * f64::from(k);
            let jut = r.span(-0.0012, 0.0012);
            let p = slat(0.17, lo + 0.0010, lo + 0.0670);
            let (x0, x1) = (s * 0.112 + jut, s * 0.130 + jut);
            b.put(set(milled(&p, Way::Across, x0.min(x1), x0.max(x1), 0.0016), mid, roll), PINE);
        }
        for z in [-0.078, 0.078] {
            let (x0, x1) = (s * 0.131, s * 0.146);
            b.put(set(block(v3(x0.min(x1), -0.128, z - 0.021), v3(x0.max(x1), 0.128, z + 0.021), 0.0022), mid, roll), PINE);
            for y in [-0.102, -0.034, 0.034, 0.102] {
                b.put(turned(&[[-0.001, 0.0042], [0.0008, 0.0040], [0.0014, 0.0]], mid + roll * v3(s * 0.146, y, z + r.span(-0.004, 0.004)), DVec3::X * s, 10), STEEL);
            }
        }
        b.put(turned(&[[0.0, 0.040], [0.0025, 0.0396], [0.0030, 0.038], [0.0030, 0.016], [-0.010, 0.015], [-0.010, 0.0]], mid + DVec3::X * s * 0.130, DVec3::X * s, 34), STEEL);
        for k in 0..4 {
            let a = FRAC_PI_4 + FRAC_PI_2 * f64::from(k);
            b.put(turned(&[[0.0, 0.0052], [0.0036, 0.0052], [0.0042, 0.0044], [0.0042, 0.0]], mid + v3(s * 0.133, 0.028 * a.sin(), 0.028 * a.cos()), DVec3::X * s, 6), BRIGHT);
        }
    }
    // turn beside turn, each a little off, the last layer half run out
    let wire = 0.0034;
    let turns = 32;
    let mut line = vec![[-0.1115, 0.030], [-0.1115, 0.110]];
    for k in 0..turns {
        let x = -0.1100 + 2.0 * wire * (f64::from(k) + 0.5);
        let layer = if k < 19 { 0.1260 } else { 0.1195 } + r.span(-0.0007, 0.0007);
        for a in [0.0, 0.18, 0.36, 0.5, 0.64, 0.82, 1.0] {
            let t = PI * a;
            line.push([x - wire * t.cos(), layer + wire * t.sin()]);
        }
    }
    line.extend([[0.1115, 0.110], [0.1115, 0.030]]);
    b.put(turned(&line, mid, DVec3::X, 60), COPPER);
    // the loose end springs off and lies on the ground
    let x = 0.020;
    b.put(tube(&[mid + v3(x, 0.060, 0.1115), mid + v3(x + 0.002, 0.000, 0.1300), mid + v3(x + 0.010, -0.080, 0.150), mid + v3(x + 0.028, -0.150, 0.178), mid + v3(x + 0.060, -0.1665, 0.226), mid + v3(x + 0.020, -0.1665, 0.272), mid + v3(x - 0.050, -0.1660, 0.262), mid + v3(x - 0.072, -0.1600, 0.214), mid + v3(x - 0.030, -0.1500, 0.190)], 9, wire, 10), COPPER);
}

fn plug(b: &mut Bench) {
    // tip down as one holds it: electrode, thread, nut, ribbed ceramic, terminal
    let mut thread = vec![[0.0060, 0.0], [0.0060, 0.0052], [0.0070, 0.0062]];
    for k in 0..12 {
        let y = 0.0075 + 0.00125 * f64::from(k);
        thread.extend([[y, 0.0062], [y + 0.0005, 0.0070], [y + 0.0008, 0.0070]]);
    }
    thread.extend([[0.0235, 0.0062], [0.0240, 0.0104], [0.0262, 0.0104], [0.0268, 0.0098], [0.0268, 0.0]]);
    let up = |line: &[[f64; 2]], n: usize| turned(line, DVec3::ZERO, DVec3::Y, n);
    b.put(up(&thread, 30), BRIGHT);
    b.put(up(&[[0.0268, 0.0], [0.0268, 0.0112], [0.0275, 0.0120], [0.0370, 0.0120], [0.0378, 0.0112], [0.0378, 0.0]], 6), BRIGHT);
    b.put(up(&[[0.0376, 0.0095], [0.0405, 0.0092], [0.0412, 0.0080]], 28), BRIGHT);
    let mut cup = vec![[0.0405, 0.0072], [0.0480, 0.0070]];
    for k in 0..5 {
        let y = 0.0490 + 0.0040 * f64::from(k);
        cup.extend([[y, 0.0060], [y + 0.0009, 0.0060], [y + 0.0016, 0.0068], [y + 0.0028, 0.0068], [y + 0.0036, 0.0060]]);
    }
    cup.extend([[0.0700, 0.0056], [0.0720, 0.0050], [0.0724, 0.0]]);
    b.put(up(&cup, 28), WHITE);
    b.put(up(&[[0.0715, 0.0030], [0.0745, 0.0030], [0.0748, 0.0040], [0.0790, 0.0040], [0.0800, 0.0030], [0.0800, 0.0]], 20), BRASS);
    b.put(up(&[[0.0030, 0.0], [0.0030, 0.0013], [0.0070, 0.0015]], 14), COPPER);
    b.put(up(&[[0.0042, 0.0018], [0.0060, 0.0034], [0.0075, 0.0040]], 18), WHITE);
    b.put(tube(&[v3(0.0056, 0.0075, 0.0), v3(0.0060, 0.0030, 0.0), v3(0.0045, 0.0008, 0.0), v3(0.0004, 0.0007, 0.0), v3(-0.0014, 0.0008, 0.0)], 5, 0.0008, 8), STEEL);
}

/// A pipe from `at` along `d`, its bore open.
fn pipe(at: DVec3, d: DVec3, long: f64, r: f64) -> PieceMesh {
    turned(&[[0.05, 0.0], [0.05, r * 0.80], [0.0, r * 0.82], [0.0006, r * 0.98], [0.004, r], [long - 0.004, r], [long, r * 0.98], [long, r * 0.82], [long - 0.05, r * 0.80], [long - 0.05, 0.0]], at, d.normalize(), 26)
}

fn scrap(b: &mut Bench, r: &mut Rng) {
    // three pipes thrown on each other
    b.put(pipe(v3(-0.42, 0.024, -0.16), v3(1.0, 0.004, 0.26), 0.92, 0.0240), RUST);
    b.put(pipe(v3(-0.30, 0.018, 0.20), v3(1.0, 0.074, -0.55), 0.80, 0.0180), RUST);
    b.put(tube(&[v3(0.33, 0.021, 0.30), v3(0.20, 0.022, 0.12), v3(0.09, 0.058, -0.06), v3(0.04, 0.090, -0.18), v3(0.035, 0.098, -0.33)], 9, 0.0150, 20), STEEL);
    // a coupling and a flange with its bolts
    b.put(turned(&[[0.0, 0.0240], [0.0, 0.0300], [0.002, 0.0320], [0.048, 0.0320], [0.050, 0.0300], [0.050, 0.0240]], v3(-0.09, 0.0255, -0.0745), v3(1.0, 0.004, 0.26).normalize(), 28), RUST);
    // an angle iron
    let l = [[0.0, 0.0], [0.050, 0.0], [0.050, 0.005], [0.006, 0.006], [0.005, 0.050], [0.0, 0.050]].map(|p| v2(p[0], p[1]));
    b.put(set(milled(&l, Way::Along, -0.36, 0.30, 0.0009), v3(0.12, 0.001, 0.02), DMat3::from_rotation_y(0.95)), RUST);
    // a gear wheel that leans on a pipe
    let teeth = 26;
    let gear: Vec<DVec2> = (0..teeth * 4)
        .map(|k| {
            let out = matches!(k % 4, 1 | 2);
            let a = TAU * (f64::from(k) + if out { 0.0 } else if k % 4 == 0 { 0.25 } else { -0.25 }) / f64::from(teeth * 4);
            v2(a.cos(), a.sin()) * if out { 0.0880 } else { 0.0760 }
        })
        .collect();
    let lean = DMat3::from_rotation_y(0.7) * DMat3::from_rotation_x(-0.24);
    let at = v3(-0.17, 0.034, 0.055);
    b.put(set(milled(&gear, Way::Up, -0.0110, 0.0110, 0.0012), at, lean), STEEL);
    for s in [-1.0, 1.0] {
        b.put(turned(&[[0.0105, 0.0300], [0.0200, 0.0290], [0.0215, 0.0275], [0.0215, 0.0150], [0.0020, 0.0145], [0.0020, 0.0]], at, lean * DVec3::Y * s, 26), STEEL);
        b.put(turned(&[[0.0090, 0.0640], [0.0130, 0.0630], [0.0130, 0.0560], [0.0090, 0.0550]], at, lean * DVec3::Y * s, 40), RUST);
    }
    // a plate torn along one side, curled up there
    let n = 26;
    let rows: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            let jag = if i == 0 || i == n { 0.0 } else { r.span(-0.012, 0.012) };
            let end = 0.13 + jag + 0.02 * (t * 9.0).sin();
            let curl = |z: f64| 0.0035 + 0.030 * ((z - 0.02).max(0.0) / 0.11).powi(2) * (0.6 + 0.4 * (t * 5.0).sin());
            let x = -0.19 + 0.38 * t;
            let zs: Vec<f64> = (0..=8).map(|k| -0.11 + (end + 0.11) * f64::from(k) / 8.0).collect();
            zs.iter().map(|&z| v3(x, curl(z) + 0.0018, z)).chain(zs.iter().rev().map(|&z| v3(x, curl(z) - 0.0018, z))).collect()
        })
        .collect();
    b.put(set(lofted(&rows), v3(0.22, 0.0, -0.26), DMat3::from_rotation_y(-0.5)), RUST);
}

fn watch(b: &mut Bench) {
    let up = |line: &[[f64; 2]], n: usize| turned(line, DVec3::ZERO, DVec3::Y, n);
    // the case, a ring one can turn, the dial sunk in it
    b.put(up(&[[0.0040, 0.0], [0.0040, 0.0235], [0.0055, 0.0262], [0.0110, 0.0270], [0.0130, 0.0262], [0.0136, 0.0250], [0.0136, 0.0]], 48), BRIGHT);
    let grip: Vec<DVec2> = (0..120).map(|k| { let a = TAU * f64::from(k) / 120.0; v2(a.cos(), a.sin()) * if k % 5 < 3 { 0.0268 } else { 0.0258 } }).collect();
    b.put(milled(&grip, Way::Up, 0.0132, 0.0166, 0.0004), BLACK);
    b.put(up(&[[0.0166, 0.0252], [0.0180, 0.0236], [0.0180, 0.0214], [0.0172, 0.0210], [0.0168, 0.0206], [0.0168, 0.0]], 48), PLASTIC);
    for k in 0..12 {
        let a = TAU * f64::from(k) / 12.0;
        let (long, wide) = if k % 3 == 0 { (0.0026, 0.0011) } else { (0.0014, 0.0008) };
        b.put(set(block(v3(-wide, 0.0166, -long), v3(wide, 0.0174, long), 0.0002), v3(a.sin(), 0.0, a.cos()) * 0.0172, facing(v3(a.sin(), 0.0, a.cos()))), LUME);
        if k % 3 == 0 {
            b.put(turned(&[[0.0178, 0.0009], [0.0184, 0.0008], [0.0185, 0.0]], v3(a.sin() * 0.0226, 0.0, a.cos() * 0.0226), DVec3::Y, 10), if k == 0 { LUME } else { BRIGHT });
        }
    }
    // ten past ten
    for (a, long, wide, y) in [(-0.95, 0.0095, 0.0011, 0.0174), (1.10, 0.0142, 0.0009, 0.0179)] {
        b.put(set(block(v3(-wide, y, -0.002), v3(wide, y + 0.0004, long), 0.0002), DVec3::ZERO, facing(v3(f64::sin(a), 0.0, f64::cos(a)))), LUME);
    }
    b.put(set(block(v3(-0.0003, 0.0184, -0.005), v3(0.0003, 0.0187, 0.0150), 0.0001), DVec3::ZERO, facing(v3(0.35, 0.0, -0.94).normalize())), (Stuff::StainedGlass, 0.0));
    b.put(up(&[[0.0172, 0.0016], [0.0192, 0.0014], [0.0194, 0.0]], 14), BRIGHT);
    // crown between its guards
    let crown: Vec<[f64; 2]> = vec![[0.0255, 0.0020], [0.0278, 0.0020], [0.0280, 0.0036], [0.0318, 0.0036], [0.0326, 0.0028], [0.0326, 0.0]];
    b.put(turned(&crown, v3(0.0, 0.0090, 0.0), DVec3::X, 14), BRIGHT);
    for z in [-0.0062, 0.0062] {
        b.put(block(v3(0.0220, 0.0055, z - 0.0015), v3(0.0300, 0.0122, z + 0.0015), 0.0012), BRIGHT);
    }
    // lugs, and a rubber strap that waves over the sand
    for s in [-1.0, 1.0] {
        for x in [-0.0128, 0.0128] {
            let lug = [[0.018, 0.0120], [0.018, 0.0040], [0.0310, 0.0020], [0.0325, 0.0045], [0.0290, 0.0100]].map(|p| [p[0] * s, p[1]]);
            let mut lug: Vec<[f64; 2]> = lug.to_vec();
            if s > 0.0 {
                lug.reverse();
            }
            lug.reverse();
            b.put(milled(&soft(&lug, 0.0012), Way::Across, x - 0.0020, x + 0.0020, 0.0006), BRIGHT);
        }
        let long = if s > 0.0 { 0.098 } else { 0.068 };
        let n = 30;
        let rings: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                let z = 0.0285 + long * t;
                let y = 0.0050 + 0.0045 * (t * 5.2 + s).sin() * t;
                let rib = if i % 3 == 0 && t < 0.75 { 0.0004 } else { 0.0 };
                let end = if i == n { 0.62 } else if i == n - 1 { 0.88 } else { 1.0 };
                ring(v3(0.0, y, z * s), DVec3::X * s, DVec3::Y, (0.0106 - 0.0016 * t) * end, 0.0019 - rib, 4.0, 22)
            })
            .collect();
        b.put(lofted(&rings), RUBBER);
        if s < 0.0 {
            // the buckle
            let z = -(0.0285 + long + 0.003);
            b.put(tube(&[v3(-0.0118, 0.006, z + 0.006), v3(-0.0118, 0.006, z - 0.005), v3(-0.009, 0.006, z - 0.0075), v3(0.009, 0.006, z - 0.0075), v3(0.0118, 0.006, z - 0.005), v3(0.0118, 0.006, z + 0.006)], 4, 0.0011, 10), BRIGHT);
            b.put(tube(&[v3(-0.0118, 0.006, z + 0.005), v3(0.0118, 0.006, z + 0.005)], 2, 0.0009, 8), BRIGHT);
            b.put(tube(&[v3(0.0, 0.0065, z + 0.005), v3(0.0, 0.0085, z - 0.002), v3(0.0, 0.0078, z - 0.0085)], 4, 0.0008, 8), BRIGHT);
        } else {
            for k in 0..5 {
                b.put(turned(&[[0.0, 0.0012], [0.0032, 0.0012], [0.0034, 0.0010], [0.0034, 0.0]], v3(0.0, 0.0050 + 0.0010 * f64::from(k % 2), 0.080 + 0.008 * f64::from(k)), DVec3::Y, 10), PLASTIC);
            }
        }
    }
}

fn sea_glass(b: &mut Bench, r: &mut Rng) {
    // shards of bottles: flat, three to five corners, everything ground round
    for (k, (x, z, size, corners)) in [(0.0, 0.0, 0.034, 4), (0.058, 0.030, 0.016, 3), (-0.046, 0.038, 0.020, 5)].into_iter().enumerate() {
        let (p, q, bow) = (r.span(0.0, TAU), r.span(0.0, TAU), r.span(0.04, 0.09));
        let thick = 0.0052 + 0.10 * size;
        let turn = DMat3::from_rotation_y(p) * DMat3::from_rotation_x(r.span(-0.12, 0.12));
        // straight sides, as glass breaks, their corners long gone
        let sides: Vec<(f64, f64)> = (0..corners).map(|c| (TAU * (f64::from(c) + r.span(-0.22, 0.22)) / f64::from(corners) + q, r.span(0.80, 1.0))).collect();
        let n = 16;
        let rings: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let v = PI * (0.008 + 0.984 * f64::from(i) / f64::from(n));
                (0..40)
                    .map(|j| {
                        let a = TAU * f64::from(j) / 40.0;
                        let side = sides.iter().map(|(at, far)| ((a - at).cos().max(0.0) / far).powi(5)).sum::<f64>().powf(-1.0 / 5.0) + 0.012 * (a * 5.0 + q).sin();
                        // flat faces, a round rim, a chip here and there
                        let w = v.sin().powf(0.42) * size * side;
                        let h = -v.cos().signum() * v.cos().abs().powf(0.75) * thick;
                        let (x, z) = (w * a.cos() * 1.15, w * a.sin() * 0.85);
                        let dent = 0.0012 * ((x * 260.0 + q).sin() * (z * 310.0 + p).cos());
                        v3(x, h + bow * x * x / size + dent, -z)
                    })
                    .collect()
            })
            .collect();
        b.put(set(lofted(&rings), v3(x, thick * 0.95, z), turn), (Stuff::GlazedTile, 0.5 * k as f32));
    }
}

fn ribbon(b: &mut Bench, r: &mut Rng) {
    // a peeled branch, not quite straight, with rope round it where the ribbons are tied
    let top = 1.72;
    let n = 40;
    let way = |t: f64| v3(0.012 * (t * 4.1).sin(), top * t - 0.10 * (1.0 - t), 0.010 * (t * 5.3 + 1.0).sin());
    let rings: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            let knot = 0.0030 * (-((t - 0.37) / 0.020).powi(2)).exp() + 0.0025 * (-((t - 0.71) / 0.016).powi(2)).exp();
            let end = if i == n { 0.55 } else { 1.0 };
            let w = (0.0265 - 0.0090 * t + knot) * end;
            (0..22).map(|j| { let a = TAU * f64::from(j) / 22.0; let q = w * (1.0 + 0.05 * (a * 2.0 + t * 3.0).cos() + 0.02 * (a * 5.0).sin()); way(t) + v3(a.cos() * q, 0.0, -a.sin() * q) }).collect()
        })
        .collect();
    b.put(lofted(&rings), CHALK);
    let coil: Vec<DVec3> = (0..=70).map(|i| { let t = f64::from(i) / 70.0; let a = TAU * 7.0 * t; way(0.925 + 0.045 * t) + v3(a.cos(), 0.0, a.sin()) * 0.0205 }).collect();
    b.put(tube(&coil, 2, 0.0046, 8), CORD);
    for (k, (long, wide, y)) in [(0.98, 0.050, 0.962), (0.78, 0.042, 0.948), (0.60, 0.036, 0.934)].into_iter().enumerate() {
        let (p, q) = (r.span(0.0, TAU), 2.1 * k as f64);
        let n = 46;
        let from = way(y);
        let rings: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                // gathered at the knot, wider and freer towards the end, cut to a swallowtail
                let w = wide * (0.22 + 0.78 * (t * 4.0).min(1.0));
                let wave = t * (0.055 * (t * 8.5 + p).sin() + 0.020 * (t * 19.0 + q).sin());
                let hang = -0.16 * t * t + 0.030 * (t * 6.0 + q).sin() * t;
                let roll = 0.9 * (t * 5.0 + p).sin() * t;
                let c = from + v3(0.018 + long * t, hang, wave);
                let across = v3(0.0, roll.cos(), roll.sin());
                let thin = v3(0.0, -roll.sin(), roll.cos()) * 0.0009;
                let cells = 8;
                let edge = |s: f64| { let cut = if t > 0.86 { (t - 0.86) / 0.14 * 0.075 * (1.0 - s.abs()) } else { 0.0 }; c + across * (s * w) - DVec3::X * cut + v3(0.0, 0.0, 0.004 * (s * 5.0 + t * 30.0).sin() * t) };
                (0..=cells).map(|j| edge(2.0 * f64::from(j) / f64::from(cells) - 1.0) + thin).chain((0..=cells).rev().map(|j| edge(2.0 * f64::from(j) / f64::from(cells) - 1.0) - thin)).collect()
            })
            .collect();
        b.put(lofted(&rings), SILK);
    }
}

fn cooler(b: &mut Bench, step: usize) {
    let fine = step == 0;
    let sides = |n: usize| match step {
        0 => n,
        1 => n / 3 + 3,
        _ => n / 8 + 2,
    };
    let (z0, z1) = (0.065, 0.335);
    // the case, its lid and its skirt
    let case = [[-0.400, 0.030], [0.400, 0.030], [0.400, 0.545], [-0.400, 0.545]];
    let front = if step > 1 { case.map(|p| v2(p[0], p[1])).to_vec() } else { soft(&case, 0.014) };
    b.put(milled(&front, Way::Along, z0, z1, 0.0030), WHITE);
    b.put(milled(&soft(&[[-0.408, 0.540], [0.408, 0.540], [0.404, 0.562], [-0.404, 0.562]], 0.008), Way::Along, z0 - 0.006, z1 - 0.0030, 0.0030), WHITE);
    b.put(block(v3(-0.398, 0.014, z0 + 0.006), v3(0.398, 0.032, z1 - 0.006), 0.0020), PLASTIC);
    // the fan behind its guard, in a pressed ring
    let hub = v3(-0.105, 0.288, z1);
    let on = |line: &[[f64; 2]], n: usize| turned(line, hub, DVec3::Z, sides(n));
    b.put(on(&[[0.0, 0.232], [0.007, 0.228], [0.010, 0.220], [0.008, 0.211], [0.001, 0.206]], 72), WHITE);
    b.put(on(&[[0.0012, 0.207], [0.0012, 0.0]], 60), PLASTIC);
    if fine {
        for k in 0..3 {
            let a = TAU * f64::from(k) / 3.0 + 0.4;
            let rings: Vec<Vec<DVec3>> = (0..=7)
                .map(|i| {
                    let t = f64::from(i) / 7.0;
                    let q = a + 0.38 * t;
                    let e = v3(q.cos(), q.sin(), 0.0);
                    let s = v3(-q.sin(), q.cos(), 0.0);
                    let lean = 0.32;
                    ring(hub + e * (0.040 + 0.155 * t) + DVec3::Z * 0.0050, s * f64::cos(lean) + DVec3::Z * 0.06, DVec3::Z, 0.030 + 0.042 * (t * 2.4).sin().max(0.0), 0.0020, 2.0, 20)
                })
                .collect();
            b.put(lofted(&rings), (Stuff::Aluminium, 0.5));
        }
        b.put(on(&[[0.001, 0.046], [0.0085, 0.043], [0.0105, 0.034], [0.0110, 0.0]], 40), BLACK);
        for k in 0..13 {
            let r = 0.040 + 0.0140 * f64::from(k);
            let z = 0.0150 + 0.0040 * (1.0 - (r / 0.21).powi(2));
            b.put(on(&[[z - 0.0016, r], [z, r + 0.0016], [z + 0.0016, r], [z, r - 0.0016], [z - 0.0016, r]], 66), WHITE);
        }
        for k in 0..8 {
            let a = TAU * (f64::from(k) + 0.5) / 8.0;
            let e = v3(a.cos(), a.sin(), 0.0);
            b.put(tube(&[hub + e * 0.030 + DVec3::Z * 0.0172, hub + e * 0.120 + DVec3::Z * 0.0145, hub + e * 0.205 + DVec3::Z * 0.0112, hub + e * 0.222 + DVec3::Z * 0.0070], 4, 0.0019, 8), WHITE);
        }
        b.put(on(&[[0.0150, 0.036], [0.0205, 0.034], [0.0215, 0.028], [0.0215, 0.0]], 34), WHITE);
    } else if step == 1 {
        for k in 0..4 {
            let r = 0.050 + 0.042 * f64::from(k);
            b.put(on(&[[0.012, r - 0.0024], [0.017, r], [0.012, r + 0.0024]], 40), WHITE);
        }
    }
    // the other half of the front: louvres, a plate with the maker's name, a grip
    b.put(block(v3(0.168, 0.070, z1 - 0.002), v3(0.368, 0.380, z1 + 0.0012), 0.0006), PLASTIC);
    let slats = [17, 6, 0][step.min(2)];
    for k in 0..slats {
        let y = 0.076 + 0.300 * (f64::from(k) + 0.5) / f64::from(slats);
        let slat = [[z1 - 0.001, y - 0.0070], [z1 + 0.0085, y - 0.0085], [z1 + 0.0095, y - 0.0070], [z1 + 0.0010, y + 0.0035], [z1 - 0.001, y + 0.0035]];
        b.put(milled(&slat.map(|p| v2(p[0], p[1])), Way::Across, 0.170, 0.366, 0.0004), WHITE);
    }
    b.put(block(v3(0.196, 0.448, z1 - 0.001), v3(0.340, 0.488, z1 + 0.0022), 0.0008), (Stuff::Aluminium, 0.5));
    if fine {
        b.put(block(v3(0.206, 0.462, z1 + 0.0020), v3(0.262, 0.474, z1 + 0.0030), 0.0004), BRIGHT);
        for (x, y) in [(-0.386, 0.046), (0.386, 0.046), (-0.386, 0.526), (0.386, 0.526), (0.150, 0.046), (0.150, 0.526)] {
            b.screw(v3(x, y, z1), DVec3::Z, 0.0050);
        }
        // fins of the coil show at the open side
        for k in 0..34 {
            let y = 0.060 + 0.0135 * f64::from(k);
            b.put(block(v3(-0.4045, y, z0 + 0.030), v3(-0.399, y + 0.0060, z1 - 0.045), 0.0008), BLACK);
        }
    }
    // valves at the right, under a cover; two lagged pipes and a cable run down the wall
    b.put(block(v3(0.398, 0.070, 0.110), v3(0.428, 0.230, 0.205), 0.0060), WHITE);
    let bends = |x: f64, z: f64, low: f64| [v3(0.422, x, z), v3(0.462, x - 0.012, z * 0.82), v3(0.480, x - 0.060, z * 0.45), v3(0.482, x - 0.150, 0.040), v3(0.478, x - 0.70, 0.034), v3(0.484, low, 0.034)];
    for (y, z, r, low, look) in [(0.205, 0.180, 0.0170, -1.82, CHALK), (0.150, 0.150, 0.0130, -1.80, CHALK), (0.100, 0.125, 0.0055, -1.86, RUBBER)].into_iter().take(if step > 1 { 2 } else { 3 }) {
        let mut way = bends(y, z, low);
        // side by side on the wall
        let k = f64::from(u8::from(r < 0.015)) + f64::from(u8::from(r < 0.010));
        way[2..].iter_mut().for_each(|p| p.x += 0.031 * k - 0.010);
        b.put(tube(&way, [8, 3, 1][step.min(2)], r, sides(16)), look);
    }
    if step > 1 {
        return;
    }
    for y in [-0.42, -1.10, -1.70] {
        b.put(block(v3(0.446, y - 0.011, 0.0), v3(0.560, y + 0.011, 0.0150), 0.0014), STEEL);
        b.put(block(v3(0.452, y - 0.009, 0.0140), v3(0.546, y + 0.009, 0.0545), 0.0040), STEEL);
    }
    // the drain hose
    b.put(tube(&[v3(0.180, 0.020, 0.200), v3(0.184, -0.040, 0.190), v3(0.230, -0.110, 0.080), v3(0.250, -0.240, 0.026), v3(0.246, -0.900, 0.020), v3(0.250, -1.420, 0.024)], if fine { 9 } else { 3 }, 0.0085, sides(14)), RUBBER);
    // brackets of angle iron, rust at their feet
    for x in [-0.290, 0.290] {
        let l = [[0.0, 0.0], [0.034, 0.0], [0.034, 0.004], [0.004, 0.004], [0.004, 0.034], [0.0, 0.034]].map(|p| v2(p[0], -p[1])).into_iter().rev().collect::<Vec<_>>();
        b.put(set(milled(&l, Way::Along, 0.0, 0.385, 0.0008), v3(x - 0.017, 0.0, 0.0), DMat3::IDENTITY), STEEL);
        b.put(block(v3(x - 0.020, -0.330, 0.0), v3(x + 0.020, 0.004, 0.0050), 0.0010), STEEL);
        let (from, to) = (v3(x, -0.300, 0.004), v3(x, -0.012, 0.300));
        b.put(set(block(v3(-0.0140, -0.0022, 0.0), v3(0.0140, 0.0022, from.distance(to)), 0.0008), from, DMat3::from_rotation_x(-(to.y - from.y).atan2(to.z - from.z))), STEEL);
        for y in [-0.050, -0.270] {
            b.put(turned(&[[0.0045, 0.0110], [0.0062, 0.0110], [0.0062, 0.0]], v3(x, y, 0.0), DVec3::Z, sides(18)), RUST);
            b.put(turned(&[[0.0060, 0.0075], [0.0118, 0.0075], [0.0128, 0.0062], [0.0128, 0.0]], v3(x, y, 0.0), DVec3::Z, 6), RUST);
        }
        for z in [0.105, 0.300] {
            // rubber feet
            b.put(turned(&[[0.0, 0.0160], [0.003, 0.0180], [0.011, 0.0180], [0.014, 0.0160], [0.014, 0.0]], v3(x, 0.0, z), DVec3::Y, sides(20)), RUBBER);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything is whole, stands on the ground and is as large as the real thing.
    #[test]
    fn finds_are_whole() {
        for (what, size) in Find::ALL.into_iter().zip([0.40, 0.45, 0.080, 1.05, 0.21, 0.16, 1.72, 2.45]) {
            for fine in 0..3 {
                let m = find(what, 3, fine);
                let (mut lo, mut hi, mut n) = (DVec3::MAX, DVec3::MIN, 0);
                for q in &m.pieces {
                    for l in &m.shapes[q.shape as usize].lods {
                        n += l.mesh.indices.len() / 3;
                        for v in &l.mesh.vertices {
                            assert!((DVec3::from(v.normal.map(f64::from)).length() - 1.0).abs() < 0.02, "{what:?}: {:?}", v.normal);
                            let p = DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3])));
                            assert!(p.is_finite());
                            lo = lo.min(p);
                            hi = hi.max(p);
                        }
                    }
                }
                println!("{what:?} {fine}: {n} triangles, {lo:.3} to {hi:.3}");
                let long = (hi - lo).max_element();
                assert!((long / size - 1.0).abs() < 0.25, "{what:?} is {long} m");
                assert!(what == Find::Cooler || what == Find::Ribbon || lo.y > -0.012, "{what:?} is in the ground: {lo}");
            }
        }
    }
}
