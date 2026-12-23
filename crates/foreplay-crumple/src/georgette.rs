// SPDX-License-Identifier: MPL-2.0
//! Georgette: the red open two-seater of 1980, sharper in the nose than its sister Taffeta: a flat
//! prow over a thin black bumper, slatted panels in wings and quarters, a black screen frame, long
//! sails running down to a cut-off tail, and heavy bumpers. It stands on Taffeta's tubes and wheels.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, boxed, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::taffeta::{AXLE, GAP, REAR, alloy, blades, c, frame, grp, inside, joints, r, works};
use crate::vehicle::Matter;
use crate::works::{Loft, beam, blade, flat_spokes};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::LazyLock;

pub const CAR: Car = Car {
    name: "georgette",
    trim: Trim { paint: [0.52, 0.012, 0.008], second: [0.02; 3], metal: 0.0, seats: [0.42, 0.22, 0.10], carpet: [0.16, 0.08, 0.04] },
    weighs: 1230.0,
    drives: Drives { low: true, top_speed: 69.0, to_sixty: 6.6, grip: 1.1, front_drive: 0.0, redline_rpm: 7700.0, drag_area: 0.64, spring: 40_000.0 },
    make,
};

/// Stations of the skin, nose to tail: x, then height in the middle, wing crest (y, z), widest
/// point (y, z), and lower edge (y, z).
const LINES: [[f32; 8]; 27] = [
    [-0.004, 0.534, 0.080, 0.532, 0.150, 0.518, 0.110, 0.470],
    [0.002, 0.537, 0.250, 0.535, 0.300, 0.518, 0.250, 0.450],
    [0.014, 0.541, 0.390, 0.539, 0.430, 0.516, 0.380, 0.420],
    [0.036, 0.548, 0.520, 0.547, 0.570, 0.513, 0.510, 0.385],
    [0.064, 0.557, 0.592, 0.556, 0.645, 0.508, 0.580, 0.350],
    [0.110, 0.572, 0.632, 0.573, 0.694, 0.500, 0.630, 0.315],
    [0.200, 0.598, 0.660, 0.606, 0.740, 0.490, 0.680, 0.280],
    [0.310, 0.620, 0.680, 0.645, 0.772, 0.482, 0.715, 0.255],
    [0.450, 0.649, 0.697, 0.690, 0.800, 0.478, 0.745, 0.240],
    [0.600, 0.678, 0.712, 0.728, 0.822, 0.478, 0.775, 0.228],
    [0.800, 0.711, 0.725, 0.764, 0.840, 0.486, 0.782, 0.215],
    [0.980, 0.739, 0.733, 0.782, 0.845, 0.492, 0.782, 0.206],
    [1.200, 0.768, 0.735, 0.787, 0.842, 0.487, 0.779, 0.200],
    [1.380, 0.788, 0.736, 0.779, 0.837, 0.480, 0.778, 0.195],
    [1.600, 0.786, 0.738, 0.766, 0.833, 0.478, 0.789, 0.181],
    [1.900, 0.776, 0.742, 0.768, 0.832, 0.478, 0.792, 0.178],
    [2.200, 0.780, 0.748, 0.786, 0.838, 0.480, 0.793, 0.178],
    [2.500, 0.815, 0.754, 0.812, 0.846, 0.483, 0.798, 0.181],
    [2.750, 0.857, 0.757, 0.836, 0.851, 0.487, 0.805, 0.188],
    [3.000, 0.861, 0.755, 0.853, 0.857, 0.490, 0.811, 0.205],
    [3.320, 0.857, 0.746, 0.862, 0.862, 0.494, 0.806, 0.235],
    [3.600, 0.852, 0.734, 0.863, 0.856, 0.492, 0.796, 0.250],
    [3.850, 0.850, 0.720, 0.862, 0.842, 0.488, 0.775, 0.262],
    [4.020, 0.853, 0.706, 0.864, 0.818, 0.485, 0.745, 0.266],
    [4.100, 0.860, 0.694, 0.869, 0.798, 0.485, 0.720, 0.270],
    [4.140, 0.866, 0.686, 0.873, 0.784, 0.485, 0.700, 0.275],
    [4.156, 0.866, 0.681, 0.872, 0.776, 0.485, 0.690, 0.280],
];

static SKIN: LazyLock<Loft> = LazyLock::new(|| Loft::new(&LINES, |a| ease(0.45, 1.02, a), 1.7, 0.35));

/// The hollow that starts in the door and deepens to the black mouth behind it.
const MOUTH: f32 = 2.815;
fn hollow(x: f32, z: f32) -> f32 {
    if !(1.92..MOUTH).contains(&x) {
        return 0.0;
    }
    let k = (x - 1.92) / (MOUTH - 1.92);
    // its upper edge runs nearly level, the lower one falls away
    let (mid, half) = (0.722 - 0.022 * k, 0.012 + 0.070 * k);
    0.062 * ease(0.0, 1.0, k).powf(1.10) * ease(half + 0.014, half - 0.016, (z - mid).abs())
}

/// The skin from above.
fn top(x: f32, y: f32) -> Vec3 {
    c(x, y, SKIN.top(x, y))
}

/// The skin from the side, `out` proud of it.
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    c(x, SKIN.side(x, z) - hollow(x, z) + out, z)
}

fn half_skin() -> Mesh {
    SKIN.half(0.0082, 168, |x, y, z| {
        // a slight brow round each wheel
        let brow = if y > 0.70 { [AXLE, REAR].iter().map(|u| ease(0.030, 0.012, (Vec2::new(x - u, z - 0.325).length() - ARCH).abs())).sum::<f32>() * 0.0045 } else { 0.0 };
        c(x, y + brow - if y > 0.7 { hollow(x, z) } else { 0.0 }, z)
    })
}

const ARCH: f32 = 0.363;
/// Wheel openings; negative inside.
fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.62 {
        return 0.1;
    }
    [AXLE, REAR].iter().map(|u| {
        let d = Vec2::new(q.x - u, q.z - 0.325);
        if d.y > 0.0 { Vec2::new(d.x, d.y * 1.028).length() - ARCH } else { d.x.abs() - ARCH + 0.03 * d.y.abs() }
    }).fold(1.0, f32::min)
}

const WAIST: f32 = 0.482;

/// From above: negative inside the outline.
fn lid(k: &'static [[f32; 2]], round: f32) -> impl Fn(Vec3) -> f32 {
    let mut v: Vec<Vec2> = k.iter().map(|p| Vec2::from(*p)).collect();
    v.extend(k.iter().rev().map(|p| Vec2::new(p[0], -p[1])));
    move |p| if p.y < 0.55 { 1.0 } else { polygon(Vec2::new(AXLE - p.z, p.x.abs()), &v, round) }
}

const FRONT_LID: [[f32; 2]; 3] = [[0.165, 0.385], [1.02, 0.392], [1.275, 0.405]];
const ENGINE_LID: [[f32; 2]; 3] = [[2.960, 0.442], [3.70, 0.486], [4.070, 0.515]];
const POD: [[f32; 2]; 4] = [[0.232, 0.425], [0.490, 0.425], [0.490, 0.640], [0.232, 0.612]];
const VENT: [[f32; 2]; 4] = [[0.515, 0.440], [0.800, 0.440], [0.800, 0.632], [0.515, 0.632]];
const BANK: [f32; 4] = [3.030, 3.440, 0.080, 0.420];

/// Where the headlamps lie, asleep under their lids.
const LAMP: f32 = 0.360;

fn four(k: [[f32; 2]; 4], round: f32) -> impl Fn(Vec3) -> f32 {
    let v = k.map(Vec2::from);
    move |p| if p.y < 0.55 { 1.0 } else { polygon(Vec2::new(AXLE - p.z, p.x.abs()), &v, round) }
}

/// The hole the people sit in, screen foot to rear window.
fn cockpit(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.60 {
        return 1.0;
    }
    polygon(Vec2::new(q.x, q.y), &[[1.392, -0.1], [1.397, 0.2], [1.417, 0.38], [1.457, 0.52], [1.517, 0.612], [1.580, 0.660], [1.640, 0.694], [2.100, 0.700], [2.560, 0.704], [2.880, 0.700], [2.900, 0.60], [2.900, -0.1]].map(Vec2::from), 0.0)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { 1.0 } else { polygon(Vec2::new(q.x, q.z), &[[1.428, 0.232], [2.385, 0.232], [2.485, 0.32], [2.550, 0.50], [2.572, 0.95], [1.640, 0.95], [1.560, 0.77], [1.440, 0.52], [1.420, 0.38]].map(Vec2::from), 0.022) }
}

/// Everything painted that is cut from the skin.
fn panels(b: &mut Bench) {
    let mild = metal(1.95e8, 3.2e8, 0.75);
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = half_skin();
    let (front, engine, pod, vent) = (lid(&FRONT_LID, 0.022), lid(&ENGINE_LID, 0.030), four(POD, 0.012), four(VENT, 0.006));
    let bank = |p: Vec3| {
        let q = r(p);
        if q.z < 0.6 { 1.0 } else { (BANK[0] - q.x).max(q.x - BANK[1]).max(BANK[2] - q.y).max(q.y - BANK[3]) }
    };
    let step = |p: Vec3| {
        let q = r(p);
        if q.y < 0.7 { 1.0 } else { ((q.x - MOUTH).abs() - 0.006).max((q.z - 0.700).abs() - 0.080) }
    };
    let low = |p: Vec3| r(p).z - WAIST;
    b.stage = 3;
    let whole = skin.drop(arch).drop(cockpit).drop(|p| door(p) - GAP);
    let fore = |p: Vec3| r(p).x - 2.0;
    // upper half of the front, nose to screen, in one piece as if there were no seams
    let nose = whole.keep(fore).drop(low).drop(|p| front(p) - GAP).drop(|p| pod(p) - GAP).drop(|p| vent(p) - 0.0005);
    b.sheet("front body", fold(nose, 0.0022, 0.013).both(), Finish::Paint, 0.9, 21.0, &mild);
    let tail = whole.drop(fore).drop(low).drop(|p| engine(p) - GAP).drop(step);
    b.sheet("rear body", fold(tail, 0.0022, 0.013).both(), Finish::Paint, 0.9, 27.0, &mild);
    // below the black line
    let under = whole.keep(low);
    b.sheet("sill panel ~", fold(under.keep(|p| (1.2 - r(p).x).max(r(p).x - 3.1)), 0.0018, 0.010), Finish::Paint, 0.9, 6.5, &mild);
    b.sheet("front corner ~", fold(under.keep(|p| r(p).x - 0.8).drop(|p| r(p).x - 0.420), 0.0018, 0.010), Finish::Paint, 0.9, 1.0, &mild);
    b.sheet("rear corner ~", fold(under.keep(|p| 3.5 - r(p).x).drop(|p| 3.862 - r(p).x), 0.0018, 0.010), Finish::Paint, 0.9, 1.0, &mild);
    b.stage = 6;
    b.sheet("door ~", fold(skin.drop(cockpit).keep(|p| door(p) + GAP), 0.0022, 0.020), Finish::Paint, 0.9, 9.5, &mild);
    b.stage = 8;
    let cover = skin.keep(|p| front(p) + GAP);
    b.sheet("front lid", fold(cover.clone(), 0.0022, 0.012).both(), Finish::Paint, 1.2, 7.5, &alloy());
    let ribs = |p: Vec3| {
        let inside = front(p);
        let brace = ((r(p).y - 0.36 * ((r(p).x - 0.72) / 0.42).abs()).abs() - 0.035).min((r(p).x - 0.72).abs() - 0.04);
        (-(inside + 0.070)).min(brace).max(inside + 0.012)
    };
    b.sheet("front lid frame", cover.offset(-0.016).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 3.0, &alloy());
    b.sheet("lamp pod ~", fold(skin.keep(|p| pod(p) + GAP), 0.0022, 0.012), Finish::Paint, 1.0, 1.2, &mild);
    b.sheet("lamp vent ~", blades(10, 30, 0.008, |a, t, up| top(0.5125 + 0.290 * a, 0.4375 + 0.197 * t) + Vec3::Y * (up - 0.003)), Finish::Black, 1.2, 0.4, &alloy());
    let deck = skin.keep(|p| engine(p) + GAP);
    b.sheet("engine lid", fold(deck.drop(bank), 0.0022, 0.013).both(), Finish::Paint, 1.2, 10.0, &alloy());
    b.sheet("engine lid louvres ~", blades(13, 50, 0.011, |a, t, up| top(BANK[0] - 0.004 + (BANK[1] - BANK[0] + 0.008) * a, BANK[2] - 0.004 + (BANK[3] - BANK[2] + 0.008) * t) + Vec3::Y * (up - 0.0015)), Finish::Black, 1.2, 1.3, &alloy());
    b.sheet("engine lid frame", deck.offset(-0.018).keep(|p| {
        let i = engine(p);
        let brace = ((r(p).x - 3.52).abs() - 0.045).min(r(p).y - 0.035);
        (-(i + 0.040)).min(brace).max(i + 0.012)
    }).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 3.6, &alloy());
    // the black line that ties both halves, broken only by the wheels
    let line = |a: f32, z: f32| {
        let n = ((z - a) / 0.02).max(3.0) as usize;
        let l: Vec<Vec3> = (0..=n).map(|i| side(a + (z - a) * i as f32 / n as f32, WAIST, 0.0008)).collect();
        Mesh::sweep(&l, &ellipse(0.0030, 0.0068, 12), true, false, |_| Vec3::Y, |_| 1.0)
    };
    let mid = |a: f32| (AXLE + a * 0.329, REAR + a * 0.329);
    for (stage, n, on, runs) in [
        (3, "front waist line ~", "front body", vec![(0.415, mid(-1.0).0), (mid(1.0).0, 1.424)]),
        (6, "door waist line ~", "door ~", vec![(1.434, 2.540)]),
        (3, "rear waist line ~", "rear body", vec![(2.550, mid(-1.0).1), (mid(1.0).1, 3.865)]),
    ] {
        b.stage = stage;
        b.rides(n, runs.iter().fold(Mesh::default(), |m, k| m.with(&line(k.0, k.1))), Finish::Black, 0.3, on);
    }
    b.stage = 7;
    b.sheet("side intake ~", Mesh::grid(10, 26, |s, t| {
        // four dark walls running in behind the mouth
        let a = t * TAU;
        let (k, n) = (a.cos(), a.sin());
        let e = (k.abs().powi(8) + n.abs().powi(8)).powf(-0.125);
        let (d, z) = (0.034 * e * k, 0.700 + 0.078 * e * n);
        c(MOUTH - 0.004 + 0.11 * s, side(MOUTH + 0.004, z, 0.0).x - 0.036 + d - 0.05 * s, z)
    }), Finish::Black, 2.5, 0.6, &grp());
}

/// Where the sails stand: height and place of their ridge, and of their outer foot.
fn ridge(x: f32) -> (f32, f32) {
    let k = Curve::at_knots(vec![2.55, 2.62, 2.75, 2.90, 3.05, 3.20, 3.35, 3.50, 3.65, 3.80, 3.95, 4.05], [1.054, 1.060, 1.064, 1.060, 1.046, 1.026, 1.002, 0.976, 0.949, 0.921, 0.892, 0.871].map(|z| [z]).to_vec());
    (0.546 + 0.080 * (x - 2.60) / 1.45, k.at(x)[0])
}
fn foot(x: f32) -> Vec3 {
    let k = Curve::at_knots(vec![2.55, 2.75, 2.90, 3.15, 3.32, 3.50, 3.80, 4.05], [0.710, 0.709, 0.706, 0.698, 0.692, 0.686, 0.672, 0.648].map(|z| [z]).to_vec());
    let y = k.at(x)[0];
    c(x, y, top(x, y).y - 0.001)
}
fn roof(x: f32) -> f32 {
    let k = [[1.960, 1.085], [2.060, 1.106], [2.200, 1.117], [2.380, 1.117], [2.550, 1.110], [2.700, 1.098], [2.820, 1.084], [2.900, 1.066]];
    Curve::at_knots(k.map(|k| k[0]).to_vec(), k.map(|k| [k[1]]).to_vec()).at(x)[0]
}

/// Outer face of a sail, ridge to foot.
fn sail(x: f32, t: f32) -> Vec3 {
    let ((yr, zr), f) = (ridge(x), foot(x));
    let (y, z) = (f.x, f.y);
    let zr = zr.max(z + 0.0015);
    let k = Curve::new(&[[yr, zr], [yr + 0.014, zr - 0.10 * (zr - z)], [yr + (y - yr) * 0.45, zr - 0.44 * (zr - z)], [y - 0.030 * ((zr - z) / 0.2).min(1.0), z + 0.12 * (zr - z)], [y, z]]);
    let [y, z] = k.at(k.len() * t);
    c(x, y, z)
}

const SLATS: [[f32; 2]; 7] = [[2.612, 0.862], [2.616, 0.990], [2.655, 1.022], [2.735, 1.020], [2.93, 0.965], [3.080, 0.912], [3.110, 0.888]];

const SCREEN_LOW: [[f32; 3]; 6] = [[0.0, 1.380, 0.797], [0.20, 1.385, 0.797], [0.38, 1.405, 0.795], [0.52, 1.445, 0.788], [0.615, 1.505, 0.781], [0.664, 1.566, 0.779]];
const SCREEN_HIGH: [[f32; 3]; 6] = [[0.0, 1.960, 1.085], [0.20, 1.963, 1.083], [0.34, 1.970, 1.077], [0.44, 1.984, 1.067], [0.49, 1.998, 1.057], [0.515, 2.016, 1.046]];

fn screen(t: f32, h: f32) -> Vec3 {
    let line = |k: &[[f32; 3]]| Curve::new(&k.iter().map(|p| c(p[1], p[0], p[2]).to_array()).collect::<Vec<_>>());
    let (a, b) = (line(&SCREEN_LOW), line(&SCREEN_HIGH));
    Vec3::from(a.at(a.len() * t)).lerp(Vec3::from(b.at(b.len() * t)), h) + Vec3::new(0.0, 0.014, 0.008) * (h * PI).sin() * (1.0 - 0.6 * t)
}

/// How far out the side glass stands at a height.
fn flank(z: f32) -> f32 {
    0.703 - 0.545 * (z - 0.770) - 0.10 * (z - 0.770).powi(2)
}

/// Screen, roof panel, hoop with its sails, and glass.
fn upper(b: &mut Bench) {
    let mild = metal(1.95e8, 3.2e8, 0.75);
    let hot = metal(2.8e8, 4.1e8, 0.55);
    b.stage = 3;
    let louvre = SLATS.map(Vec2::from);
    let open = |p: Vec3| if p.y < 0.6 { 1.0 } else { polygon(Vec2::new(r(p).x, r(p).z), &louvre, 0.010) };
    let (na, nb) = (42usize, 144usize);
    let xa = |a: f32| 2.557 + (2.900 - 2.557) * a;
    let xb = |a: f32| 2.900 + (4.045 - 2.900) * a;
    let hoop = Mesh::grid(na, 60, |a, t| {
        let x = xa(a);
        let (yr, zr) = ridge(x);
        let zc = roof(x);
        let k = Curve::new(&[[0.0, zc], [0.30, zc - 0.005 - 0.3 * (zc - 1.066).max(0.0) * 0.05], [0.44, 0.35 * zr + 0.65 * zc - 0.004], [yr - 0.035, zr + 0.13 * (zc - zr)], [yr, zr]]);
        let [y, z] = k.at(k.len() * t);
        c(x, if t == 0.0 { 0.0 } else { y }, z)
    });
    let outer = Mesh::grid(na, 40, |a, t| sail(xa(a), t)).with(&Mesh::grid(nb, 40, |a, t| sail(xb(a), t)));
    let inner = Mesh::grid(nb, 26, |a, t| {
        let x = xb(a);
        let (yr, zr) = ridge(x);
        let y = yr - 0.060;
        let z = top(x, y).y - 0.001;
        let zr = zr.max(foot(x).y + 0.0015);
        let k = Curve::new(&[[y - 0.004, z], [y, z + 0.10 * (zr - z)], [y + 0.012, zr - 0.18 * (zr - z)], [y + 0.030, zr - 0.02 * (zr - z)], [yr, zr]]);
        let [y, z] = k.at(k.len() * t);
        c(x, y, z)
    });
    let shell = hoop.with(&outer).with(&inner).weld(1e-4).drop(open);
    b.sheet("roof hoop", shell.hem(0.0022, 0.012, |p| open(p).abs() < 0.004 || r(p).x < 2.56 || ((r(p).x - 2.900).abs() < 0.012 && r(p).y < 0.52)).both(), Finish::Paint, 0.9, 11.0, &mild);
    // behind each opening, black slats standing on edge
    let slats = blades(19, 44, 0.012, |a, t, up| {
        // they lean back with the screen of the door
        let x = 2.560 + 0.600 * a + 0.055 * (0.5 - t);
        let p = sail(x, 0.03 + 0.94 * t);
        p + Vec3::new(0.8, 0.6, 0.0) * (up - 0.014)
    });
    b.sheet("quarter louvre ~", slats.keep(|p| open(p + Vec3::new(0.8, 0.6, 0.0) * 0.010) - 0.010), Finish::Black, 1.0, 1.4, &mild);
    // screen and its frame
    let edge = |n: usize, h: f32| (0..=n).map(|i| screen(i as f32 / n as f32, h)).collect::<Vec<_>>();
    let pillar: Vec<Vec3> = path(&[c(1.545, 0.688, 0.755), c(1.600, 0.672, 0.800), c(1.700, 0.640, 0.866), c(1.800, 0.607, 0.931), c(1.900, 0.573, 0.991), c(1.985, 0.543, 1.036), c(2.024, 0.528, 1.050)], 0.012);
    b.sheet("screen pillar ~", Mesh::sweep(&pillar, &ellipse(0.013, 0.023, 20), true, false, |_| Vec3::new(-0.75, 0.0, 0.66), |_| 1.0), Finish::Black, 1.6, 3.0, &hot);
    let lead = |y: f32| 2.004 + 0.050 * (y / 0.53).abs().powf(2.6);
    b.sheet("screen header", Mesh::grid(12, 70, |s, t| {
        let a = screen(t, 1.0);
        let y = a.x * (1.0 + 0.02 * s);
        let x = r(a).x + (lead(y) - 0.003 - r(a).x) * s;
        let z = panel(x, y);
        c(x, if t == 0.0 { 0.0 } else { y }, a.y + (z - a.y) * ease(0.0, 0.45, s))
    }).both().hem(0.002, 0.014, |_| true), Finish::Black, 1.2, 3.0, &hot);
    b.stage = 9;
    b.sheet("roof panel", Mesh::grid(60, 60, |s, t| {
        let y = 0.545 * t;
        let x = lead(y) + (2.5535 - lead(y)) * s;
        c(x, y, panel(x, y) + 0.0015)
    }).both().hem(0.004, 0.018, |_| true), Finish::Black, 4.0, 8.0, &grp());
    b.stage = 5;
    b.sheet("windscreen", Mesh::grid(60, 34, screen).flipped().both(), Finish::Glass, 6.0, 12.5, &laminated());
    let foot: Vec<Vec3> = edge(60, 0.0);
    b.rides("windscreen seal", Mesh::sweep(&foot, &ellipse(0.008, 0.009, 12), true, false, |_| Vec3::Y, |_| 1.0).both().with(&Mesh::sweep(&edge(60, 1.0), &ellipse(0.005, 0.006, 12), true, false, |_| Vec3::Y, |_| 1.0).both()), Finish::Rubber, 1.0, "front body");
    let rear = |y: f32, h: f32| c(2.905 - 0.040 * h - 0.012 * (y / 0.5).powi(2), y, 0.862 + 0.196 * h - 0.018 * (y / 0.5).powi(2) * h);
    b.sheet("rear window", Mesh::grid(24, 90, |h, t| rear((t * 2.0 - 1.0) * (0.500 - 0.012 * h), h)), Finish::Pane, 4.0, 2.6, &toughened());
    b.rides("rear window seal", Mesh::sweep(&resample(&(0..80).map(|i| {
        let q = i as f32 / 20.0;
        let (y, h) = match i / 20 { 0 => (q, 0.0), 1 => (1.0, q - 1.0), 2 => (3.0 - q, 1.0), _ => (0.0, 4.0 - q) };
        rear((y * 2.0 - 1.0) * 0.496, h)
    }).collect::<Vec<_>>(), 240), &ellipse(0.007, 0.007, 10), true, true, |_| Vec3::Z, |_| 1.0), Finish::Rubber, 0.6, "roof hoop");
    b.rides("rear shelf", Mesh::grid(10, 40, |s, t| c(2.690 + 0.215 * s, -0.600 + 1.2 * t, 0.852 + 0.004 * s)), Finish::Black, 1.5, "engine bulkhead");
    // a black band where hoop and roof panel meet, down to the belt
    let band = Mesh::grid(3, 24, |s, t| { let x = 2.5585 + 0.030 * s; let [y, z] = { let zc = roof(x); let (yr, zr) = ridge(x); [(yr - 0.006) * t, zc + (zr - zc) * t.powi(4)] }; c(x, y, z + 0.0035) }).both().with(&Mesh::grid(3, 30, |s, t| sail(2.5585 + 0.034 * s, t) + Vec3::new(0.0028, 0.0015, 0.0)).both());
    b.rides("roof hoop band", band, Finish::Black, 0.4, "roof hoop");
    b.stage = 6;
    let pane = Mesh::grid(120, 40, |s, t| { let z = 0.745 + 0.315 * t; c(1.56 + 1.02 * s, flank(z) - 0.008, z) });
    let shape = [[1.600, 0.70], [1.600, 0.782], [1.700, 0.852], [1.820, 0.930], [1.930, 0.994], [2.030, 1.040], [2.070, 1.049], [2.480, 1.049], [2.520, 1.030], [2.560, 0.92], [2.580, 0.70]].map(Vec2::from);
    b.sheet("door glass ~", pane.keep(|p| polygon(Vec2::new(r(p).x, r(p).z), &shape, 0.0)), Finish::Pane, 4.0, 3.4, &toughened());
    // the upright of the little front pane
    let l: Vec<Vec3> = (0..=12).map(|i| { let z = 0.780 + 0.262 * i as f32 / 12.0; c(1.830 + 0.170 * i as f32 / 12.0, flank(z) - 0.004, z) }).collect();
    b.rides("vent pane post ~", Mesh::sweep(&l, &ellipse(0.0075, 0.0060, 12), true, false, |_| Vec3::X, |_| 1.0), Finish::Black, 0.3, "door glass ~");
    let l: Vec<Vec3> = (0..=50).map(|i| { let x = 1.650 + 0.890 * i as f32 / 50.0; c(x, 0.7045, top(x, 0.706).y + 0.002) }).collect();
    b.rides("belt strip ~", Mesh::sweep(&l, &ellipse(0.0060, 0.0050, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.3, "door ~");
    let m = c(1.735, 0.845, 0.852);
    b.rides("mirror ~", boxed(m, [0.080, 0.050, 0.030], 0.026).with(&rod(m - Vec3::new(0.03, 0.03, 0.0), c(1.735, 0.755, 0.758), 0.012)), Finish::Black, 0.7, "door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.030, [0.062, 0.034, 0.0015], 0.001), Finish::Mirror, 0.1, "door ~");
    b.rides("door handle ~", boxed(side(2.44, 0.742, 0.002), [0.007, 0.008, 0.040], 0.005), Finish::Black, 0.2, "door ~");
}

/// Height of roof and header at a place.
fn panel(x: f32, y: f32) -> f32 {
    let k = (y / 0.545).abs();
    roof(x) - 0.016 * k.powi(2) - 0.036 * k.powi(6)
}

/// Bumpers, lamps and the black work at both ends.
fn ends(b: &mut Bench) {
    let bar = metal(2.6e8, 4.0e8, 0.6);
    let skin = Matter { density: 1200.0, young: 1.6e9, poisson: 0.4, yield_curve: vec![[0.0, 2.4e7], [0.5, 4.0e7]], fail_strain: 0.9, ..metal(1.0, 1.0, 1.0) };
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    b.stage = 9;
    let nose = plan(&[[-0.078, 0.0], [-0.070, 0.25], [-0.050, 0.44], [-0.018, 0.585], [0.018, 0.668], [0.062, 0.712], [0.125, 0.738], [0.185, 0.752]]);
    let lip = [[-0.070, 0.519], [-0.030, 0.521], [-0.004, 0.516], [0.006, 0.506], [0.010, 0.490], [0.012, 0.470], [0.010, 0.446], [0.003, 0.433], [-0.018, 0.428], [-0.055, 0.430]];
    b.sheet("front bumper", blade(&nose, &lip, 1.0).both().hem(0.003, 0.006, |_| true), Finish::Black, 3.5, 8.0, &skin);
    b.sheet("front bumper bar", beam(&[c(0.050, -0.54, 0.473), c(0.010, -0.36, 0.473), c(-0.020, 0.0, 0.473), c(0.010, 0.36, 0.473), c(0.050, 0.54, 0.473)], 0.022, 0.030), Finish::Under, 2.0, 7.0, &bar);
    let within = |m: Mesh, lo: f32, hi: f32| m.keep(|p| (lo - r(p).y).max(r(p).y - hi));
    b.rides("front side lamp ~", within(blade(&nose, &[[0.009, 0.499], [0.0145, 0.496], [0.0160, 0.474], [0.0145, 0.452], [0.009, 0.449]], 1.0), 0.405, 0.470), Finish::Silver, 0.1, "front bumper");
    b.rides("front turn lamp ~", within(blade(&nose, &[[0.008, 0.500], [0.0140, 0.497], [0.0155, 0.474], [0.0140, 0.451], [0.008, 0.448]], 1.0), 0.472, 0.640), Finish::Amber, 0.3, "front bumper");
    let chin = plan(&[[0.040, 0.0], [0.050, 0.25], [0.070, 0.42], [0.102, 0.550], [0.160, 0.645], [0.262, 0.722], [0.425, 0.786]]);
    let mouth = |p: Vec3| polygon(Vec2::new(r(p).y, r(p).z), &[[-0.6, 0.3185], [0.480, 0.3185], [0.525, 0.412], [-0.6, 0.412]].map(Vec2::from), 0.012);
    b.sheet("front valance", blade(&chin, &[[0.000, 0.480], [-0.002, 0.425], [-0.014, 0.360], [-0.022, 0.312], [-0.016, 0.290], [-0.018, 0.255], [-0.034, 0.222], [-0.070, 0.204], [-0.115, 0.200]], 1.0).drop(mouth).both().hem(0.0025, 0.016, |_| true), Finish::Paint, 3.0, 3.5, &grp());
    // bright egg-crate, a hand's breadth behind the mouth
    let set = |y: f32| 0.088 + 0.36 * (y.abs() / 0.6).powf(2.8) * 0.30;
    let mut g = Mesh::default();
    for i in 0..=37 {
        let y = -0.518 + 0.028 * i as f32;
        g.add(&boxed(c(set(y), y, 0.312), [0.0008, 0.076, 0.012], 0.0006));
    }
    for i in 0..=5 {
        let z = 0.240 + 0.0288 * i as f32;
        let l: Vec<Vec3> = (0..=40).map(|i| { let y = -0.522 + 1.044 * i as f32 / 40.0; c(set(y), y, z) }).collect();
        g.add(&Mesh::sweep(&l, &[[-0.012, -0.0008], [0.012, -0.0008], [0.012, 0.0008], [-0.012, 0.0008]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.caged("grille", g, Mesh::grid(50, 8, |s, t| { let y = -0.522 + 1.044 * s; c(set(y), y, 0.238 + 0.148 * t) }), Finish::Black, 1.2, 1.6, &alloy());
    let v = Vec3::Y;
    // lamps lie under their pods until they are wanted
    b.stage = 8;
    let l = c(LAMP, 0.520, 0.600);
    b.lump("lamp motor ~", boxed(l - v * 0.055, [0.085, 0.012, 0.115], 0.006).with(&turned(l - v * 0.05 + Vec3::X * 0.095, Vec3::X, &[[0.0, 0.0], [0.0, 0.030], [0.050, 0.030], [0.056, 0.0]], 24)), Finish::Black, 3.2, "lamp ~");
    b.lump("headlamp ~", turned(l - v * 0.04, v, &[[0.0, 0.0], [0.004, 0.055], [0.030, 0.086], [0.046, 0.088], [0.052, 0.082], [0.058, 0.0]], 44), Finish::LampGlass, 0.9, "lamp ~");
    b.stage = 3;
    b.rides("side marker ~", boxed(side(0.445, 0.545, 0.001), [0.004, 0.015, 0.046], 0.0035), Finish::Amber, 0.08, "front body");
    // tail
    let ring = SKIN.section(SKIN.slice(4.150));
    let out: Vec<Vec2> = (0..=60).map(|i| Vec2::from(ring.at(ring.len() * i as f32 / 60.0))).collect();
    let mut loop_ = out.clone();
    loop_.extend(out.iter().rev().map(|p| Vec2::new(-p.x, p.y)));
    let lamps = [0.632f32, 0.476];
    let holes = |p: Vec3| lamps.iter().map(|y| Vec2::new(p.x.abs() - y, p.y - 0.700).length() - 0.064).fold(1.0, f32::min);
    let sheet = Mesh::grid(70, 190, |s, t| {
        let (z, y) = (0.495 + 0.385 * s, -0.78 + 1.56 * t);
        c(4.128 - 0.008 * (1.0 - (y / 0.75).powi(2)) , y, z)
    });
    b.sheet("tail panel", sheet.keep(|p| polygon(Vec2::new(p.x, p.y), &loop_, -0.0035)).drop(holes).hem(0.002, 0.022, |p| holes(p).abs() < 0.004), Finish::Paint, 0.9, 5.5, &metal(1.95e8, 3.2e8, 0.75));
    b.stage = 7;
    for (n, y, f) in [("outer tail lamp ~", lamps[0], Finish::Amber), ("inner tail lamp ~", lamps[1], Finish::Red)] {
        let o = c(4.122, y, 0.700);
        let lens = Mesh::grid(40, 96, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let q = 0.0585 * a;
            let rib = 0.0014 * ((q * 700.0).sin() * 0.5 + 0.5) * ease(0.0, 0.006, 0.056 - q);
            o + Vec3::new(q * k, q * s, -(0.012 * (1.0 - a.powi(4)) + rib))
        }).flipped();
        b.rides(n, lens, f, 0.45, "tail panel");
        let l: Vec<Vec3> = (0..96).map(|i| { let (s, k) = (i as f32 / 96.0 * TAU).sin_cos(); o + Vec3::new(0.0615 * k, 0.0615 * s, -0.004) }).collect();
        b.rides(&n.replace("lamp", "lamp ring"), Mesh::sweep(&l, &ellipse(0.0040, 0.0075, 12), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.1, "tail panel");
        b.rides(&n.replace("lamp", "lamp bowl"), Mesh::grid(14, 48, |a, t| { let (s, k) = (t * TAU).sin_cos(); o + Vec3::new(0.060 * a * k, 0.060 * a * s, 0.030 * (1.0 - a * a)) }).flipped(), Finish::Mirror, 0.1, "tail panel");
    }
    b.rides("plate", boxed(c(4.131, 0.0, 0.690), [0.153, 0.076, 0.0012], 0.001), Finish::White, 0.3, "tail panel");
    b.rides("plate lamp ~", boxed(c(4.134, 0.115, 0.790), [0.030, 0.012, 0.014], 0.005), Finish::Chrome, 0.05, "tail panel");
    b.stage = 9;
    let tail = plan(&[[4.262, 0.0], [4.258, 0.44], [4.246, 0.640], [4.222, 0.735], [4.170, 0.790], [4.080, 0.822], [3.960, 0.846], [3.868, 0.862]]);
    // a deep square beam in rubber, with a groove along it
    let back = [[-0.080, 0.566], [-0.030, 0.572], [0.000, 0.568], [0.012, 0.556], [0.016, 0.535], [0.017, 0.512], [0.010, 0.506], [0.017, 0.500], [0.017, 0.478], [0.014, 0.456], [0.002, 0.444], [-0.030, 0.438], [-0.075, 0.442]];
    b.sheet("rear bumper", blade(&tail, &back, -1.0).flipped().both().hem(0.003, 0.006, |_| true), Finish::Black, 3.5, 7.5, &skin);
    b.sheet("rear bumper bar", beam(&[c(4.165, -0.54, 0.490), c(4.190, -0.36, 0.488), c(4.205, 0.0, 0.488), c(4.190, 0.36, 0.488), c(4.165, 0.54, 0.490)], 0.020, 0.040), Finish::Under, 2.0, 7.0, &bar);
    let skirt = plan(&[[4.172, 0.0], [4.167, 0.44], [4.150, 0.61], [4.112, 0.714], [4.040, 0.780], [3.948, 0.812], [3.858, 0.828]]);
    let gap = |p: Vec3| polygon(Vec2::new(r(p).y, r(p).z), &[[-0.6, 0.20], [0.560, 0.20], [0.610, 0.440], [-0.6, 0.440]].map(Vec2::from), 0.010);
    b.sheet("rear valance", blade(&skirt, &[[-0.004, 0.424], [-0.006, 0.380], [-0.016, 0.330], [-0.036, 0.288], [-0.062, 0.268]], -1.0).flipped().drop(gap).both().hem(0.0025, 0.014, |_| true), Finish::Paint, 3.0, 3.5, &grp());
    b.sheet("exhaust shroud", blades(8, 120, 0.010, |a, t, up| {
        let (z, y) = (0.436 - 0.186 * a, (-0.610 + 1.22 * t) * (1.0 - 0.10 * a));
        c(4.150 - 0.075 * a * a + up, y, z)
    }).drop(|p| [0.360f32, 0.432].iter().map(|y| Vec2::new(p.x.abs() - y, p.y - 0.292).length() - 0.031).fold(1.0, f32::min)), Finish::Black, 1.2, 3.0, &metal(1.95e8, 3.2e8, 0.6));
}

/// A flat star of five, broad at the hub.
fn wheel() -> (Mesh, Mesh) {
    flat_spokes(5, [0.0400, 0.0215], [0.046, 0.074], 1.0)
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    frame(&mut b);
    works(&mut b, wheel());
    // two pipes each side, well apart
    let mut tips = Mesh::default();
    for y in [-0.432f32, -0.360, 0.360, 0.432] {
        let l = path(&[c(3.880, y * 0.85, 0.370), c(3.98, y, 0.310), c(4.195, y, 0.292)], 0.012);
        tips.add(&Mesh::tube(&l, 0.0255, 28)).add(&Mesh::tube(&l[l.len() / 2..], 0.0230, 28).flipped());
    }
    let bores = [-0.432f32, -0.360, 0.360, 0.432].iter().fold(Mesh::default(), |m, y| m.with(&turned(c(4.1965, *y, 0.292), -Vec3::Z, &[[0.0, 0.0225], [0.0008, 0.0]], 28)));
    b.rides("tail pipe bores", bores, Finish::Black, 0.05, "tail pipes");
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "tail pipes") {
        p.mesh = tips;
        p.finish = Finish::Steel;
    }
    inside(&mut b);
    panels(&mut b);
    upper(&mut b);
    ends(&mut b);
    joints(&mut b, LAMP, 2.955);
    b.bolt("front bumper", "front body", c(0.165, 0.735, 0.500), 4.0);
    b.done()
}
