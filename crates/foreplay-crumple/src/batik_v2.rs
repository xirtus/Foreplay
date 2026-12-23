// SPDX-License-Identifier: MPL-2.0
//! Batik v2: the long pickup coupé once more, as it was in 1971, traced from two factory pictures
//! solved together. The nose is a blunt arrow with one wide black mouth that runs out to a point at
//! each side, a fine bright mesh between four round lamps, a hood in dull black, a tapering stripe
//! down the side, a grained roof, a bench seat in striped cloth and a dash with one long strip of speed.

use crate::chassis::Coupe;
use crate::fascia::{Board, stalks};
use crate::hardtop::{Bed, Cabin, Cut};
use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::running::wrap;
use crate::shape::{Curve, Mesh, ease};
use crate::tailor::{Bucket, Form, Helm, Rest, Sewn, barrel, fold, funnel, hot, mild, plastic, poly, round_lamp, shoe, smin, square, wipers};
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::sync::LazyLock;

pub const CAR: Car = Car {
    name: "batik-v2",
    trim: Trim { paint: [0.800, 0.520, 0.012], second: [0.014, 0.014, 0.014], metal: 0.0, seats: [0.260, 0.095, 0.028], carpet: [0.120, 0.046, 0.016] },
    make,
    ..crate::batik::CAR
};

const FORM: Form = Form { skin: body, axle: 0.945, rear: 3.841, tail: 5.237 };
const TYRE: Tyre = Tyre { r: 0.338, wide: 0.200, bead: 0.1830, hub: 0.328, blocks: false };
const BED: Bed = Bed { from: 3.275, to: 4.985, half: [0.588, 0.690], floor: 0.630, gate, wheel: [3.841, 0.415] };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// How far the grille lies back at `y`: a blunt arrow.
fn sweep(y: f32) -> f32 { 0.225 * ((y * y + 0.0016).sqrt() - 0.04) }
/// How far the front itself lies back: outside the lamps the wings come forward again as blades,
/// highest at the middle of the mouth, gone behind the bumper.
fn bow(y: f32, z: f32) -> f32 {
    let blade = ease(0.725, 0.835, y) * ease(0.500, 0.570, z);
    let lean = (z - 0.640).max(0.0);
    sweep(y) * (1.0 - 0.18 * ease(0.56, 0.48, z)) - blade * (0.128 - (0.62 * lean).min(0.115)) + 0.050 * ease(0.885, 0.995, y).powi(2)
}
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.480], [0.30, 0.340], [0.34, 0.245], [0.38, 0.175], [0.42, 0.146], [0.46, 0.124], [0.50, 0.104], [0.54, 0.090], [0.60, 0.084], [0.70, 0.084], [0.740, 0.090], [0.770, 0.104], [0.790, 0.124], [0.815, 0.160], [0.850, 0.215], [1.20, 0.240]], z) + bow(y, z)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 5.01], [0.42, 5.105], [0.50, 5.150], [0.58, 5.166], [0.64, 5.164], [0.74, 5.146], [0.84, 5.116], [0.92, 5.078], [0.965, 5.044], [1.010, 4.980]], z) - 0.020 * (y / 0.92).powi(4) - 0.060 * ease(0.74, 0.96, y).powi(2)
}
/// The edge along the top of the side, nose to tail: one long rise that never quite stops.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.750], [0.15, 0.780], [0.27, 0.812], [0.47, 0.856], [0.87, 0.903], [1.23, 0.922], [1.62, 0.936], [2.00, 0.950], [2.40, 0.958], [2.90, 0.970], [3.20, 0.984], [3.50, 0.998], [3.90, 1.006], [4.60, 1.006], [5.03, 0.988], [5.25, 0.962]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // the wings stand a little proud of the hood, a soft valley between, a fold down the middle
    let valley = -0.020 * ease(0.85, 0.755, y) * ease(0.58, 0.72, y) * ease(0.35, 0.80, x) * ease(1.72, 1.45, x);
    let spine = 0.004 * ease(0.060, 0.0, y) * ease(0.10, 0.30, x) * ease(1.20, 0.70, x);
    let crown = 0.020 * ease(0.70, 0.10, y) * ease(0.10, 0.50, x) * ease(1.85, 1.55, x);
    shoulder(x) + valley + spine + crown
}
/// The wheel openings as they are cut, x and z.
const FRONT_ARCH: [[f32; 2]; 10] = [[0.505, 0.340], [0.511, 0.500], [0.543, 0.600], [0.620, 0.662], [0.750, 0.692], [0.930, 0.694], [1.090, 0.665], [1.210, 0.600], [1.300, 0.480], [1.345, 0.320]];
const REAR_ARCH: [[f32; 2]; 10] = [[3.410, 0.320], [3.430, 0.480], [3.490, 0.586], [3.600, 0.646], [3.780, 0.664], [3.960, 0.657], [4.100, 0.622], [4.205, 0.552], [4.265, 0.460], [4.300, 0.350]];
static ROUND: LazyLock<[Vec<[f32; 2]>; 2]> = LazyLock::new(|| [&FRONT_ARCH, &REAR_ARCH].map(|k| {
    let l = Curve::new(k);
    let mut v = vec![[k[0][0], -0.3]];
    v.extend((0..=20).map(|i| l.at(l.len() * i as f32 / 20.0)));
    v.push([k[9][0], -0.3]);
    v
}));
fn opening(x: f32, z: f32) -> f32 {
    if z > 0.95 { return 0.3; }
    let near = |i: usize, a: f32| if (x - a).abs() < 0.64 { poly(x, z, &ROUND[i], 0.0) } else { 0.3 };
    near(0, 0.93).min(near(1, 3.855))
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.884], [0.15, 0.900], [0.30, 0.915], [0.60, 0.934], [0.95, 0.942], [1.40, 0.934], [1.90, 0.918], [2.40, 0.913], [2.90, 0.923], [3.40, 0.941], [3.85, 0.948], [4.40, 0.940], [4.90, 0.918], [5.25, 0.890]], x);
    let fall = glide(&[[0.16, -0.130], [0.24, -0.088], [0.32, -0.050], [0.42, -0.022], [0.54, -0.003], [0.64, 0.002], [0.74, -0.004], [0.82, -0.020], [0.88, -0.040], [0.93, -0.064], [0.98, -0.092], [1.04, -0.125], [1.10, -0.150]], z);
    let brow = 0.0110 * ease(0.085, 0.012, opening(x, z)) * ease(0.36, 0.55, z);
    plan + fall + brow
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.90, 1.215], [2.05, 1.286], [2.25, 1.331], [2.50, 1.354], [2.70, 1.356], [2.84, 1.341], [2.92, 1.308], [3.00, 1.242], [3.07, 1.158], [3.14, 1.074], [3.21, 1.008], [3.32, 0.950], [3.60, 0.915], [3.8, 0.87]], x)
}
fn screen_bow(y: f32) -> f32 { 0.110 * (y / 0.73).abs().powf(2.2) }
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.73).abs();
    let screen = (z - 0.948 - (x - 1.680 - screen_bow(y)) * 0.879) * 0.751;
    let over = (z - roof_line(x) + 0.026 * k.powi(3)) * 0.88;
    // the window stands in a valley between the sides of the roof
    let valley = (z - 1.320 + (x - 2.785 - 0.020 * k.powi(2)) * 0.880) * 0.751;
    let sail = smooth_max(over, 0.600 - y, 0.018);
    let side = (y - 0.822 + (z - 0.955) * 0.468 + 0.022 * ((z - 1.12) / 0.2).powi(2) - 0.050 * ease(2.84, 3.28, x)) * 0.90;
    let top = smin(smooth_max(over, valley, 0.030), sail, 0.012);
    smooth_max(smooth_max(top, screen, 0.022), side, 0.034)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.84;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.048);
    let shell = smooth_max(shell, ends, 0.026);
    let whole = if q.z < 0.75 || q.x < 1.4 || q.x > 3.9 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.016) };
    if q.x < 3.2 { whole } else { smooth_max(whole, -BED.hollow(q), 0.012) }
}

fn arch(q: Vec3) -> f32 { if q.y < 0.735 { 0.3 } else { opening(q.x, q.z) } }
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.380], [0.45, 0.370], [0.60, 0.330], [1.30, 0.262], [3.40, 0.262], [4.35, 0.330], [4.80, 0.370], [5.25, 0.405]], x)
}
/// The hood comes right down to the mouth; its sides run in a little toward the screen.
fn hood_side(x: f32) -> f32 { glide(&[[0.10, 0.600], [0.30, 0.662], [0.80, 0.658], [1.70, 0.625]], x) }
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.190 - bow(q.y, q.z)).max(q.z - 0.7146).min((q.x - 0.440 - bow(q.y, q.z) * 0.3).max(q.z - 0.500))
}
fn gate(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    (4.980 - q.x).max(q.y - 0.7500).max(0.6440 - q.z)
}
/// What is left of the tail round the gate: corners with the lamps, and the strip under it.
fn stern(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    let inner = q.x < 5.010 && q.y < 0.730 && q.z > 0.600;
    if inner { return 0.2; }
    (5.030 - 0.020 * (q.y / 0.92).powi(4) - 0.060 * ease(0.74, 0.96, q.y).powi(2) - q.x).max(-gate(q)).max(q.z - 0.9080)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    (q.x - 1.560 - 0.100 * (q.y / 0.74).powi(2)).max(q.y - hood_side(q.x)).max((0.7170 - q.z).min(0.1924 + bow(q.y, q.z) - q.x))
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.2 { return 1.0; }
    (1.560 + 0.100 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.745).max(q.x - 1.93)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.62 { return 1.0; }
    poly(q.x, q.z, &[[1.690, 0.348], [1.660, 0.550], [1.656, 0.800], [1.672, 0.910], [1.745, 0.958], [2.880, 0.968], [2.950, 0.930], [2.975, 0.860], [2.985, 0.600], [2.985, 0.348]], 0.006)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.675 - q.x).max(q.x - 2.985).max(q.z - 0.3400)
}
fn belt(x: f32) -> f32 {
    glide(&[[1.60, 0.968], [2.40, 0.968], [2.88, 0.974], [3.00, 0.984], [3.09, 1.004], [3.17, 1.034], [3.24, 1.060]], x)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.72 || q.x > 3.36 { return 0.3; }
    let edge = if q.y < 0.66 { belt(q.x).min(0.976) } else { belt(q.x) };
    (edge - q.z).max(q.x - 3.300)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x > 2.6 || q.x < 1.5 { return 1.0; }
    poly(q.x - screen_bow(q.y), q.y, &[[1.712, -0.1], [1.712, 0.722], [2.026, 0.604], [2.034, -0.1]], 0.026)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.975 || q.x < 2.7 || q.x > 3.4 { return 1.0; }
    poly(q.x, q.y, &[[2.860, -0.1], [2.860, 0.545], [3.136, 0.560], [3.136, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.45 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.885, 0.982], [2.190, 1.234], [2.270, 1.262], [2.620, 1.270], [2.705, 1.244], [2.790, 1.130], [2.880, 0.984]], 0.016)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.472, wall: 1.680, post: 2.985, seat: 3.105, back: 4.930, floor: 0.235, cowl: 0.915, belt: 0.960, boot: 0.500,
            pillar: [[1.900, 0.765, 1.005], [2.030, 0.695, 1.140], [2.150, 0.620, 1.250]], quarter: [[2.840, 0.615, 1.280], [2.965, 0.690, 1.160], [3.120, 0.742, 1.028]],
            rails: 0.420, track: [1.537, 1.524], tyre: TYRE, kg: 0.86, brow: 0.735, bumpers: [[0.196, 0.420, 0.480], [5.120, 0.440, 0.500]],
        },
        cell: 0.0085, wide: 1.0, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: |_| 1.0, boot: |_| 1.0, tail: stern, screen, rear, glass, quarter: |_| 1.0,
        vent: None, over: Finish::Second, cloth: (mild, 0.9), bright: true, behind: None, bed: Some(BED),
    }
}

const LAMPS: [f32; 2] = [0.487, 0.680];
/// Where the mesh of the grille stands, behind the rim of the mouth.
fn deep(y: f32) -> f32 { 0.140 + sweep(y.abs()) }
/// Half of the mouth, from the post in the middle out to its point.
const MOUTH: [[f32; 2]; 8] = [[0.052, 0.548], [0.052, 0.692], [0.560, 0.698], [0.725, 0.697], [0.780, 0.664], [0.790, 0.612], [0.752, 0.556], [0.600, 0.545]];
fn mouth(q: Vec3) -> f32 {
    if q.x > 0.6 { return 1.0; }
    let mut k = MOUTH;
    k[0][0] = -0.1;
    k[1][0] = -0.1;
    poly(q.y, q.z, &k, 0.008)
}
/// How far out the mouth reaches at `z`.
fn half(z: f32) -> f32 { glide(&[[0.540, 0.730], [0.560, 0.752], [0.604, 0.780], [0.655, 0.778], [0.690, 0.730], [0.700, 0.715]], z) }

/// The outer face of a bumper as `wrap` wants it, foot to top, from a few points given top to foot.
fn smooth(k: &[[f32; 2]], n: usize) -> Vec<[f32; 2]> {
    let l = Curve::new(k);
    (0..=n).rev().map(|i| l.at(l.len() * i as f32 / n as f32)).collect()
}

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let mouth = |p: Vec3| mouth(r(p));
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5025 - p.y).drop(mouth), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    // hidden behind the bumper there is only air
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.4995).drop(|p| (p.x.abs() - 0.52).max(0.440 - p.y).max(p.y - 0.60)), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    let rim = |z: &dyn Fn(Vec3) -> f32| rim_of(&nose.keep(z).both(), 520);
    b.sheet("grille surround", funnel(&rim(&mouth), c(0.0, 0.0, 0.622), [0.010, 0.03], Vec3::NEG_Z, 0.002, 0.060), Finish::Black, 1.2, 1.6, &plastic());
    b.sheet("grille", Mesh::grid(14, 120, |s, t| { let z = 0.546 + 0.150 * s; let y = half(z) * (2.0 * t - 1.0); c(deep(y) + 0.018, y, z) }), Finish::Black, 2.0, 2.2, &plastic());
    // a fine bright net, five wires one way and many the other, open round the lamps
    let off = |p: Vec3| LAMPS.iter().map(|y| Vec2::new(p.x.abs() - y, p.y - 0.615).length() - 0.081).fold(f32::MAX, f32::min);
    let mut net = Mesh::default();
    for i in 0..5 {
        let z = 0.5670 + 0.0268 * i as f32;
        for s in [-1.0f32, 1.0] {
            let end = half(z) - 0.030;
            net.add(&Mesh::tube(&(0..=90).map(|i| { let y = s * (0.085 + (end - 0.085) * i as f32 / 90.0); c(deep(y) + 0.004, y, z) }).collect::<Vec<_>>(), 0.0019, 8));
        }
    }
    for i in 0..12 {
        for s in [-1.0f32, 1.0] {
            let y = s * (0.085 + 0.0545 * i as f32);
            net.add(&Mesh::tube(&(0..=30).map(|j| c(deep(y) + 0.004, y, 0.5670 + 0.1072 * j as f32 / 30.0)).collect::<Vec<_>>(), 0.0019, 8));
        }
    }
    b.rides("grille net", net.drop(off), Finish::Silver, 1.2, "grille");
    // black slats behind it
    let mut fins = Mesh::default();
    for i in 0..10 {
        let z = 0.553 + 0.0150 * i as f32;
        fins.add(&bead(&(0..=100).map(|i| { let y = (half(z) - 0.012) * (i as f32 / 50.0 - 1.0); c(deep(y) + 0.010, y, z) }).collect::<Vec<_>>(), 0.008, 0.0016, false));
    }
    b.rides("grille fins", fins.drop(off), Finish::Black, 1.2, "grille");
    // a black post in the middle with a small bright crest, and a bright frame round each half
    b.rides("grille post", Mesh::grid(14, 14, |s, t| { let y = 0.050 * (2.0 * t - 1.0); c(0.090 + sweep(y.abs()), y, 0.548 + 0.145 * s) }).hem(0.004, 0.030, |_| true), Finish::Black, 0.6, "grille");
    let crest = c(0.086, 0.0, 0.620);
    b.rides("nose crest", boxed(crest, [0.0175, 0.046, 0.005], 0.004), Finish::Chrome, 0.1, "grille");
    b.rides("nose crest inlay", boxed(crest + Vec3::new(0.0, 0.021, 0.0035), [0.0120, 0.018, 0.003], 0.002).with(&boxed(crest + Vec3::new(0.0, -0.021, 0.0035), [0.0120, 0.018, 0.003], 0.002)), Finish::Red, 0.05, "grille");
    let mut frames = Mesh::default();
    let ring = { let mut k: Vec<[f32; 2]> = MOUTH.to_vec(); k.push(MOUTH[0]); k };
    for s in [-1.0f32, 1.0] {
        let mut l: Vec<Vec3> = Vec::new();
        for w in ring.windows(2) {
            for j in 0..24 {
                let k = j as f32 / 24.0;
                let (y, z) = (w[0][0] + (w[1][0] - w[0][0]) * k, w[0][1] + (w[1][1] - w[0][1]) * k);
                l.push(c(self::nose(y, z) - 0.001, y * s, z));
            }
        }
        // take the points off the corners
        for _ in 0..10 { let n = l.len(); l = (0..n).map(|i| (l[(i + n - 1) % n] + l[i] * 2.0 + l[(i + 1) % n]) * 0.25).collect(); }
        if s < 0.0 { l.reverse(); }
        frames.add(&bead(&l, 0.0048, 0.0042, true));
    }
    b.rides("grille frames", frames, Finish::Chrome, 0.8, "nose panel");
    // the lamps are screwed to a pressed steel panel behind the grille
    let holes = |p: Vec3| LAMPS.iter().map(|y| Vec2::new(p.x - y, p.y - 0.613).length() - 0.050).fold(f32::MAX, f32::min);
    b.sheet("headlamp panel ~", Mesh::grid(20, 44, |s, t| { let z = 0.520 + 0.200 * s; let y = 0.330 + 0.420 * t; c(deep(y) + 0.072, y, z) }).drop(holes).hem(0.002, 0.016, |_| true), Finish::Black, 1.2, 1.4, &steel);
    // stays keep that panel off the radiator
    for (n, y, z0, z1) in [("upper headlamp stay ~", 0.560, 0.700, 0.700), ("lower headlamp stay ~", 0.540, 0.540, 0.520)] {
        b.sheet(n, beam(&[c(deep(y) + 0.074, y, z0), c(0.468, y, z1)], 0.012, 0.012), Finish::Black, 2.0, 0.4, &hot());
        b.weld(n, "headlamp panel ~", 0.05, 0.05, 14.0);
        b.weld(n, "radiator support", 0.05, 0.05, 14.0);
    }
    for (n, y) in ["inner headlamp", "outer headlamp"].iter().zip(LAMPS) {
        let p = c(deep(y) - 0.016, y, 0.613);
        let d = Vec3::new(0.05, 0.0, 1.0).normalize();
        round_lamp(b, n, p, d, 0.0670, Finish::Steel, "headlamp panel ~");
        b.rides(&format!("{n} cowl ~"), turned(p - d * 0.030, d, &[[0.0, 0.0800], [0.036, 0.0800], [0.038, 0.0775], [0.034, 0.0755], [0.018, 0.0745]], 60), Finish::Black, 0.1, "headlamp panel ~");
    }
    // a slim bumper with a hollow face; the ends climb where they turn round the corners
    let section = smooth(&[[0.018, 0.529], [0.042, 0.528], [0.054, 0.520], [0.056, 0.508], [0.050, 0.497], [0.043, 0.480], [0.043, 0.468], [0.052, 0.454], [0.057, 0.445], [0.052, 0.435], [0.036, 0.428], [0.016, 0.425]], 34);
    let lift = |p: Vec3| p + Vec3::Y * (0.062 * ease(0.70, 0.90, p.x.abs()) * ease(0.43, 0.53, p.y) + 0.026 * ease(0.70, 0.90, p.x.abs()) * ease(0.53, 0.43, p.y));
    b.sheet("front bumper", wrap(&FORM, 0.490, 0.315, 0.0, &section, 0.42).map(lift), Finish::Chrome, 3.0, 15.0, &steel);
    for (n, f, w, d) in [("turn lamp bezel ~", Finish::Black, [0.082f32, 0.022f32], 0.0f32), ("turn lamp ~", Finish::Amber, [0.072, 0.015], 0.004)] {
        let p = FORM.front(0.620, 0.394, 0.0) + Vec3::Z * (0.008 + d);
        let turn = |q: Vec3| { let (s, k) = 0.22f32.sin_cos(); Vec3::new(q.x * k, q.y, -q.x * s + q.z) };
        b.rides(n, boxed(Vec3::ZERO, [w[0], w[1], 0.010], 0.006).map(|q| p + turn(q)), f, 0.1, "front valance");
    }
    b.rides("front plate", boxed(c(0.008, 0.0, 0.425), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front bumper");
    b.sheet("bumper brace", beam(&[c(0.262, -0.66, 0.475), c(0.200, -0.42, 0.475), c(0.112, 0.0, 0.475), c(0.200, 0.42, 0.475), c(0.262, 0.66, 0.475)], 0.012, 0.018), Finish::Under, 1.8, 6.0, &hot());
    b.sheet("radiator cover", Mesh::grid(20, 80, |s, t| {
        let y = 0.72 * (2.0 * t - 1.0);
        let x = 0.190 + sweep(y.abs());
        let x = x + (0.452 - x) * s;
        c(x, y, 0.706 + 0.036 * s - 0.006 * ((s * 5.0).fract() - 0.5).abs())
    }), Finish::Black, 1.2, 4.0, &steel);
    for (x, y, reach, kn) in [("bumper brace", "front bumper bracket ~", 0.13, 16.0), ("front bumper", "bumper brace", 0.12, 12.0), ("front bumper", "front bumper bracket ~", 0.15, 12.0), ("grille surround", "nose panel", 0.03, 3.0), ("grille", "grille surround", 0.06, 3.0), ("headlamp panel ~", "grille surround", 0.08, 5.0), ("headlamp panel ~", "nose panel", 0.13, 6.0), ("headlamp panel ~", "grille", 0.08, 3.0), ("nose panel", "front valance", 0.03, 5.0), ("nose panel", "front wing ~", 0.03, 6.0), ("front valance", "front wing ~", 0.03, 5.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "nose panel", 0.11, 5.0), ("front bumper", "front valance", 0.09, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    // lamps in the corners, a little of each round the side
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.768, 0.600], [1.5, 0.886], 0.008).max(5.034 - q.x) };
    b.stage = 5;
    b.sheet("tail corner ~", fold(tail.keep(|p| (0.7530 - p.x).max(0.5700 - p.y)).drop(lamp), 0.002, 0.012), Finish::Paint, 0.9, 1.6, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| (p.y - 0.6420).max((p.y - 0.5670).min(p.x - 0.7505))), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.0, &steel);
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.024).hem(0.002, 0.018, |_| true), Finish::Silver, 1.6, 0.9, &plastic());
    // red above and below, a clear window for backing up between
    let flute = |m: Mesh| m.refine(0.005).map(|p| p - FORM.out(p) * (0.0016 * ((p.y * 480.0).sin() * 0.5 + 0.5))).offset(0.002).hem(0.002, 0.014, |_| true);
    b.rides("tail lamp ~", flute(all.keep(|p| (lamp(p) + 0.007).max(0.0275 - (p.y - 0.728).abs()))), Finish::RedLens, 0.4, "tail lamp housing ~");
    b.rides("reversing lamp ~", flute(all.keep(|p| (lamp(p) + 0.007).max((p.y - 0.728).abs() - 0.0255))), Finish::White, 0.2, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 260), 0.0055, 0.0050, true), Finish::Chrome, 0.3, "tail corner ~");
    // the band across the gate
    b.stage = 9;
    let line = |m: f32, h: f32| move |q: Vec3| ((q.z - m).abs() - h).max(q.y - 0.744).max(5.02 - q.x);
    b.rides("tailgate stripe", k.plate(all, line(0.7700, 0.0135), 0.0010).both(), Finish::Amber, 0.1, "tailgate");
    b.rides("tailgate stripe edge", k.plate(all, line(0.7900, 0.0032), 0.0010).both().with(&k.plate(all, line(0.7500, 0.0032), 0.0010).both()), Finish::Second, 0.1, "tailgate");
    let on = |y: f32, z: f32, o: f32| { let p = FORM.back(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
    b.rides("tailgate pull", boxed(on(0.0, 0.866, 0.004), [0.070, 0.019, 0.009], 0.008).with(&boxed(on(0.0, 0.859, 0.016), [0.050, 0.008, 0.006], 0.005)), Finish::Chrome, 0.4, "tailgate");
    // bright cap along the rails and over the gate
    let rail: Vec<Vec3> = (0..=160).map(|i| { let x = 3.360 + (4.985 - 3.360) * i as f32 / 160.0; let y = 0.695 + 0.085 * ease(3.38, 3.56, x) + 0.030 * ease(3.4, 4.0, x) - 0.012 * ease(4.6, 5.1, x); FORM.top(x, y, 0.002) }).collect();
    b.stage = 5;
    b.rides("rail cap ~", bead(&rail, 0.017, 0.0040, false), Finish::Chrome, 1.0, "quarter panel ~");
    b.rides("tailgate cap", bead(&(0..=60).map(|i| { let y = 0.735 * (i as f32 / 30.0 - 1.0); let p = FORM.top(5.002, y.abs(), 0.002); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.004, 0.013, false), Finish::Chrome, 0.7, "tailgate");
    b.stage = 8;
    let section = smooth(&[[0.018, 0.584], [0.046, 0.583], [0.060, 0.574], [0.062, 0.560], [0.054, 0.546], [0.048, 0.520], [0.048, 0.480], [0.056, 0.452], [0.060, 0.438], [0.052, 0.424], [0.016, 0.416]], 30);
    b.sheet("rear bumper", wrap(&FORM, 0.500, 4.900, 0.0, &section, 0.35), Finish::Chrome, 2.4, 15.0, &hot());
    b.rides("rear plate", boxed(c(5.224, 0.0, 0.492), [0.152, 0.070, 0.0015], 0.001), Finish::White, 0.3, "rear bumper");
    b.weld("rear bumper", "rear bumper bracket ~", 0.15, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail corner ~", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 7.0), ("tail corner ~", "rear valance", 0.03, 6.0), ("rear valance", "bed floor", 0.19, 7.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail corner ~", 0.05, 3.0), ("rear bumper", "rear valance", 0.09, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

/// The stripe down the side: its lower and upper edge at `x`.
fn stripe(x: f32) -> [f32; 2] {
    let up = glide(&[[0.13, 0.716], [0.39, 0.750], [0.65, 0.767], [0.97, 0.778], [1.53, 0.784], [2.30, 0.787], [3.16, 0.794], [4.50, 0.790], [5.10, 0.784]], x);
    let down = glide(&[[0.13, 0.668], [0.38, 0.680], [0.67, 0.692], [1.10, 0.700], [1.50, 0.707], [2.25, 0.714], [3.12, 0.729], [4.46, 0.752], [5.10, 0.758]], x);
    [down, up]
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    k.lips(b, Finish::Paint);
    b.stage = 9;
    // the hood is dull black inside a thin line that follows its edges
    let black = |q: Vec3| (q.y - hood_side(q.x) + 0.052).max(0.150 + bow(q.y, q.z) - q.x).max(hood(q) + 0.004);
    b.rides("hood black", k.plate(all, |q| black(q) + 0.011, 0.0030).map(|p| p + Vec3::Y * (0.0070 * ease(0.010, 0.090, -black(r(p))))).both(), Finish::Black, 0.1, "hood");
    let mut line = Vec::new();
    for i in 0..=70 { let x = 1.545 - (1.545 - 0.300) * i as f32 / 70.0; line.push((x, hood_side(x) - 0.052)); }
    for i in 1..=30 { let y = 0.600 * (1.0 - i as f32 / 30.0); line.push((0.152 + bow(y, 0.79), y)); }
    let mut edge: Vec<Vec3> = line.iter().map(|q| FORM.top(q.0, q.1, 0.0020)).collect();
    for _ in 0..3 { let n = edge.len(); edge = (0..n).map(|i| if i == 0 || i == n - 1 { edge[i] } else { (edge[i - 1] + edge[i] * 2.0 + edge[i + 1]) * 0.25 }).collect(); }
    b.rides("hood black edge ~", bead(&edge, 0.0034, 0.0036, false), Finish::Black, 0.05, "hood");
    // the tapering stripe, a black line above and below it
    let tip = |z: f32| 0.165 + (z - 0.690) * 1.3;
    let seam = |q: Vec3| 0.190 + bow(q.y, q.z);
    for (n, a, z, on, stage) in [("nose", 0.0f32, 1.0f32, "nose panel", 7), ("wing", 0.0, 1.650, "front wing ~", 7), ("door", 1.666, 2.976, "front door ~", 6), ("quarter", 2.994, 5.040, "quarter panel ~", 5)] {
        b.stage = stage;
        b.rides(&format!("{n} stripe ~"), k.plate(all, |q| {
            if q.y < 0.86 { return 1.0; }
            let s = stripe(q.x);
            let end = match n { "nose" => (q.x - seam(q) + 0.002).max(tip(q.z) - q.x), "wing" => (seam(q) + 0.002 - q.x).max(tip(q.z) - q.x).max(q.x - z), _ => (a - q.x).max(q.x - z) };
            (q.z - s[1]).max(s[0] - q.z).max(end).max(0.004 - arch(q))
        }, 0.0016), Finish::Amber, 0.05, on);
        // thin black lines a finger above and below
        for (m, e, off) in [("upper", 1, 0.0095f32), ("lower", 0, -0.0095)] {
            let (from, to) = match n { "nose" => (tip(0.690) + if e == 1 { 0.055 } else { 0.012 }, 0.252), "wing" => (0.256, z), _ => (a, z) };
            let pts: Vec<[f32; 2]> = (0..=((to - from) / 0.02) as usize + 1).map(|i| { let x = (from + 0.02 * i as f32).min(to); [x, stripe(x)[e] + off] }).filter(|p| opening(p[0], p[1]) > 0.004).collect();
            let gap = pts.windows(2).position(|w| w[1][0] - w[0][0] > 0.05).map_or(pts.len(), |i| i + 1);
            let mut m0 = Mesh::default();
            for part in [&pts[..gap], &pts[gap..]] { if part.len() > 2 { m0.add(&bead(&k.along(part, 0.0014), 0.0010, 0.0034, false)); } }
            b.rides(&format!("{n} stripe {m} line ~"), m0, Finish::Black, 0.05, on);
        }
    }
    // bright cover along the sill, from wheel to wheel
    for (n, a, z, on, stage) in [("wing", 1.350f32, 1.668f32, "front wing ~", 7), ("sill", 1.680, 2.980, "sill panel ~", 5), ("quarter", 2.990, 3.405, "quarter panel ~", 5)] {
        b.stage = stage;
        b.rides(&format!("{n} sill moulding ~"), k.plate(all, |q| ((q.z - 0.3090).abs() - 0.0270).max(a - q.x).max(q.x - z).max(0.6 - q.y), 0.0040), Finish::Chrome, 0.4, on);
    }
    // where grained cloth meets paint
    b.stage = 5;
    let seam: Vec<Vec3> = k.along(&[[2.880, 0.974], [3.000, 0.984], [3.060, 0.996], [3.100, 1.007]], 0.002);
    b.rides("roof seam strip ~", bead(&seam, 0.005, 0.0055, false), Finish::Chrome, 0.3, "quarter panel ~");
    b.stage = 6;
    k.handle(b, 2.790, 0.888);
    // a bullet on a flat foot, in the colour of the car
    let foot = FORM.side(1.985, 0.948, 0.0);
    let m = foot + Vec3::new(0.075, 0.100, -0.030);
    let shell = turned(m, Vec3::Z, &[[-0.004, 0.0], [-0.004, 0.0480], [0.000, 0.0525], [0.028, 0.0505], [0.058, 0.0425], [0.084, 0.0295], [0.100, 0.0140], [0.104, 0.0]], 56).map(|p| Vec3::new(m.x + (p.x - m.x) * 1.22, m.y + (p.y - m.y) * 0.94, p.z));
    b.rides("door mirror ~", shell.with(&beam(&[foot + Vec3::new(0.004, 0.0, 0.0), foot + Vec3::new(0.026, 0.030, -0.006), m + Vec3::new(-0.010, -0.034, 0.030)], 0.012, 0.030)).with(&boxed(foot + Vec3::Y * 0.004, [0.024, 0.006, 0.078], 0.006)), Finish::Paint, 0.8, "front door ~");
    b.rides("mirror glass ~", turned(m - Vec3::Z * 0.0045, Vec3::NEG_Z, &[[0.0, 0.045], [0.002, 0.043], [0.002, 0.0]], 48).map(|p| Vec3::new(m.x + (p.x - m.x) * 1.22, m.y + (p.y - m.y) * 0.94, p.z)), Finish::Mirror, 0.1, "front door ~");
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.7 - q.y), off);
    b.stage = 7;
    b.rides("side marker frame ~", chip(0.385, 0.586, 0.050, 0.025, 0.003), Finish::Chrome, 0.1, "front wing ~");
    b.rides("side marker ~", chip(0.385, 0.586, 0.043, 0.018, 0.006), Finish::Amber, 0.1, "front wing ~");
    b.stage = 5;
    b.rides("rear side marker frame ~", chip(4.900, 0.655, 0.050, 0.025, 0.003), Finish::Chrome, 0.1, "quarter panel ~");
    b.rides("rear side marker ~", chip(4.900, 0.655, 0.043, 0.018, 0.006), Finish::Red, 0.1, "quarter panel ~");
    b.rides("fuel cap", turned(FORM.side(4.560, 0.860, 0.0), Vec3::new(1.0, 0.20, 0.0).normalize(), &[[0.0, 0.054], [0.006, 0.054], [0.010, 0.050], [0.007, 0.042], [0.010, 0.030], [0.018, 0.008], [0.018, 0.0]], 56), Finish::Paint, 0.3, "quarter panel left");
    // the wipers lie hidden under the edge of the hood
    wipers(b, &[[[0.46, 0.012], [-0.06, 0.020]], [[-0.10, 0.012], [-0.60, 0.024]]], |y, h| {
        let p = FORM.top(1.676 + screen_bow(y) + 0.80 * h, y.abs(), 0.008);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
}

fn wheels(b: &mut Bench) {
    // a plain silver wheel, a bright cap on its middle and a broad stepped ring
    let grow = TYRE.bead / 0.1812;
    let dish = Mesh::lathe(&[[0.050, 0.060], [0.050, 0.090], [0.046, 0.108], [0.034, 0.124], [0.022, 0.140], [0.022, 0.150], [0.034, 0.162], [0.040, 0.172]].map(Vec2::from), 140);
    let cap = Mesh::lathe(&[[0.050, 0.1060], [0.060, 0.1050], [0.071, 0.0990], [0.0745, 0.0900], [0.0740, 0.0800], [0.0760, 0.0720], [0.0800, 0.0640], [0.0810, 0.0500], [0.0840, 0.0440], [0.0855, 0.0300], [0.0860, 0.0]].map(Vec2::from), 140);
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.537f32), ("rear", FORM.rear, 1.524)] {
        let ring = Mesh::lathe(&[[0.0930, 0.1950 * grow], [0.0980, 0.1915 * grow], [0.0930, 0.1850 * grow], [0.0840, 0.1800 * grow], [0.0820, 0.1740 * grow], [0.0700, 0.1690 * grow], [0.0680, 0.1630 * grow], [0.0520, 0.1570 * grow], [0.0420, 0.1500 * grow]].map(Vec2::from), 140);
        let hub = c(x, track * 0.5, TYRE.hub);
        let lump = if axle == "front" { "front ~ corner" } else { "rear axle" };
        shoe(b, axle, lump, hub, TYRE, (barrel(TYRE.bead, 0.090).with(&dish), Finish::Silver), vec![("trim ring", ring, Finish::Chrome), ("hub cap", cap.clone(), Finish::Chrome)], [10.5, 8.6]);
    }
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    let hub = c(2.115, 0.370, 0.850);
    k.furnish(b, &Cabin {
        seat: [2.200, 0.345, 0.500],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.343, tall: 0.545, lean: 0.200, sewn: Sewn::Along, rest: Rest::None, hug: 0.004, kg: 21.0 },
        back: [2.960, 0.500],
        dash: &[[1.790, 0.925], [1.870, 0.948], [1.940, 0.955], [1.975, 0.946], [1.985, 0.925], [1.978, 0.900], [1.965, 0.800], [1.970, 0.775], [1.985, 0.762], [1.985, 0.692], [1.950, 0.650], [1.850, 0.600]],
        dash_wide: 0.690, dash_finish: Finish::Black,
        helm: Helm { at: hub, axis, r: 0.203, grip: 0.0105, spokes: &[1.50, -1.50], broad: 0.020, slot: false, flat: 0.0, rim: Finish::Black, arms: Finish::Black, pad: 0.052 },
        pedals: 2,
    });
    // a slim bright-edged bar across the wheel, swelling round the crest in its middle
    let up = (Vec3::Y - axis * axis.y).normalize();
    let right = up.cross(axis);
    let put = |x: f32, y: f32, z: f32| hub + right * x + up * y + axis * z;
    let tall = |q: f32| 0.0145 + 0.0125 * (1.0 - q.abs()).powf(1.3);
    let bar = Mesh::grid(34, 90, |s, t| {
        let (p, q) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let e = ((1.0 - p.abs().powi(8)) * (1.0 - q.abs().powi(30))).max(0.0).powf(0.35);
        put(0.176 * q, -0.012 + tall(q) * p, -0.030 + 0.036 * e - 0.006 * q * q)
    });
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "horn pad") { p.mesh = bar; }
    let mut line: Vec<Vec3> = (0..=40).map(|i| { let q = 0.94 * (i as f32 / 20.0 - 1.0); put(0.176 * q, -0.012 + 0.72 * tall(q), 0.0066 - 0.006 * q * q) }).collect();
    line.extend((0..=40).map(|i| { let q = 0.94 * (1.0 - i as f32 / 20.0); put(0.176 * q, -0.012 - 0.72 * tall(q), 0.0066 - 0.006 * q * q) }));
    b.rides("horn pad line", bead(&line, 0.0024, 0.0018, true), Finish::Chrome, 0.05, "steering wheel");
    b.rides("horn crest", turned(put(0.0, -0.012, 0.004), axis, &[[0.0, 0.015], [0.005, 0.014], [0.006, 0.010], [0.006, 0.0]], 40).map(|p| p + right * (p - put(0.0, -0.012, 0.004)).dot(right) * 0.8), Finish::Chrome, 0.05, "steering wheel");
    b.rides("stalks", stalks(hub, axis, 0.17), Finish::Chrome, 0.2, "steering column");
    // the lever for the gears stands on the column
    b.rides("gear lever", Mesh::tube(&crate::shape::path(&[hub - axis * 0.075 - right * 0.010, hub - axis * 0.065 - right * 0.110 + up * 0.020, hub - axis * 0.040 - right * 0.215 + up * 0.050], 0.01), 0.0050, 14).with(&turned(hub - axis * 0.040 - right * 0.205 + up * 0.047, -right, &[[0.0, 0.007], [0.010, 0.0115], [0.030, 0.0115], [0.038, 0.006], [0.039, 0.0]], 24)), Finish::Chrome, 0.4, "steering column");
    let tilt = Vec3::new(0.0, 0.10, -0.995).normalize();
    let on = |y: f32, z: f32, d: f32| c(1.972 - (0.880 - z) * 0.10 + 0.030 * (y / 0.69f32).powi(4) + d, y, z);
    // the hood over the instruments: a deep frame with rounded ends round a sunken black face
    let frame = |h: f32, w: f32, d: f32| (0..160).map(|i| {
        let a = i as f32 / 160.0 * std::f32::consts::TAU;
        let k = |v: f32| v.signum() * v.abs().powf(0.34);
        on(0.372 + w * k(a.cos()), 0.860 + h * k(a.sin()), d)
    }).collect::<Vec<_>>();
    b.rides("instrument cowl", bead(&frame(0.080, 0.272, 0.030), 0.024, 0.010, true), Finish::Black, 1.2, "dash");
    b.rides("instrument cowl line", bead(&frame(0.0705, 0.2620, 0.050), 0.0020, 0.0020, true), Finish::Chrome, 0.1, "dash");
    b.rides("instrument panel", Mesh::grid(20, 60, |s, t| on(0.372 + 0.262 * (2.0 * t - 1.0), 0.790 + 0.140 * s, 0.006)), Finish::Black, 0.9, "dash");
    // above, one long strip of speed in an arched window; below, a row of small windows
    let mut board = Board::default();
    board.slab(Finish::Dial, [0.0, 0.026], [0.205, 0.027], 0.003).frame(Finish::Silver, [0.0, 0.026], [0.207, 0.029], 0.022, 0.0016, 0.006);
    for i in 0..=24 {
        let x = -0.168 + 0.014 * i as f32;
        board.slab(Finish::White, [x, 0.040], [0.0007, if i % 2 == 0 { 0.0055 } else { 0.0030 }], 0.0036);
        if i % 2 == 0 { board.words(Finish::White, &(5 * i).to_string(), [x, 0.022], 0.0098, 0.0036); }
    }
    board.slab(Finish::Amber, [-0.166, 0.020], [0.0012, 0.018], 0.0044);
    board.slab(Finish::Silver, [0.0, -0.0090], [0.236, 0.0012], 0.004);
    for (x, w, says) in [(-0.170f32, 0.050f32, "FUEL"), (-0.052, 0.050, "TEMP"), (0.066, 0.050, "OIL"), (0.178, 0.044, "TIME")] {
        board.slab(Finish::Dial, [x, -0.036], [w, 0.019], 0.003).frame(Finish::Silver, [x, -0.036], [w + 0.002, 0.021], 0.004, 0.0012, 0.005);
        board.words(Finish::White, says, [x, -0.046], 0.0062, 0.0036);
        for i in 0..5 { board.slab(Finish::White, [x + 0.016 * (i as f32 - 2.0), -0.026], [0.0006, 0.0035], 0.0036); }
        board.slab(Finish::Amber, [x + 0.006, -0.028], [0.0009, 0.0080], 0.0044);
    }
    board.fit(b, "dial", on(0.372, 0.860, 0.008), tilt, "dash");
    // padded bulge before the passenger, vents on top in the middle
    b.rides("dash pad", Mesh::grid(30, 70, |s, t| {
        let k = (s * std::f32::consts::PI).sin().max(0.0).powf(0.7);
        on(-0.655 + 0.735 * t, 0.792 + 0.136 * s, 0.004 + 0.022 * k * (1.0 - 0.35 * s))
    }).hem(0.003, 0.016, |_| true), Finish::Black, 1.6, "dash");
    let mut slots = Mesh::default();
    for i in 0..4 { slots.add(&boxed(FORM.c(1.915, 0.055 - 0.058 * i as f32, 0.9530), [0.024, 0.0030, 0.016], 0.002)); }
    b.rides("dash vents", slots, Finish::Cloth, 0.2, "dash");
    // the wooden strip under it: wireless, ash tray, glove box
    let low = |y: f32, z: f32, d: f32| c(1.985 + 0.030 * (y / 0.69f32).powi(4) + d, y, z);
    b.rides("dash wood", Mesh::grid(8, 90, |s, t| low(-0.640 + 0.740 * t, 0.700 + 0.054 * s, 0.003)).hem(0.002, 0.010, |_| true), Finish::Wood, 0.8, "dash");
    b.rides("glove box catch", turned(low(-0.330, 0.728, 0.004), Vec3::NEG_Z, &[[0.0, 0.013], [0.006, 0.012], [0.009, 0.008], [0.010, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    let mut gaps = Mesh::default();
    for y in [-0.175f32, -0.545] { gaps.add(&boxed(low(y, 0.727, 0.0035), [0.0010, 0.026, 0.0008], 0.0004)); }
    b.rides("glove box gap", gaps, Finish::Black, 0.05, "dash");
    let mut side = Board::default();
    side.wireless([0.0, 0.0], [0.080, 0.023]);
    side.fit(b, "radio", low(-0.010, 0.727, 0.005), Vec3::NEG_Z, "dash");
    // striped cloth down the middle of the bench, plain hide round it
    let seat = b.parts.iter().find(|p| p.name == "seat left").map(|p| p.mesh.clone()).unwrap_or_default();
    let normal_up = |p: Vec3| p.y > 0.0;
    for (n, f, phase) in [("rust", Finish::Tape, 0.0f32), ("gold", Finish::Amber, 0.0660), ("dark", Finish::Second, 0.1320)] {
        let band = seat.clone().refine(0.008).keep(|p| {
            let u = (p.x - 0.345 + 0.264 - phase).rem_euclid(0.198);
            if normal_up(p) { (u - 0.033).max((p.x - 0.345).abs() - 0.262) } else { 1.0 }
        });
        b.rides(&format!("seat {n} cloth stripe ~"), band.offset(0.0012), f, 0.1, "seat ~");
    }
    // carpeted shelf and spare wheel cover behind the seats
    let fl = k.coupe.floor;
    b.rides("cab back trim", Mesh::grid(30, 60, |s, t| c(3.080 + 0.075 * s, 0.600 * (2.0 * t - 1.0), fl + 0.300 + (0.885 - fl - 0.300) * s)), Finish::Carpet, 3.0, "rear seat wall");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    // the panel round the radiator is black, as it left the works
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "radiator support") {
        p.finish = Finish::Black;
    }
    k.coupe.open_back(&mut b, &BED);
    k.coupe.stiffen(&mut b, 1.8);
    k.coupe.works(&mut b, 0.090, 1.0, |n, f| match n { "air cleaner" => Finish::Second, _ => f }, true);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    // the hood is held by its own skin at the hinges too, so that it folds instead of flying off
    for x in [1.40, 1.50] {
        b.bolt("hood", "apron ~", FORM.top(x, 0.60, -0.030), 24.0);
    }
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.215), ("lock post ~", k.coupe.post - 0.005));
    b.done()
}
