// SPDX-License-Identifier: MPL-2.0
//! Street things that can be run over: each as it stands, and the pieces it falls into. Metres, foot
//! at the origin, +Y up, the long side along X. A board that breaks does so across, with torn ends.

use crate::drone::{set, tube};
use crate::guns::{BRIGHT, Bench, CORD, Look, STEEL};
use crate::solid::{Way, block, lofted, milled, ring, sleeve, soft, turned, v2, v3};
use bevy_math::{DMat3, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Smashable {
    /// A road cone with two pale bands.
    Cone,
    /// A steel drum for 200 litres.
    Drum,
    /// A dustbin on two wheels, its back to -Z.
    Bin,
    Crate,
    /// Two posts and three rails.
    Fence,
    /// A street lamp of steel, its arm towards +X.
    Lamp,
    /// A market stall with a striped awning and trays of fruit, its front to +Z.
    Stall,
}

impl Smashable {
    pub const ALL: [Self; 7] = [Self::Cone, Self::Drum, Self::Bin, Self::Crate, Self::Fence, Self::Lamp, Self::Stall];
}

/// A piece about its own middle.
#[derive(Clone, Debug)]
pub struct Piece {
    pub model: BuildingModel,
    /// Where its middle was when the thing stood, and half its size.
    pub mid: DVec3,
    pub half: DVec3,
}

const RED: Look = (Stuff::WroughtIron, 0.0);
const ORANGE: Look = (Stuff::PaintedSteel, 0.5);
const PALE: Look = (Stuff::Plaster, 0.0);
const RUBBER: Look = (Stuff::Dark, 1.0);
const PLASTIC: Look = (Stuff::Dark, 0.0);
const GREEN: Look = (Stuff::GlazedTile, 1.0);
const GREY: Look = (Stuff::Aluminium, 0.5);
const GLOW: Look = (Stuff::Gilt, 0.0);
/// Raw boards, their grain along x, y and z; and painted ones.
const RAW: [Look; 3] = [(Stuff::Bark, 0.0), (Stuff::Bark, 0.5), (Stuff::Bark, 1.0)];
const PAINTED: [Look; 3] = [(Stuff::Thatch, 0.0), (Stuff::Thatch, 0.5), (Stuff::Thatch, 1.0)];
const STRIPES: [Look; 2] = [(Stuff::Leaf, 0.5), (Stuff::Leaf, 1.0)];

type Parts = Vec<(PieceMesh, Look)>;

#[derive(Default)]
struct Kit {
    whole: Parts,
    pieces: Vec<Parts>,
    step: usize,
}

impl Kit {
    /// Stands there, and stays in one piece.
    fn both(&mut self, p: Parts) {
        self.whole.extend(p.iter().cloned());
        self.pieces.push(p);
    }

    fn sides(&self, n: usize) -> usize {
        (n >> self.step).max(5)
    }

    /// A board along x (0), y (1) or z (2). `torn`: how far along it breaks, 0 to 1.
    fn board(&mut self, lo: DVec3, hi: DVec3, along: usize, looks: [Look; 3], torn: Option<f64>, r: &mut Rng) {
        let mut p = vec![(block(lo, hi, if self.step == 0 { 0.0025 } else { 0.0 }), looks[along])];
        if self.step == 0 {
            p.extend(nails(lo, hi, along));
        }
        let Some(t) = torn else { return self.both(p) };
        self.whole.append(&mut p);
        for half in tear(lo, hi, along, t, r) {
            self.pieces.push(vec![(half, looks[along])]);
        }
    }
}

/// Two nail heads at either end of a board, on its wide side away from the middle of the thing.
fn nails(lo: DVec3, hi: DVec3, along: usize) -> Parts {
    let size = hi - lo;
    let mid = (lo + hi) * 0.5;
    let thin = (0..3).filter(|a| *a != along).min_by(|a, b| size[*a].total_cmp(&size[*b])).unwrap_or(0);
    let wide = 3 - along - thin;
    let up = DVec3::AXES[thin] * if mid[thin] < 0.0 { -1.0 } else { 1.0 };
    let mut out = Vec::new();
    for (s, t) in [(-1.0, -0.28), (-1.0, 0.27), (1.0, -0.26), (1.0, 0.29)] {
        let mut p = mid + up * size[thin] * 0.5;
        p[along] += s * (size[along] * 0.5 - 0.022);
        p[wide] += t * size[wide];
        out.push((turned(&[[-0.001, 0.0036], [0.0005, 0.0034], [0.0010, 0.0]], p, up, 8), STEEL));
    }
    out
}

/// A board broken across at `t` of its length: splinters as long as they like on either end.
fn tear(lo: DVec3, hi: DVec3, along: usize, t: f64, r: &mut Rng) -> [PieceMesh; 2] {
    let (size, mid) = (hi - lo, (lo + hi) * 0.5);
    let thin = (0..3).filter(|a| *a != along).min_by(|a, b| size[*a].total_cmp(&size[*b])).unwrap_or(0);
    let wide = 3 - along - thin;
    let (long, w, d) = (size[along], size[wide], size[thin]);
    let n = 9;
    let jag: Vec<[f64; 2]> = (0..=n).map(|k| { let deep = if k % 2 == 0 { r.span(0.0, 0.3) } else { r.span(0.5, 1.0) }; [long * (t - 0.5) + (deep - 0.5) * (0.9 * w).min(0.11), w * (f64::from(k) / f64::from(n) - 0.5)] }).collect();
    let mut left = vec![v2(-long * 0.5, w * 0.5), v2(-long * 0.5, -w * 0.5)];
    left.extend(jag.iter().map(|p| v2(p[0], p[1])));
    let mut right = vec![v2(long * 0.5, -w * 0.5), v2(long * 0.5, w * 0.5)];
    right.extend(jag.iter().rev().map(|p| v2(p[0], p[1])));
    let (x, y) = (DVec3::AXES[along], DVec3::AXES[wide]);
    let turn = DMat3::from_cols(x, y, x.cross(y));
    [left, right].map(|p| set(milled(&p, Way::Along, -d * 0.5, d * 0.5, 0.0), mid, turn))
}

fn cone(k: &mut Kit) {
    let n = k.sides(48);
    let foot = [[-0.225, -0.225], [0.225, -0.225], [0.225, 0.225], [-0.225, 0.225]];
    let round = |y: f64| 0.168 - 0.198 * y;
    let up = |line: &[[f64; 2]]| turned(line, DVec3::ZERO, DVec3::Y, n);
    let mut p = vec![
        (milled(&soft(&foot, 0.050), Way::Up, 0.008, 0.034, 0.006), RUBBER),
        (up(&[[0.030, 0.196], [0.044, 0.186], [0.060, round(0.05)], [0.300, round(0.30)], [0.690, round(0.69)], [0.708, 0.030], [0.716, 0.022], [0.712, 0.016], [0.690, 0.014], [0.300, round(0.30) - 0.008]]), ORANGE),
    ];
    for (lo, hi) in [(0.250, 0.380), (0.480, 0.560)] {
        p.push((up(&[[lo, round(lo)], [lo + 0.001, round(lo) + 0.0016], [hi - 0.001, round(hi) + 0.0016], [hi, round(hi)]]), PALE));
    }
    if k.step == 0 {
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            p.push((block(v3(x * 0.17 - 0.035, 0.0, z * 0.17 - 0.035), v3(x * 0.17 + 0.035, 0.010, z * 0.17 + 0.035), 0.003), RUBBER));
        }
    }
    k.both(p);
}

fn drum(k: &mut Kit) {
    let n = k.sides(64);
    let r = 0.288;
    let mut line = vec![[0.012, 0.0], [0.012, r - 0.010], [0.0, r - 0.006], [0.0, r + 0.004], [0.006, r + 0.007], [0.014, r + 0.004], [0.018, r]];
    // ribs pressed into the wall between two rolling hoops
    for (y, h, out) in [(0.140, 0.010, 0.003), (0.305, 0.017, 0.012), (0.420, 0.010, 0.003), (0.500, 0.010, 0.003), (0.615, 0.017, 0.012), (0.780, 0.010, 0.003)] {
        let m = if k.step > 1 { 2 } else { 4 };
        line.extend((0..=m).map(|i| { let a = PI * f64::from(i) / f64::from(m); [y - h * a.cos(), r + out * a.sin()] }));
    }
    line.extend([[0.902, r], [0.906, r + 0.004], [0.914, r + 0.007], [0.920, r + 0.004], [0.920, r - 0.006], [0.906, r - 0.010], [0.904, r - 0.020], [0.906, 0.10], [0.906, 0.0]]);
    let mut p = vec![(turned(&line, DVec3::ZERO, DVec3::Y, n), RED)];
    if k.step == 0 {
        for (x, z, w) in [(0.0, 0.200, 0.036), (0.0, -0.205, 0.020)] {
            p.push((turned(&[[0.0, w + 0.008], [0.004, w + 0.007], [0.005, w]], v3(x, 0.905, z), DVec3::Y, 24), RED));
            p.push((turned(&[[0.0, w], [0.009, w], [0.011, w - 0.003], [0.011, w * 0.55], [0.007, w * 0.5], [0.007, 0.0]], v3(x, 0.905, z), DVec3::Y, 24), GREY));
        }
    }
    k.both(p);
}

fn bin(k: &mut Kit) {
    let n = k.sides(40).max(12);
    let square = |y: f64, w: f64, d: f64, z: f64| ring(v3(0.0, y, z), DVec3::Z, DVec3::X, d, w, 7.0, n);
    let mut p = vec![
        (lofted(&[square(0.045, 0.212, 0.220, 0.015), square(0.060, 0.228, 0.238, 0.015), square(0.500, 0.256, 0.288, 0.005), square(0.930, 0.282, 0.336, 0.0), square(0.932, 0.302, 0.356, 0.0), square(0.962, 0.304, 0.358, 0.0), square(0.966, 0.290, 0.344, 0.0)]), GREEN),
        // the lid, domed and with a lip
        (lofted(&[square(0.968, 0.310, 0.366, 0.004), square(0.985, 0.314, 0.370, 0.004), square(0.998, 0.306, 0.362, 0.004), square(1.030, 0.270, 0.320, 0.0), square(1.050, 0.200, 0.240, -0.010), square(1.056, 0.100, 0.120, -0.010)]), GREEN),
    ];
    for s in [-1.0, 1.0] {
        // wheels
        p.push((turned(&[[-0.024, 0.0], [-0.024, 0.040], [-0.016, 0.060], [-0.022, 0.066], [-0.024, 0.092], [-0.016, 0.100], [0.016, 0.100], [0.024, 0.092], [0.022, 0.066], [0.012, 0.058], [0.014, 0.022], [0.020, 0.018], [0.020, 0.0]], v3(s * 0.262, 0.100, -0.268), DVec3::X * s, k.sides(36)), RUBBER));
    }
    p.push((turned(&[[-0.26, 0.0], [-0.26, 0.011], [0.26, 0.011], [0.26, 0.0]], v3(0.0, 0.100, -0.268), DVec3::X, k.sides(14)), STEEL));
    if k.step < 2 {
        p.push((tube(&[v3(-0.235, 0.945, -0.340), v3(-0.235, 0.955, -0.405), v3(-0.210, 0.958, -0.420), v3(0.210, 0.958, -0.420), v3(0.235, 0.955, -0.405), v3(0.235, 0.945, -0.340)], 4, 0.0125, k.sides(14)), GREEN));
        for x in [-0.130, 0.130] {
            p.push((block(v3(x - 0.028, 0.940, -0.402), v3(x + 0.028, 0.995, -0.352), 0.008), GREEN));
        }
        // ribs down the front, a lifting comb under its rim, a plate
        for x in [-0.165, 0.165] {
            p.push((set(block(v3(-0.011, 0.0, -0.006), v3(0.011, 0.780, 0.009), 0.004), v3(x, 0.090, 0.252), DMat3::from_rotation_x(0.108)), GREEN));
        }
        for i in 0..9 {
            let x = -0.200 + 0.050 * f64::from(i);
            p.push((block(v3(x - 0.004, 0.872, 0.325), v3(x + 0.004, 0.932, 0.352), 0.002), GREEN));
        }
        p.push((set(block(v3(-0.070, -0.035, -0.002), v3(0.070, 0.035, 0.004), 0.003), v3(0.0, 0.660, 0.3120), DMat3::from_rotation_x(0.108)), PALE));
    }
    k.both(p);
}

fn crate_(k: &mut Kit, r: &mut Rng) {
    let jut = |r: &mut Rng| r.span(-0.004, 0.004);
    for s in [-1.0, 1.0] {
        // an end: two posts and its two lower boards hold together, the top one flies
        let (x0, x1) = (s * 0.262, s * 0.282);
        let mut end = Vec::new();
        for z in [-0.243, 0.243] {
            end.push((block(v3(s * 0.239 - 0.022, 0.022, z - 0.022), v3(s * 0.239 + 0.022, 0.578, z + 0.022), 0.003), RAW[1]));
        }
        for y in [0.026, 0.214] {
            let (lo, hi) = (v3(x0.min(x1), y, -0.268 + jut(r)), v3(x0.max(x1), y + 0.172, 0.268 + jut(r)));
            end.push((block(lo, hi, 0.0025), RAW[2]));
            if k.step == 0 {
                end.extend(nails(lo, hi, 2));
            }
        }
        k.both(end);
        k.board(v3(x0.min(x1), 0.402, -0.268), v3(x0.max(x1), 0.574, 0.268), 2, RAW, None, r);
        // the long sides
        for (i, y) in [0.026, 0.214, 0.402].into_iter().enumerate() {
            let (z0, z1) = (s * 0.268, s * 0.288);
            let torn = ((i == 1) == (s > 0.0)).then(|| r.span(0.35, 0.65));
            k.board(v3(-0.288 + jut(r), y, z0.min(z1)), v3(0.288 + jut(r), y + 0.172, z0.max(z1)), 0, RAW, torn, r);
        }
    }
    for i in 0..4 {
        let z = -0.294 + 0.148 * f64::from(i);
        let torn = (i == 2).then(|| r.span(0.4, 0.6));
        k.board(v3(-0.294 + jut(r), 0.579, z), v3(0.294 + jut(r), 0.597, z + 0.140), 0, RAW, torn, r);
    }
    let floor = (0..3).map(|i| { let z = -0.262 + 0.176 * f64::from(i); (block(v3(-0.258, 0.003, z), v3(0.258, 0.021, z + 0.170), 0.0025), RAW[0]) }).collect();
    k.both(floor);
}

fn fence(k: &mut Kit, r: &mut Rng) {
    for x in [-1.15, 1.15] {
        let a = r.span(-0.012, 0.012);
        let top = 1.060 + r.span(-0.012, 0.012);
        // four-sided, its head cut to a low point
        let line: Vec<Vec<DVec3>> = [(0.0, 0.050), (top - 0.050, 0.048), (top - 0.044, 0.040), (top - 0.036, 0.040), (top - 0.032, 0.056), (top - 0.018, 0.056), (top, 0.006)].iter().map(|&(y, w)| ring(v3(x + a * y, y, 0.0), DVec3::Z, DVec3::X, w, w, 14.0, if k.step == 0 { 28 } else { 12 })).collect();
        let mut p = vec![(lofted(&line), PAINTED[1])];
        if k.step == 0 {
            for y in [0.300, 0.620, 0.940] {
                p.push((turned(&[[-0.002, 0.012], [0.002, 0.012], [0.007, 0.007], [0.008, 0.0]], v3(x + a * y, y, 0.076), DVec3::Z, 14), BRIGHT));
            }
        }
        k.both(p);
    }
    for (i, y) in [0.300, 0.620, 0.940].into_iter().enumerate() {
        let (a, b) = (y + r.span(-0.008, 0.008), r.span(0.32, 0.68));
        k.board(v3(-1.215 + 0.006 * i as f64, a - 0.052, 0.050), v3(1.212, a + 0.052, 0.075), 0, PAINTED, Some(b), r);
    }
}

fn lamp(k: &mut Kit) {
    let n = k.sides(32);
    let mut p = vec![
        (milled(&soft(&[[-0.130, -0.130], [0.130, -0.130], [0.130, 0.130], [-0.130, 0.130]], 0.030), Way::Up, 0.0, 0.016, 0.003), GREY),
        (turned(&[[0.016, 0.104], [0.030, 0.094], [0.034, 0.090], [0.900, 0.086], [0.930, 0.070], [0.940, 0.062], [4.000, 0.046], [4.180, 0.045], [4.200, 0.038], [4.206, 0.0]], DVec3::ZERO, DVec3::Y, n), GREY),
        (tube(&[v3(0.0, 4.020, 0.0), v3(0.060, 4.170, 0.0), v3(0.210, 4.268, 0.0), v3(0.400, 4.312, 0.0), v3(0.560, 4.330, 0.0)], if k.step == 0 { 6 } else { 2 }, 0.027, k.sides(18)), GREY),
    ];
    // the head: a flat hull with a rim, its light under it
    let m = k.sides(32).max(8);
    let hull = |y: f64, l: f64, w: f64| (0..m).map(|j| { let a = TAU * j as f64 / m as f64; let nose = 1.0 - 0.22 * a.cos().max(0.0); v3(0.660 + l * a.cos(), y, -w * a.sin() * nose) }).collect::<Vec<_>>();
    p.push((lofted(&[hull(4.292, 0.225, 0.100), hull(4.296, 0.240, 0.112), hull(4.318, 0.244, 0.115), hull(4.350, 0.215, 0.092), hull(4.372, 0.150, 0.055), hull(4.378, 0.080, 0.026)]), GREY));
    p.push((lofted(&[hull(4.276, 0.150, 0.060), hull(4.284, 0.185, 0.080), hull(4.293, 0.196, 0.086)]), GLOW));
    if k.step == 0 {
        for (x, z) in [(-0.095, -0.095), (0.095, -0.095), (0.095, 0.095), (-0.095, 0.095)] {
            p.push((turned(&[[0.0, 0.016], [0.003, 0.016], [0.003, 0.0125], [0.016, 0.0125], [0.017, 0.007], [0.030, 0.007], [0.031, 0.0]], v3(x, 0.016, z), DVec3::Y, 6), BRIGHT));
        }
        // the door to its fuse, with its lock
        let door = milled(&soft(&[[-0.036, 0.420], [0.036, 0.420], [0.036, 0.720], [-0.036, 0.720]], 0.018), Way::Along, 0.080, 0.0925, 0.002);
        p.push((door, GREY));
        p.push((turned(&[[0.0, 0.007], [0.0025, 0.006], [0.0025, 0.0]], v3(0.0, 0.680, 0.0922), DVec3::Z, 12), BRIGHT));
        p.push((turned(&[[-0.016, 0.050], [-0.014, 0.056], [0.014, 0.056], [0.016, 0.050]], v3(0.0, 4.010, 0.0), DVec3::Y, 28), GREY));
    }
    k.both(p);
}

/// An orange, a lemon or a green apple about `at`.
fn fruit(sort: usize, at: DVec3, turn: DMat3, step: usize) -> (PieceMesh, Look) {
    let n = [14, 7, 5][step.min(2)];
    let lemon = sort == 1;
    let size = [0.040, 0.030, 0.036][sort];
    let line: Vec<[f64; 2]> = (0..=n / 2 + 1)
        .map(|i| {
            let a = PI * i as f64 / (n / 2 + 1) as f64;
            let long = if lemon { 1.28 + 0.16 * a.cos().powi(8) } else { 0.94 - if sort == 2 { 0.16 * a.sin().abs().mul_add(-1.0, 1.0).powi(2) } else { 0.0 } };
            [-a.cos() * size * long, (a.sin() * size).max(0.0)]
        })
        .collect();
    (set(turned(&line, DVec3::ZERO, DVec3::Y, n), at, turn), (Stuff::Terracotta, 0.5 * sort as f32))
}

/// The awning's cloth between two of its seams, from the ridge over the front and down in a scallop.
fn strip(x0: f64, x1: f64, step: usize) -> PieceMesh {
    let nx = [6, 3, 2][step.min(2)];
    let nz = [9, 4, 2][step.min(2)];
    let at = |s: f64, z: f64, off: f64| {
        // it hangs a little between the seams, and between back and front
        let x = x0 + (x1 - x0) * s;
        let t = (z + 0.72) / 1.62;
        v3(x, 2.330 - 0.300 * t - 0.022 * (PI * t).sin() - 0.010 * (PI * s).sin() + off, z)
    };
    let mut rings: Vec<Vec<DVec3>> = (0..=nz)
        .map(|i| {
            let z = -0.72 + 1.62 * f64::from(i) / f64::from(nz);
            (0..=nx).map(|j| at(f64::from(j) / f64::from(nx), z, 0.0015)).chain((0..=nx).rev().map(|j| at(f64::from(j) / f64::from(nx), z, -0.0015))).collect()
        })
        .collect();
    for d in [0.12, 0.5, 1.0] {
        let hang = |j: i32, off: f64| {
            let s = f64::from(j) / f64::from(nx);
            at(s, 0.90, 0.0) + v3(0.0, -d * (0.085 + 0.055 * (PI * s).sin()), 0.006 + off + 0.012 * d * (s * 7.0 + x0 * 9.0).sin())
        };
        rings.push((0..=nx).map(|j| hang(j, 0.0015)).chain((0..=nx).rev().map(|j| hang(j, -0.0015))).collect());
    }
    sleeve(&rings)
}

fn stall(k: &mut Kit, r: &mut Rng) {
    for (x, z) in [(-1.04, -0.62), (1.04, -0.62), (-1.04, 0.60), (1.04, 0.60)] {
        let top = if z < 0.0 { 2.285 } else { 2.055 };
        k.board(v3(x - 0.034, 0.0, z - 0.034), v3(x + 0.034, top, z + 0.034), 1, PAINTED, (z > 0.0).then(|| r.span(0.40, 0.62)), r);
    }
    // the front of upright boards, in two halves
    for s in [-1.0, 1.0] {
        let mut p = Vec::new();
        for i in 0..5 {
            let x = s * (0.105 + 0.196 * f64::from(i));
            p.push((block(v3(x - 0.094, 0.060 + r.span(-0.006, 0.006), 0.566), v3(x + 0.094, 0.812, 0.584), if k.step == 0 { 0.003 } else { 0.0 }), PAINTED[1]));
        }
        for y in [0.16, 0.70] {
            p.push((block(v3((s * 1.0).min(s * 0.01), y, 0.540), v3((s * 1.0).max(s * 0.01), y + 0.070, 0.566), 0.0), RAW[0]));
        }
        k.both(p);
        // what bears the top
        k.board(v3(s * 0.985 - 0.020, 0.740, -0.58), v3(s * 0.985 + 0.020, 0.812, 0.560), 2, RAW, None, r);
    }
    for i in 0..4 {
        let z = -0.115 + 0.196 * f64::from(i);
        k.board(v3(-1.12 + r.span(-0.01, 0.01), 0.814, z), v3(1.12 + r.span(-0.01, 0.01), 0.840, z + 0.188), 0, RAW, (i % 2 == 0).then(|| r.span(0.35, 0.65)), r);
    }
    // the awning on its frame, one cloth of ten strips
    let mut p = Vec::new();
    for i in 0..10 {
        let x = -1.20 + 0.24 * f64::from(i);
        p.push((strip(x, x + 0.24, k.step), STRIPES[i as usize % 2]));
    }
    for x in [-1.04, 0.0, 1.04] {
        p.push((tube(&[v3(x, 2.300, -0.70), v3(x, 2.135, 0.10), v3(x, 2.010, 0.885)], 2, 0.013, k.sides(12)), RAW[2]));
    }
    for (y, z) in [(2.296, -0.62), (2.050, 0.60)] {
        p.push((block(v3(-1.10, y - 0.022, z - 0.016), v3(1.10, y + 0.010, z + 0.016), 0.002), RAW[0]));
    }
    k.both(p);
    // trays that lean to the street, with fruit; some of it rolls away
    for (sort, x) in [(0, -0.72), (1, 0.0), (2, 0.72)] {
        let lean = DMat3::from_rotation_x(0.20);
        let at = v3(x, 0.880, 0.270);
        let mut p = vec![(set(block(v3(-0.31, -0.016, -0.24), v3(0.31, -0.006, 0.24), 0.0), at, lean), RAW[0])];
        for z in [-0.24, 0.228] {
            p.push((set(block(v3(-0.31, -0.006, z), v3(0.31, 0.066, z + 0.012), 0.0015), at, lean), RAW[0]));
        }
        for x in [-0.31, 0.298] {
            p.push((set(block(v3(x, -0.006, -0.228), v3(x + 0.012, 0.082, 0.228), 0.0015), at, lean), RAW[2]));
        }
        // a leg under its back edge
        p.push((block(v3(x - 0.30, 0.840, 0.036), v3(x + 0.30, 0.902, 0.050), 0.0), RAW[0]));
        let wide = [0.086, 0.074, 0.078][sort];
        let mut loose = 0;
        for layer in 0..2 {
            let (nx, nz) = (((0.56 / wide) as i32) - layer, ((0.42 / wide) as i32) - layer);
            for (i, j) in (0..nx).flat_map(|i| (0..nz).map(move |j| (i, j))) {
                if layer == 1 && r.span(0.0, 1.0) < 0.22 {
                    continue;
                }
                let q = v3((f64::from(i) - f64::from(nx - 1) * 0.5) * wide + r.span(-0.004, 0.004), 0.030 + f64::from(layer) * wide * 0.62, (f64::from(j) - f64::from(nz - 1) * 0.5) * wide + r.span(-0.004, 0.004));
                let turn = DMat3::from_rotation_y(r.span(0.0, TAU)) * DMat3::from_rotation_x(if sort == 1 { FRAC_PI_2 + r.span(-0.3, 0.3) } else { r.span(-0.5, 0.5) });
                let one = fruit(sort, at + lean * q, turn, k.step);
                if layer == 1 && loose < 3 && (i * 7 + j * 3) % 5 == 0 {
                    loose += 1;
                    k.both(vec![one]);
                } else if layer == 0 && k.step > 1 && i > 0 && j > 0 && i < nx - 1 && j < nz - 1 {
                    // under the others
                } else {
                    p.push(one);
                }
            }
        }
        k.both(p);
    }
    // a price board on a cord
    k.both(vec![(set(block(v3(-0.15, -0.09, -0.004), v3(0.15, 0.09, 0.004), 0.002), v3(0.36, 1.800, 0.622), DMat3::from_rotation_x(-0.03)), PLASTIC), (tube(&[v3(0.24, 1.885, 0.622), v3(0.30, 1.99, 0.615), v3(0.36, 2.050, 0.612), v3(0.42, 1.99, 0.615), v3(0.48, 1.885, 0.622)], 1, 0.0025, 5), CORD)]);
}

/// The thing as it stands and its pieces. `step` 0 is for close by, 1 for across a street, 2 for the
/// far end of it; the pieces stay the same in number.
#[must_use]
pub fn smashable(what: Smashable, seed: u64, step: usize) -> (BuildingModel, Vec<Piece>) {
    let mut k = Kit { step, ..Kit::default() };
    let r = &mut Rng::new(seed ^ 0x5A_5A11);
    match what {
        Smashable::Cone => cone(&mut k),
        Smashable::Drum => drum(&mut k),
        Smashable::Bin => bin(&mut k),
        Smashable::Crate => crate_(&mut k, r),
        Smashable::Fence => fence(&mut k, r),
        Smashable::Lamp => lamp(&mut k),
        Smashable::Stall => stall(&mut k, r),
    }
    let made = |p: Parts, by: DVec3| {
        let mut b = Bench::default();
        for (mesh, look) in p {
            b.put(set(mesh, -by, DMat3::IDENTITY), look);
        }
        b.finish()
    };
    let pieces = k.pieces.into_iter().map(|p| {
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for v in p.iter().flat_map(|(m, _)| &m.vertices) {
            let q = DVec3::from(v.pos.map(f64::from));
            (lo, hi) = (lo.min(q), hi.max(q));
        }
        let mid = (lo + hi) * 0.5;
        Piece { model: made(p, mid), mid, half: (hi - lo) * 0.5 }
    });
    let pieces = pieces.collect();
    (made(k.whole, DVec3::ZERO), pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_stands_there_is_what_falls_apart() {
        for (what, high) in Smashable::ALL.into_iter().zip([0.72, 0.92, 1.08, 0.60, 1.05, 4.38, 2.33]) {
            for step in 0..3 {
                let (whole, pieces) = smashable(what, 5, step);
                let (mut lo, mut hi, mut n) = (DVec3::MAX, DVec3::MIN, 0);
                for q in &whole.pieces {
                    let m = &whole.shapes[q.shape as usize].lods[0].mesh;
                    n += m.indices.len() / 3;
                    for v in &m.vertices {
                        let p = DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3])));
                        assert!(p.is_finite());
                        (lo, hi) = (lo.min(p), hi.max(p));
                    }
                }
                println!("{what:?} {step}: {n} triangles, {} pieces, {lo:.3} to {hi:.3}", pieces.len());
                assert!((hi.y / high - 1.0).abs() < 0.04 && lo.y > -0.01, "{what:?}: {lo} to {hi}");
                // the pieces fill the same room
                let (a, b) = pieces.iter().fold((DVec3::MAX, DVec3::MIN), |(a, b), p| (a.min(p.mid - p.half), b.max(p.mid + p.half)));
                assert!((a - lo).abs().max_element() < 0.03 && (b - hi).abs().max_element() < 0.03, "{what:?}: {a} {lo}, {b} {hi}");
            }
        }
    }
}
