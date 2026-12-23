// SPDX-License-Identifier: MPL-2.0
//! The room behind in an ambulance: cabinets in alloy frames, a counter with its instruments, a
//! padded bench, the seat at the patient's head, lamps that shine, and the wheeled stretcher.
//!
//! Drawn for [`crate::gauze`], in its measure: `x` behind the front bumper, `y` left, `z` up.

use crate::gauze::{FLOOR, REAR, c, r, side_glass};
use crate::heavy::{elbow, handrail, letters, light, pipe, square, tread_plate};
use crate::kit::{Bench, Finish, blob, boxed, coil, ellipse, rod, turned};
use crate::shape::{Mesh, path};
use crate::works::{bead, beam, rim_of};
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Face of the cabinets along the left, and of the tall lockers at either end.
const FACE: f32 = 0.600;
const TALL: f32 = 0.684;
/// Heights of the counter ahead and of the higher one over the rear locker.
const TOP: [f32; 2] = [1.300, 1.512];
const STEP: f32 = 5.330;
const CEILING: f32 = 2.572;

/// Something small, drawn on a wall: across, up, and out of it.
struct Wall {
    at: Vec3,
    across: Vec3,
    out: Vec3,
}

impl Wall {
    /// A wall along the room, `s` = the side it stands on, seen from the middle.
    fn side(s: f32, y: f32) -> Self {
        Self { at: c(0.0, s * y, 0.0), across: -Vec3::Z, out: -Vec3::X * s }
    }
    fn p(&self, x: f32, z: f32, out: f32) -> Vec3 {
        self.at + self.across * x + Vec3::Y * z + self.out * out
    }
    /// A box from corner to corner, standing `out` proud with its back at `from`.
    fn slab(&self, lo: [f32; 2], hi: [f32; 2], from: f32, out: f32, round: f32) -> Mesh {
        let (w, h, d) = ((hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (out - from) * 0.5);
        let half = self.across.abs() * w + Vec3::Y * h + self.out.abs() * d;
        boxed(self.p((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, from + d), half.to_array(), round.min(w.min(h).min(d) * 0.98))
    }
    /// Four bars round a rectangle.
    fn border(&self, lo: [f32; 2], hi: [f32; 2], wide: f32, from: f32, out: f32) -> Mesh {
        self.slab(lo, [hi[0], lo[1] + wide], from, out, 0.004)
            .with(&self.slab([lo[0], hi[1] - wide], hi, from, out, 0.004))
            .with(&self.slab([lo[0], lo[1] + wide], [lo[0] + wide, hi[1] - wide], from, out, 0.004))
            .with(&self.slab([hi[0] - wide, lo[1] + wide], [hi[0], hi[1] - wide], from, out, 0.004))
    }
    fn knob(&self, x: f32, z: f32, profile: &[[f32; 2]]) -> Mesh {
        turned(self.p(x, z, 0.0), self.out, profile, 32)
    }
}

/// Parts of the same finish on the same thing, gathered as the fittings go on.
#[derive(Default)]
struct Fittings {
    door: Mesh,
    trim: Mesh,
    dark: Mesh,
    bright: Mesh,
}

impl Fittings {
    /// A cupboard door in an alloy frame with a gap all round, its hinge and its slam latch.
    fn door(&mut self, w: &Wall, lo: [f32; 2], hi: [f32; 2], latch: [f32; 2]) {
        self.dark.add(&w.slab([lo[0] - 0.004, lo[1] - 0.004], [hi[0] + 0.004, hi[1] + 0.004], 0.0005, 0.003, 0.001));
        self.trim.add(&w.border(lo, hi, 0.020, 0.003, 0.016));
        self.door.add(&w.slab([lo[0] + 0.018, lo[1] + 0.018], [hi[0] - 0.018, hi[1] - 0.018], 0.003, 0.012, 0.003));
        self.latch(w, latch[0], latch[1]);
        let x = if latch[0] > (lo[0] + hi[0]) * 0.5 { lo[0] + 0.006 } else { hi[0] - 0.006 };
        for z in [lo[1] + 0.06, hi[1] - 0.06] {
            self.bright.add(&rod(w.p(x, z - 0.022, 0.018), w.p(x, z + 0.022, 0.018), 0.0055));
        }
    }
    fn latch(&mut self, w: &Wall, x: f32, z: f32) {
        self.bright.add(&w.knob(x, z, &[[0.010, 0.030], [0.019, 0.029], [0.021, 0.025], [0.017, 0.021]]));
        self.dark.add(&w.knob(x, z, &[[0.013, 0.022], [0.016, 0.0]])).add(&w.slab([x - 0.006, z - 0.019], [x + 0.006, z + 0.019], 0.014, 0.024, 0.004));
    }
    fn put(self, b: &mut Bench, name: &str, on: &str) {
        for (n, m, f, kg) in [("doors", self.door, Finish::Enamel, 12.0), ("trim", self.trim, Finish::Silver, 6.0), ("gaps", self.dark, Finish::Black, 0.8), ("latches", self.bright, Finish::Chrome, 2.0)] {
            if !m.tris.is_empty() {
                b.rides(&format!("{name} {n}"), m, f, kg, on);
            }
        }
    }
}

/// A flat board, cut fine enough to fold.
fn board(o: Vec3, u: Vec3, v: Vec3) -> Mesh {
    Mesh::grid(((u.length() / 0.05) as usize).max(3), ((v.length() / 0.05) as usize).max(3), |s, t| o + u * s + v * t)
}

/// An upholstered pad: `half` = across, up its length, and thick; stitched across every `pleat` metres.
pub(crate) fn pad(half: Vec3, pleat: f32) -> Mesh {
    Mesh::grid(60, 64, |s, t| {
        let (n, m) = (t * TAU).sin_cos();
        let v = 2.0 * s - 1.0;
        let e = (n.abs().powi(8) + m.abs().powi(8)).powf(-1.0 / 8.0);
        let cap = (1.0 - v.abs().powi(12)).max(0.0).powf(0.45);
        let seam = if pleat > 0.0 { let q = (v * half.y / pleat).fract().abs(); 1.0 - 0.16 * (-((q.min(1.0 - q)) / 0.09).powi(2)).exp() } else { 1.0 };
        Vec3::new(half.x * m * e * (0.86 + 0.14 * cap), half.y * v, half.z * n * e * cap * seam * (1.0 - 0.18 * (m * e).powi(4)))
    })
}

/// A webbing strap along a line of points.
pub(crate) fn strap(l: &[Vec3], wide: f32, across: Vec3) -> Mesh {
    Mesh::sweep(&path(l, 0.02), &ellipse(0.0014, wide * 0.5, 10), true, false, move |_| across, |_| 1.0)
}

/// Lamps let into the ceiling, with their bright rims.
fn ceiling(b: &mut Bench) {
    let sheet = Mesh::grid(80, 60, |s, t| c(2.575 + 4.180 * s, 1.150 * (2.0 * t - 1.0), CEILING - 0.05 * ((2.0 * t - 1.0f32).abs()).powi(10))).flipped();
    b.rides("room ceiling", sheet, Finish::Enamel, 30.0, "module roof");
    let (mut lit, mut rims, mut dark, mut seams) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    for i in 0..5 {
        for y in [0.46f32, -0.46] {
            let m = c(3.02 + 0.84 * i as f32, y, CEILING);
            rims.add(&turned(m, Vec3::NEG_Y, &[[-0.004, 0.112], [0.006, 0.110], [0.010, 0.100], [0.004, 0.088], [-0.001, 0.086]], 56));
            lit.add(&turned(m, Vec3::NEG_Y, &[[0.0015, 0.087], [0.004, 0.060], [0.005, 0.0]], 48));
        }
    }
    for i in 0..4 {
        seams.add(&boxed(c(3.44 + 0.84 * i as f32, 0.0, CEILING - 0.001), [1.02, 0.003, 0.016], 0.002));
    }
    // the cooler's outlet, a pair of speakers
    let m = c(2.800, 0.0, CEILING - 0.030);
    b.rides("cooler", boxed(m, [0.300, 0.034, 0.150], 0.018), Finish::Enamel, 14.0, "module roof");
    for i in 0..9 {
        dark.add(&boxed(m + Vec3::new(0.0, -0.034, -0.110 + 0.0275 * i as f32), [0.255, 0.002, 0.008], 0.001));
    }
    for y in [0.24f32, -0.24] {
        let m = c(6.480, y, CEILING);
        rims.add(&turned(m, Vec3::NEG_Y, &[[-0.004, 0.090], [0.008, 0.088], [0.012, 0.078], [0.008, 0.072]], 48));
        dark.add(&turned(m, Vec3::NEG_Y, &[[0.007, 0.074], [0.010, 0.050], [0.004, 0.030], [0.008, 0.014], [0.009, 0.0]], 48));
    }
    b.rides("room lamps", lit, Finish::Lit, 4.0, "module roof");
    b.rides("room lamp rims", rims, Finish::Chrome, 3.0, "module roof");
    b.rides("ceiling grilles", dark, Finish::Black, 2.0, "module roof");
    b.rides("ceiling strips", seams, Finish::Silver, 3.0, "module roof");
    // rails to hold, with sliding hooks for the drips
    let mut rails = Mesh::default();
    let mut feet = Mesh::default();
    for y in [0.150f32, -0.150] {
        rails.add(&elbow(&[c(3.10, y, CEILING), c(3.10, y, 2.482), c(6.30, y, 2.482), c(6.30, y, CEILING)], 0.0155, 0.05));
        for x in [3.10f32, 4.15, 5.25, 6.30] {
            feet.add(&turned(c(x, y, CEILING - 0.0005), Vec3::NEG_Y, &[[0.0, 0.034], [0.006, 0.032], [0.010, 0.018]], 28)).add(&rod(c(x, y, CEILING), c(x, y, 2.482), 0.011));
        }
    }
    b.rides("ceiling rails", rails, Finish::Yellow, 7.0, "module roof");
    b.rides("ceiling rail feet", feet, Finish::Steel, 1.5, "module roof");
    let h = c(4.62, 0.150, 2.482);
    let (mut bags, mut lines) = (Mesh::default(), Mesh::default());
    for d in [0.0f32, 0.17] {
        let p = h - Vec3::Z * d;
        lines.add(&elbow(&[p + Vec3::new(-0.022, -0.01, 0.0), p + Vec3::new(-0.022, 0.022, 0.0), p + Vec3::new(0.022, 0.022, 0.0), p + Vec3::new(0.022, -0.035, 0.0), p + Vec3::new(0.0, -0.045, 0.0), p + Vec3::new(0.0, -0.105, 0.0)], 0.0035, 0.012));
        bags.add(&pad(Vec3::new(0.055, 0.095, 0.017), 0.0).moved(p - Vec3::Y * 0.200)).add(&rod(p - Vec3::Y * 0.305, p - Vec3::Y * 0.375, 0.0095));
        lines.add(&pipe(&[p - Vec3::Y * 0.290, p - Vec3::Y * 0.46, p + Vec3::new(-0.05, -0.80, -0.05), p + Vec3::new(-0.02, -1.10, -0.02)], 0.0025));
    }
    b.rides("drip bags", bags, Finish::LampGlass, 1.6, "module roof");
    b.rides("drip lines", lines, Finish::Steel, 0.3, "module roof");
}

/// Everything along the left: cupboards, counter, instruments, panes with what lies behind them.
fn left(b: &mut Bench) {
    let soft = light();
    let w = Wall::side(1.0, FACE);
    let (a, z) = (3.170, 6.690);
    let mut low = board(c(a, FACE, FLOOR), Vec3::Z * (a - STEP), Vec3::Y * (TOP[0] - 0.012 - FLOOR));
    low.add(&board(c(STEP, FACE, FLOOR), Vec3::Z * (STEP - z), Vec3::Y * (TOP[1] - 0.012 - FLOOR)));
    low.add(&board(c(STEP, FACE, TOP[0]), Vec3::X * 0.555, Vec3::Y * (TOP[1] - TOP[0] - 0.012)));
    low.add(&board(c(z, FACE, FLOOR), Vec3::X * 0.555, Vec3::Y * (TOP[1] - 0.012 - FLOOR)));
    b.sheet("lower cabinets", low, Finish::Enamel, 2.0, 0.0, &soft);
    let mut top = board(c(a, FACE - 0.026, TOP[0]), Vec3::Z * (a - STEP), Vec3::X * 0.580);
    top.add(&board(c(STEP - 0.020, FACE - 0.026, TOP[1]), Vec3::Z * (STEP - 0.020 - z - 0.012), Vec3::X * 0.580));
    b.sheet("counter", top.flipped().thick(0.016), Finish::Brushed, 1.4, 0.0, &soft);
    let mut f = Fittings::default();
    for (x0, x1, h) in [(3.215f32, 3.735f32, 1.235f32), (3.755, 4.275, 1.235), (4.315, 4.795, 1.235), (4.815, 5.295, 1.235), (5.375, 5.995, 1.450), (6.015, 6.640, 1.450)] {
        f.door(&w, [x0, 0.930], [x1, h], [if x0 % 1.0 < 0.5 || x0 > 5.9 { x0 + 0.065 } else { x1 - 0.065 }, h - 0.070]);
    }
    // a dark kick board, and bright corners
    f.dark.add(&w.slab([a, FLOOR + 0.002], [z, FLOOR + 0.075], 0.0, 0.004, 0.001));
    f.trim.add(&w.slab([a, TOP[0] - 0.030], [STEP - 0.02, TOP[0] + 0.010], 0.004, 0.030, 0.010)).add(&w.slab([STEP - 0.03, TOP[1] - 0.030], [z + 0.012, TOP[1] + 0.010], 0.004, 0.030, 0.010));
    f.trim.add(&w.slab([z - 0.016, FLOOR], [z + 0.006, TOP[1]], -0.012, 0.008, 0.006)).add(&w.slab([STEP - 0.012, FLOOR], [STEP + 0.012, TOP[1]], 0.0, 0.008, 0.004));
    f.put(b, "lower cabinet", "lower cabinets");

    // over the counter: two banks of sliding panes, and a pair of shut cupboards behind them
    let (deep, back) = (0.815, 1.155);
    let bank = [(3.170f32, 4.340f32, 1.660f32), (4.340, 5.510, 1.660), (5.510, 6.690, 1.985)];
    let mut shell = Mesh::default();
    for (x0, x1, h) in bank {
        let (o, l, d, u) = (c(x0, deep, h), Vec3::Z * (x0 - x1), Vec3::X * (back - deep), Vec3::Y * (2.510 - h));
        shell.add(&board(o, l, d)).add(&board(o + u, l, d)).add(&board(o, d, u)).add(&board(o + l, d, u)).add(&board(o + d, l, u));
        if h < 1.9 {
            shell.add(&board(o + Vec3::Y * 0.425, l, d)).add(&board(o + l * 0.5, d, u));
        }
    }
    b.sheet("upper cabinets", shell, Finish::Enamel, 2.0, 0.0, &soft);
    let w = Wall::side(1.0, deep);
    let mut f = Fittings::default();
    let mut panes = Mesh::default();
    for (x0, x1, h) in bank {
        f.trim.add(&w.border([x0, h], [x1, 2.510], 0.034, -0.002, 0.026));
        if h > 1.9 {
            let m = 0.5 * (x0 + x1);
            f.door(&w, [x0 + 0.045, h + 0.045], [m - 0.008, 2.465], [m - 0.065, h + 0.105]);
            f.door(&w, [m + 0.008, h + 0.045], [x1 - 0.045, 2.465], [m + 0.065, h + 0.105]);
            continue;
        }
        f.trim.add(&w.slab([x0, h + 0.408], [x1, h + 0.442], -0.002, 0.026, 0.004));
        for i in 0..2 {
            let (z0, z1) = (h + 0.034 + 0.408 * i as f32, h + 0.408 + 0.408 * i as f32);
            f.dark.add(&w.slab([x0 + 0.034, z0], [x1 - 0.034, z0 + 0.007], 0.0, 0.020, 0.001)).add(&w.slab([x0 + 0.034, z1 - 0.007], [x1 - 0.034, z1], 0.0, 0.020, 0.001));
            for (j, d) in [0.005f32, 0.014].into_iter().enumerate() {
                let half = 0.5 * (x1 - x0) - 0.034;
                let q = x0 + 0.034 + (half - 0.022) * j as f32;
                panes.add(&w.slab([q, z0 + 0.004], [q + half + 0.022, z1 - 0.004], d, d + 0.005, 0.001));
                f.trim.add(&w.slab([if j == 0 { q + half + 0.008 } else { q }, z0 + 0.008], [if j == 0 { q + half + 0.022 } else { q + 0.014 }, z1 - 0.008], d - 0.002, d + 0.007, 0.002));
                let k = if j == 0 { q + 0.050 } else { q + half - 0.030 };
                f.bright.add(&w.knob(k, z0 + 0.075, &[[d + 0.004, 0.017], [d + 0.008, 0.016], [d + 0.006, 0.011]]));
            }
        }
    }
    f.put(b, "upper cabinet", "upper cabinets");
    b.rides("cabinet panes", panes, Finish::Pane, 14.0, "upper cabinets");
    stores(b, &[bank[0], bank[1]]);
    // light over the counter
    let strip = |x0: f32, x1: f32, h: f32| boxed(c(0.5 * (x0 + x1), 0.905, h - 0.006), [0.024, 0.006, 0.5 * (x1 - x0)], 0.004);
    b.rides("counter lamps", strip(3.30, 4.22, 1.657).with(&strip(4.46, 5.38, 1.657)).with(&strip(5.70, 6.50, 1.982)), Finish::Lit, 1.0, "upper cabinets");
    counter(b);
}

/// What lies on the shelves.
fn stores(b: &mut Bench, bank: &[(f32, f32, f32)]) {
    let (mut rolls, mut boxes, mut vials, mut caps, mut trays) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    let mut k = 0usize;
    for &(x0, x1, h) in bank {
        for h in [h, h + 0.425] {
            let mut x = x0 + 0.055;
            while x < x1 - 0.11 {
                if (x - 0.5 * (x0 + x1)).abs() < 0.045 {
                    x += 0.050;
                    continue;
                }
                k += 1;
                match (k * 7 + k / 3) % 5 {
                    0 => {
                        // rolled bandages, piled up
                        for (d, up) in [(0.0f32, 0.0f32), (0.066, 0.0), (0.033, 0.057)] {
                            rolls.add(&turned(c(x + d + 0.02, 0.860, h + 0.034 + up), Vec3::X, &[[0.0, 0.006], [0.002, 0.030], [0.004, 0.033], [0.120, 0.033], [0.123, 0.028]], 26));
                        }
                        x += 0.145;
                    }
                    1 => {
                        boxes.add(&boxed(c(x + 0.055, 0.925, h + 0.042), [0.085, 0.040, 0.058], 0.003)).add(&boxed(c(x + 0.055, 0.930, h + 0.124), [0.085, 0.040, 0.055], 0.003));
                        x += 0.145;
                    }
                    2 => {
                        for i in 0..4 {
                            let p = c(x + 0.020 + 0.058 * (i % 2) as f32, 0.870 + 0.062 * (i / 2) as f32, h + 0.002);
                            vials.add(&turned(p, Vec3::Y, &[[0.0, 0.0], [0.0, 0.022], [0.003, 0.026], [0.105, 0.026], [0.125, 0.012], [0.135, 0.012]], 24));
                            caps.add(&turned(p + Vec3::Y * 0.133, Vec3::Y, &[[0.0, 0.015], [0.020, 0.014], [0.021, 0.0]], 20));
                        }
                        x += 0.140;
                    }
                    3 => {
                        // flat packs in a bin
                        trays.add(&boxed(c(x + 0.080, 0.940, h + 0.040), [0.105, 0.040, 0.082], 0.010));
                        for i in 0..6 {
                            rolls.add(&boxed(c(x + 0.020 + 0.024 * i as f32, 0.940, h + 0.085), [0.088, 0.055, 0.0085], 0.004).turned(Quat::IDENTITY));
                        }
                        x += 0.195;
                    }
                    _ => {
                        for i in 0..3 {
                            rolls.add(&pad(Vec3::new(0.100, 0.075, 0.020), 0.0).turned(Quat::from_rotation_x(PI * 0.5)).moved(c(x + 0.080, 0.940, h + 0.022 + 0.038 * i as f32)));
                        }
                        x += 0.185;
                    }
                }
            }
        }
    }
    b.rides("bandages", rolls, Finish::Linen, 9.0, "upper cabinets");
    b.rides("cartons", boxes, Finish::Second, 5.0, "upper cabinets");
    b.rides("bottles", vials, Finish::Amber, 5.0, "upper cabinets");
    b.rides("bottle caps", caps, Finish::Black, 0.3, "upper cabinets");
    b.rides("store bins", trays, Finish::Red, 2.0, "upper cabinets");
}

/// On the counter and on the wall behind it.
fn counter(b: &mut Bench) {
    let w = Wall::side(1.0, 1.150);
    b.rides("splash wall", board(c(3.170, 1.151, TOP[0]), Vec3::Z * (3.170 - 5.510), Vec3::Y * 0.36).with(&board(c(5.510, 1.151, TOP[1]), Vec3::Z * (5.510 - 6.690), Vec3::Y * 0.475)), Finish::Enamel, 5.0, "module side left");
    // a dark board with switches, gauges and the outlets for oxygen, air and suction
    let (mut dark, mut bright, mut dial, mut red, mut lit) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    dark.add(&w.slab([4.180, 1.375], [5.060, 1.625], 0.0, 0.014, 0.006));
    bright.add(&w.border([4.172, 1.367], [5.068, 1.633], 0.012, 0.0, 0.018));
    for i in 0..8 {
        let x = 4.225 + 0.048 * i as f32;
        bright.add(&w.slab([x - 0.014, 1.560], [x + 0.014, 1.602], 0.012, 0.018, 0.002));
        dark.add(&w.slab([x - 0.009, 1.567], [x + 0.009, 1.595], 0.016, 0.025, 0.003));
        if i % 3 == 0 { red.add(&w.knob(x, 1.546, &[[0.013, 0.005], [0.018, 0.004], [0.019, 0.0]])); } else { lit.add(&w.knob(x, 1.546, &[[0.013, 0.005], [0.018, 0.004], [0.019, 0.0]])); }
    }
    for i in 0..3 {
        let x = 4.265 + 0.115 * i as f32;
        bright.add(&w.knob(x, 1.455, &[[0.012, 0.045], [0.024, 0.044], [0.027, 0.040], [0.021, 0.037]]));
        dial.add(&w.knob(x, 1.455, &[[0.021, 0.038], [0.0212, 0.0]]));
        red.add(&rod(w.p(x, 1.455, 0.023), w.p(x - 0.014 + 0.012 * i as f32, 1.480, 0.023), 0.0012));
    }
    for i in 0..3 {
        let x = 4.690 + 0.130 * i as f32;
        bright.add(&w.knob(x, 1.560, &[[0.012, 0.024], [0.030, 0.023], [0.034, 0.018], [0.060, 0.014], [0.062, 0.0]]));
        // a flow meter hangs from it: a clear tube with its ball, and a wheel to turn
        bright.add(&rod(w.p(x, 1.560, 0.050), w.p(x, 1.530, 0.050), 0.012)).add(&rod(w.p(x, 1.405, 0.050), w.p(x, 1.390, 0.050), 0.012));
        dark.add(&turned(w.p(x + 0.012, 1.540, 0.050), w.across, &[[0.0, 0.015], [0.022, 0.015], [0.024, 0.0]], 16));
        lit.add(&rod(w.p(x, 1.440 + 0.02 * i as f32, 0.050), w.p(x, 1.446 + 0.02 * i as f32, 0.050), 0.005));
    }
    b.rides("flow tubes", (0..3).fold(Mesh::default(), |g, i| { let x = 4.690 + 0.130 * i as f32; g.with(&rod(w.p(x, 1.405, 0.050), w.p(x, 1.530, 0.050), 0.011)) }), Finish::LampGlass, 0.3, "module side left");
    // the heart monitor: a rugged box with a big screen, keys, cables and a printer
    let m = c(3.560, 0.905, TOP[0] + 0.010);
    let face = Wall { at: m + Vec3::X * -0.120, across: -Vec3::Z, out: -Vec3::X };
    let mut body = boxed(m + Vec3::Y * 0.135, [0.115, 0.125, 0.180], 0.022);
    for s in [-1.0f32, 1.0] {
        body.add(&boxed(m + Vec3::new(0.0, 0.135, s * 0.180), [0.122, 0.134, 0.020], 0.018));
    }
    body.add(&handrail(m + Vec3::new(0.0, 0.255, 0.140), m + Vec3::new(0.0, 0.255, -0.140), Vec3::Y * 0.048, 0.014));
    b.rides("heart monitor", body, Finish::Black, 9.0, "counter");
    dark.add(&face.slab([-0.165, 0.030], [0.165, 0.240], -0.010, 0.004, 0.006));
    b.rides("monitor screen", face.slab([-0.150, 0.092], [0.045, 0.228], 0.002, 0.006, 0.002), Finish::Dial, 0.3, "counter");
    let trace = |z: f32, tall: f32, f: fn(f32) -> f32| pipe(&(0..=60).map(|i| { let q = i as f32 / 60.0; face.p(-0.142 + 0.178 * q, z + tall * f(q * 4.0), 0.0072) }).collect::<Vec<_>>(), 0.0011);
    b.rides("monitor traces", trace(0.190, 0.026, |q| { let q = q.fract(); (-((q - 0.40) / 0.035).powi(2)).exp() - 0.25 * (-((q - 0.48) / 0.04).powi(2)).exp() + 0.2 * (-((q - 0.72) / 0.07).powi(2)).exp() }).with(&trace(0.146, 0.018, |q| (q * PI).sin().abs())).with(&trace(0.112, 0.010, |q| (q * PI * 0.5).sin())), Finish::Screen, 0.0, "counter");
    for i in 0..8 {
        let (x, z) = (0.075 + 0.026 * (i % 4) as f32, 0.205 - 0.032 * (i / 4) as f32);
        (if i == 5 { &mut red } else { &mut bright }).add(&face.slab([x - 0.010, z - 0.010], [x + 0.010, z + 0.010], 0.003, 0.009, 0.003));
    }
    bright.add(&face.knob(0.115, 0.125, &[[0.003, 0.024], [0.018, 0.022], [0.020, 0.0]]));
    dark.add(&face.slab([-0.150, 0.040], [0.040, 0.078], 0.002, 0.007, 0.003));
    let lead = |k: usize| { let e = 0.030 * k as f32; let o = face.p(0.060 + e, 0.055, 0.0); pipe(&[o, o + Vec3::new(-0.035, -0.004, 0.0), o + Vec3::new(-0.070, -0.040, -0.02), c(3.72 + e, FACE - 0.040, 1.10 - e), c(3.86 + e, FACE - 0.045, 1.02 - 2.0 * e), c(3.98, FACE - 0.040, 1.12 - e), c(4.02, FACE - 0.030, 1.24)], 0.0032) };
    b.rides("monitor leads", (0..4).fold(Mesh::default(), |g, k| g.with(&lead(k))), Finish::Black, 0.4, "counter");
    // suction: a clear jar in a ring with its hose
    let m = c(4.560, 0.900, TOP[0] + 0.010);
    b.rides("suction jar", turned(m, Vec3::Y, &[[0.0, 0.0], [0.0, 0.052], [0.010, 0.060], [0.175, 0.066], [0.178, 0.0]], 40), Finish::LampGlass, 0.8, "counter");
    red.add(&turned(m + Vec3::Y * 0.176, Vec3::Y, &[[0.0, 0.071], [0.016, 0.069], [0.022, 0.030], [0.036, 0.012], [0.038, 0.0]], 40));
    b.rides("suction hose", coil(m + Vec3::new(0.02, 0.040, -0.12), m + Vec3::new(0.02, 0.120, -0.12), 0.062, 0.0070, 4.0).with(&pipe(&[m + Vec3::Y * 0.212, m + Vec3::new(-0.02, 0.255, -0.05), m + Vec3::new(-0.01, 0.200, -0.11), m + Vec3::new(-0.04, 0.120, -0.12)], 0.0070)), Finish::Linen, 0.5, "counter");
    // gloves in their racks, and a bin for needles
    let mut packs = [Mesh::default(), Mesh::default(), Mesh::default()];
    for (i, g) in packs.iter_mut().enumerate() {
        let x = 5.680 + 0.265 * i as f32;
        g.add(&w.slab([x, 1.600], [x + 0.245, 1.725], 0.004, 0.090, 0.004));
        bright.add(&w.border([x - 0.006, 1.594], [x + 0.251, 1.731], 0.008, 0.0, 0.094));
        dark.add(&turned(w.p(x + 0.122, 1.663, 0.0895), w.out, &[[0.0, 0.034], [0.002, 0.0]], 28));
    }
    let [one, two, three] = packs;
    b.rides("glove box 1", one, Finish::Second, 0.4, "module side left");
    b.rides("glove box 2", two, Finish::Yellow, 0.4, "module side left");
    b.rides("glove box 3", three, Finish::Linen, 0.4, "module side left");
    red.add(&boxed(c(6.520, 0.960, TOP[1] + 0.105), [0.070, 0.095, 0.080], 0.014));
    b.rides("needle bin lid", boxed(c(6.520, 0.960, TOP[1] + 0.206), [0.074, 0.012, 0.084], 0.006).with(&boxed(c(6.520, 0.8885, TOP[1] + 0.120), [0.002, 0.036, 0.048], 0.001)), Finish::Linen, 0.3, "counter");
    b.rides("towels", (0..4).fold(Mesh::default(), |g, i| g.with(&pad(Vec3::new(0.130, 0.120, 0.024), 0.0).turned(Quat::from_rotation_x(PI * 0.5)).moved(c(5.720, 0.880, TOP[1] + 0.036 + 0.044 * i as f32)))), Finish::Linen, 2.0, "counter");
    for (n, m, f, kg) in [("board", dark, Finish::Black, 4.0), ("fittings", bright, Finish::Chrome, 3.0), ("gauges", dial, Finish::Dial, 0.6), ("bins", red, Finish::Red, 1.5), ("tell-tales", lit, Finish::Screen, 0.1)] {
        b.rides(&format!("counter {n}"), m, f, kg, "counter");
    }
}

/// The right side: the bench and its cupboards, the window, and the tall locker by the tail doors.
fn right(b: &mut Bench) {
    let soft = light();
    let inside = |p: Vec3| side_glass(Vec3::new(-1.2, p.y, p.z)) + 0.010;
    let wall = board(c(3.990, -1.160, FLOOR), Vec3::Z * (3.990 - 6.720), Vec3::Y * 1.73).drop(inside);
    let hole = board(c(4.200, -1.158, 1.50), Vec3::Z * (4.200 - 5.380), Vec3::Y * 0.68);
    let hole = Mesh::grid(120, 70, |s, t| hole.points[0] + Vec3::new(0.0, 0.68 * t, -1.18 * s)).keep(inside);
    b.rides("room wall right", wall, Finish::Enamel, 26.0, "module side right");
    b.rides("window frame", bead(&rim_of(&hole, 200), 0.022, 0.016, true), Finish::Silver, 1.2, "module side right");
    let (x0, x1, y, top) = (4.030f32, 5.945f32, -0.600f32, FLOOR + 0.335);
    let mut chest = board(c(x0, y, FLOOR), Vec3::Z * (x0 - x1), Vec3::Y * (top - FLOOR));
    chest.add(&board(c(x0, y, top), Vec3::Z * (x0 - x1), -Vec3::X * 0.555)).add(&board(c(x0, y, FLOOR), -Vec3::X * 0.555, Vec3::Y * (top - FLOOR))).add(&board(c(x1, y, FLOOR), -Vec3::X * 0.555, Vec3::Y * (top - FLOOR)));
    b.sheet("bench box", chest, Finish::Enamel, 2.0, 0.0, &soft);
    let w = Wall::side(-1.0, 0.600);
    let mut f = Fittings::default();
    f.door(&w, [4.075, 0.925], [4.980, 1.135], [4.527, 1.090]);
    f.door(&w, [5.000, 0.925], [5.905, 1.135], [5.452, 1.090]);
    f.dark.add(&w.slab([x0, FLOOR + 0.002], [x1, FLOOR + 0.070], 0.0, 0.004, 0.001));
    f.trim.add(&w.slab([x0 - 0.004, FLOOR], [x0 + 0.018, top], -0.012, 0.007, 0.005));
    f.put(b, "bench", "bench box");
    let lie = Quat::from_rotation_x(PI * 0.5);
    let mut seat = Mesh::default();
    for i in 0..2 {
        seat.add(&pad(Vec3::new(0.285, 0.474, 0.042), 0.316).turned(lie).moved(c(4.512 + 0.952 * i as f32, -0.868, top + 0.046)));
    }
    b.lump("bench cushion", seat, Finish::Leather, 22.0, "bench cushion");
    let mut backs = Mesh::default();
    for i in 0..3 {
        backs.add(&pad(Vec3::new(0.310, 0.105, 0.030), 0.0).turned(Quat::from_rotation_y(PI * 0.5)).moved(c(4.360 + 0.634 * i as f32, -1.128, 1.430)));
    }
    b.rides("bench back", backs, Finish::Leather, 9.0, "module side right");
    // three belts, each with its buckle on the pad
    let (mut belts, mut buckles) = (Mesh::default(), Mesh::default());
    for x in [4.38f32, 4.98, 5.58] {
        let h = top + 0.092;
        belts.add(&strap(&[c(x - 0.14, -1.10, h + 0.02), c(x - 0.11, -0.95, h), c(x - 0.03, -0.80, h + 0.002)], 0.046, Vec3::Z)).add(&strap(&[c(x + 0.16, -1.10, h + 0.02), c(x + 0.13, -0.90, h), c(x + 0.06, -0.72, h), c(x + 0.05, -0.590, h - 0.04), c(x + 0.05, -0.578, h - 0.15)], 0.046, Vec3::Z));
        buckles.add(&boxed(c(x - 0.015, -0.785, h + 0.008), [0.030, 0.008, 0.024], 0.005)).add(&boxed(c(x + 0.05, -0.572, h - 0.17), [0.004, 0.028, 0.026], 0.003));
    }
    b.rides("bench belts", belts, Finish::Black, 1.2, "bench box");
    b.rides("bench buckles", buckles, Finish::Chrome, 0.8, "bench box");
    b.rides("bench rail", elbow(&[c(4.012, -0.622, FLOOR), c(4.012, -0.622, 1.660), c(4.012, -1.150, 1.660)], 0.0165, 0.09).with(&rod(c(4.012, -0.622, FLOOR + 0.001), c(4.012, -0.622, FLOOR + 0.008), 0.040)), Finish::Yellow, 3.0, "module floor");
    // cupboards over the bench, with doors that lift
    let mut over = boxed(c(4.985, -1.005, 2.325), [0.150, 0.185, 0.965], 0.012);
    let w = Wall::side(-1.0, 0.855);
    let mut f = Fittings::default();
    for i in 0..3 {
        let x = 4.045 + 0.632 * i as f32;
        f.door(&w, [x, 2.165], [x + 0.616, 2.485], [x + 0.308, 2.215]);
    }
    f.put(b, "bench cupboard", "module side right");
    // the back of the tall locker outside, made up as a closet
    let w = Wall::side(-1.0, TALL);
    over.add(&w.slab([5.955, FLOOR], [6.690, 2.130], -0.470, 0.0, 0.006));
    b.rides("room cupboards", over, Finish::Enamel, 26.0, "module side right");
    let mut f = Fittings::default();
    // a roller shutter in its frame
    f.dark.add(&w.slab([5.985, 1.465], [6.660, 2.100], 0.0005, 0.003, 0.001));
    f.trim.add(&w.border([5.985, 1.465], [6.660, 2.100], 0.026, 0.002, 0.018));
    for i in 0..23 {
        let z = 1.494 + 0.0252 * i as f32;
        f.door.add(&w.slab([6.012, z], [6.633, z + 0.0230], 0.002, 0.011, 0.004));
    }
    f.bright.add(&w.slab([6.180, 1.498], [6.465, 1.512], 0.010, 0.024, 0.005));
    f.trim.add(&w.slab([5.945, FLOOR], [5.967, 2.135], -0.012, 0.010, 0.006)).add(&w.slab([6.678, FLOOR], [6.700, 2.135], -0.012, 0.010, 0.006)).add(&w.slab([5.945, 2.118], [6.700, 2.140], -0.012, 0.010, 0.006));
    f.dark.add(&w.slab([5.955, FLOOR + 0.002], [6.690, FLOOR + 0.070], 0.0, 0.004, 0.001));
    // a net with soft bags below
    f.trim.add(&w.border([5.995, 0.930], [6.650, 1.440], 0.018, 0.002, 0.014));
    for i in 1..9 {
        let x = 6.013 + 0.0688 * i as f32;
        f.dark.add(&rod(w.p(x, 0.945, 0.012), w.p(x, 1.425, 0.012), 0.0022));
    }
    for i in 1..7 {
        let z = 0.945 + 0.0686 * i as f32;
        f.dark.add(&rod(w.p(6.01, z, 0.012), w.p(6.635, z, 0.012), 0.0022));
    }
    f.put(b, "closet", "module side right");
    b.rides("closet packs", (0..3).fold(Mesh::default(), |g, i| g.with(&w.slab([6.03 + 0.205 * i as f32, 0.960], [6.215 + 0.205 * i as f32, 1.230 + 0.05 * (i % 2) as f32], -0.004, 0.009, 0.006))), Finish::Second, 1.5, "module side right");
    b.rides("spare blankets", (0..4).fold(Mesh::default(), |g, i| g.with(&pad(Vec3::new(0.200, 0.290, 0.034), 0.0).turned(lie).moved(c(6.320, -0.920, 2.172 + 0.062 * i as f32)))), Finish::Linen, 6.0, "module side right");
    // the jump bag, strapped down at the end of the bench
    let m = c(5.700, -0.880, top + 0.090);
    b.rides("jump bag", blob(Vec3::new(0.190, 0.150, 0.230)).map(|p| Vec3::new(p.x.signum() * 0.190 * (p.x.abs() / 0.190).powf(0.45), p.y.signum() * 0.150 * (p.y.abs() / 0.150).powf(0.55), p.z.signum() * 0.230 * (p.z.abs() / 0.230).powf(0.45))).moved(m + Vec3::Y * 0.150).with(&boxed(m + Vec3::new(0.195, 0.115, 0.0), [0.028, 0.080, 0.150], 0.022)), Finish::Red, 11.0, "bench cushion");
    let around = |z: f32| strap(&[m + Vec3::new(0.200, 0.02, z), m + Vec3::new(0.198, 0.150, z), m + Vec3::new(0.175, 0.285, z), m + Vec3::new(0.0, 0.306, z), m + Vec3::new(-0.175, 0.285, z), m + Vec3::new(-0.198, 0.150, z), m + Vec3::new(-0.200, 0.02, z)], 0.036, Vec3::Z);
    b.rides("jump bag straps", around(0.110).with(&around(-0.110)).with(&handrail(m + Vec3::new(0.0, 0.300, 0.11), m + Vec3::new(0.0, 0.300, -0.11), Vec3::Y * 0.065, 0.010)), Finish::Black, 0.6, "bench cushion");
}

/// The wall behind the cab, the tall cupboards beside it, and the seat at the patient's head.
fn front(b: &mut Bench) {
    let w = Wall { at: c(2.566, 0.0, 0.0), across: -Vec3::X, out: -Vec3::Z };
    // the way through to the cab, trimmed
    b.rides("pass-through trim", elbow(&[w.p(0.0, 1.000, 0.004), w.p(-0.330, 1.000, 0.004), w.p(-0.330, 1.900, 0.004), w.p(0.330, 1.900, 0.004), w.p(0.330, 1.000, 0.004), w.p(-0.01, 1.000, 0.004)], 0.014, 0.06), Finish::Rubber, 1.2, "bulkhead");
    let (mut dark, mut bright, mut lit, mut dial) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    dark.add(&w.slab([-0.300, 1.985], [0.300, 2.180], 0.0, 0.018, 0.006));
    bright.add(&w.border([-0.310, 1.975], [0.310, 2.190], 0.012, 0.0, 0.022));
    for i in 0..10 {
        let x = -0.250 + 0.0555 * i as f32;
        bright.add(&w.slab([x - 0.012, 2.095], [x + 0.012, 2.150], 0.016, 0.021, 0.002)).add(&w.knob(x, 2.120, &[[0.018, 0.006], [0.036, 0.004], [0.038, 0.0]]));
        if i % 2 == 0 { lit.add(&w.knob(x, 2.075, &[[0.017, 0.0055], [0.022, 0.004], [0.023, 0.0]])); }
    }
    lit.add(&w.slab([-0.110, 2.005], [0.110, 2.055], 0.017, 0.020, 0.002));
    // a clock
    bright.add(&w.knob(0.505, 2.270, &[[0.0, 0.112], [0.026, 0.110], [0.032, 0.102], [0.022, 0.096]]));
    b.rides("clock face", w.knob(0.505, 2.270, &[[0.018, 0.098], [0.0185, 0.0]]), Finish::Linen, 0.4, "bulkhead");
    for i in 0..12 {
        let (s, k) = (i as f32 / 12.0 * TAU).sin_cos();
        dark.add(&rod(w.p(0.505 + 0.076 * s, 2.270 + 0.076 * k, 0.0195), w.p(0.505 + 0.089 * s, 2.270 + 0.089 * k, 0.0195), 0.0026));
    }
    dark.add(&rod(w.p(0.505, 2.270, 0.021), w.p(0.548, 2.302, 0.021), 0.0032)).add(&rod(w.p(0.505, 2.270, 0.022), w.p(0.492, 2.344, 0.022), 0.0024));
    // a telephone to the driver
    dark.add(&w.slab([-0.590, 1.530], [-0.430, 1.760], 0.0, 0.045, 0.012)).add(&elbow(&[w.p(-0.510, 1.560, 0.045), w.p(-0.510, 1.560, 0.080), w.p(-0.510, 1.735, 0.080), w.p(-0.510, 1.735, 0.045)], 0.020, 0.028));
    dark.add(&coil(w.p(-0.480, 1.535, 0.030), w.p(-0.440, 1.360, 0.035), 0.010, 0.0024, 14.0));
    dial.add(&w.slab([-0.455, 1.640], [-0.438, 1.740], 0.044, 0.047, 0.001));
    for (n, m, f, kg) in [("switch panel", dark, Finish::Black, 5.0), ("switches", bright, Finish::Chrome, 2.0), ("tell-tales", lit, Finish::Screen, 0.2), ("phone card", dial, Finish::Linen, 0.1)] {
        b.rides(&format!("bulkhead {n}"), m, f, kg, "bulkhead");
    }
    b.rides("smoking sign", w.slab([0.395, 1.955], [0.625, 2.095], 0.001, 0.005, 0.002), Finish::Linen, 0.1, "bulkhead");
    let at = w.p(0.510, 0.0, 0.0065);
    b.rides("smoking sign words", letters("NO", 0.036, 0.007, |x, z| (at + w.across * x + Vec3::Y * (2.042 + z), w.out)).with(&letters("SMOKING", 0.030, 0.0055, |x, z| (at + w.across * x + Vec3::Y * (1.985 + z), w.out))), Finish::Red, 0.0, "bulkhead");
    // backs of the tall lockers outside
    for (s, end, high) in [(1.0f32, 3.165f32, 2.140f32), (-1.0, 3.035, 2.140)] {
        let w = Wall::side(s, TALL);
        let n = if s > 0.0 { "left closet" } else { "right closet" };
        b.rides(n, w.slab([2.575, FLOOR], [end, high], -0.470, 0.0, 0.006), Finish::Enamel, 9.0, "bulkhead");
        let mut f = Fittings::default();
        f.door(&w, [2.615, 1.480], [end - 0.045, high - 0.045], [end - 0.105, 1.560]);
        f.door(&w, [2.615, 0.930], [end - 0.045, 1.460], [end - 0.105, 1.380]);
        f.trim.add(&w.slab([end - 0.012, FLOOR], [end + 0.010, high], -0.012, 0.010, 0.006)).add(&w.slab([2.575, high - 0.012], [end + 0.010, high + 0.010], -0.012, 0.010, 0.006));
        f.dark.add(&w.slab([2.575, FLOOR + 0.002], [end, FLOOR + 0.070], 0.0, 0.004, 0.001));
        f.put(b, n, "bulkhead");
    }
    // a fire extinguisher by the side door
    let m = c(3.085, -0.780, FLOOR + 0.130);
    b.rides("fire extinguisher", turned(m, Vec3::Y, &[[0.0, 0.0], [0.0, 0.050], [0.012, 0.058], [0.330, 0.058], [0.375, 0.036], [0.390, 0.020]], 40), Finish::Red, 5.0, "bulkhead");
    b.rides("extinguisher head", turned(m + Vec3::Y * 0.388, Vec3::Y, &[[0.0, 0.021], [0.030, 0.021], [0.036, 0.012], [0.040, 0.0]], 24).with(&boxed(m + Vec3::new(0.030, 0.436, 0.0), [0.062, 0.007, 0.011], 0.004)).with(&boxed(m + Vec3::new(0.030, 0.412, 0.0), [0.050, 0.006, 0.010], 0.004)).with(&pipe(&[m + Vec3::new(0.0, 0.400, -0.02), m + Vec3::new(0.0, 0.390, -0.075), m + Vec3::new(0.0, 0.230, -0.074), m + Vec3::new(0.0, 0.090, -0.070)], 0.009)).with(&turned(m + Vec3::Y * 0.215, Vec3::Y, &[[0.0, 0.060], [0.026, 0.060]], 32)), Finish::Black, 0.6, "bulkhead");
    captain(b);
}

/// A deep chair on a pedestal, looking back at the patient.
fn captain(b: &mut Bench) {
    let foot = c(2.930, 0.080, FLOOR);
    let at = |x: f32, y: f32, z: f32| foot + Vec3::new(x, y, -z);
    let lie = Quat::from_rotation_x(PI * 0.5);
    let lean = |m: Mesh| m.turned(Quat::from_rotation_x(0.17));
    let mut soft = pad(Vec3::new(0.205, 0.225, 0.052), 0.150).turned(lie).moved(at(0.0, 0.445, 0.020));
    for s in [-1.0f32, 1.0] {
        soft.add(&pad(Vec3::new(0.040, 0.230, 0.064), 0.0).turned(lie).moved(at(s * 0.225, 0.452, 0.020)));
        soft.add(&lean(pad(Vec3::new(0.042, 0.280, 0.062), 0.0)).moved(at(s * 0.215, 0.790, -0.245)));
        soft.add(&pad(Vec3::new(0.033, 0.150, 0.024), 0.0).turned(lie).moved(at(s * 0.295, 0.665, -0.050)));
    }
    soft.add(&lean(pad(Vec3::new(0.195, 0.310, 0.050), 0.155)).moved(at(0.0, 0.785, -0.250)));
    soft.add(&lean(pad(Vec3::new(0.135, 0.105, 0.048), 0.0)).moved(at(0.0, 1.185, -0.318)));
    b.lump("attendant seat", soft, Finish::Leather, 16.0, "attendant seat");
    let mut under = boxed(at(0.0, 0.372, 0.010), [0.215, 0.022, 0.215], 0.014);
    under.add(&turned(foot, Vec3::Y, &[[0.0, 0.175], [0.014, 0.172], [0.022, 0.150], [0.060, 0.075], [0.300, 0.070], [0.345, 0.130], [0.352, 0.0]], 48));
    for s in [-1.0f32, 1.0] {
        under.add(&elbow(&[at(s * 0.215, 0.380, -0.05), at(s * 0.295, 0.380, -0.05), at(s * 0.295, 0.650, -0.05)], 0.013, 0.05));
        under.add(&rod(at(s * 0.055, 1.050, -0.300), at(s * 0.055, 1.150, -0.318), 0.007));
    }
    b.lump("attendant seat frame", under, Finish::Black, 20.0, "attendant seat");
    let over = strap(&[at(0.195, 1.080, -0.235), at(0.150, 0.980, -0.190), at(0.020, 0.700, -0.165), at(-0.120, 0.520, -0.120), at(-0.225, 0.500, -0.150)], 0.046, Vec3::Y);
    b.inner("attendant belt", over, Finish::Red, 0.6, "attendant seat");
}

pub(crate) fn room(b: &mut Bench) {
    b.stage = 4;
    let way = |q: Vec3, left: f32, pad: f32| if left < -0.700 { square(q.x, q.y, [3.130 + pad, 0.760 + pad], [3.980 - pad, 1.30], 0.02) } else { 1.0 };
    let tub = |q: Vec3| { let t = (q.x - REAR).abs() - 0.500; if q.y > 0.60 && t < 0.0 { t.max(0.60 - q.y) } else { 1.0 } };
    b.rides("room floor", Mesh::grid(140, 60, |s, t| c(2.590 + 4.200 * s, 1.170 * (2.0 * t - 1.0), FLOOR)).drop(|p| tub(r(p)).min(way(r(p), p.x, 0.0))), Finish::Carpet, 95.0, "module floor");
    // bright strips: at the tail sill, under the stretcher's wheels, round the step
    let mut strips = tread_plate(0.120, 1.360, |a, w| c(6.655 + a, w - 0.680, FLOOR + 0.002));
    for y in [-0.125f32, 0.285] {
        strips.add(&boxed(c(5.000, y, FLOOR + 0.0015), [0.038, 0.0018, 1.640], 0.001));
    }
    strips.add(&boxed(c(3.555, -0.752, FLOOR + 0.004), [0.012, 0.005, 0.425], 0.003));
    b.rides("floor strips", strips, Finish::Brushed, 6.0, "module floor");
    ceiling(b);
    left(b);
    right(b);
    front(b);
}

/// The wheeled stretcher: `out` = 0 folded down on the floor, 1 out behind with its legs down.
pub(crate) fn stretcher(b: &mut Bench, out: f32) {
    b.stage = 8;
    let (x0, ground) = (3.560 + 4.000 * out, FLOOR + 0.004 - FLOOR * out);
    let top = ground + 0.330 + 0.520 * out;
    let y0 = 0.080;
    let p = |x: f32, y: f32, z: f32| c(x0 + x, y0 + y, z);
    let bar = |k: &[Vec3], w: f32, h: f32| beam(k, w, h);
    // the bed frame: two box rails, bent bars across, loops to lift by at both ends
    let mut frame = Mesh::default();
    for s in [-1.0f32, 1.0] {
        frame.add(&bar(&[p(0.060, s * 0.232, top), p(0.95, s * 0.232, top), p(1.840, s * 0.232, top)], 0.013, 0.021));
    }
    for x in [0.10f32, 0.52, 0.94, 1.38, 1.80] {
        frame.add(&bar(&[p(x, -0.232, top - 0.004), p(x, 0.0, top - 0.004), p(x, 0.232, top - 0.004)], 0.013, 0.013));
    }
    frame.add(&elbow(&[p(1.78, 0.215, top), p(1.960, 0.215, top), p(1.960, -0.215, top), p(1.78, -0.215, top)], 0.0165, 0.07));
    frame.add(&elbow(&[p(0.12, 0.215, top), p(-0.040, 0.215, top), p(-0.040, -0.215, top), p(0.12, -0.215, top)], 0.0165, 0.07));
    // the carriage: box rails with bars across
    let low = ground + 0.130;
    for s in [-1.0f32, 1.0] {
        frame.add(&bar(&[p(0.140, s * 0.205, low), p(0.95, s * 0.205, low), p(1.800, s * 0.205, low)], 0.013, 0.019));
    }
    // crossed legs, flat when the bed is down
    let reach = 0.62 - 0.14 * out;
    let hub = 0.5 * (low + top - 0.02);
    let mut dark = Mesh::default();
    let mut bright = Mesh::default();
    for s in [-1.0f32, 1.0] {
        frame.add(&bar(&[p(0.95 - reach, s * 0.250, low + 0.012), p(0.95, s * 0.250, hub), p(0.95 + reach, s * 0.250, top - 0.026)], 0.0095, 0.0200));
        dark.add(&bar(&[p(0.95 + reach, s * 0.226, low + 0.012), p(0.95, s * 0.226, hub), p(0.95 - reach, s * 0.226, top - 0.026)], 0.0095, 0.0180));
        bright.add(&turned(p(0.95, s * 0.210, hub), Vec3::X * s, &[[0.0, 0.0], [0.0, 0.030], [0.056, 0.030], [0.060, 0.022], [0.066, 0.014], [0.067, 0.0]], 32));
        for (x, z) in [(0.95 - reach, low + 0.012), (0.95 + reach, low + 0.012), (0.95 - reach, top - 0.026), (0.95 + reach, top - 0.026)] {
            bright.add(&turned(p(x, s * 0.205, z), Vec3::X * s, &[[0.0, 0.0], [0.0, 0.017], [0.060, 0.017], [0.063, 0.010], [0.063, 0.0]], 24));
        }
    }
    for x in [0.95 - reach, 0.95 + reach] {
        dark.add(&rod(p(x, -0.24, low + 0.012), p(x, 0.24, low + 0.012), 0.0125)).add(&rod(p(x, -0.24, top - 0.026), p(x, 0.24, top - 0.026), 0.0125));
    }
    // the ram that lifts it
    bright.add(&rod(p(0.95 - 0.35 * reach, 0.0, low + 0.03), p(0.95 + 0.45 * reach, 0.0, 0.35 * low + 0.65 * top - 0.03), 0.014));
    dark.add(&rod(p(0.95 - 0.95 * reach, 0.0, low + 0.015), p(0.95 - 0.05 * reach, 0.0, 0.60 * low + 0.40 * top - 0.02), 0.024));
    b.lump("stretcher frame", frame, Finish::Yellow, 24.0, "stretcher");
    // the deck the pad lies on, grips on the loops
    let lift = 0.50f32;
    let hinge = 0.740;
    let deck = Quat::from_rotation_x(-lift);
    let back = |along: f32, y: f32, up: f32| p(hinge, y, top + 0.012) + deck * Vec3::new(0.0, up, along);
    dark.add(&boxed(p(1.265, 0.0, top + 0.016), [0.215, 0.006, 0.525], 0.004));
    dark.add(&boxed(Vec3::ZERO, [0.215, 0.006, 0.355], 0.004).turned(deck).moved(back(0.360, 0.0, 0.004)));
    for (x, z) in [(1.965f32, 0.110f32), (-0.045, 0.110)] {
        for s in [-1.0f32, 1.0] {
            dark.add(&rod(p(x - 0.0025, s * (z - 0.055), top), p(x - 0.0025, s * (z + 0.055), top), 0.0205));
        }
    }
    b.lump("stretcher legs", dark, Finish::Black, 11.0, "stretcher");
    b.inner("stretcher pins", bright, Finish::Chrome, 3.0, "stretcher");
    let mut red = boxed(p(1.985, 0.0, top - 0.010), [0.045, 0.012, 0.016], 0.006);
    // wheels in swivelling forks, brakes on two of them
    let (mut wheels, mut forks) = (Mesh::default(), Mesh::default());
    for x in [0.14f32, 1.80] {
        for s in [-1.0f32, 1.0] {
            let m = p(x + 0.025, s * 0.205, ground + 0.072);
            wheels.add(&turned(m - Vec3::X * 0.018, Vec3::X, &[[0.0, 0.050], [0.0, 0.062], [0.005, 0.070], [0.012, 0.072], [0.024, 0.072], [0.031, 0.070], [0.036, 0.062], [0.036, 0.050]], 52));
            forks.add(&turned(m - Vec3::X * 0.016, Vec3::X, &[[0.0, 0.0], [0.0, 0.014], [0.006, 0.020], [0.004, 0.044], [0.002, 0.051], [0.030, 0.051], [0.028, 0.044], [0.026, 0.020], [0.032, 0.014], [0.032, 0.0]], 36));
            for t in [-0.026f32, 0.026] {
                forks.add(&beam(&[m + Vec3::new(t, 0.0, 0.0), m + Vec3::new(t, 0.040, 0.010), m + Vec3::new(t * 0.8, 0.074, 0.025)], 0.003, 0.015));
            }
            forks.add(&boxed(m + Vec3::new(0.0, 0.077, 0.022), [0.028, 0.005, 0.026], 0.004)).add(&rod(m + Vec3::new(0.0, 0.077, 0.025), m + Vec3::new(0.0, 0.112, 0.025), 0.016));
            if x > 1.0 {
                red.add(&boxed(m + Vec3::new(0.0, 0.058, -0.068), [0.026, 0.006, 0.026], 0.005));
            }
        }
    }
    b.inner("stretcher tyres", wheels, Finish::Rubber, 4.0, "stretcher");
    b.inner("stretcher forks", forks, Finish::Steel, 5.0, "stretcher");
    b.inner("stretcher levers", red, Finish::Red, 0.6, "stretcher");
    // the pad in three lengths, the back one raised
    let lie = Quat::from_rotation_x(-PI * 0.5);
    let thick = 0.040;
    let mut mattress = pad(Vec3::new(0.252, 0.350, thick), 0.0).turned(deck * lie).moved(back(0.352, 0.0, 0.052));
    mattress.add(&pad(Vec3::new(0.252, 0.262, thick), 0.0).turned(lie).moved(p(1.005, 0.0, top + 0.064))).add(&pad(Vec3::new(0.252, 0.292, thick), 0.0).turned(lie).moved(p(1.560, 0.0, top + 0.064)));
    b.inner("mattress", mattress, Finish::Leather, 7.0, "stretcher");
    // sheet over it, creased and tucked in; a folded blanket at the foot; a pillow
    let crease = |x: f32, y: f32| 0.0035 * ((x * 23.0 + y * 9.0).sin() + 0.7 * (x * 11.0 - y * 31.0 + 1.3).sin() + 0.5 * (x * 47.0 + (y * 17.0).sin() * 2.0).sin());
    let sheet = Mesh::grid(150, 80, |s, t| {
        let v = 2.0 * t - 1.0;
        // across the top, then down over the edge
        let y = 0.262 * (v.abs() * 1.32).min(1.0).powf(0.96) * v.signum();
        let down = ((v.abs() * 1.32 - 1.0).max(0.0) * 0.262).max(0.0);
        let x = -0.560 + 1.560 * s;
        let bulge = 0.012 * (1.0 - (y / 0.27).powi(4));
        let up = 0.108 + bulge - down - 0.010 * (v.abs() * 1.32).clamp(0.8, 1.0).powi(20) + crease(x, y) * (1.0 - 2.0 * down);
        if x < 0.0 { back(-x, y, up - 0.004) } else { p(hinge + x, y, top + 0.012 + up) }
    });
    b.inner("stretcher sheet", sheet.thick(0.003), Finish::Linen, 1.0, "stretcher");
    let mut fold = Mesh::default();
    for i in 0..3 {
        fold.add(&pad(Vec3::new(0.232 - 0.004 * i as f32, 0.155, 0.019), 0.0).turned(lie).moved(p(1.640, 0.004 * i as f32, top + 0.146 + 0.034 * i as f32)));
    }
    b.inner("folded blanket", fold, Finish::Second, 1.6, "stretcher");
    b.inner("pillow", pad(Vec3::new(0.205, 0.140, 0.058), 0.0).map(|q| q * (1.0 + 0.10 * (q.x * 26.0).sin() * (q.y * 21.0).cos() * 0.4)).turned(deck * lie).moved(back(0.520, 0.0, 0.165)), Finish::Linen, 0.8, "stretcher");
    // belts with bright buckles
    let (mut belts, mut buckles) = (Mesh::default(), Mesh::default());
    for x in [0.980f32, 1.400] {
        let h = top + 0.140;
        belts.add(&strap(&[p(x, 0.262, top - 0.01), p(x, 0.272, top + 0.070), p(x, 0.240, h - 0.010), p(x, 0.120, h), p(x, 0.0, h + 0.003), p(x, -0.120, h), p(x, -0.240, h - 0.010), p(x, -0.272, top + 0.070), p(x, -0.262, top - 0.01)], 0.048, Vec3::Z));
        buckles.add(&boxed(p(x, 0.03, h + 0.006), [0.034, 0.007, 0.028], 0.005)).add(&boxed(p(x, -0.035, h + 0.004), [0.016, 0.004, 0.026], 0.003));
    }
    for s in [-1.0f32, 1.0] {
        belts.add(&strap(&[back(0.66, s * 0.090, 0.060), back(0.54, s * 0.100, 0.236), back(0.32, s * 0.095, 0.136), back(0.12, s * 0.060, 0.130)], 0.042, Vec3::X));
        buckles.add(&boxed(Vec3::ZERO, [0.026, 0.006, 0.020], 0.004).turned(deck).moved(back(0.110, s * 0.058, 0.134)));
    }
    b.inner("stretcher belts", belts, Finish::Black, 0.8, "stretcher");
    b.inner("stretcher buckles", buckles, Finish::Chrome, 0.4, "stretcher");
    // side guards that fold down, a pole for the drip lying along the left rail
    let mut guard = Mesh::default();
    for s in [-1.0f32, 1.0] {
        let y = s * 0.292;
        guard.add(&elbow(&[p(1.140, y, top + 0.185), p(0.830, y, top + 0.185), p(0.790, y, top - 0.005), p(1.490, y, top - 0.005), p(1.450, y, top + 0.185), p(1.130, y, top + 0.185)], 0.0115, 0.045));
        for i in 1..5 {
            guard.add(&rod(p(0.800 + 0.136 * i as f32, y, top), p(0.812 + 0.131 * i as f32, y, top + 0.180), 0.0075));
        }
        for x in [0.86f32, 1.42] {
            guard.add(&boxed(p(x, s * 0.262, top - 0.004), [0.030, 0.014, 0.016], 0.005));
        }
    }
    b.inner("stretcher guards", guard, Finish::Black, 3.0, "stretcher");
    b.inner("drip pole", rod(p(0.150, 0.272, top - 0.030), p(1.050, 0.272, top - 0.030), 0.0085).with(&rod(p(0.120, 0.272, top - 0.030), p(0.620, 0.272, top - 0.030), 0.0115)).with(&elbow(&[p(1.050, 0.272, top - 0.030), p(1.085, 0.272, top - 0.030), p(1.085, 0.305, top - 0.030)], 0.005, 0.015)), Finish::Steel, 1.2, "stretcher");
    // the catch on the floor that holds it: two horns ahead, a rail with its hook beside
    let mut horns = boxed(c(3.440, 0.080, FLOOR + 0.008), [0.075, 0.008, 0.050], 0.004);
    for s in [-1.0f32, 1.0] {
        horns.add(&pipe(&[c(3.440, 0.080 + s * 0.030, FLOOR + 0.012), c(3.445, 0.080 + s * 0.070, FLOOR + 0.050), c(3.470, 0.080 + s * 0.190, FLOOR + 0.110), c(3.560, 0.080 + s * 0.250, FLOOR + 0.125)], 0.0125));
    }
    horns.add(&boxed(c(5.05, 0.400, FLOOR + 0.014), [0.020, 0.012, 0.520], 0.004)).add(&boxed(c(4.700, 0.385, FLOOR + 0.055), [0.018, 0.045, 0.060], 0.008)).add(&rod(c(4.700, 0.345, FLOOR + 0.075), c(4.700, 0.395, FLOOR + 0.075), 0.010));
    b.rides("stretcher catch", horns, Finish::Chrome, 9.0, "module floor");
}
