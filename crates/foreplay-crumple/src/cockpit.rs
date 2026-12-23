// SPDX-License-Identifier: MPL-2.0
//! What a driver of something heavy has round them: clocks with figures and needles, rows of
//! switches, outlets, two-way radios on coiled leads, sprung chairs with belts, lined doors.

use crate::heavy::{elbow, handrail, lens, pipe};
use crate::kit::{Bench, Finish, blob, boxed, rod, turned};
use crate::shape::Mesh;
use crate::ward::{pad, strap};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// A flat board one looks at: `across` to the right, `up`, and `out` toward the eye.
#[derive(Clone, Copy)]
pub(crate) struct Face {
    pub at: Vec3,
    pub across: Vec3,
    pub up: Vec3,
    pub out: Vec3,
}

impl Face {
    /// In front of someone looking ahead, its top leaning away by `lean` radians.
    pub fn ahead(at: Vec3, lean: f32) -> Self {
        let (n, k) = lean.sin_cos();
        Self { at, across: -Vec3::X, up: Vec3::new(0.0, k, n), out: Vec3::new(0.0, n, -k) }
    }
    /// The inside of a wall or door on the left.
    pub fn left(at: Vec3) -> Self {
        Self { at, across: Vec3::Z, up: Vec3::Y, out: -Vec3::X }
    }
    pub fn p(&self, x: f32, y: f32, d: f32) -> Vec3 {
        self.at + self.across * x + self.up * y + self.out * d
    }
    pub fn slab(&self, lo: [f32; 2], hi: [f32; 2], from: f32, to: f32, round: f32) -> Mesh {
        let half = [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (to - from) * 0.5];
        let q = Quat::from_mat3(&Mat3::from_cols(self.across, self.up, self.out));
        boxed(Vec3::ZERO, half, round.min(half[0]).min(half[1] * 0.98).min(half[2] * 0.98)).turned(q).moved(self.p((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (from + to) * 0.5))
    }
    pub fn knob(&self, x: f32, y: f32, profile: &[[f32; 2]]) -> Mesh {
        turned(self.p(x, y, 0.0), self.out, profile, 32)
    }
    /// Four bars round a rectangle.
    pub fn border(&self, lo: [f32; 2], hi: [f32; 2], wide: f32, from: f32, to: f32) -> Mesh {
        self.slab(lo, [hi[0], lo[1] + wide], from, to, 0.003).with(&self.slab([lo[0], hi[1] - wide], hi, from, to, 0.003)).with(&self.slab([lo[0], lo[1] + wide], [lo[0] + wide, hi[1] - wide], from, to, 0.003)).with(&self.slab([hi[0] - wide, lo[1] + wide], [hi[0], hi[1] - wide], from, to, 0.003))
    }
}

/// Small things on a board, gathered by what they are made of.
#[derive(Default)]
pub(crate) struct Gear {
    pub black: Mesh,
    pub bright: Mesh,
    pub dial: Mesh,
    pub mark: Mesh,
    pub red: Mesh,
    pub amber: Mesh,
    pub glow: Mesh,
}

impl Gear {
    /// A round clock of radius `r`: rim, black face, a scale with long and short marks, a needle
    /// that has come `value` of the way, 0 to 1.
    pub fn clock(&mut self, f: &Face, x: f32, y: f32, r: f32, value: f32) {
        self.bright.add(&f.knob(x, y, &[[-0.002, r * 1.13], [0.10 * r + 0.004, r * 1.12], [0.14 * r + 0.005, r * 1.04], [0.10 * r + 0.004, r * 0.97], [0.002, r * 0.95]]));
        self.dial.add(&f.knob(x, y, &[[0.0022, r * 0.97], [0.0022, 0.0]]));
        let way = |v: f32| { let (n, k) = ((-1.25 + 2.5 * v) * PI * 0.6).sin_cos(); (f.across * n + f.up * k, f.across * k - f.up * n) };
        let long = if r > 0.036 { 40 } else { 12 };
        let every = if r > 0.036 { 5 } else { 3 };
        for i in 0..=long {
            let (d, s) = way(i as f32 / long as f32);
            let big = i % every == 0;
            let (a, w) = if big { (0.74, 0.019) } else { (0.83, 0.009) };
            let (o, e, s) = (f.p(x, y, 0.0028) + d * r * a, f.p(x, y, 0.0028) + d * r * 0.92, s * r * w);
            self.mark.add(&Mesh::grid(1, 1, |u, t| o.lerp(e, u) + s * (2.0 * t - 1.0)));
            if big && r > 0.036 {
                // a dash where the figure stands
                let q = f.p(x, y, 0.0028) + d * r * 0.60;
                for t in [-0.055f32, 0.055] {
                    self.mark.add(&Mesh::grid(1, 1, |u, v| q + f.across * r * (t + 0.034 * (2.0 * v - 1.0)) + f.up * r * 0.062 * (2.0 * u - 1.0)));
                }
            }
        }
        let (d, s) = way(value);
        let o = f.p(x, y, 0.0060);
        self.red.add(&Mesh::grid(6, 1, |u, t| o + d * r * (1.02 * u - 0.18) + s * r * (0.042 - 0.030 * u) * (2.0 * t - 1.0)));
        self.black.add(&f.knob(x, y, &[[0.003, r * 0.13], [0.0085, r * 0.12], [0.0095, 0.0]]));
    }
    /// A lever switch with its round nut.
    pub fn toggle(&mut self, f: &Face, x: f32, y: f32, on: bool) {
        self.bright.add(&f.knob(x, y, &[[0.0, 0.0095], [0.004, 0.0090], [0.006, 0.0060], [0.007, 0.0]]));
        let e = f.p(x, y, 0.0225) + f.up * if on { 0.009 } else { -0.009 };
        self.bright.add(&rod(f.p(x, y, 0.004), e, 0.0026)).add(&blob(Vec3::splat(0.0044)).moved(e));
    }
    /// A square rocker, pressed one way or the other.
    pub fn rocker(&mut self, f: &Face, x: f32, y: f32, on: bool) {
        self.black.add(&f.slab([x - 0.0125, y - 0.020], [x + 0.0125, y + 0.020], 0.0, 0.006, 0.003));
        let s = if on { 1.0 } else { -1.0 };
        self.black.add(&f.slab([x - 0.0095, y - 0.0165 + 0.008 * s], [x + 0.0095, y + 0.0165 * s.max(-0.5)], 0.004, 0.011, 0.003));
        self.mark.add(&Mesh::grid(1, 1, |u, t| f.p(x + 0.005 * (2.0 * t - 1.0), y + 0.011 + 0.0011 * (2.0 * u - 1.0), 0.0113)));
    }
    /// A small round tell-tale; `kind` 0 = out, 1 = green, 2 = red, 3 = amber.
    pub fn tale(&mut self, f: &Face, x: f32, y: f32, kind: usize) {
        self.bright.add(&f.knob(x, y, &[[0.0, 0.0078], [0.003, 0.0076], [0.004, 0.0062]]));
        let m = f.knob(x, y, &[[0.002, 0.0062], [0.006, 0.0048], [0.0075, 0.0]]);
        match kind { 1 => &mut self.glow, 2 => &mut self.red, 3 => &mut self.amber, _ => &mut self.black }.add(&m);
    }
    /// A knob one turns, with a line on it.
    pub fn dialknob(&mut self, f: &Face, x: f32, y: f32, r: f32) {
        self.black.add(&f.knob(x, y, &[[0.0, r * 1.25], [0.002, r * 1.22], [0.004, r * 1.02], [0.016, r * 0.92], [0.018, r * 0.80], [0.018, 0.0]]));
        self.mark.add(&f.slab([x - 0.0008, y + r * 0.2], [x + 0.0008, y + r * 0.85], 0.017, 0.0187, 0.0005));
    }
    /// An outlet for air: a frame, five slats, a tab to turn them.
    pub fn vent(&mut self, f: &Face, lo: [f32; 2], hi: [f32; 2]) {
        self.black.add(&f.border(lo, hi, 0.007, -0.002, 0.008));
        let n = (((hi[1] - lo[1]) / 0.014) as usize).max(2);
        for i in 0..n {
            let y = lo[1] + 0.008 + (hi[1] - lo[1] - 0.016) * (i as f32 + 0.5) / n as f32;
            let g = Face { up: (f.up + f.out * 0.7).normalize(), out: (f.out - f.up * 0.7).normalize(), at: f.p(0.0, y, 0.001), ..*f };
            self.black.add(&g.slab([lo[0] + 0.006, -0.0055], [hi[0] - 0.006, 0.0055], -0.0007, 0.0007, 0.0005));
        }
        let x = 0.5 * (lo[0] + hi[0]);
        self.black.add(&f.slab([x - 0.005, 0.5 * (lo[1] + hi[1]) - 0.008], [x + 0.005, 0.5 * (lo[1] + hi[1]) + 0.008], 0.004, 0.013, 0.003));
    }
    /// A wireless set `wide` across and `tall` high: window, two knobs, a row of keys.
    pub fn radio(&mut self, f: &Face, x: f32, y: f32, wide: f32, tall: f32) {
        let (a, z) = (x - wide * 0.5, x + wide * 0.5);
        self.black.add(&f.slab([a, y - tall * 0.5], [z, y + tall * 0.5], -0.03, 0.007, 0.004));
        self.bright.add(&f.border([a, y - tall * 0.5], [z, y + tall * 0.5], 0.0022, 0.004, 0.0085));
        let (l, h) = (a + tall * 0.95, z - tall * 0.95);
        self.dial.add(&f.slab([l, y - 0.002], [h, y + tall * 0.38], 0.005, 0.0078, 0.001));
        for i in 0..4 {
            let q = l + (h - l) * (0.30 + 0.13 * i as f32);
            self.glow.add(&f.slab([q, y + tall * 0.08], [q + (h - l) * 0.075, y + tall * 0.29], 0.0075, 0.0082, 0.0002));
        }
        let n = 6;
        for i in 0..n {
            let (u, v) = (l + (h - l) * (i as f32 + 0.12) / n as f32, l + (h - l) * (i as f32 + 0.88) / n as f32);
            self.black.add(&f.slab([u, y - tall * 0.36], [v, y - tall * 0.10], 0.005, 0.0115, 0.0015));
            self.mark.add(&f.slab([u * 0.6 + v * 0.4, y - tall * 0.25], [u * 0.4 + v * 0.6, y - tall * 0.22], 0.0110, 0.0118, 0.0002));
        }
        self.dialknob(f, a + tall * 0.47, y, tall * 0.21);
        self.dialknob(f, z - tall * 0.47, y, tall * 0.21);
    }
    /// A hand microphone on its clip, the lead coiling down to `to`.
    pub fn microphone(&mut self, f: &Face, x: f32, y: f32, to: Vec3) {
        self.bright.add(&f.slab([x - 0.010, y - 0.012], [x + 0.010, y + 0.020], 0.0, 0.010, 0.003));
        self.black.add(&f.slab([x - 0.026, y - 0.040], [x + 0.026, y + 0.034], 0.010, 0.042, 0.012)).add(&f.slab([x + 0.024, y - 0.016], [x + 0.033, y + 0.018], 0.016, 0.036, 0.004));
        for i in 0..6 {
            self.bright.add(&f.slab([x - 0.016, y - 0.002 + 0.0052 * i as f32], [x + 0.016, y + 0.0002 + 0.0052 * i as f32], 0.0405, 0.0425, 0.0004));
        }
        self.black.add(&curly(f.p(x, y - 0.038, 0.026), to, 0.10));
    }
    pub fn put(self, b: &mut Bench, name: &str, on: &str) {
        for (n, m, f, kg) in [("fittings", self.black, Finish::Black, 1.6), ("bright bits", self.bright, Finish::Chrome, 1.2), ("clock faces", self.dial, Finish::Dial, 0.6), ("marks", self.mark, Finish::Linen, 0.02), ("needles", self.red, Finish::Red, 0.05), ("amber lamps", self.amber, Finish::Amber, 0.02), ("small lamps", self.glow, Finish::Screen, 0.02)] {
            if !m.tris.is_empty() {
                b.rides(&format!("{name} {n}"), m, f, kg, on);
            }
        }
    }
}

/// A curled lead hanging between two points, `sag` metres low.
pub(crate) fn curly(a: Vec3, z: Vec3, sag: f32) -> Mesh {
    let mid = |t: f32| a.lerp(z, t) - Vec3::Y * sag * 4.0 * t * (1.0 - t);
    let turns = ((a.distance(z) + 2.0 * sag) / 0.0085).max(8.0);
    let n = (turns * 11.0) as usize;
    let l: Vec<Vec3> = (0..=n).map(|i| {
        let t = i as f32 / n as f32;
        let d = (mid((t + 0.004).min(1.0)) - mid((t - 0.004).max(0.0))).normalize();
        let u = d.cross(Vec3::new(0.31, 0.12, 0.94)).normalize();
        let (s, k) = (t * turns * TAU).sin_cos();
        mid(t) + (u * k + d.cross(u) * s) * 0.0072 * (t * 14.0).min((1.0 - t) * 14.0).min(1.0)
    }).collect();
    Mesh::tube(&l, 0.0021, 6)
}

/// A sprung chair on `foot`, facing ahead: cushion, tall back, bolsters, head rest; and what holds
/// it: pan, bellows, slides. `sit` is the height of the seat, `arms` whether it has any.
pub(crate) fn chair(foot: Vec3, sit: f32, tall: f32, wide: f32, arms: bool) -> (Mesh, Mesh, Mesh) {
    let lie = Quat::from_rotation_x(-PI * 0.5);
    let (at, tilt) = (|x: f32, y: f32, z: f32| foot + Vec3::new(x, y, z), Quat::from_rotation_x(-0.17));
    let lean = |m: Mesh, y: f32| m.turned(tilt).moved(at(0.0, sit + y, -0.235 - 0.17 * y));
    let w = wide - 0.045;
    let mut soft = pad(Vec3::new(w, 0.225, 0.052), 0.090).turned(lie).moved(at(0.0, sit - 0.045, 0.0));
    for s in [-1.0f32, 1.0] {
        soft.add(&pad(Vec3::new(0.045, 0.232, 0.064), 0.0).turned(lie).moved(at(s * (wide - 0.020), sit - 0.040, 0.0)));
        soft.add(&lean(pad(Vec3::new(0.045, tall * 0.42, 0.060), 0.0), tall * 0.45).moved(Vec3::X * s * (wide - 0.026)));
        if arms {
            soft.add(&pad(Vec3::new(0.030, 0.150, 0.022), 0.0).turned(lie).moved(at(s * (wide + 0.052), sit + 0.185, -0.040)));
        }
    }
    soft.add(&lean(pad(Vec3::new(w - 0.010, tall * 0.46, 0.048), 0.090), tall * 0.47));
    soft.add(&lean(pad(Vec3::new(0.135, 0.095, 0.045), 0.0), tall + 0.110));
    let mut under = boxed(at(0.0, sit - 0.115, 0.0), [wide - 0.010, 0.020, 0.215], 0.014);
    under.add(&lean(boxed(Vec3::Z * -0.040, [wide - 0.020, tall * 0.47, 0.014], 0.012), tall * 0.47));
    let n = 5;
    for i in 0..n {
        let h = (sit - 0.150) / n as f32;
        under.add(&boxed(at(0.0, h * (i as f32 + 0.5), -0.005), [0.150, h * 0.42, 0.150], h * 0.40));
    }
    under.add(&boxed(at(0.0, 0.012, 0.0), [0.185, 0.012, 0.200], 0.006));
    for s in [-1.0f32, 1.0] {
        under.add(&boxed(at(s * 0.165, 0.030, 0.0), [0.018, 0.014, 0.215], 0.004));
        under.add(&rod(at(s * 0.055, sit + tall - 0.03, -0.262 - 0.17 * tall), at(s * 0.055, sit + tall + 0.11, -0.262 - 0.17 * (tall + 0.12)), 0.007));
        if arms {
            under.add(&elbow(&[at(s * (wide - 0.01), sit - 0.11, -0.12), at(s * (wide + 0.052), sit - 0.11, -0.12), at(s * (wide + 0.052), sit + 0.170, -0.12)], 0.012, 0.04));
        }
    }
    under.add(&handrail(at(-0.10, sit - 0.125, 0.205), at(0.10, sit - 0.125, 0.205), Vec3::new(0.0, -0.01, 0.045), 0.006));
    under.add(&rod(at(wide, sit - 0.10, 0.04), at(wide + 0.050, sit - 0.10, 0.04), 0.012));
    // the belt lies over the back and across the seat
    let mut web = strap(&[at(wide - 0.055, sit + tall * 0.95, -0.245 - 0.17 * tall), at(wide - 0.075, sit + tall * 0.88, -0.170 - 0.17 * tall), at(wide - 0.10, sit + 0.30, -0.218), at(wide - 0.085, sit + 0.04, -0.160), at(wide - 0.010, sit - 0.045, -0.115)], 0.046, Vec3::X);
    web.add(&strap(&[at(-wide + 0.02, sit - 0.05, -0.14), at(-wide + 0.075, sit + 0.022, -0.125), at(-0.02, sit + 0.014, -0.06), at(0.06, sit + 0.015, -0.02)], 0.046, Vec3::Z));
    (soft, under, web)
}

/// The lining of the left door: a quilted panel between `lo` and `hi`, arm rest, window crank,
/// grab handle, map pocket and loudspeaker. `lo`, `hi` in the measure of `f`.
pub(crate) fn lining(g: &mut Gear, f: &Face, lo: [f32; 2], hi: [f32; 2]) -> Mesh {
    let (w, h) = (hi[0] - lo[0], hi[1] - lo[1]);
    let x = |t: f32| lo[0] + w * t;
    let y = |t: f32| lo[1] + h * t;
    // upholstery in upright pleats over a plain lower half
    let soft = Mesh::grid(50, 160, |s, t| {
        let e = (1.0 - (2.0 * s - 1.0).abs().powi(16)).max(0.0).powf(0.4) * (1.0 - (2.0 * t - 1.0).abs().powi(24)).max(0.0).powf(0.4);
        let pleat = if s > 0.52 { 0.0045 * ((t * w / 0.050 * PI).sin().abs()).powf(0.5) } else { 0.0015 };
        f.p(x(t), y(s), 0.006 * e + pleat * e)
    });
    g.bright.add(&f.slab([x(0.02), y(0.505)], [x(0.98), y(0.525)], 0.004, 0.010, 0.003));
    // arm rest
    g.black.add(&f.slab([x(0.18), y(0.545)], [x(0.74), y(0.625)], 0.004, 0.075, 0.022));
    g.bright.add(&handrail(f.p(x(0.20), y(0.70), 0.006), f.p(x(0.45), y(0.70), 0.006), f.out * 0.040, 0.0085));
    // window crank, and the lever that opens the door
    let k = [x(0.62), y(0.76)];
    g.bright.add(&f.knob(k[0], k[1], &[[0.004, 0.028], [0.012, 0.026], [0.018, 0.014], [0.030, 0.012], [0.032, 0.0]]));
    let e = f.p(k[0] - 0.085, k[1] - 0.055, 0.036);
    g.bright.add(&pipe(&[f.p(k[0], k[1], 0.026), f.p(k[0] - 0.045, k[1] - 0.03, 0.036), e], 0.0065));
    g.black.add(&turned(e, f.out, &[[-0.004, 0.0], [-0.004, 0.011], [0.004, 0.013], [0.028, 0.012], [0.032, 0.0]], 24));
    let k = [x(0.13), y(0.80)];
    g.bright.add(&f.slab([k[0] - 0.035, k[1] - 0.024], [k[0] + 0.035, k[1] + 0.024], 0.004, 0.009, 0.004)).add(&f.slab([k[0] - 0.012, k[1] - 0.008], [k[0] + 0.080, k[1] + 0.008], 0.014, 0.022, 0.004));
    // pocket with papers, loudspeaker
    g.black.add(&f.slab([x(0.36), y(0.06)], [x(0.94), y(0.36)], 0.004, 0.034, 0.008));
    g.mark.add(&f.slab([x(0.42), y(0.12)], [x(0.70), y(0.43)], 0.012, 0.017, 0.001)).add(&f.slab([x(0.55), y(0.12)], [x(0.86), y(0.40)], 0.020, 0.026, 0.001));
    let k = [x(0.19), y(0.26)];
    let q = 0.062f32.min(0.15 * w);
    g.black.add(&f.knob(k[0], k[1], &[[0.004, q * 1.15], [0.010, q * 1.12], [0.012, q], [0.008, q * 0.96], [0.009, 0.0]]));
    for i in 0..9 {
        let v = q * 0.94 * ((i as f32 + 0.5) / 4.5 - 1.0);
        let u = (q * q * 0.9 - v * v).max(0.0).sqrt();
        g.black.add(&f.slab([k[0] - u, k[1] + v - 0.0022], [k[0] + u, k[1] + v + 0.0022], 0.009, 0.0125, 0.0008));
    }
    // a red marker for whoever comes up behind an open door
    g.red.add(&lens(f.p(x(0.06), y(0.10), 0.006), f.out, [0.020, 0.012, 0.006]));
    soft
}

/// A sun flap under the roof, with a card tucked in its strap.
pub(crate) fn flap(m: Vec3, half: [f32; 2]) -> Mesh {
    boxed(Vec3::ZERO, [half[0], half[1], 0.008], 0.007).turned(Quat::from_rotation_x(0.55)).moved(m)
}

/// A small fan in a wire cage, on a foot at `m`, blowing back.
pub(crate) fn fan(g: &mut Gear, m: Vec3) {
    let k = m + Vec3::Y * 0.125;
    g.bright.add(&turned(m, Vec3::Y, &[[0.0, 0.034], [0.006, 0.032], [0.012, 0.012], [0.050, 0.008], [0.052, 0.0]], 28));
    let ring = |r: f32, z: f32, w: f32| Mesh::tube(&(0..=48).map(|i| { let (n, c) = (TAU * i as f32 / 48.0).sin_cos(); k + Vec3::new(r * c, r * n, z) }).collect::<Vec<_>>(), w, 7);
    g.bright.add(&ring(0.078, 0.0, 0.0024)).add(&ring(0.050, -0.022, 0.0013)).add(&ring(0.022, -0.028, 0.0013)).add(&rod(m + Vec3::Y * 0.040, k - Vec3::Y * 0.078, 0.007));
    for i in 0..14 {
        let (n, c) = (TAU * i as f32 / 14.0).sin_cos();
        let d = Vec3::new(c, n, 0.0);
        g.bright.add(&Mesh::tube(&[k + d * 0.078, k + d * 0.050 - Vec3::Z * 0.022, k + d * 0.022 - Vec3::Z * 0.028], 0.0011, 6));
    }
    g.black.add(&turned(k + Vec3::Z * 0.050, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.024], [0.006, 0.030], [0.045, 0.030], [0.050, 0.014], [0.062, 0.010], [0.064, 0.0]], 28));
    for i in 0..4 {
        let q = Quat::from_rotation_z(TAU * i as f32 / 4.0) * Quat::from_rotation_y(0.5);
        g.black.add(&boxed(Vec3::new(0.0, 0.040, 0.0), [0.020, 0.028, 0.0012], 0.001).turned(q).moved(k - Vec3::Z * 0.004));
    }
}

/// Papers in a binder standing in a holder.
pub(crate) fn binders(g: &mut Gear, f: &Face, x: f32, y: f32) {
    g.black.add(&f.slab([x - 0.085, y], [x + 0.085, y + 0.10], -0.06, 0.06, 0.006));
    for (i, d) in [-0.036f32, -0.008, 0.024].into_iter().enumerate() {
        let m = f.slab([x - 0.076, y + 0.02], [x + 0.076, y + 0.19 - 0.012 * i as f32], d, d + 0.020, 0.004);
        if i == 1 { &mut g.red } else { &mut g.mark }.add(&m);
    }
}
