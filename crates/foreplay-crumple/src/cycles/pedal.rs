// SPDX-License-Identifier: MPL-2.0
//! What bicycles share: cranks and pedals, saddles, hubs, brakes.

use super::kit::{Tubes, casting, chain, column, outward, pitch_r, spider, sprocket};
use crate::kit::{Bench, Finish, at, boxed, bullet, ellipse, rod, turned};
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;
use std::f32::consts::PI;

/// Half-inch chain, as on every bicycle here.
pub(crate) const PITCH: f32 = 0.0127;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pedal {
    /// Metal cage with a toe clip and strap.
    Cage,
    /// Two rubber blocks.
    Block,
    /// A moulded plastic platform with pins of its own, on a round tubular arm.
    Moulded,
}

/// Cranks with the chain wheel on the right, all one lump called `cranks`.
pub(crate) struct Cranks {
    pub bb: Vec3,
    pub arm: f32,
    /// Degrees the left crank points below straight ahead.
    pub at: f32,
    /// How far out the arms run.
    pub out: f32,
    pub rings: &'static [usize],
    /// How far right the chain runs.
    pub line: f32,
    pub finish: Finish,
    pub pedal: Pedal,
    pub kg: f32,
}

impl Cranks {
    /// Middle of the pedal on one side (1 left, -1 right).
    pub fn foot(&self, side: f32) -> Vec3 {
        let (s, c) = self.at.to_radians().sin_cos();
        self.bb + at(-c * self.arm * side, side * (self.out + 0.062), -s * self.arm * side)
    }

    pub fn build(&self, b: &mut Bench) {
        let g = "cranks";
        let k = self.kg;
        b.lump("bottom bracket axle", rod(self.bb - Vec3::X * self.out, self.bb + Vec3::X * self.out, 0.0095), Finish::Steel, 0.25 * k, g);
        let mut arms = Mesh::default();
        let mut feet = Mesh::default();
        let mut pins = Mesh::default();
        for side in [1.0f32, -1.0] {
            let hub = self.bb + Vec3::X * (side * self.out);
            let mut end = self.foot(side);
            end.x = side * (self.out + 0.008);
            let d = (end - hub).normalize();
            let l = path(&[hub - d * 0.012, hub.lerp(end, 0.5), end + d * 0.010], 0.004);
            if self.pedal == Pedal::Moulded {
                arms.add(&Mesh::sweep(&l, &ellipse(0.0108, 0.0108, 28), true, false, |_| d.cross(Vec3::X), |_| 1.0));
                arms.add(&turned(end - Vec3::X * (0.013 * side), Vec3::X * side, &[[0.0, 0.0], [0.0, 0.0125], [0.002, 0.0140], [0.024, 0.0140], [0.026, 0.0125], [0.026, 0.0]], 32));
                arms.add(&turned(hub + Vec3::X * (side * 0.004), Vec3::X * side, &[[-0.020, 0.0], [-0.020, 0.0165], [0.012, 0.0165], [0.014, 0.0150], [0.014, 0.0110], [0.010, 0.0105], [0.010, 0.0]], 36));
                pins.add(&super::kit::hex(hub + Vec3::X * (side * 0.012), Vec3::X * side, 0.0080));
            } else {
                arms.add(&Mesh::sweep(&l, &ellipse(0.0068, 0.0125, 24), true, false, |_| d.cross(Vec3::X), |t| (1.30 - 0.38 * t) * bullet(0.5 * t + 0.02 + 0.46 * ease(0.0, 0.1, t)).max(0.6)));
            }
            arms.add(&turned(hub - Vec3::X * (side * 0.014), Vec3::X * side, &[[0.0, 0.0], [0.0, 0.017], [0.022, 0.017], [0.025, 0.013], [0.025, 0.0]], 28));
            arms.add(&rod(end - Vec3::X * (0.008 * side), end + Vec3::X * (0.012 * side), 0.0105));
            pins.add(&rod(end, end + Vec3::X * (0.098 * side), 0.0048));
            let c = self.foot(side);
            match self.pedal {
                Pedal::Moulded => {
                    // a waisted plate, thinner in the middle, with six windows round the spindle
                    let slim = |p: Vec3| 0.0050 + 0.0045 * ease(0.020, 0.044, (p.z - c.z).abs());
                    let deck = Mesh::block(Vec3::new(0.050, 0.010, 0.050), 0.004).refine(0.004).moved(c).drop(|p| {
                        let q = bevy_math::Vec2::new((p.x - c.x).abs(), (p.z - c.z).abs());
                        let v = bevy_math::Vec2::new;
                        let a = crate::shape::rounded(q - v(0.0, 0.0250), v(0.0095, 0.0110), 0.003);
                        let d = crate::shape::rounded(q - v(0.0285, 0.0235), v(0.0120, 0.0095), 0.004);
                        a.min(d).clamp(-0.01, 0.01)
                    });
                    feet.add(&deck.map(|p| Vec3::new(p.x, c.y + (p.y - c.y) / 0.010 * slim(p), p.z))).add(&rod(c - Vec3::X * 0.050, c + Vec3::X * 0.050, 0.0092));
                    for i in 0..6 {
                        for z in [0.0455f32, -0.0455] {
                            let q = c + Vec3::new(-0.042 + 0.0168 * i as f32, 0.0, z);
                            feet.add(&turned(q - Vec3::Y * 0.0135, Vec3::Y, &[[0.0, 0.0], [0.0, 0.0014], [0.004, 0.0026], [0.023, 0.0026], [0.027, 0.0014], [0.027, 0.0]], 12));
                        }
                    }
                }
                Pedal::Cage => {
                    for z in [0.030f32, -0.030] {
                        let plate = Mesh::grid(60, 6, |a, t| {
                            let x = (a - 0.5) * 0.086;
                            // teeth along the edges
                            let h = 0.010 + 0.0022 * ((a * 17.0).fract() - 0.5).abs() * 2.0;
                            c + Vec3::new(x, (t * 2.0 - 1.0) * h, z)
                        });
                        feet.add(&outward(plate.thick(0.0016)));
                    }
                    for x in [-0.040f32, 0.040] {
                        feet.add(&boxed(c + Vec3::X * x, [0.0014, 0.006, 0.030], 0.001));
                    }
                    feet.add(&rod(c - Vec3::X * 0.043, c + Vec3::X * 0.043, 0.0095));
                    // the clip over the toes
                    for x in [-0.018f32, 0.018] {
                        pins.add(&Mesh::tube(&path(&[c + Vec3::new(x, 0.008, 0.032), c + Vec3::new(x * 1.2, 0.010, 0.062), c + Vec3::new(x * 1.1, 0.040, 0.082), c + Vec3::new(x * 0.7, 0.066, 0.055), c + Vec3::new(x * 0.5, 0.072, 0.022)], 0.004), 0.0022, 8));
                    }
                }
                Pedal::Block => {
                    for z in [0.021f32, -0.021] {
                        let block = Mesh::block(Vec3::new(0.043, 0.0125, 0.0125), 0.004).refine(0.004).map(|p| p * (1.0 - 0.07 * ease(0.0012, 0.0004, ((p.x / 0.0085).fract().abs() - 0.5).abs() * 0.0085) * Vec3::new(0.0, 1.0, 1.0)));
                        feet.add(&block.moved(c + Vec3::Z * z));
                    }
                    pins.add(&boxed(c + Vec3::X * 0.045, [0.0015, 0.008, 0.033], 0.001)).add(&boxed(c - Vec3::X * 0.045, [0.0015, 0.008, 0.033], 0.001)).add(&rod(c - Vec3::X * 0.045, c + Vec3::X * 0.045, 0.009));
                }
            }
        }
        b.lump("cranks", arms, self.finish, 0.40 * k, g);
        b.lump("pedals", feet, if self.pedal == Pedal::Cage { Finish::Alloy } else { Finish::Black }, 0.20 * k, g);
        b.inner("pedal pins", pins, Finish::Steel, 0.03 * k, g);
        let mut wheels = Mesh::default();
        for (i, n) in self.rings.iter().enumerate() {
            let r = pitch_r(*n, PITCH);
            let x = -(self.line + 0.0065 * (i as f32 * 2.0 - (self.rings.len() - 1) as f32));
            wheels.add(&sprocket(*n, PITCH, if *n < 30 { 0.012 } else { r - 0.017 }, 0.0024, if *n < 30 { 5 } else { 0 }).moved(self.bb + Vec3::X * x));
        }
        b.lump("chain wheel", wheels, self.finish, 0.10 * k, g);
        if let Some(n) = self.rings.iter().max().filter(|n| **n >= 30) {
            b.inner("chain wheel spider", spider(0.022, pitch_r(*n, PITCH) - 0.012, 0.0045, 5, 0.0065).moved(self.bb - Vec3::X * self.line), self.finish, 0.02 * k, g);
        }
    }
}

/// The chain from the wheel at the cranks to the rear hub, straight.
pub(crate) fn drive(b: &mut Bench, bb: Vec3, front: usize, hub: Vec3, rear: usize, line: f32, kg: f32) {
    let w = [[-bb.z, bb.y, pitch_r(front, PITCH)], [-hub.z, hub.y, pitch_r(rear, PITCH)]];
    b.inner("chain", chain(&[w[1], w[0]], -line, PITCH, 0.0030), Finish::Steel, kg, "cranks");
}

/// A hub: axle ends at `half`, flanges as the spokes want them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hub(b: &mut Bench, end: &str, c: Vec3, flange: f32, out: [f32; 2], half: f32, barrel: f32, finish: Finish, kg: f32) {
    let g = format!("{end} wheel hub");
    let f = flange + 0.0045;
    let p = [
        [-half + 0.008, 0.0], [-half + 0.008, 0.009], [-out[1] - 0.004, barrel * 0.8], [-out[1] - 0.0022, f - 0.001], [-out[1] - 0.0015, f], [-out[1] + 0.0015, f], [-out[1] + 0.0022, f - 0.001], [-out[1] + 0.005, barrel * 1.08], [-out[1] + 0.012, barrel],
        [out[0] - 0.012, barrel], [out[0] - 0.005, barrel * 1.08], [out[0] - 0.0022, f - 0.001], [out[0] - 0.0015, f], [out[0] + 0.0015, f], [out[0] + 0.0022, f - 0.001], [out[0] + 0.004, barrel * 0.8], [half - 0.008, 0.009], [half - 0.008, 0.0],
    ];
    b.lump(&g, turned(c, Vec3::X, &p, 60), finish, 0.75 * kg, &g);
    b.lump(&format!("{end} axle"), rod(c - Vec3::X * (half + 0.012), c + Vec3::X * (half + 0.012), 0.0048).with(&nut(c + Vec3::X * (half + 0.0045), Vec3::X)).with(&nut(c - Vec3::X * (half + 0.0045), -Vec3::X)), Finish::Steel, 0.25 * kg, &g);
}

fn nut(p: Vec3, n: Vec3) -> Mesh {
    turned(p, n, &[[0.0, 0.0], [0.0, 0.0115], [0.0015, 0.0115], [0.0015, 0.0085], [0.0075, 0.0085], [0.0085, 0.0070], [0.0085, 0.0]], 6)
}

/// A saddle with its nose ahead: `c` is the top at the widest place.
pub(crate) fn saddle(b: &mut Bench, c: Vec3, long: f32, half: f32, finish: Finish, springs: bool, post: Vec3) {
    let skin = |deep: f32| Mesh::grid(70, 48, move |a, t| {
        // from the nose back; narrow, then flaring to the seat bones
        let w = 0.018 + (half - 0.018) * ease(0.30, 0.86, a).powf(1.1) + 0.004 * a;
        let w = w * (1.0 - (1.0 - a / 0.10).clamp(0.0, 1.0).powi(2)).max(0.0).sqrt() * (1.0 - ((a - 0.90) / 0.10).clamp(0.0, 1.0).powi(2) * 0.75).max(0.0).sqrt();
        let f = (t - 0.5) * PI * 1.16;
        let side = f.sin().signum() * f.sin().abs().powf(0.8);
        // the back is a wall down to the same edge
        let back = ((a - 0.90) / 0.10).clamp(0.0, 1.0);
        let deepest = 1.0 - (0.5 * PI * 1.16).cos();
        let drop = ((1.0 - f.cos()) + (deepest - 1.0 + f.cos()) * back * back) * (0.026 + 0.018 * ease(0.25, 0.75, a));
        let top = 0.012 * ease(0.62, 1.0, a) + 0.006 * ease(0.35, 0.0, a) - 0.010 * (a * PI).sin();
        c + at(long * (a.min(0.90) + 0.10 * (back * PI * 0.5).sin() - 0.80), (w - deep * 0.5).max(0.0005) * side, top - drop - deep)
    });
    let top = skin(0.0);
    b.sheet("saddle", top.clone().thick(0.006), finish, 3.0, 0.30, &super::kit::plastic());
    // two rails under it, and what clamps them
    let mut rails = Mesh::default();
    for y in [0.022f32, -0.022] {
        let p = |a: f32, y: f32, h: f32| c + at(long * (a - 0.80), y, h);
        rails.add(&Mesh::tube(&path(&[p(0.08, y * 0.25, -0.022), p(0.22, y * 0.8, -0.044), p(0.42, y, -0.052), p(0.66, y, -0.052), p(0.80, y * 1.4, -0.040), p(0.94, y * 2.0, -0.022)], 0.006), 0.0035, 10));
    }
    b.rides("saddle rails", rails, Finish::Steel, 0.15, "saddle");
    if springs {
        for s in [1.0f32, -1.0] {
            let foot = c + at(long * 0.10, s * half * 0.55, -0.095);
            b.rides(if s > 0.0 { "saddle spring left" } else { "saddle spring right" }, crate::kit::coil(foot, foot + Vec3::Y * 0.068, 0.0165, 0.0026, 4.5).with(&rod(foot - Vec3::Y * 0.003, foot + Vec3::Y * 0.002, 0.019)).with(&Mesh::tube(&path(&[foot, c + at(-long * 0.08, s * 0.024, -0.088), c + at(-long * 0.16, s * 0.022, -0.056)], 0.006), 0.0035, 10)), Finish::Chrome, 0.12, "saddle");
        }
    }
    b.lump("saddle clamp", boxed(post, [0.028, 0.013, 0.020], 0.006).with(&rod(post - Vec3::X * 0.034, post + Vec3::X * 0.034, 0.0045)), Finish::Steel, 0.15, "seat post");
}

/// A post from inside the frame at `a` up to the clamp at `c`.
pub(crate) fn seat_post(b: &mut Bench, a: Vec3, c: Vec3, r: f32, finish: Finish) {
    b.lump("seat post", Mesh::tube(&[a, c], r, 24), finish, 0.35, "seat post");
}

/// A sidepull or U brake over a rim at `c`, whose shoes sit at `shoe` (out, down, along).
pub(crate) fn rim_brake(b: &mut Bench, name: &str, c: Vec3, shoe: Vec3, on: &str, finish: Finish) {
    let mut arms = Mesh::default();
    let mut pads = Mesh::default();
    for s in [1.0f32, -1.0] {
        let end = c + Vec3::new(s * shoe.x, -shoe.y, shoe.z);
        arms.add(&Mesh::sweep(&path(&[c + Vec3::new(-s * 0.020, 0.024, 0.004 * s), c + Vec3::new(s * 0.004, 0.006, 0.004 * s), c + Vec3::new(s * (shoe.x + 0.012), -0.35 * shoe.y, 0.5 * shoe.z), end + Vec3::X * (s * 0.010)], 0.004), &ellipse(0.0045, 0.0078, 14), true, false, |_| Vec3::Z, |t| 1.15 - 0.3 * t));
        pads.add(&boxed(end, [0.0050, 0.0055, 0.024], 0.002));
    }
    arms.add(&rod(c - Vec3::Z * 0.022, c + Vec3::Z * 0.022, 0.0055));
    b.rides(name, arms, finish, 0.30, on);
    b.rides(&format!("{name} shoes"), pads, Finish::Rubber, 0.04, on);
}

/// Fork blades, their crown and the steerer, brazed; the blades are called `fork blade ~`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rigid_fork(b: &mut Bench, t: &mut Tubes, crown: Vec3, tip: Vec3, bow: Vec3, half: f32, r: f32, top: Vec3) {
    let x = Vec3::X * half;
    t.shaped(b, "fork blade ~", &[crown + x, crown.lerp(tip, 0.55) + x * 1.03, crown.lerp(tip, 0.86) + x + bow, tip + x], [r * 0.82, r * 1.18], 1.3);
    t.put(b, "fork steerer", &[crown, top], 0.0135, 1.8);
    b.rides("fork crown", Mesh::sweep(&path(&[crown - x * 1.05, crown - x * 0.5 + (top - crown).normalize() * 0.007, crown + x * 0.5 + (top - crown).normalize() * 0.007, crown + x * 1.05], 0.004), &ellipse(0.015, 0.011, 18), true, false, |_| Vec3::Y, |_| 1.0).with(&column(crown - (top - crown).normalize() * 0.014, top - crown, Vec3::X, &[[0.0, 0.0], [0.004, 1.0], [0.028, 1.0], [0.030, 0.0]], [0.012, 0.012, 2.0], [0.019, 0.019, 2.0])), Finish::Paint, 0.12, "fork steerer");
    let plate = |s: f32| casting(&[[-0.013, 0.012], [0.013, 0.012], [0.013, -0.006], [0.004, -0.011], [-0.004, -0.011], [-0.013, -0.006]], -0.0025, 0.0025, 0.001, 0.0).moved(tip + x * s);
    b.rides("fork ends", plate(1.0).with(&plate(-1.0)), Finish::Steel, 0.06, "fork blade left");
}

/// Head bearings and spacers on the steering axis from `a` to `c`.
pub(crate) fn headset(b: &mut Bench, a: Vec3, c: Vec3, r: f32, finish: Finish) {
    let d = (c - a).normalize();
    let cup = |p: Vec3, d: Vec3| turned(p, d, &[[-0.002, r * 0.6], [-0.002, r * 1.10], [0.004, r * 1.16], [0.009, r * 1.05], [0.012, r * 0.80], [0.013, r * 0.5]], 36);
    b.rides("headset", cup(a, -d).with(&cup(c, d)), finish, 0.10, "head tube");
}
