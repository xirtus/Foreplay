// SPDX-License-Identifier: MPL-2.0
//! What the motorcycles share: telescopic forks and their yokes, handlebars with everything on
//! them, callipers, foot pegs, mirrors, lamps, and panels of bodywork.

use super::kit::{Head, Tubes, Tyre, cable, casting, disc, grip, hex, hexes, lever, light_alloy, outward, rim, spider};
use crate::kit::{Bench, Finish, at, blob, boxed, ellipse, resample, rod, turned};
use crate::shape::{Mesh, path};
use crate::vehicle::Matter;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// A panel seen from the side: its outline as (u, h), standing `out(u, h)` from the middle.
pub(crate) fn panel(outline: &[[f32; 2]], out: impl Fn(f32, f32) -> f32, thick: f32) -> Mesh {
    let ring: Vec<Vec3> = outline.iter().map(|p| at(p[0], 0.0, p[1])).collect();
    let n = ring.len();
    let ring: Vec<Vec3> = (0..n).flat_map(|i| [0.12, 0.5, 0.88].map(|t| ring[i].lerp(ring[(i + 1) % n], t))).collect();
    let long: f32 = (0..ring.len()).map(|i| ring[i].distance(ring[(i + 1) % ring.len()])).sum();
    let ring = resample(&ring, (long / 0.008) as usize);
    let m = Mesh::plate(&ring).refine(0.014).map(|p| Vec3::new(out(-p.z, p.y), p.y, p.z));
    let m = if m.tris.first().is_some_and(|t| { let c = t.map(|i| m.points[i as usize]); (c[1] - c[0]).cross(c[2] - c[0]).x < 0.0 }) { m.flipped() } else { m };
    outward(m.thick(thick))
}

/// A telescopic fork: heights of the upper tube's ends and its radius, the same for the lower one.
pub(crate) struct Fork {
    pub head: Head,
    pub y: f32,
    pub upper: [f32; 3],
    pub lower: [f32; 3],
    pub mm: [f32; 2],
    pub finish: [Finish; 2],
    /// Heights of the two yokes, and how thick they are.
    pub yokes: [f32; 2],
    pub thick: [f32; 2],
    pub yoke: Finish,
    /// The head tube's ends.
    pub neck: [f32; 2],
}

impl Fork {
    /// Tubes, sliders, yokes and the bearings; `of` is the metal of the lower tubes.
    pub fn build(&self, b: &mut Bench, steel: &Matter, of: &Matter) {
        let h = self.head;
        let mut t = Tubes::new(self.finish[0], steel.clone());
        t.put(b, "fork tube ~", &[h.leg(self.upper[0], self.y), h.leg(self.upper[1], self.y)], self.upper[2], self.mm[0]);
        let mut t = Tubes::new(self.finish[1], of.clone());
        t.put(b, "fork slider ~", &[h.leg(self.lower[0], self.y), h.leg(self.lower[1], self.y)], self.lower[2], self.mm[1]);
        b.weld("fork tube ~", "fork slider ~", self.upper[2] + self.lower[2] + 0.004, 0.04, 26.0);
        let up = h.up();
        // seal and cap
        let lip = if self.upper[2] > self.lower[2] { (h.leg(self.upper[0], self.y), -up, self.upper[2]) } else { (h.leg(self.lower[1], self.y), up, self.lower[2]) };
        b.rides("fork seal ~", turned(lip.0, lip.1, &[[-0.012, lip.2 * 0.9], [-0.012, lip.2 * 1.06], [0.004, lip.2 * 1.06], [0.012, lip.2 * 0.92], [0.013, lip.2 * 0.7]], 30), Finish::Rubber, 0.05, "fork slider ~");
        b.rides("fork cap ~", turned(h.leg(self.upper[1], self.y), up, &[[-0.002, 0.0], [-0.002, self.upper[2] * 1.02], [0.006, self.upper[2] * 0.96], [0.007, 0.011], [0.016, 0.011], [0.017, 0.0]], 28), Finish::Alloy, 0.10, "fork tube ~");
        for (i, name) in ["stem lower yoke", "stem upper yoke"].iter().enumerate() {
            let (c, thick, r) = (self.yokes[i], self.thick[i], self.upper[2]);
            let ring = [[0.0, 0.0], [0.0, r + 0.010], [0.003, r + 0.012], [thick - 0.003, r + 0.012], [thick, r + 0.010], [thick, 0.0]];
            let foot = |y: f32| h.leg(c, y) - up * (0.5 * thick);
            let bridge = Mesh::sweep(&path(&[h.leg(c, self.y), h.leg(c, 0.62 * self.y) - h.ahead() * (0.6 * h.offset), h.axis(c), h.leg(c, -0.62 * self.y) - h.ahead() * (0.6 * h.offset), h.leg(c, -self.y)], 0.006), &ellipse(0.024, 0.44 * thick, 20), true, false, |_| up, |t| 1.0 + 0.25 * (t * PI).sin());
            b.lump(name, turned(foot(self.y), up, &ring, 40).with(&turned(foot(-self.y), up, &ring, 40)).with(&bridge), self.yoke, 0.9 + thick * 22.0, "stem");
            let bolt = |y: f32| h.leg(c, y) - h.ahead() * (r + 0.016) + Vec3::X * (y.signum() * 0.010);
            b.inner(&format!("{name} bolts"), hexes(&[bolt(self.y), bolt(-self.y)], Vec3::X, 0.0055).with(&hexes(&[bolt(self.y) - up * 0.016, bolt(-self.y) - up * 0.016], Vec3::X, 0.0050)), Finish::Steel, 0.05, "stem");
        }
        b.lump("stem", rod(h.axis(self.yokes[0]), h.axis(self.yokes[1]), 0.0145).with(&turned(h.axis(self.yokes[1]) + up * (0.5 * self.thick[1]), up, &[[0.0, 0.0], [0.0, 0.022], [0.004, 0.022], [0.005, 0.018], [0.014, 0.017], [0.015, 0.010], [0.015, 0.0]], 6)), Finish::Steel, 0.7, "stem");
        b.bolt("fork tube ~", "stem lower yoke", h.leg(self.yokes[0], self.y), 55.0);
        b.bolt("fork tube ~", "stem upper yoke", h.leg(self.yokes[1], self.y), 40.0);
        b.bolt_once("head tube", "stem", h.axis(self.neck[0]), 60.0);
        b.bolt_once("head tube", "stem", h.axis(self.neck[1]), 60.0);
    }
}

/// Handlebars through `half`, drawn from the clamp outward on the left.
pub(crate) fn bars(b: &mut Bench, half: &[Vec3], r: f32, mm: f32, finish: Finish, of: &Matter, on: &str) {
    let mut t = Tubes::new(finish, of.clone());
    let m = half[0];
    t.put(b, "handlebar middle", &[Vec3::new(-m.x, m.y, m.z), m], r, mm);
    let mut k = half.to_vec();
    k[0].x -= 0.004;
    t.put(b, "handlebar ~", &k, r, mm);
    t.braze(b, 14.0);
    b.bolt_once("handlebar middle", on, Vec3::new(0.0, m.y, m.z), 20.0);
}

/// Grips, levers with their perches, switches and the front brake's reservoir. `inner` and `outer`
/// are the ends of the left grip; `ahead` is where the levers stand; `on` carries it all.
pub(crate) struct Hands {
    pub inner: Vec3,
    pub outer: Vec3,
    pub ahead: Vec3,
    pub r: f32,
    pub long: f32,
    pub finish: Finish,
    /// A reservoir for clutch and brake, else a cable.
    pub fluid: [bool; 2],
    pub switches: bool,
}

impl Hands {
    pub fn build(&self, b: &mut Bench, on: &str) {
        let along = (self.outer - self.inner).normalize();
        b.rides("bar grip ~", grip(self.inner, self.outer, self.r), Finish::Rubber, 0.09, on);
        let perch = self.inner - along * 0.040;
        let foot = perch + self.ahead * 0.034;
        b.rides("bar lever ~", lever(foot, foot + along * self.long + self.ahead * 0.030, self.ahead, 0.0085), self.finish, 0.11, on);
        let collar = |p: Vec3, r: f32, half: f32| turned(p - along * half, along, &[[0.0, 0.0], [0.0, r], [0.002, r + 0.002], [2.0 * half - 0.002, r + 0.002], [2.0 * half, r], [2.0 * half, 0.0]], 28);
        b.rides("bar perch ~", collar(perch, 0.017, 0.011).with(&boxed(Vec3::ZERO, [0.015, 0.0085, 0.019], 0.005).turned(Quat::from_rotation_arc(Vec3::X, along)).moved(perch + self.ahead * 0.021)), self.finish, 0.16, on);
        for (i, side) in ["left", "right"].iter().enumerate() {
            let flip = |m: Mesh| if i == 0 { m } else { m.mirrored() };
            let up = along.cross(self.ahead).normalize();
            let up = if up.y < 0.0 { -up } else { up };
            if self.fluid[i] {
                let c = perch - along * 0.018 + self.ahead * 0.030;
                let can = turned(c - self.ahead * 0.002, up, &[[-0.012, 0.0], [-0.012, 0.010], [0.004, 0.012], [0.006, 0.021], [0.030, 0.0225], [0.031, 0.0245], [0.037, 0.0245], [0.038, 0.022], [0.038, 0.0]], 40);
                b.rides(&format!("bar reservoir {side}"), flip(can.with(&rod(perch + self.ahead * 0.028, perch - along * 0.070 + self.ahead * 0.034, 0.0095))), Finish::Black, 0.25, &on.replace('~', side));
            }
            if self.switches {
                let c = perch - along * 0.040 * if self.fluid[i] { 0.0 } else { 1.0 } + along * 0.022;
                let m = boxed(Vec3::ZERO, [0.017, 0.022, 0.018], 0.006).turned(Quat::from_rotation_arc(Vec3::X, along)).moved(c - self.ahead * 0.001);
                let k = c - self.ahead * 0.021;
                b.rides(&format!("bar switches {side}"), flip(m), Finish::Black, 0.12, &on.replace('~', side));
                b.rides(&format!("bar switch knobs {side}"), flip(blob(Vec3::new(0.007, 0.004, 0.004)).moved(k + up * 0.010).with(&blob(Vec3::new(0.005, 0.005, 0.004)).moved(k - up * 0.002)).with(&blob(Vec3::new(0.006, 0.003, 0.004)).moved(k - up * 0.013))), if i == 0 { Finish::Silver } else { Finish::Red }, 0.01, &on.replace('~', side));
            }
        }
    }
}

/// A brake calliper over the edge of a disc: `c` the middle of the pads, `d` from the axle out to
/// it, `half` its half length round the disc, `thick` of the disc.
#[allow(clippy::too_many_arguments)]
pub(crate) fn calliper(b: &mut Bench, name: &str, c: Vec3, d: Vec3, half: f32, pistons: usize, finish: Finish, on: &str) {
    let d = d.normalize();
    // drawn with the axle straight below
    let turn = Quat::from_rotation_arc(Vec3::Y, d);
    let mut m = Mesh::default();
    let mut caps = Mesh::default();
    for s in [1.0f32, -1.0] {
        let k = [[-half, -0.012], [-half * 0.92, 0.030], [-half * 0.5, 0.042], [half * 0.5, 0.042], [half * 0.92, 0.030], [half, -0.012], [half * 0.7, -0.028], [-half * 0.7, -0.028]];
        m.add(&casting(&k, s * 0.005, s * 0.036, 0.006, 0.0));
        for i in 0..pistons {
            let u = (i as f32 - 0.5 * (pistons - 1) as f32) * 1.05 * half;
            caps.add(&turned(at(u, s * 0.034, 0.002), Vec3::X * s, &[[0.0, 0.0], [0.0, 0.0205], [0.005, 0.0195], [0.0065, 0.016], [0.0065, 0.0]], 32));
        }
    }
    m.add(&casting(&[[-half * 0.45, 0.026], [-half * 0.45, 0.043], [half * 0.45, 0.043], [half * 0.45, 0.026]], -0.010, 0.010, 0.003, 0.0));
    b.rides(name, m.turned(turn).moved(c), finish, 0.8, on);
    b.rides(&format!("{name} pistons"), caps.turned(turn).moved(c), finish, 0.2, on);
}

/// A folding foot peg reaching out from `a` to the left, with its bracket.
pub(crate) fn peg(a: Vec3, long: f32, r: f32) -> Mesh {
    let mut p = vec![[0.0, 0.0], [0.0, 0.8 * r], [0.012, 0.8 * r], [0.014, r]];
    let n = (long / 0.008) as usize;
    for i in 0..n {
        let x = 0.016 + (long - 0.022) * i as f32 / n as f32;
        p.extend([[x, r], [x + 0.0012, r * 0.86], [x + 0.003, r * 0.86], [x + 0.0042, r]]);
    }
    p.extend([[long, r], [long + 0.002, r * 0.8], [long + 0.002, 0.0]]);
    turned(a, Vec3::X, &p, 24)
}

/// A round lamp the size of an egg, looking along `d`.
pub(crate) fn blinker(b: &mut Bench, name: &str, c: Vec3, d: Vec3, r: f32, shell: Finish, on: &str) {
    b.rides(&format!("{name} shell ~"), turned(c, -d, &[[-0.002, 0.0], [-0.002, r], [0.3 * r, r], [0.9 * r, 0.8 * r], [1.3 * r, 0.45 * r], [1.4 * r, 0.0]], 30), shell, 0.08, on);
    b.rides(&format!("{name} lens ~"), turned(c, d, &[[0.001, r * 0.96], [0.25 * r, 0.90 * r], [0.5 * r, 0.62 * r], [0.6 * r, 0.0]], 30), Finish::Amber, 0.03, on);
}

/// A round mirror of radius `r` on a stalk through `stalk`, looking back.
pub(crate) fn mirror(b: &mut Bench, name: &str, stalk: &[Vec3], r: f32, on: &str) {
    let c = stalk[stalk.len() - 1];
    let d = at(1.0, 0.10, 0.06).normalize();
    b.rides(&format!("{name} stalk"), cable(stalk, 0.0042), Finish::Chrome, 0.10, on);
    b.rides(&format!("{name} shell"), turned(c, -d, &[[-0.010, r * 0.96], [-0.011, r], [-0.004, r * 1.02], [0.004, r * 0.92], [0.014, r * 0.55], [0.018, 0.0]], 48), Finish::Chrome, 0.15, on);
    b.rides(&format!("{name} glass"), turned(c + d * 0.008, d, &[[0.0, r * 0.97], [0.0012, r * 0.9], [0.0016, 0.0]], 48), Finish::Mirror, 0.05, on);
}

/// Cast wheel: a hub, `n` spokes of an even curve and the rim, round x at the origin. `reach` is the
/// radius the spokes meet the rim, `wide` the half width of a spoke at the hub and the rim.
pub(crate) fn cast(n: usize, hub: [f32; 2], reach: f32, wide: [f32; 2], deep: f32, phase: f32) -> Mesh {
    let mut m = turned(Vec3::X * -hub[1], Vec3::X, &[[0.0, 0.0], [0.0, hub[0] * 0.8], [0.004, hub[0] * 0.86], [hub[1] - deep * 1.2, hub[0]], [hub[1] + deep * 1.2, hub[0]], [2.0 * hub[1] - 0.004, hub[0] * 0.86], [2.0 * hub[1], hub[0] * 0.8], [2.0 * hub[1], 0.0]], 60);
    for i in 0..n {
        let (s, c) = ((i as f32 / n as f32 + phase) * 2.0 * PI).sin_cos();
        let d = Vec3::new(0.0, c, s);
        let side = Vec3::new(0.0, -s, c);
        let (na, nb) = (30, 28);
        m.add(&outward(Mesh::grid(na, nb, |a, b| {
            let r = hub[0] * 0.7 + (reach + 0.004 - hub[0] * 0.7) * a;
            // wide at both ends, slimmest past the middle
            let w = wide[0] + (wide[1] - wide[0]) * a + 0.020 * (1.0 - a / 0.25).max(0.0).powi(2) + 0.030 * ((a - 0.80) / 0.20).max(0.0).powi(2);
            let (q, p) = (b * 2.0 * PI).sin_cos();
            let sq = |x: f32| x.signum() * x.abs().powf(0.62);
            d * r + side * (w * sq(p)) + Vec3::X * (deep * (1.0 - 0.25 * a) * sq(q))
        })));
    }
    m
}

/// A line of paint along a flank: through `line` as (u, h), `half` its width to each side.
pub(crate) fn stripe(line: &[[f32; 2]], half: f32, out: impl Fn(f32, f32) -> f32) -> Mesh {
    let l = path(&line.iter().map(|p| at(p[0], 0.0, p[1])).collect::<Vec<_>>(), 0.006);
    let n = l.len() - 1;
    let m = Mesh::grid(n, 2, |a, t| {
        let i = (a * n as f32).round() as usize;
        let d = (l[(i + 1).min(n)] - l[i.max(1) - 1]).normalize_or_zero();
        let p = l[i] + d.cross(Vec3::X) * (half * (2.0 * t - 1.0));
        Vec3::new(out(-p.z, p.y), p.y, p.z)
    });
    outward(m.thick(0.0006))
}

/// Short bars clamped to the fork legs under or over the upper yoke, with all that hangs on them.
/// `r` is the radius of a leg, `end` the left tip.
pub(crate) fn clip_ons(b: &mut Bench, h: Head, y: f32, r: f32, high: f32, end: Vec3, metal: Finish, fluid: [bool; 2]) {
    let c = h.leg(high, y);
    let d = (end - c).normalize();
    let long = c.distance(end);
    let mut t = Tubes::new(Finish::Black, light_alloy());
    t.put(b, "handlebar ~", &[c + d * (r - 0.003), end], 0.0112, 4.0);
    let up = h.up();
    b.rides("bar clamp ~", turned(c - up * 0.016, up, &[[0.0, r], [0.0, r + 0.0085], [0.032, r + 0.0085], [0.032, r]], 40).with(&rod(c + d * (r + 0.003), c + d * (r + 0.033), 0.0155)), Finish::Black, 0.25, "handlebar ~");
    b.bolt("handlebar ~", "stem upper yoke", c + d * (r + 0.003), 14.0);
    let hands = Hands { inner: end - d * (0.118f32).min(long - 0.10), outer: end, ahead: (h.ahead() * 0.9 - Vec3::Y * 0.55).normalize(), r: 0.0160, long: 0.150, finish: metal, fluid, switches: true };
    hands.build(b, "handlebar ~");
}

/// One end's tyre on its cast wheel, with the axle through it out to `axle` each side.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rolling(b: &mut Bench, end: &str, hub: Vec3, tyre: Tyre, half: f32, star: &Mesh, finish: Finish, kg: [f32; 2], axle: f32) {
    let g = format!("{end} wheel");
    b.lump(&format!("{end} tyre"), tyre.mesh().moved(hub), Finish::Tyre, kg[0], &g);
    b.lump(&format!("{end} wheel casting"), rim(tyre.bead, half, 0.023).with(star).moved(hub), finish, kg[1], &g);
    let x = Vec3::X;
    b.inner(&format!("{end} wheel valve"), rod(hub + Vec3::Y * (tyre.bead - 0.020), hub + Vec3::Y * (tyre.bead - 0.052), 0.0034), Finish::Black, 0.02, &g);
    b.inner(&format!("{end} axle"), rod(hub - x * axle, hub + x * axle, 0.0120).with(&hex(hub + x * axle, x, 0.014)).with(&hex(hub - x * axle, -x, 0.014)), Finish::Steel, 0.7, &g);
}

/// A drilled brake disc on a bell, held by a ring of buttons, `s` metres left of the hub.
#[allow(clippy::too_many_arguments)]
pub(crate) fn brake_disc(b: &mut Bench, end: &str, side: &str, hub: Vec3, s: f32, r: [f32; 2], bell: Finish, arms: usize) {
    let g = format!("{end} wheel");
    let x = Vec3::X;
    let c = hub + x * s;
    b.lump(&format!("{end} wheel disc {side}"), disc(r[0], r[1], 0.005, true).moved(c), Finish::Steel, 5.6 * (r[0] * r[0] - r[1] * r[1]) * 20.0, &g);
    b.inner(&format!("{end} wheel disc bell {side}"), spider(0.046, r[1] - 0.003, 0.005, arms, 0.011).moved(c - x * (0.002 * s.signum())), bell, 0.35, &g);
    let buttons = (0..arms).fold(Mesh::default(), |m, i| {
        let (p, q) = ((i as f32 + 0.5) / arms as f32 * TAU).sin_cos();
        m.with(&turned(c + Vec3::new(-0.004 * s.signum(), (r[1] - 0.001) * q, (r[1] - 0.001) * p), x * s.signum(), &[[0.0, 0.0], [0.0, 0.0084], [0.0085, 0.0084], [0.0095, 0.0068], [0.0095, 0.0034], [0.0080, 0.0]], 20))
    });
    b.inner(&format!("{end} wheel disc buttons {side}"), buttons, Finish::Steel, 0.08, &g);
}

/// Slotted screw heads standing on a flank.
pub(crate) fn screws(places: &[[f32; 2]], r: f32, out: impl Fn(f32, f32) -> f32) -> Mesh {
    places.iter().fold(Mesh::default(), |m, p| m.with(&turned(at(p[0], out(p[0], p[1]), p[1]), Vec3::X, &[[0.0, 0.0], [0.0, r], [0.3 * r, 0.84 * r], [0.34 * r, 0.0]], 18)))
}

/// Points for a hole, seen from the side.
pub(crate) fn seen(p: Vec3) -> Vec2 {
    Vec2::new(-p.z, p.y)
}

/// What stands in for the yokes where there is no fork: a post in the head tube from `low`, and at
/// `high` a bridge with a stub on each side, `y` out, for the bars.
pub(crate) fn post(b: &mut Bench, h: Head, y: f32, low: f32, high: f32) {
    let up = h.up();
    let mut yoke = rod(h.leg(high + 0.033, y), h.leg(high + 0.033, -y), 0.0115).with(&turned(h.axis(high + 0.021), up, &[[0.0, 0.0], [0.0, 0.026], [0.022, 0.026], [0.026, 0.014], [0.034, 0.012], [0.034, 0.0]], 36));
    for s in [1.0f32, -1.0] {
        yoke.add(&turned(h.leg(high, s * y), up, &[[0.0, 0.0], [0.0, 0.0215], [0.048, 0.0215], [0.052, 0.018], [0.052, 0.0]], 36));
    }
    b.lump("stem upper yoke", yoke, Finish::Black, 1.2, "stem");
    b.lump("stem", rod(h.axis(low), h.axis(high + 0.027), 0.0130).with(&boxed(h.axis(low + 0.004) + at(0.0, 0.03, 0.0), [0.045, 0.008, 0.014], 0.004)), Finish::Steel, 0.8, "stem");
    b.bolt_once("head tube", "stem", h.axis(low + 0.045), 50.0);
    b.bolt_once("head tube", "stem", h.axis(high + 0.005), 50.0);
}
