// SPDX-License-Identifier: MPL-2.0
//! Track of its real parts: rolled rail with fishplates, sleepers, spikes or screws, broken stone.
//!
//! [`bay`] makes one sleeper with everything round it, meant to be placed many times;
//! [`rails`] makes the rails as one line. The top of the rails is `y = 0`.

use crate::alignment::Alignment;
use crate::look::of;
use crate::model::*;
use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// A rolled rail with a flat foot, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RailSection {
    pub height: f32,
    pub foot: f32,
    pub head: f32,
    pub web: f32,
    /// Depth of the head at its side.
    pub head_deep: f32,
    /// Thickness of the foot at its edge.
    pub foot_edge: f32,
}

impl RailSection {
    /// About 45 kg a metre, as main lines in northern France were laid with in the 1890s.
    pub const EXPRESS: Self = Self { height: 0.142, foot: 0.134, head: 0.066, web: 0.015, head_deep: 0.032, foot_edge: 0.011 };
    /// American 100 pounds a yard: 6 in high, 5 3/8 in foot, 2 11/16 in head, 9/16 in web.
    pub const POUND_100: Self = Self { height: 0.1524, foot: 0.1365, head: 0.0683, web: 0.0143, head_deep: 0.034, foot_edge: 0.010 };

    /// Closed outline, `(across, up)` with the running surface at 0, anticlockwise.
    #[must_use]
    pub fn outline(&self) -> Vec<Vec2> {
        let (h, f, d, w) = (self.height, self.foot * 0.5, self.head * 0.5, self.web * 0.5);
        let p = |x: f32, y: f32| Vec2::new(x, y);
        let slope = |x: f32| x / 4.0;
        let foot_top = -h + self.foot_edge + slope(f - w - 0.012);
        let neck = -self.head_deep - slope(d - w - 0.008);
        // one side, from the middle of the top down to the middle of the foot
        let mut side = vec![p(0.0, 0.0), p(d * 0.42, -0.0006), p(d * 0.70, -0.0026), p(d * 0.90, -0.0068), p(d * 0.985, -0.012), p(d, -0.018), p(d, -self.head_deep + 0.002), p(d - 0.002, -self.head_deep)];
        side.extend([p(w + 0.008, neck), p(w + 0.002, neck - 0.005), p(w, neck - 0.013)]);
        side.extend([p(w, foot_top + 0.014), p(w + 0.003, foot_top + 0.005), p(w + 0.012, foot_top)]);
        side.extend([p(f - 0.002, -h + self.foot_edge), p(f, -h + self.foot_edge - 0.002), p(f, -h)]);
        // seen with x to the right, running down the left side first goes anticlockwise
        let mut out: Vec<Vec2> = side.iter().map(|q| p(-q.x, q.y)).collect();
        out.extend(side.iter().rev().filter(|q| q.x > 0.0));
        out
    }
}

/// How the rail is held to the sleeper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fastening {
    /// Screwed down through a felt or poplar pad, as in France.
    Screws,
    /// Steel tie plates and cut spikes, as in America.
    Spikes,
}

/// The stone bed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ballast {
    /// From the middle to the edge of the flat top.
    pub half_top: f32,
    /// Below the top of the sleepers.
    pub sunk: f32,
    /// Depth from there down to the ground at the edge.
    pub deep: f32,
    /// Run of the side slope for each metre of fall.
    pub slope: f32,
    /// Usual size of a stone.
    pub stone: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSpec {
    /// Between the inner faces of the heads.
    pub gauge: f32,
    pub rail: RailSection,
    /// Across the track, high, along the track.
    pub sleeper: [f32; 3],
    /// From sleeper to sleeper.
    pub spacing: f32,
    /// Rolled length of one rail.
    pub rail_length: f32,
    pub fastening: Fastening,
    pub ballast: Option<Ballast>,
}

impl TrackSpec {
    /// A European main line about 1895: oak sleepers, 12 m rails screwed down, broken stone.
    #[must_use]
    pub const fn express() -> Self {
        Self {
            gauge: 1.435,
            rail: RailSection::EXPRESS,
            sleeper: [2.60, 0.14, 0.24],
            spacing: 0.75,
            rail_length: 12.0,
            fastening: Fastening::Screws,
            ballast: Some(Ballast { half_top: 1.70, sunk: 0.025, deep: 0.42, slope: 1.5, stone: 0.048 }),
        }
    }

    /// A New York subway line in the older tunnels: 100 lb rail in 39 ft lengths on plates and
    /// cut spikes, 8 ft ties at 24 in, stone between them.
    #[must_use]
    pub const fn subway() -> Self {
        Self {
            gauge: 1.435,
            rail: RailSection::POUND_100,
            sleeper: [2.44, 0.152, 0.203],
            spacing: 0.61,
            rail_length: 11.89,
            fastening: Fastening::Spikes,
            ballast: Some(Ballast { half_top: 1.62, sunk: 0.03, deep: 0.30, slope: 1.4, stone: 0.045 }),
        }
    }

    /// Middle of a rail head from the middle of the track.
    #[must_use]
    pub fn rail_x(&self) -> f32 {
        (self.gauge + self.rail.head) * 0.5
    }

    /// Plate or pad between rail and sleeper.
    fn seat(&self) -> f32 {
        match self.fastening { Fastening::Screws => 0.005, Fastening::Spikes => 0.017 }
    }

    /// Top of the sleepers below the top of the rails.
    #[must_use]
    pub fn sleeper_top(&self) -> f32 {
        -self.rail.height - self.seat()
    }

    /// Height of the stone surface at `x` from the middle.
    #[must_use]
    pub fn stone_top(&self, x: f32) -> f32 {
        let Some(b) = self.ballast else { return self.formation() };
        let top = self.sleeper_top() - b.sunk;
        let out = x.abs() - b.half_top;
        // the shoulder is rounded off
        let r = 0.12;
        let fall = if out < -r { 0.0 } else if out < r { (out + r).powi(2) / (4.0 * r) / b.slope } else { out / b.slope };
        (top - fall).max(self.formation())
    }

    /// Ground the track is laid on, below the top of the rails.
    #[must_use]
    pub fn formation(&self) -> f32 {
        self.sleeper_top() - self.ballast.map_or(self.sleeper[1], |b| b.sunk + b.deep)
    }

    /// From the middle to the foot of the stone.
    #[must_use]
    pub fn half_width(&self) -> f32 {
        self.ballast.map_or(self.sleeper[0] * 0.5, |b| b.half_top + b.deep * b.slope)
    }
}

/// How much of a bay to make.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    /// Sleepers and a plain bed, for far away.
    Far,
    /// Fastenings too, and larger, fewer stones.
    Middle,
    /// Every stone.
    Near,
}

/// A broken stone about one across: a block with its corners knocked off by flat breaks.
pub(crate) fn broken_stone(seed: u32) -> Mesh {
    let r = |k| chance(seed, k);
    let half = v(0.42 + 0.20 * r(90), 0.26 + 0.14 * r(91), 0.34 + 0.14 * r(92));
    // six sides, none square to the next, then seven breaks
    let mut faces: Vec<(Vec3, f32)> = (0..6u32).map(|k| {
        let mut n = Vec3::ZERO;
        n[k as usize / 2] = if k % 2 == 0 { 1.0 } else { -1.0 };
        let tilt = v(r(k * 3) - 0.5, r(k * 3 + 1) - 0.5, r(k * 3 + 2) - 0.5) * 0.7;
        ((n + tilt).normalize(), half[k as usize / 2])
    }).collect();
    faces.extend((0..7u32).map(|k| {
        let y = 2.0 * r(30 + k * 3) - 1.0;
        let (s, c) = (TAU * r(31 + k * 3)).sin_cos();
        let n = v((1.0 - y * y).sqrt() * c, y, (1.0 - y * y).sqrt() * s);
        (n, (n * half).length() * (0.86 + 0.22 * r(32 + k * 3)))
    }));
    let mut m = Mesh::default();
    for (i, (n, d)) in faces.iter().enumerate() {
        let u = n.any_orthonormal_vector();
        let w = n.cross(u);
        let mut poly: Vec<Vec3> = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)].iter().map(|(a, b)| *n * *d + u * *a + w * *b).collect();
        for (j, (o, e)) in faces.iter().enumerate() {
            if i == j {
                continue;
            }
            let mut next = vec![];
            for k in 0..poly.len() {
                let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
                let (da, db) = (o.dot(a) - e, o.dot(b) - e);
                if da <= 0.0 {
                    next.push(a);
                }
                if (da < 0.0) != (db < 0.0) && da != db {
                    next.push(a.lerp(b, da / (da - db)));
                }
            }
            poly = next;
            if poly.len() < 3 {
                break;
            }
        }
        if poly.len() >= 3 {
            let b = m.points.len() as u32;
            m.tris.extend((1..poly.len() as u32 - 1).map(|k| [b, b + k, b + k + 1]));
            m.points.extend(poly);
        }
    }
    m.weld(1e-4)
}

/// One sleeper with its fastenings and the stone round it, `spacing` long, its middle at the
/// origin. Different `variant`s are different sleepers and stones.
#[must_use]
pub fn bay(t: &TrackSpec, variant: u32, detail: Detail) -> Model {
    let mut m = Model::default();
    let seed = mix(variant ^ 0x51ee);
    let r = |k| chance(seed, k);
    let [wide, high, long] = t.sleeper;
    let top = t.sleeper_top();
    // sawn a little unevenly, ends checked, never quite square to the rails
    let skew = (r(1) - 0.5) * 0.02;
    let (nx, nz) = (26, 5);
    let sleeper = {
        let face = |x: f32, z: f32| {
            let wane = 1.0 - ((1.0 - z.abs()) * long * 0.5 / 0.014).min(1.0);
            -0.009 * wane * wane - 0.004 * crate::look::noise(v(x * 4.0, z, 3.0), seed)
        };
        let mut s = Mesh::default();
        let grid = |f: &dyn Fn(f32, f32) -> Vec3, a: usize, b: usize| Mesh::grid(a, b, |p, q| f(2.0 * p - 1.0, 2.0 * q - 1.0));
        let (hx, hz) = (wide * 0.5, long * 0.5);
        let bow = |x: f32| (r(2) - 0.5) * 0.016 * (1.0 - x * x);
        s.add(&grid(&|a, b| v(a * hx, top + face(a, b), b * hz + bow(a)), nx, nz).flipped());
        s.add(&grid(&|a, b| v(a * hx, top - high, b * hz + bow(a)), nx, nz));
        for k in [-1.0f32, 1.0] {
            let side = grid(&|a, b| v(a * hx, if b > 0.99 { top + face(a, k) } else { top - high * 0.5 * (1.0 - b) }, k * hz + bow(a)), nx, 3);
            s.add(&if k > 0.0 { side } else { side.flipped() });
            let end = grid(&|a, b| v(k * hx, if a > 0.99 { top + face(k, b) } else { top - high * 0.5 * (1.0 - a) }, b * hz + bow(k)), 3, nz);
            s.add(&if k > 0.0 { end } else { end.flipped() });
        }
        s.weld(1e-5).flipped().turned(Quat::from_rotation_y(skew))
    };
    m.put("sleeper", sleeper, of::SLEEPER);
    let rx = t.rail_x();
    if detail > Detail::Far {
        let foot = t.rail.foot * 0.5;
        let sides = [-1.0f32, 1.0];
        match t.fastening {
            Fastening::Screws => {
                for s in sides {
                    m.put("pad", boxed(v(s * rx - foot, top - 0.001, -long * 0.42), v(s * rx + foot, top + 0.005, long * 0.42), 0.0), of::SLEEPER);
                }
                // square head on a wide round collar that bears on the foot
                let y = top + 0.005 + t.rail.foot_edge;
                let head = turned(v(0.0, y - 0.016, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.013], [0.012, 0.022], [0.017, 0.027], [0.021, 0.027], [0.029, 0.013], [0.030, 0.0]], 16)
                    .with(&boxed(v(-0.0105, y + 0.008, -0.0105), v(0.0105, y + 0.030, 0.0105), 0.002));
                let places: Vec<Affine3A> = sides.iter().flat_map(|s| [(1.0f32, 1.0f32), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)].map(|(a, b)| (*s, a, b))).enumerate()
                    .map(|(i, (s, a, b))| stand(v(s * rx + a * (foot + 0.010), 0.0, b * long * 0.24), r(10 + i as u32) * TAU)).collect();
                m.many("screw", head, of::RUSTY, places);
            }
            Fastening::Spikes => {
                let mut plate = Mesh::default();
                // shoulders hold the foot on both sides
                plate.add(&boxed(v(-0.14, top, -0.092), v(0.14, top + 0.017, 0.092), 0.002));
                for s in sides {
                    plate.add(&boxed(v(s * (foot + 0.009) - 0.008, top + 0.012, -0.092), v(s * (foot + 0.009) + 0.008, top + 0.025, 0.092), 0.003));
                }
                m.many("tie plate", plate, of::RUSTY, sides.map(|s| shift(s * rx, 0.0, 0.0)));
                let y = top + 0.017 + t.rail.foot_edge;
                let spike = boxed(v(-0.008, top - 0.02, -0.008), v(0.008, y + 0.010, 0.008), 0.001)
                    .with(&boxed(v(-0.024, y + 0.002, -0.013), v(0.010, y + 0.015, 0.013), 0.004));
                let mut places = vec![];
                for (i, s) in sides.iter().enumerate() {
                    for (j, (a, b)) in [(1.0f32, 1.0f32), (-1.0, -1.0)].into_iter().enumerate() {
                        let up = 0.012 * r(20 + (i * 2 + j) as u32).powi(3);
                        places.push(stand(v(s * rx + a * (foot + 0.007), up, b * 0.055), if a > 0.0 { 0.0 } else { PI }));
                    }
                }
                m.many("spike", spike, of::RUSTY, places);
            }
        }
    }
    if let Some(b) = t.ballast {
        let half = t.half_width();
        let bed = Mesh::grid(48, 3, |a, c| {
            let x = (2.0 * a - 1.0) * (half + 0.1);
            v(x, t.stone_top(x) - b.stone * 0.45, (0.5 - c) * t.spacing)
        }).flipped();
        m.put("bed", bed, of::BALLAST);
        if detail > Detail::Far {
            let (size, pitch) = if detail == Detail::Near { (b.stone, b.stone * 0.72) } else { (b.stone * 1.6, b.stone * 1.4) };
            const KINDS: u32 = 10;
            let kinds: Vec<(u32, Vec3)> = (0..KINDS).map(|k| m.shape("stone", broken_stone(mix(seed ^ k)), of::BALLAST)).collect();
            let foot = t.rail.foot * 0.5;
            let (nx, nz) = ((2.0 * half / pitch) as i32, (t.spacing / pitch).round() as i32);
            for i in 0..nx {
                for j in 0..nz {
                    let k = (i * 131 + j) as u32;
                    let q = |n: u32| chance(seed ^ 0xba11, k * 11 + n);
                    let x = -half + (i as f32 + q(0)) * 2.0 * half / nx as f32;
                    let z = ((j as f32 + q(1)) / nz as f32 - 0.5) * t.spacing;
                    let grown = size * (0.62 + 0.75 * q(2) * q(2) + 0.2 * q(3));
                    let on_wood = x.abs() < wide * 0.5 + grown * 0.35 && z.abs() < long * 0.5 + grown * 0.35;
                    let mut y = t.stone_top(x) + (q(4) - 0.62) * grown * 0.55;
                    let under_rail = (x.abs() - rx).abs() < foot + 0.05;
                    if on_wood {
                        // now and then one lies on a sleeper
                        if q(5) > 0.035 || under_rail {
                            continue;
                        }
                        y = top + grown * 0.22;
                    } else if under_rail {
                        y -= 0.035;
                    }
                    let turn = Quat::from_euler(bevy_math::EulerRot::XYZ, q(6) * TAU, q(7) * TAU, q(8) * TAU);
                    let (s, mid) = kinds[(q(9) * KINDS as f32) as usize % KINDS as usize];
                    let at = Affine3A::from_scale_rotation_translation(Vec3::splat(grown), turn, v(x, y, z)) * Affine3A::from_translation(mid);
                    m.placed.push(Placed { shape: s, at, bone: 0, seed: mix(k ^ seed) });
                }
            }
        }
    }
    m
}

/// Where bays go between two places on a line: which variant, and its frame. Every other one is
/// turned round, so that few variants go a long way.
#[must_use]
pub fn bays(t: &TrackSpec, line: &Alignment, from: f32, to: f32, variants: u32) -> Vec<(u32, Affine3A)> {
    let n = ((to - from) / t.spacing).ceil().max(0.0) as i32;
    let first = (from / t.spacing).floor() as i32;
    (first..first + n).map(|i| {
        let at = line.chord((i as f32 + 0.5) * t.spacing, t.spacing * 0.5);
        let h = mix(i as u32 ^ 0x7ac);
        let at = if h & 1 == 0 { at } else { at * Affine3A::from_rotation_y(PI) };
        ((h >> 8) % variants.max(1), at)
    }).collect()
}

/// Both rails between two places on a line, with their joints and fishplates.
#[must_use]
pub fn rails(t: &TrackSpec, line: &Alignment, from: f32, to: f32) -> Model {
    let mut m = Model::default();
    let section = t.rail.outline();
    let gap = 0.007;
    // half a rail apart on the two sides would be American; in France the joints faced each other
    let stagger = if t.fastening == Fastening::Spikes { t.rail_length * 0.5 } else { 0.0 };
    // rails lean inwards 1 in 20
    let lean = 0.05f32.atan();
    let h = t.rail.height;
    let web_mid = -h * 0.55;
    // the bar fills the space between foot and head
    let bar = |out: f32| {
        let w = t.rail.web * 0.5;
        let (lo, hi) = (-h + t.rail.foot_edge + 0.012, -t.rail.head_deep - 0.006);
        let pts = [Vec2::new(w, lo + 0.004), Vec2::new(w + 0.017, lo - 0.001), Vec2::new(w + 0.021, lo + 0.012), Vec2::new(w + 0.013, web_mid), Vec2::new(w + 0.019, hi - 0.010), Vec2::new(w + 0.014, hi), Vec2::new(w, hi - 0.004)];
        let mut p: Vec<Vec2> = pts.iter().map(|q| Vec2::new(q.x * out, q.y)).collect();
        if out < 0.0 {
            p.reverse();
        }
        let l = 0.23;
        Mesh::sweep(&[v(0.0, 0.0, -l), v(0.0, 0.0, l)], &p.iter().map(|q| Vec2::new(-q.x, q.y)).rev().collect::<Vec<_>>(), true, false, |_| Vec3::Y, |_| 1.0)
    };
    let w = t.rail.web * 0.5;
    let bolt = {
        let mut b = Mesh::default();
        b.add(&hex(v(w + 0.014, web_mid, 0.0), Vec3::X, 0.034, 0.022));
        b.add(&hex(v(-w - 0.014, web_mid, 0.0), Vec3::NEG_X, 0.034, 0.016));
        b.add(&rod(v(-w - 0.02, web_mid, 0.0), v(w + 0.046, web_mid, 0.0), 0.011));
        b
    };
    let mut joints = vec![];
    for (side, shifted) in [(1.0f32, 0.0), (-1.0, stagger)] {
        let first = ((from - shifted) / t.rail_length).floor() as i32;
        let last = ((to - shifted) / t.rail_length).ceil() as i32;
        let frame = |s: f32| {
            let f = line.at(s);
            // the lean turns about the middle of the running surface
            f * Affine3A::from_rotation_translation(Quat::from_rotation_z(side * lean), v(side * t.rail_x(), 0.0, 0.0))
        };
        for i in first..last {
            let a = (i as f32 * t.rail_length + shifted + gap * 0.5).max(from);
            let b = ((i + 1) as f32 * t.rail_length + shifted - gap * 0.5).min(to);
            if b - a < 0.05 {
                continue;
            }
            let n = ((b - a) / 0.75).ceil() as usize;
            // drawn in its own frame, so that the metal runs with it
            let home = line.at((a + b) * 0.5);
            let back = home.inverse();
            let pts: Vec<Vec3> = (0..=n).map(|k| back.transform_point3(frame(a + (b - a) * k as f32 / n as f32).translation.into())).collect();
            let up: Vec<Vec3> = (0..=n).map(|k| back.transform_vector3(frame(a + (b - a) * k as f32 / n as f32).matrix3.y_axis.into())).collect();
            let mesh = Mesh::sweep(&pts, &section.iter().map(|q| Vec2::new(-q.x, q.y)).rev().collect::<Vec<_>>(), true, false, |k| up[k], |_| 1.0);
            m.within(home, |m| m.put("rail", mesh, of::RAIL));
            let e = (i + 1) as f32 * t.rail_length + shifted;
            if e > from && e < to {
                joints.push(frame(e));
            }
        }
    }
    m.many("fishplate", bar(1.0), of::RUSTY, joints.iter().copied());
    m.many("fishplate", bar(-1.0), of::RUSTY, joints.iter().copied());
    m.many("fish bolt", bolt, of::RUSTY, joints.iter().flat_map(|j| [-0.17, -0.06, 0.06, 0.17].map(|z| *j * shift(0.0, 0.0, z))));
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_weighs_what_it_should() {
        for (r, kg) in [(RailSection::EXPRESS, 45.0), (RailSection::POUND_100, 49.6)] {
            let p = r.outline();
            let a: f32 = (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f32>() * 0.5;
            assert!((a * 7850.0 - kg).abs() < kg * 0.08, "{} kg a metre, wanted {kg}", a * 7850.0);
        }
    }

    #[test]
    fn rails_keep_their_gauge_and_bays_meet() {
        for t in [TrackSpec::express(), TrackSpec::subway()] {
            let line = Alignment::straight(0.0, 30.0);
            let r = rails(&t, &line, 0.0, 30.0);
            let (lo, hi) = r.bounds("rail");
            assert!(hi.y.abs() < 0.004, "rail top at {}", hi.y);
            // the lean moves the foot outwards
            assert!((hi.x - lo.x) > t.gauge + 2.0 * t.rail.head && (hi.x - lo.x) < t.gauge + 0.35);
            let b = bay(&t, 1, Detail::Near);
            assert_eq!(b.faults(), Vec::<String>::new());
            assert_eq!(r.faults(), Vec::<String>::new());
            assert!(b.placed.len() > 1000, "{} pieces", b.placed.len());
            let n = bays(&t, &line, 0.0, 30.0, 6).len() as f32;
            assert!((n * t.spacing - 30.0).abs() < t.spacing * 1.1);
            let (lo, _) = b.bounds("sleeper");
            assert!((lo.y - (t.sleeper_top() - t.sleeper[1])).abs() < 0.01);
        }
    }
}
