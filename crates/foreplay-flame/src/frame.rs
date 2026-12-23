// SPDX-License-Identifier: MPL-2.0
//! A steel frame that gives way as it heats: a lattice mast, a truss, a girder, a single bar.
//!
//! Joints carry the weight, struts between them push and pull. A strut takes no more force than its
//! metal bears at the temperature it has ([`steel::strength`](crate::steel::strength)). Beyond that
//! it lengthens or shortens for good, long ones bow out sideways, and what is drawn out too far
//! parts. Molten metal runs to the lower end and drips. Struts do not collide with each other.

use crate::steel::{DENSITY, MELTS, Member, stiffness, strength};
use bevy_math::{Quat, Vec3};
use std::f32::consts::PI;

/// Yield strength of cold structural steel, Pa.
const YIELD: f32 = 2.4e8;
/// Stiffness of cold steel, Pa.
const YOUNG: f32 = 2.1e11;
/// Parts of a step. Many small ones make a stiffer frame than going over it again and again.
const BITS: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Cannot move: bolted to the ground or to something that stands.
    pub held: bool,
    /// Weight it carries besides the struts, kg.
    pub load: f32,
    /// Molten metal hanging here, m³.
    pub bead: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strut {
    /// The joints at its ends.
    pub ends: [usize; 2],
    /// Outer radius now, metres. It shrinks as the strut is drawn out.
    pub radius: f32,
    /// Thickness of the metal; half the radius for a solid bar.
    pub wall: f32,
    pub heat: Member,
    /// Torn or molten through.
    pub parted: bool,
    /// Length it wants to have now, and had when new.
    rest: f32,
    first: f32,
    /// Radius and wall before drawing out.
    whole: [f32; 2],
}

impl Strut {
    fn area(&self) -> f32 {
        2.0 * PI * self.radius * self.wall
    }

    /// Metal in it, m³.
    #[must_use]
    pub fn metal(&self) -> f32 {
        self.area() * self.rest
    }
}

/// Keeps the middle of three joints in line with its neighbours.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Line {
    joints: [usize; 3],
    struts: [usize; 2],
    off: Vec3,
    way: Vec3,
}

/// Molten metal in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drop {
    pub at: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub temperature: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub joints: Vec<Joint>,
    pub struts: Vec<Strut>,
    pub drops: Vec<Drop>,
    /// Radius of a drop, metres. Surface tension holds up 0.024; a big structure that would shed
    /// thousands may shed fewer and bigger ones.
    pub drip: f32,
    lines: Vec<Line>,
}

impl Default for Frame {
    fn default() -> Self {
        Self { joints: Vec::new(), struts: Vec::new(), drops: Vec::new(), drip: 0.024, lines: Vec::new() }
    }
}

impl Frame {
    /// A joint, and its number for [`Frame::member`].
    pub fn joint(&mut self, at: Vec3, held: bool) -> usize {
        self.joints.push(Joint { at, velocity: Vec3::ZERO, held, load: 0.0, bead: 0.0 });
        self.joints.len() - 1
    }

    /// A member between two joints: a tube of `radius` with `wall` metres of metal (half the radius
    /// makes it solid), in `pieces` pieces so that it can heat unevenly and buckle.
    pub fn member(&mut self, from: usize, to: usize, radius: f32, wall: f32, pieces: usize) {
        let n = pieces.max(1);
        let (a, b) = (self.joints[from].at, self.joints[to].at);
        // nothing is quite straight; without a bow a member would not know which way to buckle
        let aside = (b - a).normalize_or(Vec3::Y).any_orthonormal_vector() * a.distance(b) / 400.0;
        let bow = Quat::from_axis_angle((b - a).normalize_or(Vec3::Y), (from * 7 + to * 3) as f32) * aside;
        let mut line = vec![from];
        for i in 1..n {
            let k = i as f32 / n as f32;
            line.push(self.joint(a.lerp(b, k) + bow * (k * PI).sin(), false));
        }
        line.push(to);
        let first = self.struts.len();
        for w in line.windows(2) {
            let rest = self.joints[w[0]].at.distance(self.joints[w[1]].at);
            // the gas touches the outside only
            let heat = Member::new(1.0 / wall);
            self.struts.push(Strut { ends: [w[0], w[1]], radius, wall, heat, parted: false, rest, first: rest, whole: [radius, wall] });
        }
        for (i, w) in line.windows(3).enumerate() {
            let [a, m, b] = [w[0], w[1], w[2]].map(|j| self.joints[j].at);
            self.lines.push(Line { joints: [w[0], w[1], w[2]], struts: [first + i, first + i + 1], off: m - (a + b) * 0.5, way: (b - a).normalize_or(Vec3::Y) });
        }
    }

    /// Metal in the frame and its beads, m³.
    #[must_use]
    pub fn volume(&self) -> f32 {
        self.struts.iter().map(|s| s.area() * s.rest).sum::<f32>() + self.joints.iter().map(|j| j.bead).sum::<f32>()
    }

    /// Moves on by `dt`. `gas` gives the temperature (K) and speed (m/s) of the gas at a place,
    /// `hurry` heats that many times faster than nature, `floor` is the height of the ground.
    pub fn step(&mut self, dt: f32, hurry: f32, floor: f32, gas: impl Fn(Vec3) -> (f32, f32)) {
        for s in &mut self.struts {
            let (t, v) = gas((self.joints[s.ends[0]].at + self.joints[s.ends[1]].at) * 0.5);
            s.heat.step(dt, t, v, hurry);
        }
        self.conduct(dt * hurry);
        let mut weight: Vec<f32> = self.joints.iter().map(|j| 1.0 + j.load + j.bead * DENSITY).collect();
        for s in &self.struts {
            for e in s.ends {
                weight[e] += 0.5 * s.area() * s.rest * DENSITY;
            }
        }
        let ease: Vec<f32> = self.joints.iter().zip(&weight).map(|(j, w)| if j.held { 0.0 } else { 1.0 / w }).collect();
        for _ in 0..BITS {
            self.bit(dt / BITS as f32, &ease, floor);
        }
        self.run(dt, floor);
    }

    /// Heat moves along a member from piece to piece.
    fn conduct(&mut self, dt: f32) {
        const SPREADS: f32 = 1.2e-5;
        for l in &self.lines {
            let [i, j] = l.struts;
            if self.struts[i].parted || self.struts[j].parted {
                continue;
            }
            let k = (SPREADS * dt / self.struts[i].rest.powi(2)).min(0.25);
            let q = (self.struts[i].heat.temperature - self.struts[j].heat.temperature) * k;
            self.struts[i].heat.warm(-q);
            self.struts[j].heat.warm(q);
        }
    }

    fn bit(&mut self, dt: f32, ease: &[f32], floor: f32) {
        let before: Vec<Vec3> = self.joints.iter().map(|j| j.at).collect();
        for j in self.joints.iter_mut().filter(|j| !j.held) {
            j.velocity.y -= 9.81 * dt;
            j.velocity *= 1.0 - 0.6 * dt;
            j.at += j.velocity * dt;
        }
        let h2 = dt * dt;
        // soft metal still holds together like thick honey
        let bears = |s: &Strut| YIELD * strength(s.heat.temperature).max(0.004 * (1.0 - s.heat.melted));
        let stiff = |s: &Strut| YOUNG * stiffness(s.heat.temperature).max(0.004);
        for s in self.struts.iter_mut().filter(|s| !s.parted) {
            let [a, b] = s.ends;
            let w = ease[a] + ease[b];
            if w == 0.0 {
                continue;
            }
            let d = self.joints[b].at - self.joints[a].at;
            let l = d.length().max(1e-6);
            let gives = s.rest / (stiff(s) * s.area());
            let most = bears(s) * s.area();
            let off = l - s.rest;
            let want = off / (w + gives / h2);
            let force = want.clamp(-most * h2, most * h2);
            self.joints[a].at += d / l * force * ease[a];
            self.joints[b].at -= d / l * force * ease[b];
            if want != force {
                // it flows: what the force could not take back becomes its new length
                let left = off - force * (w + gives / h2);
                s.rest = (s.rest + left.clamp(-8.0 * dt * s.rest, 8.0 * dt * s.rest)).max(0.4 * s.first);
                let thin = (s.first / s.rest).min(1.0).sqrt();
                (s.radius, s.wall) = (s.whole[0] * thin, s.whole[1] * thin);
                // cold steel tears after a fifth, hot steel draws out to twice its length
                let long = 1.2 + 0.9 * (1.0 - strength(s.heat.temperature)).powi(2);
                s.parted = s.rest > s.first * long;
            }
        }
        for l in &mut self.lines {
            let [i, j] = l.struts;
            let (s, t) = (self.struts[i], self.struts[j]);
            if s.parted || t.parted {
                continue;
            }
            let [a, m, b] = l.joints;
            let chord = self.joints[b].at - self.joints[a].at;
            let long = chord.length().max(1e-4);
            // the bow turns with the member
            let way = chord / long;
            l.off = Quat::from_rotation_arc(l.way, way) * l.off;
            l.way = way;
            let w = ease[m] + 0.25 * (ease[a] + ease[b]);
            if w == 0.0 {
                continue;
            }
            let off = self.joints[m].at - (self.joints[a].at + self.joints[b].at) * 0.5 - l.off;
            let r = s.radius.min(t.radius);
            let wall = s.wall.min(t.wall);
            let gives = long.powi(3) / (48.0 * stiff(&s).min(stiff(&t)) * PI * r.powi(3) * wall);
            let most = 4.0 / long * bears(&s).min(bears(&t)) * PI * r * r * wall;
            let want = off / (w + gives / h2);
            let force = want.clamp_length_max(most * h2);
            self.joints[m].at -= force * ease[m];
            self.joints[a].at += force * 0.5 * ease[a];
            self.joints[b].at += force * 0.5 * ease[b];
            if want.length_squared() > (most * h2).powi(2) {
                l.off += (off - force * (w + gives / h2)).clamp_length_max(8.0 * dt * long);
            }
        }
        for (j, was) in self.joints.iter_mut().zip(&before).filter(|(j, _)| !j.held) {
            if j.at.y < floor {
                // it lies where it falls
                j.at = Vec3::new(was.x + (j.at.x - was.x) * 0.3, floor, was.z + (j.at.z - was.z) * 0.3);
            }
            j.velocity = (j.at - *was) / dt;
        }
    }

    /// Molten metal leaves the struts, gathers at their lower ends and drips from there.
    fn run(&mut self, dt: f32, floor: f32) {
        let mut heat = vec![MELTS; self.joints.len()];
        for s in &mut self.struts {
            if s.heat.melted <= 0.0 || s.whole[1] <= 0.0 {
                continue;
            }
            let was = s.area() * s.rest;
            let keep = (-dt * 0.5 * s.heat.melted).exp();
            s.whole[1] *= keep;
            s.wall *= keep;
            // the thinner, the faster it heats
            s.heat.thinness = (1.0 / s.wall.max(1e-4)).min(2000.0);
            let [a, b] = s.ends;
            let low = if self.joints[a].at.y < self.joints[b].at.y { a } else { b };
            self.joints[low].bead += was * (1.0 - keep);
            heat[low] = heat[low].max(s.heat.temperature);
            s.parted |= s.whole[1] < 0.0015;
        }
        for (j, t) in self.joints.iter_mut().zip(heat) {
            // more falls as several drops
            let one = 4.0 / 3.0 * PI * self.drip.powi(3);
            let mut many = 0;
            while j.bead > one && many < 4 && j.at.y > floor + 0.05 {
                j.bead -= one;
                many += 1;
                self.drops.push(Drop { at: j.at - Vec3::Y * (0.05 * many as f32), velocity: j.velocity, radius: self.drip, temperature: t });
            }
        }
        for d in &mut self.drops {
            d.velocity.y -= 9.81 * dt;
            d.at += d.velocity * dt;
            // small drops cool fast
            d.temperature -= dt * (d.temperature - 293.0) * 0.012 / d.radius.max(0.005);
        }
        self.drops.retain(|d| d.at.y > floor);
    }
}
