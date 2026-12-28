//! The bones themselves: skull, spine, ribs, shoulder blades, hips and legs.
//!
//! Drawn from the same plan as the skin, so every animal has its own.

use crate::coat::noise;
use crate::flesh::{Body, Net, Vertex, field, slope};
use crate::muscle::surface;
use crate::plan::{Bone, Flesh, Plan, bone};
use crate::wild_coat::Wild;
use bevy_math::{IVec3, Vec3, vec3};
use std::collections::HashMap;

#[path = "bone_profile.rs"]
mod bone_profile;

#[path = "giraffe_bones.rs"]
mod giraffe;

struct Bones<'a> {
    plan: &'a Plan,
    /// The flesh of the head alone.
    head: Vec<Flesh>,
    all: Vec<Flesh>,
}

impl Bones<'_> {
    fn put(&mut self, bone: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32) {
        self.all.push(Flesh {
            bone,
            a,
            b,
            ra,
            rb,
            wide,
            soft: 0.006 * self.plan.hip,
            flush: false,
        });
    }

    fn chain(&mut self, bone: usize, points: &[Vec3], ra: f32, rb: f32) {
        let n = (points.len() - 1) as f32;
        for (i, w) in points.windows(2).enumerate() {
            let r = |i: usize| ra + (rb - ra) * i as f32 / n;
            self.put(bone, w[0], w[1], r(i), r(i + 1), 1.0);
        }
    }

    /// From a point inside to `deep` under the skin.
    fn under(&self, from: Vec3, way: Vec3, deep: f32) -> Vec3 {
        let way = way.normalize();
        self.within(&self.plan.flesh, from, way, deep)
    }

    fn within(&self, flesh: &[Flesh], from: Vec3, way: Vec3, deep: f32) -> Vec3 {
        let way = way.normalize();
        let skin = surface(flesh, from, way);
        from + way * (from.distance(skin) - deep).max(0.0)
    }

    /// How much thicker the bones of a heavy beast are.
    fn stout(&self) -> f32 {
        match self.croc() {
            Some(_) => 1.35,
            _ if self.river_horse() => 1.62,
            _ => 1.0,
        }
    }

    fn croc(&self) -> Option<crate::croc::Croc> {
        crate::croc_body::who(self.plan)
    }

    fn river_horse(&self) -> bool {
        self.plan.sight == foreplay_eyes::AnimalEye::Hippo
    }

    /// A long bone: a waisted shaft with a pair of knuckles at each end.
    fn long(&mut self, id: usize, thin: f32) {
        let Bone { head, tail, .. } = self.plan.bones[id];
        let long = head.distance(tail);
        let r = thin * self.stout() * long.min(0.5 * self.plan.hip);
        self.put(id, head, head.lerp(tail, 0.45), r * 1.25, r * 0.92, 1.0);
        self.put(id, head.lerp(tail, 0.45), tail, r * 0.92, r * 1.2, 1.0);
        for (at, k) in [(head, 1.30), (tail, 1.30)] {
            for s in [-1.0, 1.0] {
                let x = Vec3::X * s * r * 0.85;
                self.put(id, at + x, at + x * 1.05, r * k * 0.8, r * k * 0.8, 0.8);
            }
        }
    }

    /// The nearest place in the middle of the tail's flesh.
    fn tail(&self, p: Vec3) -> Vec3 {
        let flesh = self.plan.flesh.iter().filter(|f| f.bone == bone::TAIL);
        let near = flesh.map(|f| {
            let ab = f.b - f.a;
            f.a + ab * ((p - f.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0)
        });
        near.min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
            .unwrap_or(p)
    }

    /// The place so far along a curled tail, from 0 at its root to 1.
    fn curled(&self, t: f32) -> Vec3 {
        let flesh = || self.plan.flesh.iter().filter(|f| f.bone == bone::TAIL);
        let mut left = t * flesh().map(|f| f.a.distance(f.b)).sum::<f32>();
        let mut at = Vec3::ZERO;
        for f in flesh() {
            let long = f.a.distance(f.b);
            at = f.a.lerp(f.b, (left / long.max(1e-9)).min(1.0));
            if left <= long {
                break;
            }
            left -= long;
        }
        at
    }

    fn spine(&mut self) {
        use bone::*;
        let h = self.plan.hip;
        let curls = self.plan.sight == foreplay_eyes::AnimalEye::Squirrel;
        let tail = if self.plan.name == "giraffe" {
            18
        } else if curls {
            20
        } else if self.plan.tail_bones().is_empty() {
            9
        } else {
            4
        };
        for (id, count, r) in [
            (PELVIS, 5, 0.022),
            (LOIN, 6, 0.024),
            (CHEST, 11, 0.023),
            (NECK, 3, 0.034),
            (NAPE, 3, 0.032),
            (TAIL, tail, 0.013),
        ] {
            if (id == TAIL && self.croc().is_some()) || (id != TAIL && self.plan.name == "giraffe") {
                continue;
            }
            let Bone { head, tail, .. } = self.plan.bones[id];
            // The last of a tail is hair.
            let more = self.plan.tail_bones();
            let long = if id == TAIL && more.is_empty() { 0.75 } else { 1.0 };
            let step = (tail - head) * long / count as f32;
            for i in 0..count {
                let a = head + step * (i as f32 + 0.12);
                let b = head + step * (i as f32 + 0.88);
                // A long tail bends more than one bone can say.
                let (a, b) = if id == TAIL && curls {
                    // Its tail is nearly all bone, in many small pieces.
                    let t = |k: f32| self.curled((i as f32 + k) / count as f32);
                    (t(0.08), t(0.92))
                } else if id == TAIL {
                    (self.tail(a), self.tail(b))
                } else {
                    (a, b)
                };
                let thin = if id == TAIL {
                    1.0 - 0.7 * i as f32 / count as f32
                } else {
                    1.0
                };
                self.put(id, a, b, r * h * thin, r * h * 0.9 * thin, 1.0);
                if id == TAIL {
                    continue;
                }
                // The spine above and the wings beside each one.
                let mid = a.lerp(b, 0.5);
                let up = Vec3::Y - step.normalize() * (step.normalize().y + 0.25);
                let neck = id == NECK || id == NAPE;
                let top = self.under(mid, up, 0.030 * h);
                let tall = mid
                    .distance(top)
                    .min(if neck { 0.05 * h } else { 0.30 * h });
                let top = mid + up.normalize() * tall;
                // A blade, deeper along the animal than it is thick.
                for k in [-1.0, 0.0, 1.0] {
                    let along = step.normalize() * 0.009 * h * k;
                    self.put(id, mid + along, top + along, 0.010 * h, 0.009 * h, 0.6);
                }
                let wing = if id == LOIN || id == PELVIS {
                    0.095
                } else {
                    0.045
                };
                for s in [-1.0, 1.0] {
                    let out = mid + vec3(s * wing * h, -0.005 * h, 0.0);
                    self.put(id, mid, out, 0.010 * h, 0.007 * h, 1.0);
                }
            }
        }
    }

    /// The bones of a long tail after its first: long and thin, each a little
    /// smaller than the one before.
    fn far_tail(&mut self) {
        const EACH: usize = 4;
        let h = self.plan.hip;
        let ids = self.plan.tail_bones();
        let count = (ids.len() * EACH) as f32;
        for (k, id) in ids.enumerate() {
            let Bone { head, tail, .. } = self.plan.bones[id];
            for i in 0..EACH {
                let at = |t: f32| head.lerp(tail, (i as f32 + t) / EACH as f32);
                let r = 0.011 * h * (1.0 - 0.72 * (k * EACH + i) as f32 / count);
                let (a, m, b) = (at(0.08), at(0.5), at(0.92));
                self.put(id, a, m, r, r * 0.72, 1.0);
                self.put(id, m, b, r * 0.72, r * 0.95, 1.0);
            }
        }
    }

    fn ribs(&mut self) {
        use bone::{CHEST, LOIN};
        // The legs lie outside the ribs.
        let trunk: Vec<Flesh> = [LOIN, CHEST].map(|b| self.plan.on(b)).concat();
        let h = self.plan.hip;
        let (back, front) = (
            self.plan.bones[LOIN].head.z * 0.72 + self.plan.bones[LOIN].tail.z * 0.28,
            self.plan.bones[CHEST].tail.z - 0.06 * h,
        );
        let count = usize::from(self.plan.ribs);
        let mut breast = Vec::new();
        for i in 0..count {
            let u = i as f32 / (count - 1) as f32;
            let z = back + (front - back) * u;
            let line = |id: usize| self.plan.bones[id];
            let id = if z > line(CHEST).head.z { CHEST } else { LOIN };
            let b = line(id);
            let t = ((z - b.head.z) / (b.tail.z - b.head.z)).clamp(0.0, 1.0);
            let top = b.head.lerp(b.tail, t);
            // The middle of the chest here.
            let floor = surface(&trunk, top, Vec3::NEG_Y);
            let mid = top.lerp(floor, 0.5);
            // The first ribs reach the breastbone, the last ones float.
            let far = 1.25 + 1.65 * (u * 1.7).min(1.0);
            for s in [-1.0, 1.0] {
                let mut points = vec![top];
                for k in 1..=10 {
                    let a = far * k as f32 / 10.0;
                    let way = vec3(s * a.sin(), a.cos(), 0.0);
                    if a < 0.35 {
                        continue;
                    }
                    let lean = vec3(0.0, 0.0, -0.10 * h * (1.0 - a.cos()) * (1.0 - 0.6 * u));
                    let p = self.within(&trunk, mid + lean, way, 0.052 * h);
                    points.push(p);
                }
                let k = self.stout();
                self.chain(id, &points, 0.0125 * h * k, 0.0100 * h * k);
                if u > 0.55 && s > 0.0 {
                    breast.push(points[points.len() - 1] * vec3(0.0, 1.0, 1.0));
                }
            }
        }
        self.chain(CHEST, &breast, 0.013 * h, 0.016 * h);
    }

    fn hips(&mut self) {
        let h = self.plan.hip;
        let id = bone::PELVIS;
        let Bone { head, tail, .. } = self.plan.bones[id];
        for (i, s) in [(2, 1.0f32), (3, -1.0)] {
            let socket = self.plan.bones[self.plan.legs[i].upper].head;
            let wing = self.under(head.lerp(tail, 0.12), vec3(s * 0.9, 0.35, 0.1), 0.035 * h);
            let sacrum = head.lerp(tail, 0.35) + vec3(s * 0.03 * h, 0.02 * h, 0.0);
            let seat = self.under(
                socket.lerp(tail, 0.4),
                vec3(s * 0.25, -0.10, -1.0),
                0.04 * h,
            );
            self.put(id, wing, sacrum, 0.026 * h, 0.020 * h, 0.7);
            self.put(
                id,
                wing.lerp(sacrum, 0.5),
                socket,
                0.026 * h,
                0.034 * h,
                0.7,
            );
            self.put(id, socket, seat, 0.026 * h, 0.028 * h, 0.7);
            let floor = socket * vec3(0.0, 1.0, 1.0) + vec3(0.0, -0.07 * h, 0.02 * h);
            self.put(id, socket, floor, 0.020 * h, 0.016 * h, 1.0);
            self.put(id, floor, seat, 0.014 * h, 0.018 * h, 1.0);
        }
    }

    fn legs(&mut self) {
        let h = self.plan.hip;
        self.paws();
        let giraffe = self.plan.name == "giraffe";
        for (i, leg) in self.plan.legs.into_iter().enumerate() {
            let bones = &self.plan.bones;
            let (upper, lower, cannon, foot) = (
                bones[leg.upper],
                bones[leg.lower],
                bones[leg.cannon],
                bones[leg.foot],
            );
            if let Some(blade) = leg.blade.filter(|_| !giraffe) {
                // A flat triangle with a ridge down the middle.
                let Bone { head, tail, .. } = bones[blade];
                let long = head.distance(tail);
                let edge = |k: f32| head + vec3(0.0, -0.10 * k.abs() * long, k * 0.42 * long);
                for i in -7..=7 {
                    let k = i as f32 / 7.0;
                    let neck = tail + vec3(0.0, 0.0, k * 0.014 * h);
                    self.put(blade, neck, edge(k), 0.020 * h, 0.015 * h, 0.42);
                }
                self.put(blade, edge(-1.0), edge(0.0), 0.018 * h, 0.018 * h, 0.42);
                self.put(blade, edge(0.0), edge(1.0), 0.018 * h, 0.018 * h, 0.42);
                let out = Vec3::X * tail.x.signum() * 0.018 * h;
                self.put(
                    blade,
                    tail.lerp(head, 0.25) + out,
                    head + out,
                    0.009 * h,
                    0.007 * h,
                    1.0,
                );
            }
            if !giraffe {
                self.long(leg.upper, 0.085);
                self.long(leg.lower, 0.062);
                if !self.river_horse() && self.croc().is_none() {
                    self.long(leg.cannon, 0.050);
                }
            }
            if leg.front && !giraffe {
                // The point of the elbow.
                let up = (upper.head - upper.tail).normalize();
                let tip = lower.head + (up * 0.6 + Vec3::NEG_Z).normalize() * 0.085 * h;
                self.put(leg.lower, lower.head, tip, 0.028 * h, 0.017 * h, 0.8);
            } else if !leg.front {
                // Kneecap, and the point of the hock.
                let knee = lower.head + vec3(0.0, 0.015 * h, 0.050 * h);
                self.put(leg.lower, knee, knee, 0.024 * h, 0.024 * h, 0.9);
                let out = (lower.tail - lower.head).normalize();
                let tip = cannon.head
                    + ((cannon.head - cannon.tail).normalize() * 0.8 - Vec3::Z * 0.4 + out * 0.2)
                        * 0.065
                        * h;
                self.put(leg.cannon, cannon.head, tip, 0.024 * h, 0.017 * h, 0.8);
            }
            if self.river_horse() {
                let side = foot.head.x.signum();
                for (toe, a, b, r) in crate::hippo::rays(leg.front, side) {
                    let id = if toe { leg.foot } else { leg.cannon };
                    self.put(id, a, b, r[0], r[1], 1.0);
                }
                continue;
            }
            if let Some(who) = self.croc() {
                for (toe, a, b, r) in crate::croc_body::rays(who, i) {
                    let id = if toe { leg.foot } else { leg.cannon };
                    self.put(id, a, b, r[0], r[1], 1.0);
                }
                continue;
            }
            if self.plan.paws.is_some() {
                continue;
            }
            // Pastern bones, then what fills the hoof or paw.
            let toe = foot.tail + Vec3::Y * 0.022 * h;
            if self.plan.skin.stock.is_some() {
                // Two toes, each with its three bones.
                let apart = 0.021 * h;
                for m in [-1.0, 1.0] {
                    let on = |t: f32| foot.head.lerp(toe, t) + Vec3::X * m * apart * (0.4 + 0.6 * t);
                    for (a, b, ra, rb) in [
                        (0.0, 0.45, 0.018, 0.014),
                        (0.45, 0.64, 0.015, 0.015),
                        (0.68, 0.92, 0.017, 0.011),
                    ] {
                        self.put(leg.foot, on(a), on(b), ra * h, rb * h, 1.0);
                    }
                }
                continue;
            }
            let a = foot.head.lerp(toe, 0.45);
            self.put(leg.foot, foot.head, a, 0.024 * h, 0.019 * h, 1.0);
            self.put(
                leg.foot,
                a,
                foot.head.lerp(toe, 0.62),
                0.021 * h,
                0.021 * h,
                1.0,
            );
            self.put(
                leg.foot,
                foot.head.lerp(toe, 0.66),
                toe,
                0.026 * h,
                0.018 * h,
                1.2,
            );
        }
    }

    /// The bones of the hand and foot, a ray to each toe.
    fn paws(&mut self) {
        for (i, leg) in self.plan.legs.into_iter().enumerate() {
            let wrist = self.plan.bones[leg.cannon].head;
            for ([a, b, c], r) in self.plan.toes(i) {
                let from = wrist.lerp(a, 0.25);
                self.put(leg.cannon, from, a, r * 0.55, r * 0.60, 1.0);
                self.put(leg.foot, a, b, r * 0.50, r * 0.46, 1.0);
                self.put(leg.foot, b, c, r * 0.46, r * 0.34, 1.0);
            }
        }
    }

    fn skull(&mut self) {
        use bone::HEAD;
        if let Some(Wild::Cat(who)) = self.plan.skin.wild {
            self.all.extend(self.plan.cat_skull(who));
            return;
        }
        if self.river_horse() {
            for (a, b, [ra, rb], wide) in crate::hippo::skull() {
                self.put(HEAD, a, b, ra, rb, wide);
            }
            return;
        }
        if self.plan.name == "elephant" {
            for (a, b, [ra, rb], wide) in crate::elephant::skull() {
                self.put(HEAD, a, b, ra, rb, wide);
            }
            return;
        }
        let Bone { head, tail, .. } = self.plan.bones[HEAD];
        let along = (tail - head).normalize();
        let long = head.distance(tail);
        let up = vec3(0.0, along.z, -along.y);
        let line = |t: f32| head.lerp(tail, t);
        // The outline of the head from above and below.
        let top = |b: &Self, t: f32| b.within(&b.head, line(t), up, 0.014 * long);
        let low = |b: &Self, t: f32| b.within(&b.head, line(t), -up, 0.020 * long);
        let mut last: Option<(Vec3, f32)> = None;
        for i in 0..=8 {
            let t = 0.02 + 0.93 * i as f32 / 8.0;
            let (a, b) = (top(self, t), low(self, t));
            let tall = a.distance(b);
            let side = self.within(&self.head, line(t), Vec3::X, 0.02 * long);
            let r = match (self.plan.paws, t < 0.45) {
                // Hunters have a deep, round braincase.
                (Some(_), true) => tall * 0.36,
                (None, true) => tall * 0.30,
                _ => tall * 0.27,
            };
            let mut wide = (side.x / r * 0.72).clamp(0.55, 1.15);
            let (mut r, eye) = (r, self.plan.eyes[0]);
            if self.plan.sight == foreplay_eyes::AnimalEye::Squirrel {
                // Its eyes fill the sides of the skull from end to end.
                r *= 0.86;
                let far = ((eye - line(t)).dot(along) / self.plan.eye_radius).abs();
                let room = (eye.x - 0.45 * self.plan.eye_radius) / r;
                wide = wide.min(room + 0.5 * crate::coat::smooth(1.0, 2.6, far));
            }
            let at = a - up * r;
            if let Some((p, q)) = last {
                self.put(HEAD, p, at, q, r, wide);
            }
            last = Some((at, r));
        }
        if self.plan.paws.is_some() {
            self.jaws();
            return;
        }
        for s in [-1.0f32, 1.0] {
            let out = |b: &Self, t: f32, k: f32| {
                let side = b.within(&b.head, line(t), Vec3::X * s, 0.03 * long);
                line(t).lerp(side, k)
            };
            // The lower jaw: up behind the cheek, then two bars to the chin.
            let joint = out(self, 0.12, 0.80) + up * 0.02 * long;
            let corner = low(self, 0.16).lerp(out(self, 0.14, 0.8), 0.35);
            let r = 0.026 * long;
            self.put(HEAD, joint, corner, r * 0.9, r * 1.5, 0.6);
            // Its broad cheek, where the masseter holds on.
            let front = low(self, 0.42) + vec3(s * 0.050 * long, 0.0, 0.0) + up * 0.05 * long;
            for i in 0..=8 {
                let from = joint.lerp(corner, i as f32 / 8.0);
                self.put(HEAD, from, front, r * 0.85, r * 1.0, 0.5);
            }
            // Deep at the back, where the long teeth stand in it.
            let mut p = corner;
            for (t, tall) in [(0.35, 0.062), (0.55, 0.050), (0.75, 0.022), (0.93, 0.012)] {
                let q = low(self, t) + vec3(s * 0.055 * long * (1.0 - 0.75 * t), 0.0, 0.0);
                for k in [0.0, 0.5, 1.0] {
                    let lift = up * tall * long * k;
                    self.put(HEAD, p + lift, q + lift, r * 1.1, r, 0.6);
                }
                p = q;
            }
            // The cheekbone, and the ring round the eye.
            let eye = self.plan.eyes[usize::from(s < 0.0)];
            let ring = self.plan.eye_radius * 1.35;
            self.put(HEAD, joint, eye - along * ring, r * 0.55, r * 0.6, 1.0);
            self.put(
                HEAD,
                eye + along * ring,
                out(self, 0.62, 0.55),
                r * 0.7,
                r * 0.4,
                1.0,
            );
            let gaze = self.plan.look_way(s);
            let across = gaze.cross(Vec3::Y).normalize_or(Vec3::Z);
            let rise = across.cross(gaze);
            let round: Vec<Vec3> = (0..=12)
                .map(|i| {
                    let (y, x) = (i as f32 / 12.0 * std::f32::consts::TAU).sin_cos();
                    eye + (across * x + rise * y) * ring + gaze * 0.2 * ring
                })
                .collect();
            self.chain(HEAD, &round, r * 0.42, r * 0.42);
            // The upper jaw, from the side of the nose down to the gums.
            for i in 0..=8 {
                let t = 0.36 + 0.045 * i as f32;
                let (b, a) = (low(self, t), top(self, t));
                let wide = out(self, t, 0.62).x;
                let from = b.lerp(a, 0.74) + Vec3::X * wide;
                let gum = b.lerp(a, 0.53) + Vec3::X * s * 0.070 * long;
                self.put(HEAD, from, gum, 0.030 * long, 0.028 * long, 0.7);
            }
            // Six cheek teeth above and six below, in one close row.
            for i in 0..6 {
                let t = 0.40 + 0.052 * i as f32;
                let (b, a) = (low(self, t), top(self, t));
                let x = Vec3::X * s * (0.080 - 0.05 * (t - 0.40)) * long;
                let (gum, crown) = (b.lerp(a, 0.52) + x, b.lerp(a, 0.355) + x);
                self.put(HEAD, gum, crown, 0.028 * long, 0.025 * long, 0.7);
                let (gum, crown) = (b.lerp(a, 0.20) + x * 0.9, b.lerp(a, 0.33) + x * 0.9);
                self.put(HEAD, gum, crown, 0.027 * long, 0.024 * long, 0.65);
            }
            // Incisors. Deer, elk and cattle have none above: they bite against a pad.
            for i in 0..3 {
                let a = (i as f32 + 0.5) * 0.42;
                let way = Vec3::X * s * a.sin() + along * a.cos();
                let bite = line(0.93) - up * 0.045 * long;
                let out = bite + way * 0.050 * long;
                use foreplay_eyes::AnimalEye::{Cow, Deer, Elk};
                if !matches!(self.plan.sight, Deer | Elk | Cow) {
                    let root = out + (up * 0.055 - way * 0.022) * long;
                    self.put(HEAD, root, out, 0.013 * long, 0.012 * long, 1.0);
                }
                let root = out - (up * 0.045 + way * 0.028) * long;
                let edge = out - up * 0.008 * long;
                self.put(HEAD, root, edge, 0.012 * long, 0.011 * long, 1.0);
            }
        }
    }
}

impl Bones<'_> {
    /// Jaws, cheekbones and teeth of an animal with paws.
    fn jaws(&mut self) {
        use bone::HEAD;
        let Bone { head, tail, .. } = self.plan.bones[HEAD];
        let along = (tail - head).normalize();
        let long = head.distance(tail);
        let up = vec3(0.0, along.z, -along.y);
        let low = |b: &Self, t: f32| b.within(&b.head, head.lerp(tail, t), -up, 0.022 * long);
        let eye = self.plan.eyes[0];
        let at = (eye - head).dot(along) / long;
        // Gnawers have a gap where the others have their fangs.
        let gnaws = matches!(self.plan.sight, foreplay_eyes::AnimalEye::Mouse | foreplay_eyes::AnimalEye::Hare | foreplay_eyes::AnimalEye::Squirrel);
        let r = 0.024 * long;
        // The ridge along the top of the skull, where the biting muscle holds.
        let ridge = |b: &Self, t: f32| b.within(&b.head, head.lerp(tail, t), up, 0.012 * long);
        let (a, b) = (ridge(self, 0.0), ridge(self, at * 0.75));
        self.put(HEAD, a, b, r * 0.45, r * 0.25, 0.6);
        for s in [-1.0f32, 1.0] {
            let out = |b: &Self, t: f32, k: f32, lift: f32| {
                let from = head.lerp(tail, t) + up * lift * long;
                from.lerp(b.within(&b.head, from, Vec3::X * s, 0.03 * long), k)
            };
            // Cheekbone: a wide bow from the ear to under the eye.
            let bow = [
                out(self, at * 0.36, 0.70, -0.06),
                out(self, at * 0.62, 0.96, -0.08),
                out(self, at * 0.90, 0.94, -0.09),
                out(self, at + 0.10, 0.80, -0.08),
            ];
            self.chain(HEAD, &bow, r * 0.75, r * 0.95);
            // The rim of the eye, open behind.
            let gaze = self.plan.look_way(s);
            let ring = self.plan.eye_radius * 1.45;
            let here = eye * vec3(s, 1.0, 1.0);
            let ahead = (along - gaze * along.dot(gaze)).normalize_or(Vec3::Z);
            let rise = gaze.cross(ahead) * -s;
            let round: Vec<Vec3> = (0..=10)
                .map(|i| {
                    let (y, x) = (-2.3 + 4.6 * i as f32 / 10.0).sin_cos();
                    here + (ahead * x + rise * y) * ring - gaze * 0.3 * ring
                })
                .collect();
            self.chain(HEAD, &round, r * 0.5, r * 0.5);
            // Lower jaw: hinge, the high wing in front of it, corner, bar.
            let hinge = out(self, at * 0.40, 0.68, -0.12);
            let corner = low(self, at * 0.42) + Vec3::X * s * 0.10 * long;
            let wing = out(self, at * 0.66, 0.62, 0.02);
            let bar = low(self, at * 0.85) + vec3(s * 0.085 * long, 0.0, 0.0);
            for i in 0..=26 {
                let k = i as f32 / 26.0;
                self.put(
                    HEAD,
                    hinge.lerp(corner, k),
                    wing.lerp(bar, k),
                    r * 0.8,
                    r * 0.8,
                    0.5,
                );
            }
            let mut p = bar;
            for t in [at + 0.12, 0.5 * (at + 1.12), 0.93] {
                let x = 0.080 - 0.052 * (t - at) / (0.93 - at);
                let q = low(self, t) + Vec3::X * s * x * long;
                self.put(HEAD, p, q, r * 1.35, r * 1.2, 0.6);
                self.put(HEAD, p + up * r, q + up * r * 0.8, r * 1.2, r, 0.6);
                p = q;
            }
            let gum = |b: &Self, t: f32, k: f32| {
                let (lo, hi) = (low(b, t), ridge(b, t));
                let x = 0.030 + 0.075 * ((0.96 - t) / (0.96 - at)).clamp(0.0, 1.0).powf(0.7);
                lo.lerp(hi, k) + Vec3::X * s * x * long
            };
            let row = at + 0.10;
            // The upper jaw, from the side of the nose down to the gums.
            for i in 0..=9 {
                let t = row - 0.03 + (0.93 - row) * i as f32 / 9.0;
                let from = gum(self, t, 0.86) * vec3(0.8, 1.0, 1.0);
                self.put(
                    HEAD,
                    from,
                    gum(self, t, 0.58),
                    0.034 * long,
                    0.030 * long,
                    0.7,
                );
            }
            for i in 0..if gnaws { 3 } else { 6 } {
                let t = row + (0.80 - row) * i as f32 / if gnaws { 9.0 } else { 5.5 };
                let big = if gnaws { 0.7 } else { 1.0 - 0.09 * i as f32 };
                let (a, b) = (gum(self, t, 0.56), gum(self, t, 0.40));
                self.put(HEAD, a, b, 0.024 * long * big, 0.010 * long * big, 0.6);
                let t = t + 0.035;
                let (a, b) = (gum(self, t, 0.22), gum(self, t, 0.38));
                self.put(HEAD, a, b, 0.022 * long * big, 0.009 * long * big, 0.6);
            }
            if gnaws {
                // One pair of chisels above and one below, curved.
                let x = Vec3::X * s * 0.018 * long;
                let tip = low(self, 0.94).lerp(ridge(self, 0.94), 0.36) + x + along * 0.03 * long;
                let root = low(self, 0.88).lerp(ridge(self, 0.88), 0.66) + x;
                self.chain(
                    HEAD,
                    &[root, root + along * 0.085 * long, tip],
                    r * 0.7,
                    r * 0.5,
                );
                let root = low(self, 0.84) + x;
                self.chain(HEAD, &[root, tip - up * 0.02 * long], r * 0.7, r * 0.45);
            } else {
                let fang = |b: &Self, t: f32, k: f32, x: f32| {
                    low(b, t).lerp(ridge(b, t), k) + Vec3::X * s * x * long
                };
                let (a, b) = (
                    fang(self, 0.87, 0.60, 0.050),
                    fang(self, 0.895, 0.24, 0.056),
                );
                self.chain(
                    HEAD,
                    &[a, a.lerp(b, 0.5) + along * 0.008 * long, b],
                    r * 0.85,
                    r * 0.2,
                );
                let (a, b) = (
                    fang(self, 0.90, 0.16, 0.040),
                    fang(self, 0.930, 0.50, 0.046),
                );
                self.chain(
                    HEAD,
                    &[a, a.lerp(b, 0.5) + along * 0.008 * long, b],
                    r * 0.8,
                    r * 0.2,
                );
                for i in 0..3 {
                    let x = 0.008 + 0.013 * i as f32;
                    let t = 0.955 - 0.007 * i as f32;
                    let (a, b) = (fang(self, t, 0.56, x), fang(self, t, 0.38, x));
                    self.put(HEAD, a, b, r * 0.32, r * 0.22, 1.0);
                    let (a, b) = (fang(self, t, 0.20, x), fang(self, t, 0.37, x));
                    self.put(HEAD, a, b, r * 0.30, r * 0.2, 1.0);
                }
            }
        }
    }
}

impl Plan {
    /// The skeleton as a skinned mesh, one bone to a vertex.
    pub fn skeleton(&self, cell: f32) -> Body {
        let mut b = Bones {
            plan: self,
            head: self.on(bone::HEAD),
            all: Vec::new(),
        };
        let axial = (self.name == "giraffe").then(|| giraffe::axial(&mut b));
        b.spine();
        if axial.is_none() {
            b.ribs();
        }
        b.hips();
        b.legs();
        let croc = b.croc();
        if let Some(who) = croc {
            for (id, from, to, r, wide) in crate::croc_body::loose_bones(self, who) {
                b.put(id, from, to, r[0], r[1], wide);
            }
        } else {
            b.far_tail();
            b.skull();
            if axial.is_some() {
                giraffe::ossicones(&mut b);
            }
        }
        let bones = b.all;
        let rest = self.bones.iter().map(|b| b.head).collect();
        let mut body = cast(&bones, cell, self.hip, self.seed, rest);
        if let Some(parts) = axial {
            parts.join(&mut body, self, cell);
            giraffe::limbs(&mut body, self);
        }
        if let Some(who) = croc {
            crate::croc_body::bare(who, &mut body, cell);
        }
        body
    }
}

/// Bone over these cones, each stiff on its own joint.
pub(crate) fn cast(bones: &[Flesh], cell: f32, unit: f32, seed: u64, rest: Vec<Vec3>) -> Body {
    let (points, indices) = Net::sample(bones, &[], cell).skin();
    // Only the bones close by shape each spot.
    let size = 0.04 * unit;
    let mut close: HashMap<IVec3, Vec<Flesh>> = HashMap::new();
    let vertices = points
        .into_iter()
        .map(|mut p| {
            let key = (p / size).floor().as_ivec3();
            let bones = close.entry(key).or_insert_with(|| {
                let middle = (key.as_vec3() + 0.5) * size;
                let near = bones.iter().filter(|f| f.distance(middle) < 2.0 * size);
                near.copied().collect()
            });
            let n = slope(bones, p);
            p -= n * (field(bones, p) / n.length_squared().max(0.25)).clamp(-cell, cell);
            let on = bones
                .iter()
                .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
                .map_or(0, |f| f.bone);
            bone_vertex(p, n, on, unit, seed)
        })
        .collect();
    Body {
        vertices,
        indices,
        rest,
        ..Default::default()
    }
}

fn bone_vertex(p: Vec3, n: Vec3, on: usize, unit: f32, seed: u64) -> Vertex {
    let old = noise(p * 40.0 / unit, seed) * 0.5 + 0.5;
    Vertex {
        pos: p,
        normal: n.normalize_or(Vec3::Y),
        colour: vec3(0.68, 0.61, 0.47).lerp(vec3(0.52, 0.42, 0.28), old * 0.6),
        rough: 0.55,
        hair: 0.0,
        grain: Vec3::Y,
        loose: 0.0,
        bones: [on as u8, 0, 0, 0],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}
