//! The bones themselves: skull, spine, ribs, shoulder blades, hips and legs.
//!
//! Drawn from the same plan as the skin, so every animal has its own.

use crate::coat::noise;
use crate::flesh::{Body, Net, Vertex, field, slope};
use crate::muscle::surface;
use crate::plan::{Bone, Flesh, Plan, bone};
use bevy_math::{Vec3, vec3};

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

    /// A long bone: a waisted shaft with a pair of knuckles at each end.
    fn long(&mut self, id: usize, thin: f32) {
        let Bone { head, tail, .. } = self.plan.bones[id];
        let long = head.distance(tail);
        let r = thin * long.min(0.5 * self.plan.hip);
        self.put(id, head, head.lerp(tail, 0.45), r * 1.25, r * 0.92, 1.0);
        self.put(id, head.lerp(tail, 0.45), tail, r * 0.92, r * 1.2, 1.0);
        for (at, k) in [(head, 1.30), (tail, 1.30)] {
            for s in [-1.0, 1.0] {
                let x = Vec3::X * s * r * 0.85;
                self.put(id, at + x, at + x * 1.05, r * k * 0.8, r * k * 0.8, 0.8);
            }
        }
    }

    fn spine(&mut self) {
        use bone::*;
        let h = self.plan.hip;
        for (id, count, r) in [
            (PELVIS, 5, 0.022),
            (LOIN, 6, 0.024),
            (CHEST, 11, 0.023),
            (NECK, 3, 0.034),
            (NAPE, 3, 0.032),
            (TAIL, 9, 0.013),
        ] {
            let Bone { head, tail, .. } = self.plan.bones[id];
            // The last of a tail is hair.
            let long = if id == TAIL { 0.75 } else { 1.0 };
            let step = (tail - head) * long / count as f32;
            for i in 0..count {
                let a = head + step * (i as f32 + 0.12);
                let b = head + step * (i as f32 + 0.88);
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
                self.chain(id, &points, 0.0125 * h, 0.0100 * h);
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
        for leg in self.plan.legs {
            let bones = &self.plan.bones;
            let (upper, lower, cannon, foot) = (
                bones[leg.upper],
                bones[leg.lower],
                bones[leg.cannon],
                bones[leg.foot],
            );
            if let Some(blade) = leg.blade {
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
            self.long(leg.upper, 0.085);
            self.long(leg.lower, 0.062);
            self.long(leg.cannon, 0.050);
            if leg.front {
                // The point of the elbow.
                let up = (upper.head - upper.tail).normalize();
                let tip = lower.head + (up * 0.6 + Vec3::NEG_Z).normalize() * 0.085 * h;
                self.put(leg.lower, lower.head, tip, 0.028 * h, 0.017 * h, 0.8);
            } else {
                // Kneecap, and the point of the hock.
                let knee = lower.head + vec3(0.0, 0.015 * h, 0.050 * h);
                self.put(leg.lower, knee, knee, 0.024 * h, 0.024 * h, 0.9);
                let out = (lower.tail - lower.head).normalize();
                let tip = cannon.head + ((cannon.head - cannon.tail).normalize() * 0.8 - Vec3::Z * 0.4 + out * 0.2) * 0.065 * h;
                self.put(leg.cannon, cannon.head, tip, 0.024 * h, 0.017 * h, 0.8);
            }
            if self.plan.paws.is_some() {
                continue;
            }
            // Pastern bones, then what fills the hoof or paw.
            let toe = foot.tail + Vec3::Y * 0.022 * h;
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
            let r = tall * if t < 0.45 { 0.30 } else { 0.27 };
            let wide = (side.x / r * 0.72).clamp(0.55, 1.15);
            let at = a - up * r;
            if let Some((p, q)) = last {
                self.put(HEAD, p, at, q, r, wide);
            }
            last = Some((at, r));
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
            let mut p = corner;
            for t in [0.35, 0.55, 0.75, 0.92] {
                let q = low(self, t) + vec3(s * 0.055 * long * (1.0 - 0.6 * t), 0.0, 0.0);
                self.put(HEAD, p, q, r * 1.25, r, 0.6);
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
            // Cheek teeth.
            for i in 0..6 {
                let t = 0.42 + 0.075 * i as f32;
                let at = low(self, t).lerp(top(self, t), 0.30);
                let at = at + Vec3::X * s * 0.055 * long;
                self.put(HEAD, at, at + up * 0.06 * long, r * 0.55, r * 0.6, 0.8);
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
        b.spine();
        b.ribs();
        b.hips();
        b.legs();
        b.skull();
        let bones = b.all;
        let (points, indices) = Net::sample(&bones, cell).skin();
        let vertices = points
            .into_iter()
            .map(|mut p| {
                let n = slope(&bones, p);
                p -= n * (field(&bones, p) / n.length_squared().max(0.25)).clamp(-cell, cell);
                let on = bones
                    .iter()
                    .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
                    .map_or(0, |f| f.bone);
                let old = noise(p * 40.0 / self.hip, self.seed) * 0.5 + 0.5;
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
            })
            .collect();
        Body {
            vertices,
            indices,
            rest: self.bones.iter().map(|b| b.head).collect(),
            ..Default::default()
        }
    }
}
