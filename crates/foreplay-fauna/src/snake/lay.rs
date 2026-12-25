//! How it lies: a line from snout to tail that rests on the ground and on
//! itself, and the frame that every place of the body gets from it.

use super::Plan;
use bevy_math::{Mat3, Quat, Vec3};

/// Holds the place `s` behind the snout near a point, 0 loosely to 1 fast.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    pub s: f32,
    pub at: Vec3,
    pub hold: f32,
}

/// The line down the middle of a snake.
#[derive(Clone, Debug)]
pub struct Spine {
    pub at: Vec<Vec3>,
    pub turn: Vec<Quat>,
    /// From one of them to the next.
    pub step: f32,
}

/// A smooth line through `points`, as `n` places at even distances, and its
/// length.
fn even(points: &[Vec3], n: usize) -> (Vec<Vec3>, f32) {
    const FINE: usize = 40;
    let m = points.len() - 1;
    let get = |k: isize| points[k.clamp(0, m as isize) as usize];
    let mut line = vec![points[0]];
    for i in 0..m as isize {
        let (a, b, c, d) = (get(i - 1), get(i), get(i + 1), get(i + 2));
        for j in 1..=FINE {
            let t = j as f32 / FINE as f32;
            let (t2, t3) = (t * t, t * t * t);
            line.push(
                0.5 * (b * 2.0
                    + (c - a) * t
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * t2
                    + (b * 3.0 - a - c * 3.0 + d) * t3),
            );
        }
    }
    let long: f32 = line.windows(2).map(|w| w[0].distance(w[1])).sum();
    let step = long / (n - 1) as f32;
    let (mut out, mut far, mut k) = (Vec::with_capacity(n), 0.0, 0);
    for i in 0..n {
        let want = step * i as f32;
        while k + 2 < line.len() && far + line[k].distance(line[k + 1]) < want {
            far += line[k].distance(line[k + 1]);
            k += 1;
        }
        let l = line[k].distance(line[k + 1]).max(1e-6);
        out.push(line[k].lerp(line[k + 1], ((want - far) / l).clamp(0.0, 1.0)));
    }
    (out, long)
}

impl Spine {
    /// It lies stretched along `z`.
    #[must_use]
    pub fn straight(plan: &Plan) -> Self {
        let n = 161;
        let step = plan.long / (n - 1) as f32;
        Self {
            at: (0..n)
                .map(|i| Vec3::new(0.0, 0.0, -step * i as f32))
                .collect(),
            turn: vec![Quat::IDENTITY; n],
            step,
        }
    }

    /// Lays a snake along `line`, snout first, and lets it sink until it
    /// rests on `ground` and on itself. The line is drawn out or in to the
    /// length of the snake. `pins` hold what it carries itself.
    #[must_use]
    pub fn laid(
        plan: &Plan,
        line: &[Vec3],
        pins: &[Pin],
        ground: &dyn Fn(f32, f32) -> f32,
    ) -> Self {
        let n = 241;
        let (mut at, _) = even(line, n);
        let step = plan.long / (n - 1) as f32;
        let size: Vec<Vec3> = (0..n).map(|i| plan.size(step * i as f32)).collect();
        // The head is stiff.
        let head = (plan.skull.long * 1.12 / step).ceil() as usize;
        let held: Vec<(usize, Vec3, f32)> = pins
            .iter()
            .map(|p| ((p.s / step).round() as usize, p.at, p.hold))
            .collect();
        let rounds = 1400;
        for round in 0..rounds {
            let ease = 1.0 - round as f32 / rounds as f32;
            for p in &mut at {
                p.y -= 0.9 * ease.max(0.10);
            }
            for &(i, to, k) in &held {
                let d = to - at[i];
                at[i] += d * k;
            }
            for _ in 0..6 {
                for i in 0..n - 1 {
                    let d = at[i + 1] - at[i];
                    let l = d.length().max(1e-6);
                    let e = d * (0.5 * (l - step) / l);
                    at[i] += e;
                    at[i + 1] -= e;
                }
                // It bends only so far: over four steps the ends keep apart.
                for i in 0..n - 4 {
                    let stiff = i < head;
                    let d = at[i + 4] - at[i];
                    let l = d.length().max(1e-6);
                    let least = 4.0 * step * if stiff { 0.9999 } else { 0.90 };
                    if l < least {
                        let e = d * (0.25 * (l - least) / l);
                        at[i] += e;
                        at[i + 4] -= e;
                    }
                }
            }
            // It smooths itself.
            for i in 1..n - 1 {
                let mid = 0.5 * (at[i - 1] + at[i + 1]);
                let k = if i < head { 0.5 } else { 0.10 };
                at[i] = at[i].lerp(mid, k);
            }
            // Neither through itself nor into the ground.
            for i in 0..n {
                for j in i + 8..n {
                    let (a, b) = (size[i], size[j]);
                    let wide = a.x + b.x;
                    if (j - i) as f32 * step < 1.35 * wide {
                        continue;
                    }
                    let d = at[j] - at[i];
                    let tall = if d.y > 0.0 { a.y + b.z } else { a.z + b.y };
                    let q = Vec3::new(d.x / wide, d.y / tall, d.z / wide);
                    let r = q.length();
                    if r < 1.02 && r > 1e-4 {
                        let e = d * (0.45 * (1.02 - r) / r);
                        at[i] -= e;
                        at[j] += e;
                    }
                }
                let low = ground(at[i].x, at[i].z) + size[i].z;
                if at[i].y < low {
                    at[i].y = low;
                }
            }
        }
        Self::over(at, step)
    }

    /// The frames of a line: the belly is turned to the ground where it can
    /// be, and the body twists as little as possible.
    #[must_use]
    pub fn over(at: Vec<Vec3>, step: f32) -> Self {
        let n = at.len();
        // The way it looks: towards the snout.
        let way: Vec<Vec3> = (0..n)
            .map(|i| (at[i.saturating_sub(1)] - at[(i + 1).min(n - 1)]).normalize_or(Vec3::Z))
            .collect();
        let flat = |v: Vec3, w: Vec3| (v - w * v.dot(w)).normalize_or(w.any_orthonormal_vector());
        // Where it stands upright the back goes on as it was further ahead.
        let mut up: Vec<Vec3> = Vec::with_capacity(n);
        for w in &way {
            let last = up.last().copied().unwrap_or(Vec3::Y);
            let steep = crate::coat::smooth(0.55, 0.80, w.y.abs());
            up.push(flat(Vec3::Y.lerp(last, steep), *w));
        }
        // A neighbour's back, turned with the line to here.
        let arc = |a: usize, b: usize| Quat::from_rotation_arc(way[a], way[b]);
        let back: Vec<Quat> = (0..n).map(|i| arc(i.saturating_sub(1), i)).collect();
        let ahead: Vec<Quat> = (0..n).map(|i| arc((i + 1).min(n - 1), i)).collect();
        for _ in 0..260 {
            for i in 0..n {
                let (j, k) = (i.saturating_sub(1), (i + 1).min(n - 1));
                let mid = back[i] * up[j] + ahead[i] * up[k];
                let level = (1.0 - way[i].y * way[i].y).max(0.0);
                let pull = (Vec3::Y - way[i] * way[i].y) * 0.22 * level * level;
                up[i] = flat(mid + pull, way[i]);
            }
        }
        let turn = (0..n)
            .map(|i| Quat::from_mat3(&Mat3::from_cols(up[i].cross(way[i]), up[i], way[i])))
            .collect();
        Self { at, turn, step }
    }

    /// The frame at `s` behind the snout.
    #[must_use]
    pub fn frame(&self, s: f32) -> (Vec3, Quat) {
        let n = self.at.len();
        let x = (s / self.step).clamp(0.0, (n - 1) as f32 - 1e-3);
        let (i, f) = (x as usize, x.fract());
        let get = |k: isize| self.at[(i as isize + k).clamp(0, n as isize - 1) as usize];
        let (a, b, c, d) = (get(-1), get(0), get(1), get(2));
        let (f2, f3) = (f * f, f * f * f);
        let p = 0.5
            * (b * 2.0
                + (c - a) * f
                + (a * 2.0 - b * 5.0 + c * 4.0 - d) * f2
                + (b * 3.0 - a - c * 3.0 + d) * f3);
        let q = self.turn[i].slerp(self.turn[i + 1], f);
        (p, q)
    }

    /// Carries a point of the straight animal to where it lies. All of the
    /// head goes with the frame behind it.
    #[must_use]
    pub fn put(&self, plan: &Plan, p: Vec3) -> Vec3 {
        let stiff = 0.98 * plan.skull.long;
        let s = (-p.z).max(stiff);
        let (at, q) = self.frame(s);
        at + q * Vec3::new(p.x, p.y, p.z + s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_rests_on_the_ground_and_not_in_itself() {
        let plan = &super::super::rattler::DIAMONDBACK;
        let line: Vec<Vec3> = (0..40)
            .map(|i| {
                let a = i as f32 * 0.32;
                let r = 150.0 - 2.6 * i as f32;
                Vec3::new(a.cos() * r, 40.0, a.sin() * r)
            })
            .collect();
        let lies = Spine::laid(plan, &line, &[], &|_, _| 0.0);
        let long: f32 = lies.at.windows(2).map(|w| w[0].distance(w[1])).sum();
        assert!((long / plan.long - 1.0).abs() < 0.03, "{long} mm long");
        for (i, p) in lies.at.iter().enumerate() {
            let low = plan.size(i as f32 * lies.step).z;
            assert!(p.y > low - 0.5, "{i} is in the ground");
        }
        for w in lies.turn.windows(2) {
            assert!(w[0].dot(w[1]).abs() > 0.97, "it is kinked");
        }
    }
}
