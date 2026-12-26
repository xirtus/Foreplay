//! From the plan to its pieces and hairs, and to a body for a game.

use super::{BELLY, BONES, FANG, Fur, JAW, PALP, Part, Plan, Spot, leg};
use crate::coat::smooth;
use crate::decapod::{self, Link, Look, Near, Piece};
use crate::flesh::Body;
use crate::garibaldi::hash;
use crate::wing::{Clay, Held};
use bevy_math::{Vec3, vec2, vec3};

/// A piece of a spider on one bone.
#[derive(Clone, Debug)]
pub struct Bit {
    pub part: Part,
    pub body: Piece,
}

/// A hair on one bone: its root, two places on it, and its tip.
#[derive(Clone, Copy, Debug)]
pub struct Strand {
    pub bone: usize,
    pub way: [Vec3; 4],
    pub wide: f32,
    pub colour: Vec3,
}

impl Bit {
    #[must_use]
    pub fn spot(&self, u: f32, t: f32) -> Spot {
        let b = &self.body;
        Spot {
            part: self.part,
            nth: b.nth,
            seg: b.seg,
            side: b.side,
            p: b.form(u, t).0,
            u,
            t,
        }
    }

    /// The skin with all that stands out of it.
    #[must_use]
    pub fn skin(&self, plan: &Plan, u: f32, t: f32) -> (Vec3, Look) {
        let (p, out) = self.body.form(u, t);
        let mut look = (plan.paint)(&self.spot(u, t));
        if matches!(self.part, Part::Shell | Part::Hump) {
            // The shell rises to a rim that holds each eye.
            for e in &plan.eyes {
                let gaze = Vec3::from(e.gaze).normalize();
                if out.dot(gaze * vec3(p.x.signum(), 1.0, 1.0)) < 0.2 {
                    continue;
                }
                let d = vec3(p.x.abs(), p.y, p.z) - Vec3::from(e.at);
                let r = (d - gaze * d.dot(gaze)).length() / e.size;
                look.lift += 0.24 * e.size * smooth(0.92, 1.06, r) * smooth(1.42, 1.12, r);
                look.colour *= 1.0 - 0.6 * smooth(1.30, 1.10, r);
            }
        }
        let ends = smooth(0.0, 0.03, t) * smooth(1.0, 0.97, t);
        (p + out * look.lift * ends, look)
    }
}

fn lone(bone: usize) -> Held {
    ([bone as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The outline of a stretch of a leg, closed at both ends.
const LIMB: [[f32; 2]; 12] = [
    [-0.02, 0.0],
    [-0.01, 0.42],
    [0.01, 0.66],
    [0.05, 0.84],
    [0.14, 0.95],
    [0.34, 1.02],
    [0.60, 1.00],
    [0.84, 0.97],
    [0.94, 0.88],
    [0.985, 0.66],
    [1.005, 0.40],
    [1.015, 0.0],
];

fn chance(n: f32, k: f32) -> f32 {
    hash(vec2(n * 0.7131 + k, (n * 0.377).fract() * 61.0 + k * 3.3))
}

impl Plan {
    /// All its pieces but the eyes.
    #[must_use]
    pub fn bits(&self) -> Vec<Bit> {
        let mut all: Vec<Bit> = Vec::new();
        let mut put =
            |part, bone, [nth, seg]: [usize; 2], side, full, up, rows: Vec<(Vec3, Vec3)>| {
                let (way, size) = rows.into_iter().unzip();
                all.push(Bit {
                    part,
                    body: Piece {
                        bone,
                        part: decapod::Part::Shell,
                        nth,
                        seg,
                        side,
                        way,
                        size,
                        up,
                        full,
                        fork: None,
                    },
                });
            };
        let table = |rows: &[[f32; 5]]| {
            rows.iter()
                .map(|&[z, w, a, b, y]| (vec3(0.0, y, z), vec3(w, a, b)))
                .collect::<Vec<_>>()
        };
        put(
            Part::Shell,
            0,
            [0; 2],
            0.0,
            self.square,
            Vec3::Y,
            table(self.shell),
        );
        put(
            Part::Belly,
            BELLY,
            [0; 2],
            0.0,
            1.0,
            Vec3::Y,
            table(self.belly),
        );
        if let Some([at, half]) = self.hump {
            let (at, half) = (Vec3::from(at), Vec3::from(half));
            let rows = (0..=10)
                .map(|i| {
                    let a = (i as f32 / 10.0 - 0.5) * std::f32::consts::PI;
                    let r = a.cos().max(0.0);
                    (
                        at + vec3(0.0, 0.0, half.z * a.sin()),
                        vec3(half.x, half.y, half.y) * r,
                    )
                })
                .collect();
            put(Part::Hump, 0, [0; 2], 0.0, 1.0, Vec3::Y, rows);
        }
        // The stalk is thin and short.
        let (waist, wide) = (
            Vec3::from(self.waist),
            0.16 * self.shell[self.shell.len() / 2][1],
        );
        put(
            Part::Waist,
            0,
            [0; 2],
            0.0,
            1.0,
            Vec3::Y,
            [-1.6, -1.0, 0.0, 1.0, 2.0, 2.6]
                .iter()
                .enumerate()
                .map(|(i, z)| {
                    let r = if i % 5 == 0 { 0.0 } else { wide };
                    (waist + vec3(0.0, 0.0, z * wide), Vec3::splat(r))
                })
                .collect(),
        );
        let limb = |l: &Link| {
            LIMB.iter()
                .map(|&[t, r]| (vec3(0.0, 0.0, t * l.long), vec3(l.wide, l.high, l.high) * r))
                .collect::<Vec<_>>()
        };
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            let (_, _, size, fang) = self.jaw;
            // Stout at the root, narrower where the fang is hinged.
            let jaw = [
                [-0.10, 0.0],
                [-0.08, 0.50],
                [0.0, 0.78],
                [0.12, 0.94],
                [0.35, 1.04],
                [0.60, 0.98],
                [0.82, 0.84],
                [0.94, 0.62],
                [1.0, 0.34],
                [1.02, 0.0],
            ]
            .iter()
            .map(|&[t, r]| {
                (
                    vec3(0.0, 0.0, t * size.long),
                    vec3(size.wide, size.high, size.high) * r,
                )
            })
            .collect();
            put(Part::Jaw, JAW + i, [0; 2], side, 0.94, Vec3::Y, jaw);
            // Folded it lies back under the jaw.
            let tooth = (0..=9)
                .map(|k| {
                    let t = k as f32 / 9.0;
                    let r = 0.13 * fang * (1.0 - t.powf(1.4)) * if k == 0 { 0.0 } else { 1.0 };
                    (
                        vec3(
                            -0.10 * fang * side * t,
                            -0.30 * fang * (t * 2.6).sin().max(0.0) * (1.0 - 0.6 * t),
                            -0.92 * fang * t + 0.05 * fang,
                        ),
                        Vec3::splat(r),
                    )
                })
                .collect();
            put(Part::Fang, FANG + i, [0; 2], side, 1.0, Vec3::Y, tooth);
            let (root, links) = self.palp;
            let hip = vec3(0.32 * side, -0.10, 0.95).normalize();
            let from = Vec3::from(root) * flip;
            put(
                Part::Palp,
                0,
                [0, 0],
                side,
                1.0,
                Vec3::Y,
                limb(&links[0])
                    .into_iter()
                    .map(|(p, s)| (from + hip * p.z, s))
                    .collect(),
            );
            for k in 0..4 {
                put(
                    Part::Palp,
                    PALP + 4 * i + k,
                    [0, k + 1],
                    side,
                    1.0,
                    Vec3::Y,
                    limb(&links[k + 1]),
                );
            }
            for (k, l) in self.legs.iter().enumerate() {
                for (j, link) in l.links.iter().enumerate() {
                    put(
                        Part::Leg,
                        leg(k, i) + j,
                        [k, j],
                        side,
                        1.0,
                        Vec3::Y,
                        limb(link),
                    );
                }
                let foot = l.links[5];
                for c in [0.55f32, -0.55] {
                    let r = foot.wide;
                    let hook = (0..=6)
                        .map(|n| {
                            let t = n as f32 / 6.0;
                            (
                                vec3(
                                    c * r * (0.7 + 0.4 * t),
                                    0.30 * r - 1.1 * r * t * t,
                                    foot.long + r * (1.25 * t - 0.25),
                                ),
                                Vec3::splat(
                                    0.17 * r * (1.0 - t.powi(2)) * if n == 0 { 0.0 } else { 1.0 },
                                ),
                            )
                        })
                        .collect();
                    put(Part::Claw, leg(k, i) + 5, [k, 6], side, 1.0, Vec3::Y, hook);
                }
            }
            for (n, (at, way, [long, wide])) in self.spinners.iter().enumerate() {
                let (at, way) = (Vec3::from(*at) * flip, Vec3::from(*way).normalize() * flip);
                let rows = [
                    [-0.2, 0.0],
                    [-0.18, 0.9],
                    [0.2, 1.0],
                    [0.46, 0.92],
                    [0.50, 0.78],
                    [0.55, 0.84],
                    [0.85, 0.62],
                    [0.97, 0.36],
                    [1.0, 0.0],
                ]
                .iter()
                .map(|&[t, r]| (at + way * long * t, Vec3::splat(wide * r)))
                .collect();
                put(Part::Spinner, BELLY, [n, 0], side, 1.0, Vec3::Y, rows);
            }
        }
        all
    }

    /// Its eight eyes on the shell: the middle of the ball, where it looks,
    /// and the radii of the ball and of what is seen of it.
    #[must_use]
    pub fn eyes(&self, bits: &[Bit]) -> Vec<(super::Eye, Vec3, Vec3, [f32; 2])> {
        let shells: Vec<&Bit> = bits
            .iter()
            .filter(|b| matches!(b.part, Part::Shell | Part::Hump))
            .collect();
        let mut all = Vec::new();
        for e in &self.eyes {
            let (near, gaze) = (Vec3::from(e.at), Vec3::from(e.gaze).normalize());
            // The outermost skin on the line that it looks along.
            let mut best = (f32::MAX, near);
            for b in &shells {
                for k in 0..160 * 160 {
                    let (u, t) = ((k % 160) as f32 / 160.0, (k / 160) as f32 / 159.0);
                    let (p, n) = b.body.form(u, t);
                    if n.dot(gaze) < 0.0 {
                        continue;
                    }
                    let d = p - near;
                    let off = (d - gaze * d.dot(gaze)).length() - 0.02 * d.dot(gaze);
                    if off < best.0 {
                        best = (off, p);
                    }
                }
            }
            let on = near + gaze * (best.1 - near).dot(gaze);
            for side in [1.0f32, -1.0] {
                let flip = vec3(side, 1.0, 1.0);
                let ball = e.size / 0.94;
                all.push((
                    *e,
                    (on - gaze * 0.42 * ball) * flip,
                    gaze * flip,
                    [ball, 0.94 * ball],
                ));
            }
        }
        all
    }

    /// Its hairs, `share` of all of them.
    #[must_use]
    pub fn hairs(&self, bits: &[Bit], share: f32) -> Vec<Strand> {
        let mut all = Vec::new();
        for (b, bit) in bits.iter().enumerate() {
            if matches!(bit.part, Part::Fang | Part::Claw | Part::Waist) {
                continue;
            }
            let (long, round) = bit.body.span();
            let most = long * round;
            for sort in 0..self.coats {
                // The densest place says how many are tried.
                let peak = (0..200)
                    .map(|k| {
                        let (u, t) = (chance(k as f32, 1.0), chance(k as f32, 2.0));
                        (self.fur)(&bit.spot(u, t), sort).many
                    })
                    .fold(0.0, f32::max)
                    * 1.1;
                let tries = (most * peak * share) as usize;
                for k in 0..tries {
                    let n = k as f32 + 0.37 * b as f32 + 1000.0 * sort as f32;
                    let (u, t) = (chance(n, 3.0), chance(n, 5.0));
                    let spot = bit.spot(u, t);
                    let fur: Fur = (self.fur)(&spot, sort);
                    // As many as there is room at this width.
                    let (p, out) = bit.body.form(u, t);
                    let e = 0.02;
                    let here = bit
                        .body
                        .form(u + e, t)
                        .0
                        .distance(bit.body.form(u - e, t).0)
                        / (2.0 * e);
                    let step =
                        bit.body.form(u, (t + e).min(1.0)).0 - bit.body.form(u, (t - e).max(0.0)).0;
                    let room = here * step.length()
                        / ((t + e).min(1.0) - (t - e).max(0.0))
                        / most.max(1e-6);
                    if chance(n, 7.0) * peak > fur.many * room.min(1.5) {
                        continue;
                    }
                    let run = step.normalize_or(Vec3::Z) * fur.rise.signum();
                    let across = run.cross(out);
                    let (h, i) = (chance(n, 11.0) - 0.5, chance(n, 13.0) - 0.5);
                    let rise = (fur.rise.abs() + 0.30 * i).clamp(0.02, 1.2);
                    let way = (run * (1.0 - rise).max(0.0) + out * rise + across * 0.7 * h)
                        .normalize_or(out);
                    let far = fur.long * (0.65 + 0.7 * chance(n, 17.0));
                    // It bends back towards the limb.
                    let bow = (run - out * 0.35 + across * 0.8 * i) * far * 0.22;
                    let (skin, _) = bit.skin(self, u, t);
                    let _ = p;
                    let from = skin - out * fur.wide;
                    all.push(Strand {
                        bone: bit.body.bone,
                        way: [0.0f32, 0.35, 0.70, 1.0].map(|t| from + way * far * t + bow * t * t),
                        wide: fur.wide,
                        colour: fur.colour * (0.75 + 0.5 * chance(n, 19.0)),
                    });
                }
            }
        }
        all
    }

    /// A body for a game, in metres, on the bones that [`Plan::pose`] sets.
    /// Draw both sides.
    #[must_use]
    pub fn grow(&'static self, near: Near) -> Body {
        let mut c = Clay::default();
        let close = near == Near::Close;
        let bits = self.bits();
        let size = self.shell[self.shell.len() / 2][1];
        let step = size * if close { 0.050 } else { 0.22 };
        for b in &bits {
            if !close && matches!(b.part, Part::Claw | Part::Spinner | Part::Waist) {
                continue;
            }
            let (long, round) = b.body.span();
            let least = if close { 7.0 } else { 4.0 };
            let across = (round / step).clamp(least, 72.0) as usize;
            let rows = (long / step).clamp(least, 84.0) as usize;
            let at = |k: usize| {
                (
                    (k % (across + 1)) as f32 / across as f32,
                    (k / (across + 1)) as f32 / rows as f32,
                )
            };
            let mut rough = 0.0;
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (u, t) = at(k);
                    let (p, look) = b.skin(self, u, t);
                    // From afar the coat is what is seen, not the shell.
                    let fur = (self.fur)(&b.spot(u, t), 0);
                    let cover = (2.2 * fur.many * fur.long * fur.wide).min(0.75);
                    rough += look.rough + (0.7 - look.rough) * cover;
                    (p, look.colour.lerp(fur.colour * 0.45, cover))
                })
                .collect();
            c.sheet(
                across,
                rows,
                &grid,
                |k| b.body.form(at(k).0, at(k).1).1,
                [rough / grid.len() as f32, 0.0],
                |_| lone(b.body.bone),
            );
            c.close(across, rows);
        }
        if close {
            // So many hairs that it can be drawn, and those a little thicker.
            let some = self.hairs(&bits, 0.02).len() as f32 / 0.02;
            let share = (12_000.0 / some.max(1.0)).min(1.0);
            let thick = share.powf(-0.36).min(3.2);
            for h in self.hairs(&bits, share) {
                let run = h.way[3] - h.way[0];
                let x = run.cross(vec3(0.3, 0.9, 0.2)).normalize_or(Vec3::X) * h.wide * thick;
                let grid = [
                    (h.way[0] - x, h.colour * 0.7),
                    (h.way[0] + x, h.colour * 0.7),
                    (h.way[2] - x * 0.6, h.colour),
                    (h.way[2] + x * 0.6, h.colour),
                    (h.way[3] - x * 0.06, h.colour * 1.15),
                    (h.way[3] + x * 0.06, h.colour * 1.15),
                ];
                let out = x.cross(run);
                c.sheet(1, 2, &grid, |_| out, [0.5, -1.0], |_| lone(h.bone));
            }
        }
        for (e, at, gaze, [ball, seen]) in self.eyes(&bits) {
            c.eye(e.who, 0, at, [gaze * ball, Vec3::Y], seen / ball);
        }
        c.done(&[Vec3::ZERO; BONES])
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ALL, Hold};
    use super::*;

    #[test]
    fn they_are_whole_and_stand_on_their_feet() {
        for plan in ALL {
            let ground = |x: f32, z: f32| 0.03 * plan.high * (x * 0.4 / plan.high).sin() + 0.01 * z;
            let hold = Hold::at_ease(plan, &ground);
            let pose = plan.pose(&hold);
            assert_eq!(pose.joints.len(), BONES);
            for (i, foot) in hold.feet.iter().enumerate() {
                let (q, at) = pose.joints[leg(i % 4, i / 4) + 5];
                let toe = plan.legs[i % 4].links[5];
                let end = (at + q * Vec3::Z * toe.long * 0.001) * 1000.0;
                let foot = *foot + Vec3::Y * toe.high;
                assert!(
                    end.distance(foot) < 0.01 * plan.high,
                    "{}: foot {i} at {end}",
                    plan.name
                );
            }
            for near in [Near::Close, Near::Far] {
                let body = plan.grow(near);
                println!("{}: {} faces", plan.name, body.indices.len() / 3);
                assert_eq!(body.rest.len(), BONES);
                assert_eq!(body.eyes.len(), 8);
                let n = body.vertices.len() as u32;
                assert!(body.indices.iter().all(|&i| i < n));
                assert!(
                    body.vertices
                        .iter()
                        .all(|v| v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite())
                );
                // It rests on nothing but its feet.
                let low = body
                    .posed(&pose)
                    .iter()
                    .map(|p| p.0.y)
                    .fold(f32::MAX, f32::min);
                assert!(low > -0.0002 * plan.high, "{}: {low}", plan.name);
            }
        }
    }
}
