//! A snake for a game: one skin on some fifty bones. Close by every scale is
//! there; far off a plain tube wears their colours.

use super::head::Gape;
use super::{Head, Part, Place, Plan, Spine};
use crate::coat::smooth;
use crate::decapod::{Look, Near};
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec3, vec2, vec3};
use std::f32::consts::TAU;

/// The head, all of it but the lower jaw.
pub const HEAD: usize = 0;
/// So many joints from the neck to the end of the tail, after the head.
pub const JOINTS: usize = 48;
pub const JAW: usize = JOINTS + 1;
pub const FANGS: usize = JOINTS + 2;
/// The stem of the tongue, and its fork.
pub const TONGUE: usize = JOINTS + 3;
pub const FORK: usize = JOINTS + 4;
pub const RATTLE: usize = JOINTS + 5;
/// The ribs of a hood: so many on its left, then on its right.
pub const HOOD: usize = JOINTS + 6;
pub const RIBS: usize = 8;
pub const BONES: usize = HOOD + 2 * RIBS;

/// Along the tongue, where the fork begins.
const SPLIT: f32 = 0.55;

fn lone(bone: usize) -> Held {
    ([bone as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

fn pair(a: usize, b: usize, k: f32) -> Held {
    ([a as u8, b as u8, 0, 0], [1.0 - k, k, 0.0, 0.0])
}

impl Plan {
    fn neck(&self) -> f32 {
        0.98 * self.skull.long
    }

    /// How far behind the snout joint `i` of the spine is.
    #[must_use]
    pub fn joint(&self, i: usize) -> f32 {
        self.neck() + (self.end() - self.neck()) * i as f32 / (JOINTS - 1) as f32
    }

    fn held(&self, s: f32) -> Held {
        let x = (s - self.neck()) / (self.end() - self.neck()) * (JOINTS - 1) as f32;
        if x <= 0.0 {
            return lone(HEAD);
        }
        let i = (x as usize).min(JOINTS - 2);
        pair(i + 1, i + 2, (x - i as f32).clamp(0.0, 1.0))
    }

    /// How far behind the snout rib `i` of the hood is.
    fn rib(&self, i: usize) -> f32 {
        let [from, to, ..] = self.hood;
        from + (to - from) * i as f32 / (RIBS - 1) as f32
    }

    /// The same for a place that may be on the hood.
    fn winged(&self, p: Vec3) -> Held {
        let s = -p.z;
        let own = self.held(s);
        let wing = self.spread(s);
        if wing == 0.0 {
            return own;
        }
        let z = self.size(s).x;
        let out = smooth(0.30, 0.75, p.x.abs() / (z + wing)) * (2.0 * wing / z).min(1.0);
        let [from, to, ..] = self.hood;
        let x = (s - from) / (to - from) * (RIBS - 1) as f32;
        let i = (x as usize).min(RIBS - 2);
        let f = x - i as f32;
        let rib = HOOD + i + if p.x < 0.0 { RIBS } else { 0 };
        let ([a, b, ..], [c, d, ..]) = own;
        (
            [a, b, rib as u8, rib as u8 + 1],
            [c * (1.0 - out), d * (1.0 - out), out * (1.0 - f), out * f],
        )
    }

    fn dye(&self, part: Part, t: f32, p: Vec3) -> Look {
        (self.paint)(&Place {
            part,
            nth: 0,
            s: -p.z,
            t: 0.0,
            v: 0.0,
            on: vec2(0.0, t),
            own: 0.5,
            p,
            mid: p,
        })
    }

    /// Where the bones start, on the straight animal in millimetres.
    fn rest(&self, head: &Head) -> Vec<Vec3> {
        let full = Gape {
            tongue: 1.0,
            ..Gape::default()
        };
        let mut all = vec![vec3(0.0, 0.0, -self.neck())];
        all.extend((0..JOINTS).map(|i| vec3(0.0, 0.0, -self.joint(i))));
        all.push(head.hinge());
        all.push(head.fang_root(1.0) * vec3(0.0, 1.0, 1.0));
        all.push(head.tongue(0.0, &full).0);
        all.push(head.tongue(SPLIT, &full).0);
        all.push(vec3(0.0, 0.0, -self.end()));
        for side in [1.0f32, -1.0] {
            all.extend((0..RIBS).map(|i| {
                let s = self.rib(i);
                vec3(0.45 * self.size(s).x * side, 0.0, -s)
            }));
        }
        all
    }

    /// A body for a game, in metres, on the bones that [`Spine::pose`] sets.
    #[must_use]
    pub fn grow(&'static self, near: Near) -> Body {
        let mut c = Clay::default();
        let head = Head::new(self);
        let mm = self.skull.long;
        let close = near == Near::Close;
        let (from, end) = (0.86 * mm, self.end());

        // The skin of the trunk. Far off it wears the colours of the scales.
        let (across, rows) = if close { (24, 190) } else { (20, 220) };
        let body = (self.vent * self.long - mm) / self.plates[0] as f32;
        let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
            .map(|k| {
                let v = (k % (across + 1)) as f32 / across as f32 - 0.5;
                let s = from + (end - from) * (k / (across + 1)) as f32 / rows as f32;
                let (p, look) = self.hide(s, v);
                if close {
                    return (p, look.colour);
                }
                let part = if v.abs() > 0.5 - super::leaf::BELLY {
                    Part::Plate
                } else {
                    Part::Leaf
                };
                let mut colour = Vec3::ZERO;
                for (own, on) in [(0.2, 0.45), (0.5, 0.7), (0.8, 0.9)] {
                    colour += (self.paint)(&Place {
                        part,
                        nth: (s / body) as usize,
                        s,
                        t: s / self.long,
                        v,
                        on: vec2(0.3, on),
                        own,
                        p,
                        mid: p,
                    })
                    .colour
                        / 3.0;
                }
                (p, colour)
            })
            .collect();
        c.sheet(
            across,
            rows,
            &grid,
            |k| vec3(grid[k].0.x, grid[k].0.y, 0.0),
            [0.55, 0.0],
            |k| self.winged(grid[k].0),
        );
        c.close(across, rows);

        if close {
            let leaves = self.leaves(0.93 * mm);
            let small = leaves.len() > 9000;
            for leaf in &leaves {
                let plate = leaf.part == Part::Plate;
                let (nx, ys): (usize, &[f32]) = if plate {
                    (6, &[0.0, 0.7, 1.0])
                } else if small {
                    (2, &[0.10, 0.55, 0.97])
                } else {
                    (2, &[0.0, 0.45, 0.80, 0.98])
                };
                let mut rough = 0.0;
                let grid: Vec<(Vec3, Vec3)> = ys
                    .iter()
                    .flat_map(|&y| (0..=nx).map(move |i| (i as f32 / nx as f32 * 2.0 - 1.0, y)))
                    .map(|(x, y)| {
                        let (p, look) = leaf.at(self, x, y);
                        rough += look.rough;
                        (p, look.colour)
                    })
                    .collect();
                let n = self.out(leaf.s.min(end), leaf.v).1;
                let held = self.winged(self.skin(leaf.s.min(end), leaf.v));
                c.sheet(
                    nx,
                    ys.len() - 1,
                    &grid,
                    |_| n,
                    [rough / grid.len() as f32, 0.0],
                    // Each stays stiff: it turns with the skin at its root.
                    |k| if plate { self.winged(grid[k].0) } else { held },
                );
            }
        }
        self.face(&mut c, &head, close);
        self.mouth(&mut c, &head, close);
        if self.rattle.0 > 0 {
            let (across, rows) = if close {
                (18, 8 * self.rattle.0)
            } else {
                (8, 2 * self.rattle.0)
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (p, look) = self.buttons(
                        (k % (across + 1)) as f32 / across as f32,
                        (k / (across + 1)) as f32 / rows as f32,
                    );
                    (p, look.colour)
                })
                .collect();
            let out = |k: usize| vec3(grid[k].0.x, grid[k].0.y, 0.0);
            c.sheet(across, rows, &grid, out, [0.5, 0.0], |_| lone(RATTLE));
            c.close(across, rows);
        }
        for side in [1.0f32, -1.0] {
            let (at, gaze, [ball, seen]) = head.ball(side);
            c.eye(
                self.eye,
                HEAD as u8,
                at,
                [gaze * ball, Vec3::Z],
                seen / ball,
            );
        }
        c.done(&self.rest(&head))
    }

    /// Upper head and lower jaw, each with its own edge at the lips.
    fn face(&self, c: &mut Clay, head: &Head, close: bool) {
        let mm = self.skull.long;
        let (per, rows) = if close { (13, 150) } else { (2, 26) };
        for (a, z) in [(-4.0f32, 4.0f32), (4.0, 6.0), (-6.0, -4.0)] {
            let across = (z - a) as usize * per;
            let at = |k: usize| {
                let u = a + (z - a) * (k % (across + 1)) as f32 / across as f32;
                (Head::net(rows, k / (across + 1)), u)
            };
            let side = |u: f32| if u < 0.0 { -1.0 } else { 1.0 };
            let mut rough = 0.0;
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (far, u) = at(k);
                    let (p, look) = head.skin(far, u.abs(), side(u));
                    rough += look.rough;
                    (p, look.colour)
                })
                .collect();
            let out = |k: usize| {
                let (far, u) = at(k);
                if far < 0.012 {
                    Vec3::Z
                } else {
                    self.out(far * mm, u / 12.0).1
                }
            };
            let lower = a != -4.0;
            c.sheet(
                across,
                rows,
                &grid,
                out,
                [rough / grid.len() as f32, 0.0],
                |k| {
                    let (far, u) = at(k);
                    if lower {
                        let w = head.jaw(far, u.abs().max(4.0001));
                        if w > 0.0 {
                            return pair(HEAD, JAW, w);
                        }
                    }
                    self.held(far * mm)
                },
            );
        }
    }

    /// What is seen when it opens: lining, fangs and tongue.
    fn mouth(&self, c: &mut Clay, head: &Head, close: bool) {
        let corner = self.skull.corner + 0.02;
        let (across, rows) = if close { (10, 24) } else { (3, 6) };
        for roof in [true, false] {
            for side in [1.0f32, -1.0] {
                let far = |k: usize| corner * (k / (across + 1)) as f32 / rows as f32;
                let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                    .map(|k| {
                        let w = (k % (across + 1)) as f32 / across as f32;
                        let (p, look) = head.lining(far(k), w, side, roof);
                        (p, look.colour)
                    })
                    .collect();
                let out = if roof { Vec3::NEG_Y } else { Vec3::Y };
                c.sheet(
                    across,
                    rows,
                    &grid,
                    |_| out,
                    [0.25, 0.0],
                    |k| {
                        if roof {
                            lone(HEAD)
                        } else {
                            pair(
                                HEAD,
                                JAW,
                                head.floor(far(k), (k % (across + 1)) as f32 / across as f32),
                            )
                        }
                    },
                );
            }
        }
        if self.skull.fang > 0.0 {
            let (across, rows) = if close { (8, 10) } else { (3, 3) };
            for side in [1.0f32, -1.0] {
                let at = |k: usize, u: f32| {
                    head.fang((k / (across + 1)) as f32 / rows as f32, u, side, 1.0)
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                    .map(|k| {
                        let p = at(k, (k % (across + 1)) as f32 / across as f32);
                        (p, self.dye(Part::Tooth, 0.5, p).colour)
                    })
                    .collect();
                let out = |k: usize| grid[k].0 - 0.5 * (at(k, 0.25) + at(k, 0.75));
                c.sheet(across, rows, &grid, out, [0.20, 0.0], |_| lone(FANGS));
            }
        }
        let full = Gape {
            tongue: 1.0,
            ..Gape::default()
        };
        let dye = |t: f32| self.dye(Part::Tongue, t, Vec3::ZERO).colour;
        let (across, rows) = if close { (6, 24) } else { (3, 8) };
        for side in [1.0f32, -1.0] {
            let place = |k: usize| {
                let t = (k / (across + 1)) as f32 / rows as f32;
                let u = (k % (across + 1)) as f32 / across as f32 * TAU;
                (t, head.prong(t, u, side, &full))
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| (place(k).1.0, dye(place(k).0)))
                .collect();
            c.sheet(
                across,
                rows,
                &grid,
                |k| place(k).1.1,
                [0.25, 0.0],
                |k| {
                    let k = ((place(k).0 - SPLIT + 0.15) / 0.3).clamp(0.0, 1.0);
                    pair(TONGUE, FORK, k)
                },
            );
        }
    }
}

impl Spine {
    /// The bones of [`Plan::grow`] for a snake that lies like this; `buzz`
    /// turns the rattle to its left or right, in radians.
    #[must_use]
    pub fn pose(&self, plan: &'static Plan, gape: &Gape, buzz: f32) -> Pose {
        let head = Head::new(plan);
        self.pose_with(&head, gape, buzz)
    }

    /// The same for one whose head is at hand, which is much quicker.
    #[must_use]
    pub fn pose_with(&self, head: &Head, gape: &Gape, buzz: f32) -> Pose {
        let plan = head.plan();
        let rest = plan.rest(head);
        let (at, q) = self.frame(plan.neck());
        let on = |p: Vec3| at + q * (p - rest[HEAD]);
        let mut joints = vec![(q, at)];
        joints.extend((0..JOINTS).map(|i| {
            let (p, q) = self.frame(plan.joint(i));
            (q, p)
        }));
        joints.push((q * Quat::from_rotation_x(gape.jaw), on(rest[JAW])));
        joints.push((
            q * Quat::from_rotation_x((1.0 - gape.fang) * 1.35),
            on(rest[FANGS]),
        ));
        // The tongue lies on the floor of the mouth and slides out over it.
        let long = plan.skull.tongue.x * plan.skull.long;
        let away = 1.0 - gape.tongue;
        let back = Quat::from_rotation_x(gape.jaw);
        let wave = 0.35 * (gape.time * 17.0).sin() * gape.tongue;
        let bend = plan.skull.tongue.z;
        let stem = q * back * Quat::from_rotation_x(0.5 * bend * away - 0.4 * wave);
        let root = head.opened(rest[TONGUE] - Vec3::Z * 1.15 * long * away, 1.0, gape);
        joints.push((stem, on(root)));
        joints.push((
            stem * Quat::from_rotation_x(bend * away - wave),
            on(root) + stem * (rest[FORK] - rest[TONGUE]),
        ));
        let (p, q) = self.frame(plan.end());
        joints.push((q * Quat::from_rotation_y(buzz), p));
        // Folded, the ribs lie back within the neck.
        let fold = 1.0 - gape.hood;
        for (k, r) in rest[HOOD..].iter().enumerate() {
            let side = if k < RIBS { 1.0 } else { -1.0 };
            let (at, q) = self.frame((-r.z).max(plan.neck()));
            let on = vec3(r.x - 0.92 * fold * side * plan.spread(-r.z), 0.0, 0.0);
            joints.push((q * Quat::from_rotation_z(-0.25 * fold * side), at + q * on));
        }
        for (_, p) in &mut joints {
            *p *= 0.001;
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ALL;
    use super::*;

    #[test]
    fn they_are_whole_and_lie_as_told() {
        for plan in ALL {
            // It lies in waves, one end a little raised.
            let line: Vec<Vec3> = (0..=80)
                .map(|i| {
                    let t = i as f32 / 80.0;
                    let x = 0.06 * plan.long * (t * 14.0).sin();
                    vec3(x, 30.0 * (1.0 - t), -0.9 * plan.long * t)
                })
                .collect();
            let lies = Spine::laid(plan, &line, &[], &|_, _| 0.0);
            let gape = Gape {
                jaw: 0.8,
                fang: 1.0,
                tongue: 0.6,
                time: 0.3,
                hood: 1.0,
            };
            for near in [Near::Close, Near::Far] {
                let body = plan.grow(near);
                println!(
                    "{}: {} vertices, {} faces",
                    plan.name,
                    body.vertices.len(),
                    body.indices.len() / 3
                );
                assert_eq!(body.rest.len(), BONES);
                assert_eq!(body.eyes.len(), 2);
                let n = body.vertices.len() as u32;
                assert!(body.indices.iter().all(|&i| i < n));
                for v in &body.vertices {
                    assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
                    assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                }
                let pose = lies.pose(plan, &gape, 0.1);
                assert_eq!(pose.joints.len(), BONES);
                // Bones carry the skin where the line itself would put it.
                let posed = body.posed(&pose);
                let trunk = |v: &crate::flesh::Vertex| {
                    v.pos.z < -0.0015 * plan.skull.long && v.pos.z > -0.001 * plan.end()
                };
                for (v, p) in body.vertices.iter().zip(&posed).filter(|(v, _)| trunk(v)) {
                    let want = lies.put(plan, v.pos * 1000.0) * 0.001;
                    let off = p.0.distance(want) * 1000.0;
                    let wide = plan.size(-v.pos.z * 1000.0).x;
                    assert!(off < 0.25 * wide + 1.0, "{}: {off} mm away", plan.name);
                }
            }
        }
    }
}
