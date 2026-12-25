//! The leopard shark without its skin: folded muscle, or with its left side
//! opened skeleton, gills, organs, vessels and nerves.
//!
//! It has no bone at all: skull, jaws, spine and fins are gristle, and no
//! ribs guard the belly. Fins stand on rods of gristle and fine horny rays.
//! Five gills each open by a slit of their own. No bladder of gas: a great
//! oily liver of two lobes holds it up. The gut is short, but its lining winds
//! through it like a stair, and a small finger at its end sheds salt. Placed
//! after what sharks have in common, not after a dissection of this one; the
//! number of turns and of the pieces of its spine is a guess.
//! Places are thousandths of its length.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi_inside::{Fillet, comb, fillet};
use crate::hummingbird_inside::{BONE, Clay, DEEP, RED, SOFT};
use crate::trace::Tri;
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::{along, noise};
use foreplay_fauna::hammerhead::Hammer;
use foreplay_fauna::leopard::{BALL, Blade, LOOK, fins, flank};
use foreplay_fauna::shark::Shark;
use std::f32::consts::{PI, TAU};

/// Gristle: cool and milky.
const PEARL: Vec3 = vec3(0.50, 0.53, 0.50);
const HORN: Vec3 = vec3(0.60, 0.45, 0.20);

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// The kin whose inside is shown. Every place below is one of the leopard
/// shark; it is carried to the same place between belly and back, middle and
/// flank of the other.
pub struct Kin {
    plan: Option<&'static Shark>,
    /// Top, bottom and half the width at every thousandth, of the leopard
    /// shark and of its kin.
    shape: [Vec<[f32; 3]>; 2],
    swim: fn(Vec3) -> Vec3,
}

const SAME: &[[f32; 2]] = &[[0.0, 0.0], [1000.0, 1000.0]];

fn cut(shape: &[[f32; 3]], x: f32) -> [f32; 3] {
    let x = x.clamp(0.0, 999.9);
    let (i, t) = (x as usize, x.fract());
    [0, 1, 2].map(|k| shape[i][k] + (shape[i + 1][k] - shape[i][k]) * t)
}

impl Kin {
    pub fn leopard() -> Self {
        let shape: Vec<[f32; 3]> = (0..=1000)
            .map(|i| {
                let x = (i as f32 * 0.001).clamp(0.001, 0.999);
                let at = |a: f32| flank(x, a, 1.0).0 * 1000.0;
                [at(1.0).y, at(0.0).y, at(0.5).z]
            })
            .collect();
        Self {
            plan: None,
            shape: [shape.clone(), shape],
            swim: crate::leopard::swim,
        }
    }

    pub fn of(plan: &'static Shark) -> Self {
        let own = (0..=1000)
            .map(|i| {
                // Its hull ends in the tail, which goes on.
                let x = (i as f32 * 0.001).clamp(0.001, plan.end() - 0.012);
                let at = |a: f32| plan.hull(x, a) * 1000.0;
                let (top, low) = (at(1.0).y, at(0.0).y);
                let far = i as f32 * 0.001;
                // The spine bends up into the upper lobe, under its front edge.
                let lobe = along(plan.lobe(), far) * 1000.0 - 14.0;
                let mid = 0.5 * (top + low);
                let up = (lobe - mid) * smooth(plan.end() - 0.075, plan.end() + 0.005, far);
                let wide = match plan.hammer {
                    // Its skull and throat lie between the wings.
                    Some(_) if x < 0.13 => along(plan.wide, x) * 1000.0,
                    _ => at(0.5).z,
                };
                [top + up, low + up, wide.max(3.0)]
            })
            .collect();
        Self {
            plan: Some(plan),
            shape: [Self::leopard().shape[0].clone(), own],
            swim: crate::shark::swim,
        }
    }

    fn put(&self, map: &[[f32; 2]], p: Vec3) -> Vec3 {
        if self.plan.is_none() {
            return (self.swim)(p * 0.001) * 1000.0;
        }
        let x = along(map, p.x);
        let [top, low, wide] = cut(&self.shape[0], p.x);
        let [up, down, out] = cut(&self.shape[1], x);
        let s = (p.y - 0.5 * (top + low)) / (0.5 * (top - low));
        let q = vec3(
            x,
            0.5 * (up + down) + 0.5 * (up - down) * s,
            p.z / wide * out,
        );
        (self.swim)(q * 0.001) * 1000.0
    }

    fn parts(&self) -> &'static [[f32; 2]] {
        self.plan.map_or(SAME, |p| p.parts)
    }

    fn w(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.put(self.parts(), vec3(x, y, z))
    }

    /// The same for what lies in the throat.
    fn g(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.put(self.plan.map_or(SAME, |p| p.throat), vec3(x, y, z))
    }

    /// How much stouter it is there, `x` along itself.
    fn fat(&self, x: f32) -> f32 {
        if self.plan.is_none() {
            return 1.0;
        }
        let map = self.parts();
        let k = map.partition_point(|m| m[1] < x).clamp(1, map.len() - 1);
        let ([a, p], [b, q]) = (map[k - 1], map[k]);
        let girth = |s: &[[f32; 3]], x: f32| {
            let [top, low, wide] = cut(s, x);
            top - low + 2.0 * wide
        };
        let own = girth(&self.shape[1], x);
        (own / girth(&self.shape[0], a + (b - a) * (x - p) / (q - p))).clamp(0.6, 2.4)
    }

    fn section(&self, x: f32) -> [f32; 3] {
        cut(&self.shape[0], x)
    }

    /// Height of the spine.
    fn chord(&self, x: f32) -> f32 {
        let [top, low, _] = self.section(x);
        low + (top - low) * (0.66 - 0.10 * smooth(500.0, 800.0, x))
    }

    /// A place under its own skin.
    fn wall(&self, x: f32, s: f32, deep: f32) -> Vec3 {
        let [top, low, wide] = cut(&self.shape[1], x);
        let deep = deep.min((top - low) * 0.2).min(wide * 0.5);
        let z = (wide - deep) * (1.0 - s * s).max(0.0).sqrt().powf(0.8);
        vec3(x, (top + low) * 0.5 + ((top - low) * 0.5 - deep) * s, z)
    }
}

/// Clay as thick as the shark that it is put into.
struct Cut<'a> {
    clay: Clay<'a>,
    kin: &'a Kin,
}

impl Cut<'_> {
    fn rod(&mut self, kind: u16, colour: Vec3, way: &[Vec3], size: impl Fn(f32) -> f32) {
        let fat: Vec<f32> = way.iter().map(|p| self.kin.fat(p.x)).collect();
        let last = (way.len() - 1) as f32;
        self.clay.rod(kind, colour, way, |t| {
            let x = (t.clamp(0.0, 1.0) * last).min(last - 0.001);
            let i = x as usize;
            size(t) * (fat[i] + (fat[i + 1] - fat[i]) * x.fract())
        });
    }

    fn bone(&mut self, a: Vec3, z: Vec3, thick: f32) {
        self.clay.bone(a, z, thick * self.kin.fat(a.x));
    }

    fn meat(&mut self, colour: Vec3, way: &[Vec3], thick: f32) {
        self.clay.meat(colour, way, thick * self.kin.fat(way[0].x));
    }

    fn egg(&mut self, kind: u16, colour: Vec3, at: Vec3, half: [Vec3; 3], bumps: f32) {
        let fat = self.kin.fat(at.x);
        self.clay
            .egg(kind, colour, at, half.map(|h| h * fat), bumps);
    }
}

pub fn build(tris: &mut Vec<Tri>, kin: &Kin, deep: bool) {
    let mut c = Cut {
        clay: Clay { tris, mm: 0.001 },
        kin,
    };
    skeleton(&mut c, kin);
    rays(&mut c.clay, kin, deep);
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        head(&mut c, kin, s, open);
        if let Some(plan) = kin.plan {
            jaws(&mut c.clay, kin, plan, s, open);
            if let Some(h) = plan.hammer {
                hammer(&mut c.clay, kin, plan, h, s);
            }
        }
        if !open {
            let front =
                |s: f32| 204.0 - 106.0 * smooth(0.12, 0.60, s) - 6.0 * smooth(-0.3, -0.9, s);
            fillet(
                &mut c.clay,
                s,
                &Fillet {
                    wall: &|x, s, deep| kin.wall(x, s, deep),
                    high: &|x| {
                        let [top, low, _] = cut(&kin.shape[1], x);
                        top - low
                    },
                    swim: &kin.swim,
                    from: &|s| along(kin.parts(), front(s)),
                    to: kin.plan.map_or(972.0, |p| p.end() * 1000.0 - 14.0),
                    step: 9.2,
                    fold: 24.0,
                    deep: 2.2,
                    red: 4.6,
                    flesh: if kin.plan.is_some() {
                        vec3(0.33, 0.070, 0.055)
                    } else {
                        vec3(0.56, 0.215, 0.165)
                    },
                },
            );
        }
    }
    gills(&mut c, kin, deep);
    if deep {
        organs(&mut c, kin);
    }
}

/// Jaws of a hunter, along its own lips; its teeth are those of its portrait.
fn jaws(c: &mut Clay, kin: &Kin, plan: &Shark, s: f32, open: bool) {
    let m = &plan.mouth;
    let q = |x: f32, a: f32, deep: f32| {
        let p = plan.hull(x, a) - plan.out(x, a) * deep;
        (kin.swim)(p * vec3(1.0, 1.0, s)) * 1000.0
    };
    for jaw in 0..2 {
        let line: Vec<Vec3> = (0..=16)
            .map(|i| {
                let a = m.corner.y * i as f32 / 16.0;
                let lips = plan.lips(a);
                q(
                    lips[jaw] + if jaw == 0 { -0.0035 } else { 0.0065 },
                    a,
                    0.0085,
                )
            })
            .chain((1..=5).map(|i| {
                // On to the joint behind the corner.
                let t = i as f32 / 5.0;
                let up = if jaw == 0 { 0.05 } else { -0.02 };
                q(
                    m.corner.x + 0.030 * t,
                    m.corner.y + up * t,
                    0.0085 + 0.004 * t,
                )
            }))
            .collect();
        let size = m.tall * 1000.0;
        c.rod(BONE, PEARL, &line, |t| {
            size * (0.34 + 0.22 * (t * PI).sin() + 0.16 * smooth(0.85, 1.0, t))
        });
    }
    // The bar that hangs them from the skull.
    let joint = q(m.corner.x + 0.030, m.corner.y + 0.01, 0.012);
    c.bone(q(m.corner.x + 0.026, 0.62, 0.030), joint, m.tall * 640.0);
    // The wall of the throat squeezes in rings, up to the first gill.
    let first = plan.gills[0] - 0.008;
    let from = m.corner.x + 0.030;
    let count = ((first - from) / 0.0062) as usize;
    for k in 0..if open { 0 } else { count } {
        let x = from + (first - from) * (k as f32 + 0.5) / count as f32;
        let line: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                q(x - 0.012 * (t * PI).sin(), 0.70 - 0.60 * t, 0.0060)
            })
            .collect();
        c.meat(RED * (1.15 + 0.07 * (k % 3) as f32), &line, 4.6);
    }
    // What shuts them: a fan from the cheek to the lower jaw.
    for k in 0..9 {
        let t = k as f32 / 8.0;
        let x = m.corner.x - 0.018 + 0.040 * t;
        c.meat(
            if k % 3 == 1 { DEEP * 1.5 } else { RED * 1.35 },
            &[
                q(x - 0.006, 0.66 - 0.05 * t, 0.012),
                q(x + 0.004, 0.50, 0.0045),
                q(x + 0.006 * (1.0 - t), 0.30 - 0.03 * t, 0.007),
            ],
            m.tall * 640.0,
        );
    }
}

/// The skull of a hammerhead, drawn out to its eyes: a flat plate along the
/// front edge to the cup of the nose, a bar behind it round the eye, and
/// between them the nerves that smell and see and the canals that feel.
fn hammer(c: &mut Clay, kin: &Kin, plan: &Shark, h: &Hammer, s: f32) {
    // `k` from the front edge 0 to the rear edge 1, `z` out, `up` in shares of
    // half its thickness.
    let q = |k: f32, z: f32, up: f32| {
        let lead = along(h.lead, z);
        let rear = along(h.rear, z).min(0.072);
        let y = along(h.high, z) + along(h.thick, z) * up;
        (kin.swim)(vec3(lead + (rear - lead) * k, y, z * s)) * 1000.0
    };
    let nose = h.nose - 0.004;
    let plate = |u: f32, v: f32| {
        let z = 0.004 + (nose - 0.004) * u;
        let a = v * TAU;
        let ragged = 0.03 * noise(vec2(z * 160.0, 2.0));
        let wide = 0.155 - 0.05 * (u * PI).sin() + ragged;
        q(0.27 + wide * a.cos(), z, 0.10 + 0.46 * a.sin()) * 0.001
    };
    sheet(c.tris, BONE, 160, 60, |u, v| {
        let n = bent(plate, u.clamp(0.004, 0.996), v);
        let mid = q(0.27, 0.004 + (nose - 0.004) * u, 0.10) * 0.001;
        let n = if n.dot(plate(u, v) - mid) < 0.0 {
            -n
        } else {
            n
        };
        corner(plate(u, v), n, PEARL)
    });
    let bar: Vec<Vec3> = (0..=20)
        .map(|i| {
            let t = i as f32 / 20.0;
            let round = smooth(0.74, 1.0, t);
            q(
                0.80 - 0.10 * (t * PI).sin() - 0.10 * round,
                0.016 + 0.096 * t.powf(0.94),
                0.10,
            )
        })
        .collect();
    c.rod(BONE, PEARL, &bar, |t| {
        3.9 - 1.0 * t + 0.8 * smooth(0.85, 1.0, t)
    });
    for (z, thick) in [(0.030f32, 2.2f32), (0.060, 1.9), (nose - 0.003, 2.4)] {
        c.rod(
            BONE,
            PEARL * 0.96,
            &[q(0.40, z, 0.10), q(0.58, z + 0.002, 0.22), q(0.72, z, 0.10)],
            |_| thick,
        );
    }
    // The cup of the nose, with its leaves.
    let cup = q(0.26, h.nose, -0.10);
    c.egg(
        BONE,
        PEARL,
        cup,
        [Vec3::X * 7.5, Vec3::Y * 5.6, Vec3::Z * 8.5],
        0.05,
    );
    // Smell and sight run home side by side.
    for (k, up, colour, thick, end) in [
        (0.47f32, 0.30f32, NERVE, 1.7f32, h.nose - 0.004),
        (0.60, 0.34, NERVE * 0.94, 1.5, 0.114),
        (0.54, -0.20, ARTERY, 1.0, 0.112),
        (0.66, -0.16, VEIN, 1.1, 0.112),
    ] {
        let line: Vec<Vec3> = (0..=16)
            .map(|i| {
                let t = i as f32 / 16.0;
                let sway = 0.02 * (t * 9.0 + k * 20.0).sin();
                q(k + sway, 0.012 + (end - 0.012) * t, up)
            })
            .collect();
        c.rod(SOFT, colour, &line, |_| thick);
    }
    // Straps from the eye to the skull behind it, which turn the eye.
    let eye = plan.eyes()[0];
    for i in 0..6 {
        let a = i as f32 / 6.0 * TAU;
        let rim = eye + vec3(a.cos(), a.sin(), -0.55) * plan.ball * 0.80;
        let rim = (kin.swim)(rim * vec3(1.0, 1.0, s)) * 1000.0;
        c.meat(
            RED * 1.3,
            &[
                q(0.62, 0.103, 0.10),
                rim.lerp(q(0.55, 0.108, 0.1), 0.4),
                rim,
            ],
            1.7,
        );
    }
    // Thin muscle over and under the rear half, spread like a fan.
    for face in [1.0f32, -1.0] {
        for i in 0..15 {
            let t = i as f32 / 14.0;
            let z = 0.030 + 0.080 * t;
            let from = q(0.60 + 0.02 * face, 0.55 * z + 0.004, face * 0.62);
            let mid = q(0.72, 0.80 * z + 0.002, face * 0.74);
            let tint = if i % 3 == 1 { DEEP * 1.5 } else { RED * 1.3 };
            c.meat(tint, &[from, mid, q(0.93, z, face * 0.42)], 2.1);
        }
    }
    // Canals of clear jelly that feel the heartbeat of a ray under the sand.
    for i in 0..46 {
        let t = (i as f32 + 0.5) / 46.0;
        let luck = noise(vec2(i as f32 * 3.7, 5.0));
        let z = 0.010 + 0.098 * t;
        let from = q(0.50, 0.86 * z, -0.45);
        let to = q(0.17 + 0.10 * luck.abs(), z + 0.003 * luck, -0.60);
        c.rod(
            SOFT,
            vec3(0.62, 0.66, 0.62),
            &[from, from.lerp(to, 0.5), to],
            |t| 0.75 - 0.3 * t,
        );
    }
}

fn skeleton(c: &mut Cut, kin: &Kin) {
    // Hourglasses of gristle with a plate on every joint.
    let count = kin.plan.map_or(132, |p| p.links);
    let (from, to) = (116.0f32, 984.0f32);
    for i in 0..count {
        let g = |t: f32| from + (to - from) * (i as f32 + t) / count as f32;
        let (a, b) = (g(0.03), g(0.94));
        let m = (a + b) * 0.5;
        let [top, low, _] = kin.section(m);
        let y = kin.chord(m);
        let thick = 5.4 * smooth(1000.0, 560.0, m).max(0.16) * smooth(80.0, 180.0, m).max(0.75);
        let (p, q) = (kin.w(a, kin.chord(a), 0.0), kin.w(b, kin.chord(b), 0.0));
        c.rod(BONE, PEARL, &[p, p.lerp(q, 0.5), q], |t| {
            thick * (0.66 + 0.34 * (2.0 * t - 1.0).powi(2))
        });
        let up = (top - y).min(24.0) * 0.42;
        c.rod(
            BONE,
            PEARL * 0.94,
            &[
                kin.w(m - 1.0, y + thick * 0.6, 0.0),
                kin.w(m + 1.0, y + up * 0.6, 0.0),
                kin.w(m + 3.5, y + up, 0.0),
            ],
            |t| 2.6 * (1.0 - 0.6 * t) * smooth(1000.0, 700.0, m).max(0.35),
        );
        if m > 600.0 {
            let down = (y - low) * 0.62;
            c.rod(
                BONE,
                PEARL * 0.94,
                &[
                    kin.w(m - 1.0, y - thick * 0.6, 0.0),
                    kin.w(m + 2.0, y - down * 0.6, 0.0),
                    kin.w(m + 5.0, y - down, 0.0),
                ],
                |t| 2.3 * (1.0 - 0.6 * t) * smooth(1000.0, 700.0, m).max(0.35),
            );
        }
    }
    for (dy, colour, thick) in [
        (7.0f32, NERVE, 1.9f32),
        (-7.5, ARTERY, 2.3),
        (-11.5, VEIN, 2.3),
    ] {
        let line: Vec<Vec3> = (0..=30)
            .map(|i| {
                let x = 122.0 + 820.0 * i as f32 / 30.0;
                kin.w(
                    x,
                    kin.chord(x) + dy * smooth(1000.0, 600.0, x).max(0.3),
                    0.0,
                )
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| thick * (1.0 - 0.7 * t));
    }
}

/// Fins: rods of gristle at the root, horny rays to the rim.
fn rays(c: &mut Clay, kin: &Kin, deep: bool) {
    let mut put = |side: Option<f32>, tail: bool, breast: bool, f: &Blade| {
        if deep && side == Some(1.0) && breast {
            // The near breast fin would hide the heart.
            return;
        }
        let at = |u: f32, v: f32| (kin.swim)((f.at(1.0, u, v) + f.at(-1.0, u, v)) * 0.5) * 1000.0;
        if tail {
            for i in 0..70 {
                let v = 0.02 + 0.95 * i as f32 / 69.0;
                c.rod(BONE, HORN, &[at(0.04, v), at(0.5, v), at(0.97, v)], |t| {
                    1.0 - 0.75 * t
                });
            }
            return;
        }
        let size = at(0.0, 0.0).distance(at(1.0, 0.0));
        let n = (size / 7.0).round().clamp(9.0, 24.0);
        for i in 0..n as usize {
            let u = 0.03 + 0.91 * (i as f32 + 0.5) / n;
            let end = 0.40 + 0.16 * (u * PI).sin();
            let r = size / n * 0.40;
            // Two or three rods in a row, wide blocks at the very root.
            for (a, b) in [(-0.10f32, 0.10f32), (0.115, 0.32), (0.335, end)] {
                c.bone(at(u, a.max(0.0)), at(u, b), r * (1.1 - 0.7 * b));
                let f = c.tris.len() - 20 * 70 * 2;
                for t in &mut c.tris[f..] {
                    for v in &mut t.c {
                        v.colour = PEARL;
                    }
                }
            }
        }
        for i in 0..(n as usize * 5) {
            let u = 0.02 + 0.95 * (i as f32 + 0.5) / (5.0 * n);
            let from = 0.36 + 0.16 * (u * PI).sin();
            let way = [at(u, from), at(u, from * 0.5 + 0.48), at(u, 0.975)];
            c.rod(BONE, HORN, &way, |t| size / n * 0.13 * (1.0 - 0.7 * t));
        }
        // What raises and bends it.
        for i in 0..n as usize {
            let u = 0.04 + 0.90 * (i as f32 + 0.5) / n;
            for face in [1.0f32, -1.0] {
                let q = |v: f32, lift: f32| {
                    let p = f.at(face, u, v);
                    (kin.swim)(p + f.out * face * lift) * 1000.0
                };
                if deep && face > 0.0 && side.is_none() {
                    continue;
                }
                c.meat(
                    RED * 1.4,
                    &[q(0.0, 0.002), q(0.16, 0.0024), q(0.40, 0.0)],
                    size / n * 0.62,
                );
            }
        }
    };
    if let Some(plan) = kin.plan {
        plan.each_fin(|pair, f| {
            let tail = pair.is_none() && f.trail[f.trail.len() - 1][0] > plan.end();
            put(pair.map(|p| p.0), tail, pair.is_some_and(|p| p.1), f);
        });
    } else {
        let mut own = 0;
        fins(|side, f| {
            put(side, own == 3, own == 4 || own == 5, f);
            own += 1;
        });
    }
    // The bars that carry the pairs; the near one would hide the heart.
    for s in [1.0f32, -1.0] {
        if deep && s > 0.0 && kin.plan.is_some() {
            continue;
        }
        c.rod(
            BONE,
            PEARL,
            &[
                kin.w(222.0, 14.0, 40.0 * s),
                kin.w(204.0, -10.0, 46.0 * s),
                kin.w(196.0, -31.0, 34.0 * s),
                kin.w(190.0, -42.0, 0.0),
            ],
            |t| 3.2 + 2.6 * (t * PI).sin(),
        );
        c.rod(
            BONE,
            PEARL,
            &[
                kin.w(541.0, -22.0, 15.0 * s),
                kin.w(539.0, -27.0, 9.0 * s),
                kin.w(538.0, -29.0, 0.0),
            ],
            |_| 3.0,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn head(c: &mut Cut, kin: &Kin, s: f32, open: bool) {
    let at = |x: f32, y: f32, z: f32| kin.w(x, y, z * s);
    let eye = LOOK * 1000.0;
    // A box round the brain in one piece, hollowed for the eyes.
    let case = |u: f32, v: f32| {
        let x = 34.0 + 86.0 * u;
        let a = PI * v;
        let hollow = (-((x - eye.x) / 13.0).powi(2)).exp();
        let round = (4.0 * u * (1.0 - u)).max(0.0).powf(0.28);
        let wide = (25.0 - 13.0 * hollow * a.sin() + 7.0 * smooth(74.0, 96.0, x)) * round;
        let brow = 5.0 * hollow * (-((v - 0.24) / 0.10).powi(2)).exp();
        let y = 17.0 + 4.0 * smooth(40.0, 110.0, x) + 14.0 * a.cos() * round;
        at(x, y, (wide + brow) * a.sin().max(0.0).powf(0.6)) * 0.001
    };
    sheet(c.clay.tris, BONE, 120, 80, |u, v| {
        let n = bent(case, u.clamp(0.004, 0.996), v.clamp(0.004, 0.996));
        let n = if n.dot(case(u, v) - at(76.0, 18.0, 0.0) * 0.001) < 0.0 {
            -n
        } else {
            n
        };
        corner(case(u, v), n, PEARL)
    });
    // Three thin struts of the snout, and the cup of the nose.
    c.rod(
        BONE,
        PEARL,
        &[at(44.0, 21.0, 12.0), at(24.0, 14.0, 7.0), at(8.0, 5.0, 0.0)],
        |t| 2.4 - t,
    );
    c.rod(
        BONE,
        PEARL,
        &[at(44.0, 4.0, 0.0), at(24.0, 2.0, 0.0), at(8.0, 3.0, 0.0)],
        |t| 2.6 - t,
    );
    if kin.plan.is_none_or(|p| p.hammer.is_none()) {
        c.egg(BONE, PEARL, at(30.0, -2.0, 18.0), axes(9.0, 6.5, 8.0), 0.05);
    }
    if kin.plan.is_none() {
        // Jaws hang free under the skull, on the bar behind them.
        c.rod(
            BONE,
            PEARL,
            &[
                at(45.0, -13.0, 0.0),
                at(52.0, -12.0, 17.0),
                at(72.0, -9.0, 28.0),
                at(97.0, -10.0, 33.0),
            ],
            |t| 3.6 + 3.2 * (t * PI).sin(),
        );
        c.rod(
            BONE,
            PEARL,
            &[
                at(49.0, -23.0, 0.0),
                at(56.0, -23.0, 16.0),
                at(76.0, -22.0, 28.0),
                at(98.0, -16.0, 33.0),
            ],
            |t| 3.6 + 3.6 * (t * PI).sin(),
        );
        c.bone(at(98.0, 14.0, 29.0), at(101.0, -13.0, 35.0), 5.0);
        c.rod(
            BONE,
            PEARL,
            &[
                at(101.0, -15.0, 34.0),
                at(86.0, -30.0, 20.0),
                at(82.0, -33.0, 0.0),
            ],
            |_| 3.2,
        );
        // Small teeth in close rows like cobbles, a new row always coming.
        for (y, up) in [(-16.0f32, 1.0f32), (-20.0, -1.0)] {
            for i in 0..20 {
                let t = (i as f32 + 0.5) / 20.0;
                for row in 0..3 {
                    let row = row as f32;
                    let x = 46.0 + 26.0 * t.powf(1.9) + 1.6 * row;
                    let z = 26.0 * t.powf(0.75);
                    let y = y + up * (row * 0.7 + 3.4 * t * t);
                    c.egg(
                        BONE,
                        vec3(0.74, 0.72, 0.64),
                        at(x, y, z),
                        axes(0.8, 1.7, 0.75),
                        0.0,
                    );
                }
            }
        }
    }
    // Eye muscles and its nerve; a hammerhead has them in its wings.
    let plain = kin.plan.is_none_or(|p| p.hammer.is_none());
    for k in 0..if plain { 4 } else { 0 } {
        let a = k as f32 / 4.0 * TAU + 0.6;
        let r = BALL * 1000.0 * 0.75;
        c.meat(
            RED * 1.3,
            &[
                at(76.0, 12.0, 14.0),
                at(68.0 + r * 0.5 * a.cos(), 10.0 + r * 0.6 * a.sin(), 27.0),
                at(eye.x + r * a.cos(), eye.y + r * a.sin(), 37.0),
            ],
            2.4,
        );
    }
    if plain {
        c.rod(
            SOFT,
            NERVE,
            &[
                at(62.0, 9.0, 34.0),
                at(72.0, 12.0, 20.0),
                at(80.0, 17.0, 6.0),
            ],
            |_| 1.6,
        );
    }
    if kin.plan.is_none() {
        // Shutters of the jaw.
        for k in 0..7 {
            let t = k as f32 / 6.0;
            c.meat(
                if k % 3 == 1 { DEEP * 1.5 } else { RED * 1.35 },
                &[
                    at(76.0 + 24.0 * t, 8.0 - 3.0 * t, 33.0 + 5.0 * t),
                    at(80.0 + 20.0 * t, -9.0, 41.0 + 3.0 * t),
                    at(74.0 + 22.0 * t, -26.0 + 3.0 * t, 30.0 + 4.0 * t),
                ],
                5.0,
            );
        }
    }
    if open {
        return;
    }
    // Lifters of head and gills.
    for k in 0..5 {
        let k = k as f32;
        c.meat(
            RED * (1.2 + 0.04 * k),
            &[
                at(100.0 + 3.0 * k, 26.0 - 3.0 * k, 30.0 + 2.0 * k),
                at(124.0, 23.0 - 3.6 * k, 45.0),
                at(158.0, 24.0 - 4.0 * k, 47.0),
            ],
            4.0,
        );
    }
    for k in 0..5 {
        let z = 3.0 + 6.0 * k as f32;
        c.meat(
            DEEP * 1.5,
            &[
                at(74.0, -28.0, z),
                at(130.0, -36.0, z * 1.1),
                at(192.0, -39.0, z),
            ],
            5.0,
        );
    }
}

/// Five gills a side, each with a slit of its own.
fn gills(c: &mut Cut, kin: &Kin, deep: bool) {
    // The wide pale throat between them.
    c.rod(
        SOFT,
        vec3(0.62, 0.27, 0.22),
        &[
            kin.g(62.0, -14.0, 0.0),
            kin.g(110.0, -12.0, 0.0),
            kin.g(170.0, -10.0, 0.0),
            kin.g(214.0, -8.0, 0.0),
        ],
        |t| 15.0 - 5.0 * t,
    );
    for s in [1.0f32, -1.0] {
        for k in (0..5).rev() {
            let k = k as f32;
            let x = 119.0 + 13.5 * k;
            let z = 36.0 - 1.5 * k;
            let arch = Bow::new(&[
                kin.g(x + 2.0, 15.0, (z - 14.0) * s),
                kin.g(x + 8.0, 6.0, (z - 4.0) * s),
                kin.g(x + 9.0, -8.0, z * s),
                kin.g(x + 5.0, -22.0, (z - 6.0) * s),
                kin.g(x - 5.0, -32.0, (z - 22.0) * s),
            ]);
            let line: Vec<Vec3> = (0..=16).map(|i| arch.at(i as f32 / 16.0)).collect();
            c.rod(BONE, PEARL, &line, |_| 1.9);
            if deep && s > 0.0 {
                comb(
                    &mut c.clay,
                    &arch,
                    76,
                    15.0 * kin.fat(arch.at(0.5).x).min(1.5),
                    0.46,
                );
            } else {
                // Muscle that squeezes the pouch, a slit before each.
                for j in 0..3 {
                    let j = j as f32;
                    let line: Vec<Vec3> = [
                        (x + 9.0 + 3.6 * j, 17.0, 40.0),
                        (x + 14.0 + 3.6 * j, 2.0, 48.0),
                        (x + 14.0 + 3.6 * j, -16.0, 45.0),
                        (x + 7.0 + 3.6 * j, -33.0, 28.0),
                    ]
                    .map(|(x, y, z)| kin.g(x, y, z * s))
                    .to_vec();
                    c.meat(RED * (1.15 + 0.1 * j), &line, 2.4);
                }
            }
            c.rod(
                SOFT,
                VEIN * 1.3,
                &[
                    kin.g(182.0 - 3.0 * k, -33.0, 0.0),
                    kin.g(x + 14.0, -35.0, 10.0 * s),
                    line[15],
                ],
                |_| 1.3,
            );
        }
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Cut, kin: &Kin) {
    let gut = vec3(0.60, 0.31, 0.22);
    // Heart: sack, chamber, and the ringed cone before it.
    let on = if kin.plan.is_some() { 5.0 } else { 0.0 };
    c.egg(
        SOFT,
        vec3(0.23, 0.022, 0.034),
        kin.w(204.0 + on, -26.0, 5.0 + 3.0 * on),
        axes(10.0, 6.5, 14.0),
        0.09,
    );
    c.egg(
        SOFT,
        vec3(0.40, 0.024, 0.022),
        kin.w(199.0 + on, -33.0, 6.0 + 2.6 * on),
        axes(9.5, 6.0, 11.0),
        0.05,
    );
    c.rod(
        SOFT,
        vec3(0.56, 0.20, 0.16),
        &[
            kin.w(193.0 + on, -34.0, 3.0 + 2.0 * on),
            kin.w(180.0, -34.5, on),
            kin.w(130.0, -34.0, 0.0),
        ],
        |t| 3.8 - 2.0 * t,
    );
    // Two long lobes of liver, full of oil.
    for (z, end, lift) in [(26.0f32, 505.0f32, 0.0f32), (-24.0, 520.0, 4.0)] {
        let line: Vec<Vec3> = (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                let from = 218.0 + 4.0 * on;
                let x = from + (end - from) * t;
                kin.w(
                    x,
                    -13.0 + lift - 14.0 * (t * PI).sin(),
                    z * (0.8 + 0.3 * (t * PI).sin()),
                )
            })
            .collect();
        c.rod(SOFT, vec3(0.50, 0.33, 0.17), &line, |t| {
            16.5 * (1.0 - (1.6 * t - 0.6).abs().min(1.0).powi(3))
                .max(0.01)
                .sqrt()
                * (1.0 - 0.42 * t)
                * (1.0 + 0.02 * (t * 31.0).sin())
        });
    }
    c.egg(
        SOFT,
        vec3(0.060, 0.170, 0.050),
        kin.w(300.0, -8.0, 37.0),
        [vec3(12.0, 2.0, 0.0), vec3(-0.5, 3.6, 0.0), Vec3::Z * 3.6],
        0.02,
    );
    // Stomach: a J, wide and then narrow, turning forward again.
    c.rod(
        SOFT,
        gut,
        &[
            kin.w(214.0, -6.0, 0.0),
            kin.w(270.0, 2.0, 6.0),
            kin.w(340.0, 4.0, 14.0),
            kin.w(410.0, -2.0, 20.0),
            kin.w(446.0, -14.0, 23.0),
            kin.w(436.0, -27.0, 24.0),
            kin.w(404.0, -28.0, 22.0),
        ],
        |t| 13.0 * smooth(-0.25, 0.25, t) * (1.0 - 0.66 * smooth(0.55, 0.85, t)),
    );
    c.rod(
        SOFT,
        vec3(0.20, 0.014, 0.026),
        &[
            kin.w(414.0, 9.0, 27.0),
            kin.w(450.0, 0.0, 32.0),
            kin.w(458.0, -20.0, 32.0),
        ],
        |t| 4.6 * (t * PI).sin().max(0.05).sqrt(),
    );
    c.rod(
        SOFT,
        vec3(0.66, 0.44, 0.28),
        &[
            kin.w(396.0, -34.0, 28.0),
            kin.w(424.0, -36.0, 30.0),
            kin.w(446.0, -30.0, 30.0),
        ],
        |t| 3.0 * (t * PI).sin().max(0.05).sqrt() * (1.0 + 0.12 * (t * 40.0).sin()),
    );
    // The gut cut open: its lining climbs round a stair of ten turns.
    let core = |t: f32| kin.w(462.0 + 98.0 * t, -16.0 - 2.0 * (t * PI).sin(), 16.0);
    let wide = |t: f32| 14.5 * smooth(-0.08, 0.12, t) * smooth(1.10, 0.80, t);
    let shell = |u: f32, v: f32| {
        let a = PI * (0.42 + 1.16 * v);
        (core(u) + (Vec3::Y * a.sin() + Vec3::Z * a.cos()) * (wide(u) + 0.8)) * 0.001
    };
    sheet(c.clay.tris, SOFT, 120, 60, |u, v| {
        let n = bent(shell, u.clamp(0.003, 0.997), v.clamp(0.003, 0.997));
        let n = if n.dot(shell(u, v) - core(u) * 0.001) > 0.0 {
            -n
        } else {
            n
        };
        corner(shell(u, v), n, gut * 0.9)
    });
    let turns = kin.plan.map_or(10.0, |p| p.turns);
    let stair = |u: f32, v: f32| {
        let a = u * TAU * turns;
        let lean = 34.0 / turns * (1.0 - v);
        let out = Vec3::Y * a.sin() + Vec3::Z * a.cos();
        (core(u) + out * wide(u) * v.max(0.03) + Vec3::X * lean) * 0.001
    };
    for face in [1.0f32, -1.0] {
        sheet(c.clay.tris, SOFT, 90 * turns as usize, 24, |u, v| {
            let n = bent(stair, u.clamp(0.001, 0.999), v.clamp(0.02, 0.98));
            let n = if n.x * face < 0.0 { -n } else { n };
            let p = stair(u, v) + n * 0.004 / turns;
            corner(
                p,
                n,
                vec3(0.68, 0.30, 0.22) * (0.84 + 0.16 * (v * 9.0).sin().abs()),
            )
        });
    }
    c.rod(
        SOFT,
        gut * 0.85,
        &[
            kin.w(558.0, -16.0, 15.0),
            kin.w(576.0, -20.0, 8.0),
            kin.w(590.0, -32.0, 0.0),
        ],
        |t| 5.4 - 2.4 * t,
    );
    // The finger that sheds salt.
    c.rod(
        SOFT,
        vec3(0.45, 0.10, 0.075),
        &[
            kin.w(566.0, -14.0, 13.0),
            kin.w(554.0, -3.0, 16.0),
            kin.w(534.0, 1.0, 17.0),
        ],
        |t| 1.0 + 2.8 * smooth(0.2, 0.5, t) * (1.0 - t.powi(8)).max(0.02).sqrt(),
    );
    if kin.plan.is_some_and(|p| p.warm) {
        // Red muscle deep against the spine, kept warm by a net of vessels
        // that run against each other.
        for k in 0..5 {
            let k = k as f32;
            let line: Vec<Vec3> = (0..=8)
                .map(|i| {
                    let x = 590.0 + 14.0 * k + (170.0 - 20.0 * k) * i as f32 / 8.0;
                    kin.w(x, kin.chord(x) - 9.0 + 4.6 * k, 9.0 + 1.5 * (k - 2.0).abs())
                })
                .collect();
            c.meat(vec3(0.30, 0.020, 0.022), &line, 3.4);
        }
        for k in 0..16 {
            let x = 226.0 + 3.2 * k as f32;
            let colour = if k % 2 == 0 { ARTERY } else { VEIN };
            c.rod(
                SOFT,
                colour,
                &[
                    kin.w(x, 6.0, 12.0),
                    kin.w(x + 4.0, -1.0, 24.0),
                    kin.w(x + 3.0, -8.0, 30.0),
                ],
                |_| 0.8,
            );
        }
    }
    // Kidneys: long bands along the roof.
    for s in [1.0f32, -1.0] {
        let line: Vec<Vec3> = (0..=16)
            .map(|i| {
                let x = 236.0 + 340.0 * i as f32 / 16.0;
                kin.w(x, kin.chord(x) - 10.0, 8.5 * s)
            })
            .collect();
        c.rod(SOFT, vec3(0.20, 0.024, 0.022), &line, |t| {
            1.6 + 2.8 * t + 0.4 * (t * 90.0).sin()
        });
    }
    for (o, colour) in [(0.0f32, ARTERY), (3.0, VEIN)] {
        c.rod(
            SOFT,
            colour,
            &[
                kin.w(300.0 + o, kin.chord(300.0) - 8.0, 2.0),
                kin.w(330.0 + o, 14.0, 25.0),
                kin.w(400.0, 7.0 + o, 33.0),
                kin.w(470.0, -1.0 + o, 26.0),
                kin.w(550.0, -2.0 + o, 21.0),
            ],
            |t| 1.6 - 0.9 * t,
        );
    }
    // Brain with its large lobes for smell.
    let brain = vec3(0.66, 0.46, 0.38);
    for s in [1.0f32, -1.0] {
        c.rod(
            SOFT,
            NERVE,
            &[
                kin.w(122.0, 18.0, 6.0 * s),
                kin.w(150.0, 21.0, 22.0 * s),
                kin.w(240.0, 14.0, 34.0 * s),
            ],
            |t| 1.3 - 0.8 * t,
        );
        c.egg(
            SOFT,
            brain,
            kin.w(40.0, 4.0, 15.0 * s),
            axes(5.0, 4.0, 5.0),
            0.05,
        );
    }
}
