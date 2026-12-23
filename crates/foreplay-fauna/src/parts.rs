//! What many bodies share: fins, whiskers, vertebrae, ribs, and a way to say
//! where something lies in a trunk without knowing how thick it is.

use crate::coat::{Spot, smooth};
use crate::creature::{Sight, cone};
use crate::flesh::{Body, Vertex, lie};
use crate::muscle::surface;
use crate::organs::smooth_line;
use crate::plan::{Bone, Flesh, Plan};
use bevy_math::{Quat, Vec3, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::TAU;

/// Bones that carry a point, and how much each.
pub(crate) type Hold = ([u8; 4], [f32; 4]);

/// On one bone.
pub(crate) fn only(id: usize) -> Hold {
    ([id as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// `t` of the way through a row of bones.
pub(crate) fn along(row: &[usize], t: f32) -> Hold {
    let f = t.clamp(0.0, 1.0) * (row.len() - 1) as f32;
    let i = (f as usize).min(row.len().saturating_sub(2));
    let j = (i + 1).min(row.len() - 1);
    let w = smooth(0.0, 1.0, f - i as f32);
    ([row[i] as u8, row[j] as u8, 0, 0], [1.0 - w, w, 0.0, 0.0])
}

/// A fin, a flipper or a wing: a leaf with an edge in front and one behind.
pub(crate) struct Fin<'a> {
    /// From root to tip.
    pub front: &'a [Vec3],
    pub back: &'a [Vec3],
    /// How far out the edge stands, from front to back: 1 is all the way.
    pub crown: &'a dyn Fn(f32) -> f32,
    /// Thickness at the root and the tip.
    pub thick: [f32; 2],
    /// Notches between the rays: how deep, how many.
    pub notch: [f32; 2],
    pub fine: f32,
    /// By how far out and how far back.
    pub hold: &'a dyn Fn(f32, f32) -> Hold,
    /// The same, and whether it is the upper side.
    pub look: &'a dyn Fn(f32, f32, bool) -> Spot,
}

impl Fin<'_> {
    pub(crate) fn grow(&self, body: &mut Body) {
        const N: usize = 48;
        let edge = |way: &[Vec3]| -> Vec<Vec3> {
            let line = if way.len() > 2 {
                smooth_line(way, N)
            } else {
                way.to_vec()
            };
            let at = |t: f32| {
                let f = t * (line.len() - 1) as f32;
                let i = (f as usize).min(line.len() - 2);
                line[i].lerp(line[i + 1], f - i as f32)
            };
            (0..=N).map(|i| at(i as f32 / N as f32)).collect()
        };
        let (front, back) = (edge(self.front), edge(self.back));
        let pick = |line: &[Vec3], u: f32| {
            let f = u.clamp(0.0, 1.0) * N as f32;
            let i = (f as usize).min(N - 1);
            line[i].lerp(line[i + 1], f - i as f32)
        };
        let place = |u: f32, v: f32| {
            let cut = 1.0 - self.notch[0] * (u * self.notch[1] * std::f32::consts::PI).sin().abs();
            let u = u * (self.crown)(v);
            pick(&front, u).lerp(pick(&back, u), v * cut)
        };
        let deep = |u: f32, v: f32| {
            let t = self.thick[0] + (self.thick[1] - self.thick[0]) * u;
            t * 0.5 * (v.sqrt() * (1.0 - v) / 0.385).max(0.10 * (1.0 - v)) * (1.0 - 0.8 * u.powi(6))
        };
        let (n, m) = (
            (36.0 * self.fine) as usize + 8,
            (14.0 * self.fine) as usize + 6,
        );
        for top in [true, false] {
            Plan::sheet(body, m, n, top, |v, u| {
                // Closer rows at the front edge, where it is round.
                let v = v * v * (1.6 - 0.6 * v);
                let e = 0.01;
                let du = place((u + e).min(1.0), v) - place((u - e).max(0.0), v);
                let dv = place(u, (v + e).min(1.0)) - place(u, (v - e).max(0.0));
                let flat = dv.cross(du).normalize_or(Vec3::Y);
                let s = if top { 1.0 } else { -1.0 };
                let rise = deep(u, (v + e).min(1.0)) - deep(u, (v - e).max(0.0));
                let back = dv.normalize_or(Vec3::NEG_Z);
                let n =
                    (flat * s - back * (rise / dv.length().max(1e-5)).clamp(-2.0, 2.0)).normalize();
                let upper = if flat.y.abs() > 0.2 {
                    flat.y * s > 0.0
                } else {
                    top
                };
                let spot = (self.look)(u, v, upper);
                let (bones, weights) = (self.hold)(u, v);
                Vertex {
                    pos: place(u, v) + flat * s * deep(u, v),
                    normal: n,
                    colour: spot.colour,
                    rough: spot.rough,
                    hair: spot.hair,
                    grain: lie(back, n),
                    loose: 0.0,
                    bones,
                    weights,
                }
            });
        }
    }
}

/// A thread: a whisker, a feeler, a tentacle.
pub(crate) fn thread(
    body: &mut Body,
    way: &[Vec3],
    [r0, r1]: [f32; 2],
    sides: usize,
    hold: &dyn Fn(f32) -> Hold,
    look: &dyn Fn(f32) -> Spot,
) {
    let line = if way.len() > 2 {
        smooth_line(way, way.len() * 6)
    } else {
        way.to_vec()
    };
    let last = line.len() - 1;
    Plan::sheet(body, sides, last, false, |a, t| {
        let i = (t * last as f32).round() as usize;
        let to = (line[(i + 1).min(last)] - line[i.saturating_sub(1)]).normalize_or(Vec3::NEG_Y);
        let up = lie(if to.y.abs() > 0.8 { Vec3::Z } else { Vec3::Y }, to);
        let n = up * (a * TAU).cos() + up.cross(to) * (a * TAU).sin();
        let spot = look(t);
        let (bones, weights) = hold(t);
        Vertex {
            pos: line[i] + n * (r0 + (r1 - r0) * t),
            normal: n,
            colour: spot.colour,
            rough: spot.rough,
            hair: spot.hair,
            grain: to,
            loose: 0.0,
            bones,
            weights,
        }
    });
}

/// Every joint, from the turn of each bone against its parent.
pub(crate) fn turned(
    bones: &[Bone],
    root: usize,
    start: (Quat, Vec3),
    turn: &dyn Fn(usize) -> Quat,
) -> Vec<(Quat, Vec3)> {
    let mut out: Vec<Option<(Quat, Vec3)>> = vec![None; bones.len()];
    out[root] = Some(start);
    for _ in 0..bones.len() {
        let mut done = true;
        for id in 0..bones.len() {
            if out[id].is_some() {
                continue;
            }
            let Some(p) = bones[id].parent else {
                out[id] = Some((
                    start.0,
                    start.1 + start.0 * (bones[id].head - bones[root].head),
                ));
                continue;
            };
            match out[p] {
                Some((q, at)) => {
                    out[id] = Some((q * turn(id), at + q * (bones[id].head - bones[p].head)))
                }
                None => done = false,
            }
        }
        if done {
            break;
        }
    }
    out.into_iter().map(|j| j.unwrap_or(start)).collect()
}

/// Turn a bone in the world and carry along all that hangs from it.
pub(crate) fn swing(bones: &[Bone], out: &mut [(Quat, Vec3)], id: usize, to: Quat) {
    let by = to * out[id].0.inverse();
    let at = out[id].1;
    for j in 0..bones.len() {
        let mut p = Some(j);
        while let Some(q) = p {
            if q == id {
                out[j] = (by * out[j].0, at + by * (out[j].1 - at));
                break;
            }
            p = bones[q].parent;
        }
    }
}

/// The room in a trunk that lies along z.
pub(crate) struct Trunk {
    pub flesh: Vec<Flesh>,
}

impl Trunk {
    /// Lowest, highest point and middle of the slice at z.
    pub fn slice(&self, z: f32) -> [f32; 2] {
        let line = |f: &&Flesh| (f.a.z.min(f.b.z) - f.ra..f.a.z.max(f.b.z) + f.ra).contains(&z);
        let near = self
            .flesh
            .iter()
            .filter(line)
            .min_by(|a, b| {
                let far = |f: &Flesh| (f.a.z.min(f.b.z) - z).max(z - f.a.z.max(f.b.z)).max(0.0);
                far(a).total_cmp(&far(b))
            })
            .or(self.flesh.first());
        let Some(f) = near else { return [-0.1, 0.1] };
        let long = f.b.z - f.a.z;
        let t = if long.abs() < 1e-5 {
            0.5
        } else {
            ((z - f.a.z) / long).clamp(0.0, 1.0)
        };
        let mut from = f.a.lerp(f.b, t);
        from.z = z;
        from.x = 0.0;
        [
            surface(&self.flesh, from, Vec3::NEG_Y).y,
            surface(&self.flesh, from, Vec3::Y).y,
        ]
    }

    /// `x` from -1 (right wall) to 1 (left wall), `y` from -1 (belly) to 1.
    pub fn at(&self, z: f32, x: f32, y: f32) -> Vec3 {
        let [low, top] = self.slice(z);
        let high = low + (top - low) * (y * 0.5 + 0.5).clamp(0.02, 0.98);
        let wall = surface(&self.flesh, vec3(0.0, high, z), Vec3::X).x;
        vec3(wall * x, low + (top - low) * (y * 0.5 + 0.5), z)
    }

    /// Half its height at z.
    pub fn half(&self, z: f32) -> f32 {
        let [low, top] = self.slice(z);
        (top - low) * 0.5
    }
}

/// An eye on the left and one on the right of a head, set into its skin.
pub(crate) fn pair(
    head: &[Flesh],
    who: AnimalEye,
    bone: usize,
    from: Vec3,
    gaze: Vec3,
    radius: f32,
    open: f32,
    ring: Vec3,
) -> [Sight; 2] {
    let gaze = gaze.normalize();
    let at = surface(head, from, gaze) - gaze * 0.62 * radius;
    let mirror = |v: Vec3| vec3(-v.x, v.y, v.z);
    [(at, gaze), (mirror(at), mirror(gaze))].map(|(at, gaze)| Sight {
        who,
        bone,
        at,
        gaze,
        radius,
        open,
        ring,
    })
}

/// `n` vertebrae in a line, with a spine on each and a wing on both sides.
pub(crate) fn vertebrae(
    out: &mut Vec<Flesh>,
    id: &dyn Fn(Vec3) -> usize,
    way: &[Vec3],
    n: usize,
    r: [f32; 2],
    [spine, wing]: [f32; 2],
) {
    let line = if way.len() > 2 {
        smooth_line(way, n * 4)
    } else {
        way.to_vec()
    };
    let at = |t: f32| {
        let f = t * (line.len() - 1) as f32;
        let i = (f as usize).min(line.len() - 2);
        line[i].lerp(line[i + 1], f - i as f32)
    };
    for i in 0..n {
        let t = |s: f32| (i as f32 + s) / n as f32;
        let r = r[0] + (r[1] - r[0]) * t(0.5);
        let (a, m, b) = (at(t(0.08)), at(t(0.5)), at(t(0.90)));
        let bone = id(m);
        out.push(cone(bone, a, b, [r, r * 0.95], 1.0, 0.002));
        if spine > 0.0 {
            let back = (b - a).normalize_or(Vec3::NEG_Z) * r * spine * 0.35;
            out.push(cone(
                bone,
                m,
                m + Vec3::Y * r * spine + back,
                [r * 0.42, r * 0.28],
                0.6,
                0.002,
            ));
        }
        if wing > 0.0 {
            for x in [1.0, -1.0] {
                out.push(cone(
                    bone,
                    m,
                    m + vec3(x * wing * r, 0.0, 0.0),
                    [r * 0.36, r * 0.22],
                    1.0,
                    0.002,
                ));
            }
        }
    }
}

/// A ring of ribs just under the skin, slanted back by `lean`.
pub(crate) fn ribs(
    out: &mut Vec<Flesh>,
    trunk: &Trunk,
    id: &dyn Fn(Vec3) -> usize,
    zs: [f32; 2],
    n: usize,
    lean: f32,
    r: f32,
    spine: &dyn Fn(f32) -> f32,
) {
    for i in 0..n {
        let t = i as f32 / (n - 1).max(1) as f32;
        let z = zs[0] + (zs[1] - zs[0]) * t;
        // The last ones do not reach the breastbone.
        let down = if t < 0.62 {
            -0.84
        } else {
            -0.84 + 1.1 * (t - 0.62)
        };
        for x in [1.0f32, -1.0] {
            let place = |y: f32| {
                let z = z - lean * (0.72 - y) * 0.5;
                trunk.at(z, 0.88 * x * smooth(-1.06, -0.55, y).max(0.12), y)
            };
            let mut way = vec![vec3(0.0, spine(z), z)];
            for j in 0..8 {
                way.push(place(0.66 + (down - 0.66) * j as f32 / 7.0));
            }
            for w in way.windows(2) {
                out.push(cone(id(w[0]), w[0], w[1], [r, r], 0.8, 0.001));
            }
        }
    }
}

/// A small ball.
pub(crate) fn knob(body: &mut Body, at: Vec3, r: f32, (bones, weights): Hold, spot: Spot) {
    Plan::sheet(body, 12, 7, false, |a, b| {
        let (a, b) = (a * TAU, (b - 0.5) * std::f32::consts::PI);
        let d = vec3(a.cos() * b.cos(), b.sin(), -a.sin() * b.cos());
        Vertex {
            pos: at + d * r,
            normal: d,
            colour: spot.colour,
            rough: spot.rough,
            hair: 0.0,
            grain: lie(Vec3::Y, d),
            loose: 0.0,
            bones,
            weights,
        }
    });
}
