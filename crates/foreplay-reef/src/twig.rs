// SPDX-License-Identifier: MPL-2.0
//! Branching colonies as skeletons. Every tip grows a step at a time, bends to the light and away
//! from its neighbours, forks when it has gone far enough, and stops when it meets another branch
//! or the edge of the colony.

use std::collections::HashMap;

use bevy_math::Vec3;
use foreplay_quarry::noise::{Rng, noise};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub p: Vec3,
    /// Its own index at a root.
    pub parent: usize,
    pub r: f32,
    /// Metres of branch between it and the root.
    pub way: f32,
    /// Growing ends above it, and metres to the nearest of them.
    pub tips: u32,
    pub end: f32,
}

/// How a colony grows. Metres and radians.
pub(crate) struct Habit {
    pub step: f32,
    /// Metres between forks along one branch, least and most.
    pub fork: (f32, f32),
    /// Angle of a side branch.
    pub angle: (f32, f32),
    /// Pull towards the light, wander, and push away from neighbours, against going straight on.
    pub light: f32,
    pub wander: f32,
    pub crowd: f32,
    /// No branch comes closer to another than this.
    pub apart: f32,
    /// A tip that meets another branch grows on to it, as in a sea fan.
    pub join: bool,
    pub most: usize,
}

struct Tip {
    at: usize,
    dir: Vec3,
    next: f32,
    stem: u32,
}

/// Grow from `roots` (place, direction) while `inside` holds. `flat` bends a direction into the
/// surface the colony keeps to.
pub(crate) fn grow(
    h: &Habit,
    roots: &[(Vec3, Vec3)],
    inside: &dyn Fn(Vec3) -> bool,
    flat: &dyn Fn(Vec3, Vec3) -> Vec3,
    r: &mut Rng,
) -> Vec<Node> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut stems: Vec<u32> = Vec::new();
    let cell = |p: Vec3| ((p / h.apart).floor()).to_array().map(|v| v as i32);
    let mut near: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    let mut tips = Vec::new();
    let mut stem = 0;
    // where each branch began, and how far from the root
    let mut births: Vec<(Vec3, f32)> = Vec::new();
    for (p, d) in roots {
        near.entry(cell(*p)).or_default().push(nodes.len());
        tips.push(Tip {
            at: nodes.len(),
            dir: *d,
            next: r.range(h.fork.0, h.fork.1),
            stem,
        });
        nodes.push(Node {
            p: *p,
            parent: nodes.len(),
            r: 0.0,
            way: 0.0,
            tips: 0,
            end: f32::INFINITY,
        });
        stems.push(stem);
        births.push((*p, 0.0));
        stem += 1;
    }
    let off = r.offset();
    while !tips.is_empty() && nodes.len() < h.most {
        let mut born = Vec::new();
        let mut live = Vec::new();
        for mut t in tips {
            let from = nodes[t.at];
            // who stands close, leaving out the branch just grown
            let mut push = Vec3::ZERO;
            let mut close = (f32::INFINITY, 0);
            let ahead = from.p + t.dir * h.step;
            let c = cell(ahead);
            for k in 0..27 {
                let q = [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
                for &i in near.get(&q).into_iter().flatten() {
                    let e = ahead - nodes[i].p;
                    let l = e.length();
                    let own = stems[i] == t.stem && from.way - nodes[i].way < 3.0 * h.apart;
                    // a fork is narrow at first, seen from either of its branches
                    let young = |s: u32, way: f32, other: Vec3| {
                        let (p, w): (Vec3, f32) = births[s as usize];
                        way - w < 2.4 * h.apart
                            && other.distance_squared(p) < 4.8 * h.apart * h.apart
                    };
                    let fork = young(t.stem, from.way, nodes[i].p)
                        || young(stems[i], nodes[i].way, from.p);
                    if own || fork {
                        continue;
                    }
                    push += e / (l * l + 1e-9) * h.apart * 0.5;
                    if l < close.0 {
                        close = (l, i);
                    }
                }
            }
            if close.0 < 0.72 * h.apart {
                if h.join {
                    let q = nodes[close.1];
                    nodes.push(Node {
                        p: q.p,
                        parent: t.at,
                        way: from.way + from.p.distance(q.p),
                        ..from
                    });
                    stems.push(t.stem);
                }
                continue;
            }
            let w = from.p * (0.35 / h.step) * 0.6 + off + Vec3::splat(t.stem as f32 * 3.7);
            let wander = Vec3::new(
                noise(w),
                noise(w + Vec3::splat(40.0)),
                noise(w + Vec3::splat(80.0)),
            );
            let dir = t.dir + Vec3::Y * h.light + wander * h.wander + push * h.crowd;
            t.dir = flat(from.p, dir).normalize_or(t.dir);
            let p = from.p + t.dir * h.step;
            if !inside(p) {
                continue;
            }
            let way = from.way + h.step;
            let id = nodes.len();
            nodes.push(Node {
                p,
                parent: t.at,
                r: 0.0,
                way,
                tips: 0,
                end: f32::INFINITY,
            });
            stems.push(t.stem);
            near.entry(cell(p)).or_default().push(id);
            t.at = id;
            t.next -= h.step;
            if t.next <= 0.0 {
                t.next = r.range(h.fork.0, h.fork.1);
                let side = t.dir.cross(r.dir()).normalize_or(Vec3::X);
                let a = r.range(h.angle.0, h.angle.1);
                let d = t.dir * libm::cosf(a) + side * libm::sinf(a);
                born.push(Tip {
                    at: id,
                    dir: flat(p, d).normalize_or(t.dir),
                    next: r.range(h.fork.0, h.fork.1),
                    stem,
                });
                births.push((p, way));
                stem += 1;
            }
            live.push(t);
        }
        live.append(&mut born);
        tips = live;
    }
    // Growing ends above each node, counted from the ends down: a parent comes before its child.
    let mut has = vec![false; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        has[n.parent] |= n.parent != i;
    }
    for i in (0..nodes.len()).rev() {
        if !has[i] {
            nodes[i].tips = 1;
            nodes[i].end = 0.0;
        }
        let (k, t) = (nodes[i].parent, nodes[i].tips);
        if k != i {
            nodes[k].tips += t;
            let e = nodes[i].end + nodes[i].p.distance(nodes[k].p);
            nodes[k].end = nodes[k].end.min(e);
        }
    }
    nodes
}
