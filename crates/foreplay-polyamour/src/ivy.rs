// SPDX-License-Identifier: MPL-2.0
//! Ivy that climbs what is really there (`foreplay-polyamour::ivy`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Shoots feel their way over the stones with rays ([`TouchIndex`]): up a wall, round its edges,
//! into its corners, over a ledge and down as a free end where nothing is left to hold. Glass and
//! doors are left clear. Every node knows when it was born, so the same plant can be shown at any
//! age, and wood thickens with the shoots it feeds.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::tube;
use crate::handmade_kit::{Rng, noise2};
use crate::touch_index::TouchIndex;
use bevy_math::{DQuat, DVec2, DVec3, IVec3};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::f64::consts::TAU;

/// How a plant grows; lengths in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct IvySpec {
    pub seed: u64,
    pub step: f64,
    /// Longest way from the root along a shoot.
    pub reach: f64,
    /// Chance per metre of shoot to branch.
    pub branch: f64,
    /// How strongly shoots climb, against wandering: 0 to 1.
    pub climb: f64,
    /// Longest end that hangs free.
    pub free: f64,
    /// Shoots keep this far from older ones.
    pub space: f64,
    /// Leaves per metre of shoot.
    pub leaves: f64,
    /// Width of a full leaf.
    pub leaf: f64,
    pub most: usize,
    /// Never grown on.
    pub avoid: Vec<Stuff>,
}

impl Default for IvySpec {
    fn default() -> Self {
        Self {
            seed: 1,
            step: 0.05,
            reach: 7.0,
            branch: 5.0,
            climb: 0.9,
            free: 0.7,
            space: 0.06,
            leaves: 26.0,
            leaf: 0.075,
            most: 40_000,
            avoid: vec![
                Stuff::Glass,
                Stuff::StainedGlass,
                Stuff::PaintedWood,
                Stuff::Water,
                Stuff::Dark,
                Stuff::Leaf,
            ],
        }
    }
}

/// One joint of the plant. Parents always come before their children.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IvyNode {
    pub at: DVec3,
    /// Out of the surface it holds, or up for a free end.
    pub normal: DVec3,
    pub parent: Option<u32>,
    /// Metres of growth from the root; the age it appears at.
    pub born: f64,
    /// Metres since it last held on; 0 on a surface.
    pub free: f64,
    /// Radius of the wood when full grown.
    pub radius: f64,
}

/// A grown plant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ivy {
    pub nodes: Vec<IvyNode>,
}

struct Tip {
    node: u32,
    dir: DVec3,
    stem: u32,
    left: f64,
    /// Age of the plant when this shoot left its parent, and that shoot.
    start: f64,
    mother: u32,
}

/// What one feeler found.
struct Grip {
    at: DVec3,
    normal: DVec3,
    dir: DVec3,
    free: f64,
}

/// Height of the shoot over the surface.
const SKIN: f64 = 0.006;

/// Whether something not to be grown on lies just over the surface, such as a pane on a wall.
fn covered(s: &TouchIndex, spec: &IvySpec, g: &Grip) -> bool {
    g.free == 0.0
        && s.ray(g.at, g.normal, 0.05)
            .is_some_and(|t| spec.avoid.contains(&t.stuff))
}

/// One step from `p` along `dir` over the surface with the normal `n`. A `loose` shoot
/// does not follow the edge of a ledge but hangs over it.
fn feel(
    s: &TouchIndex,
    spec: &IvySpec,
    p: DVec3,
    n: DVec3,
    dir: DVec3,
    free: f64,
    loose: bool,
) -> Option<Grip> {
    let d = spec.step;
    let lift = p + n * 0.02;
    let good = |stuff: Stuff| !spec.avoid.contains(&stuff);
    let flat = |v: DVec3, n: DVec3| (v - n * v.dot(n)).normalize_or(n.any_orthonormal_vector());
    // a corner that closes: climb the new face
    if let Some(t) = s.ray(lift, dir, d + 0.01) {
        return good(t.stuff).then(|| Grip {
            at: t.at + t.normal * SKIN,
            normal: t.normal,
            dir: flat(n + dir * 0.2, t.normal),
            free: 0.0,
        });
    }
    let q = lift + dir * d;
    let hold = if free > 0.0 { 0.16 } else { 0.055 };
    if let Some(t) = s.ray(q, -n, hold) {
        return good(t.stuff).then(|| Grip {
            at: t.at + t.normal * SKIN,
            normal: t.normal,
            dir: flat(dir, t.normal),
            free: 0.0,
        });
    }
    // an edge that opens: reach back round it, but never along the underside
    if free == 0.0
        && !(loose && n.y > 0.5)
        && let Some(t) = s.ray(q - n * 0.055, -dir, d + 0.03)
        && t.normal.y > -0.5
    {
        return good(t.stuff).then(|| Grip {
            at: t.at + t.normal * SKIN,
            normal: t.normal,
            dir: flat(-n + dir * 0.2, t.normal),
            free: 0.0,
        });
    }
    // nothing to hold: the end bows down under its weight
    let free = free + d;
    if free > spec.free {
        return None;
    }
    let bow = (dir - DVec3::Y * (free / 0.35).min(1.0) * 0.55).normalize_or(-DVec3::Y);
    Some(Grip {
        at: p + bow * d,
        normal: (n * 0.9 + DVec3::Y * 0.1).normalize_or(n),
        dir: bow,
        free,
    })
}

impl Ivy {
    /// Grows shoots from `roots`, given as points near a surface, over what `s` holds.
    pub fn grow(s: &TouchIndex, roots: &[DVec3], spec: &IvySpec) -> Self {
        let mut nodes: Vec<IvyNode> = Vec::new();
        let mut near: HashMap<IVec3, Vec<(u32, u32)>> = HashMap::new();
        let cell = |p: DVec3| (p / 0.1).floor().as_ivec3();
        let mut tips: Vec<Tip> = Vec::new();
        // the youngest reach grows first, so that no stem gets ahead of the others
        let mut queue: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
        let key = |born: f64| (born * 1e6) as u64;
        let mut rng = Rng::new(spec.seed);
        let mut stems = 0u32;
        for r in roots {
            // the nearest surface in 26 directions
            let found = (0..27)
                .filter(|i| *i != 13)
                .filter_map(|i| {
                    s.ray(
                        *r,
                        DVec3::new(
                            f64::from(i % 3) - 1.0,
                            f64::from(i / 3 % 3) - 1.0,
                            f64::from(i / 9) - 1.0,
                        )
                        .normalize(),
                        0.6,
                    )
                })
                .filter(|t| !spec.avoid.contains(&t.stuff))
                .min_by(|a, b| a.t.total_cmp(&b.t));
            let Some(t) = found else { continue };
            for k in 0..3 {
                let a = (f64::from(k) - 1.0) * 0.7 + rng.pm(0.3);
                let up = (DVec3::Y - t.normal * t.normal.y)
                    .normalize_or(t.normal.any_orthonormal_vector());
                nodes.push(IvyNode {
                    at: t.at + t.normal * SKIN,
                    normal: t.normal,
                    parent: None,
                    born: 0.0,
                    free: 0.0,
                    radius: 0.0,
                });
                let node = nodes.len() as u32 - 1;
                queue.push(Reverse((0, tips.len() as u32)));
                tips.push(Tip {
                    node,
                    dir: DQuat::from_axis_angle(t.normal, a) * up,
                    stem: stems,
                    left: spec.reach * rng.span(0.75, 1.0),
                    start: 0.0,
                    mother: u32::MAX,
                });
                stems += 1;
            }
        }
        while let Some(Reverse((_, id))) = queue.pop() {
            if nodes.len() >= spec.most {
                break;
            }
            let Tip {
                node,
                dir,
                stem,
                left,
                start,
                mother,
            } = tips[id as usize];
            let from = nodes[node as usize];
            if left <= 0.0 {
                continue;
            }
            // wander: slow noise along the stem, and a pull upwards on walls
            let sway = noise2(from.born * 2.2, f64::from(stem) * 7.3, spec.seed) - 0.5;
            let up = DVec3::Y - from.normal * from.normal.y;
            let want = if from.free > 0.0 {
                dir
            } else {
                DQuat::from_axis_angle(from.normal, sway * 1.1) * dir + up * spec.climb * 0.22
            };
            let want = if from.free > 0.0 {
                want.normalize_or(dir)
            } else {
                (want - from.normal * want.dot(from.normal)).normalize_or(dir)
            };
            let crowd = |p: DVec3| {
                let c = cell(p);
                // the first stems push through between the others
                let r2 = (spec.space * if start == 0.0 { 0.45 } else { 1.0 }).powi(2);
                (0..27).any(|i| {
                    near.get(&(c + IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1)))
                        .is_some_and(|l| {
                            l.iter().any(|(n, st)| {
                                let n = &nodes[*n as usize];
                                // not its own last stretch, and not the shoot it is just leaving
                                let kin = (*st == stem && from.born - n.born < 0.25)
                                    || (*st == mother && from.born - start < 0.22)
                                    || (start == 0.0 && from.born < 0.4);
                                !kin && n.at.distance_squared(p) < r2
                            })
                        })
                })
            };
            let side = if rng.next() < 0.5 { 1.0 } else { -1.0 };
            let next = [0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6].iter().find_map(|a| {
                let d = DQuat::from_axis_angle(from.normal, a * side) * want;
                feel(
                    s,
                    spec,
                    from.at,
                    from.normal,
                    d,
                    from.free,
                    stem.is_multiple_of(2),
                )
                .filter(|g| !crowd(g.at) && !covered(s, spec, g))
            });
            let Some(g) = next else { continue };
            let born = from.born + spec.step;
            nodes.push(IvyNode {
                at: g.at,
                normal: g.normal,
                parent: Some(node),
                born,
                free: g.free,
                radius: 0.0,
            });
            let new = nodes.len() as u32 - 1;
            near.entry(cell(g.at)).or_default().push((new, stem));
            tips[id as usize] = Tip {
                node: new,
                dir: g.dir,
                stem,
                left: left - spec.step,
                start,
                mother,
            };
            queue.push(Reverse((key(born), id)));
            if g.free == 0.0 && rng.next() < spec.branch * spec.step {
                let a = side * rng.span(0.5, 1.05);
                queue.push(Reverse((key(born), tips.len() as u32)));
                tips.push(Tip {
                    node: new,
                    dir: DQuat::from_axis_angle(g.normal, a) * g.dir,
                    stem: stems,
                    left: (left - spec.step) * rng.span(0.55, 0.95),
                    start: born,
                    mother: stem,
                });
                stems += 1;
            }
        }
        // wood as thick as the ends it feeds: r^2.5 adds up at a fork
        let mut ends = vec![0.0f64; nodes.len()];
        for i in (0..nodes.len()).rev() {
            ends[i] = ends[i].max(1.0);
            nodes[i].radius = (0.0016 * ends[i].powf(0.4)).min(0.03);
            if let Some(p) = nodes[i].parent {
                ends[p as usize] += ends[i];
            }
        }
        Self { nodes }
    }

    /// Age at which the last node appears.
    pub fn age(&self) -> f64 {
        self.nodes.iter().map(|n| n.born).fold(0.0, f64::max)
    }

    /// Nodes in chains from fork to end; each chain starts with the node it leaves.
    pub fn chains(&self) -> Vec<Vec<u32>> {
        let mut heir: Vec<Option<u32>> = vec![None; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            if let Some(p) = n.parent {
                let h = &mut heir[p as usize];
                // the first child goes on, others leave
                *h = h.or(Some(i as u32));
            }
        }
        let mut out = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            let first = n.parent.is_none_or(|p| heir[p as usize] != Some(i as u32));
            if first {
                let mut c: Vec<u32> = n.parent.into_iter().chain([i as u32]).collect();
                while let Some(h) = heir[c[c.len() - 1] as usize] {
                    c.push(h);
                }
                out.push(c);
            }
        }
        out
    }

    /// Adds the plant at the age `t` to a model: wood by chains, leaves in clumps of half a metre.
    pub fn put(&self, m: &mut BuildingModel, spec: &IvySpec, t: f64) {
        let was = (m.bears, m.tint);
        m.bears = false;
        let mut wood: BTreeMap<[i32; 3], PieceMesh> = BTreeMap::new();
        let mut green: BTreeMap<[i32; 3], [PieceMesh; 2]> = BTreeMap::new();
        let cell = |p: DVec3, s: f64| (p / s).floor().as_ivec3().to_array();
        for c in self.chains() {
            let mut alive: Vec<u32> = c
                .iter()
                .copied()
                .filter(|i| self.nodes[*i as usize].born <= t)
                .collect();
            alive.dedup();
            // one tube for each stretch of much the same thickness
            for run in alive.windows(9).step_by(8).chain(
                (!(alive.len().saturating_sub(1)).is_multiple_of(8))
                    .then(|| &alive[(alive.len() - 1) / 8 * 8..]),
            ) {
                let path: Vec<DVec3> = run.iter().map(|i| self.nodes[*i as usize].at).collect();
                if path.len() < 2 {
                    continue;
                }
                let own = &self.nodes[run[1] as usize];
                let old = ((t - own.born) / 3.0).clamp(0.25, 1.0);
                let r = (own.radius * old).max(0.0015);
                crate::building_trim::join(
                    wood.entry(cell(path[0], 1.5)).or_default(),
                    &tube(&path, r, if r > 0.006 { 6 } else { 4 }),
                );
            }
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.born > t {
                continue;
            }
            let mut rng = Rng::new(spec.seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let want = spec.leaves * spec.step;
            let count = want.floor() as u32 + u32::from(rng.next() < want.fract());
            for _ in 0..count {
                let young = ((t - n.born) / 0.5).clamp(0.12, 1.0);
                let size = spec.leaf * rng.span(0.55, 1.15) * young;
                // stalks lift the blade off the wall and turn it to the light
                let around = rng.span(0.0, TAU);
                let x = n.normal.any_orthonormal_vector();
                let off =
                    (x * around.cos() + n.normal.cross(x) * around.sin()) * rng.span(0.01, 0.055);
                let at = n.at + off + n.normal * rng.span(0.025, 0.075);
                let face =
                    (n.normal + DVec3::Y * rng.span(0.15, 0.65) + off * 5.0).normalize_or(DVec3::Y);
                let down = (-DVec3::Y + off * 6.0 + x * rng.pm(0.35)).normalize_or(-DVec3::Y);
                let down =
                    (down - face * down.dot(face)).normalize_or(face.any_orthonormal_vector());
                let g = green.entry(cell(at, 0.5)).or_default();
                leaf(&mut g[0], at, face, down, size, rng.next(), true);
                leaf(&mut g[1], at, face, down, size * 1.1, rng.next(), false);
            }
        }
        for q in wood.into_values() {
            m.once(q, Stuff::Bark);
        }
        for (k, [fine, far]) in green {
            let mid = (DVec3::from(k.map(f64::from)) + 0.5) * 0.5;
            let own = |mut q: PieceMesh| {
                q.vertices.iter_mut().for_each(|v| {
                    v.pos = (DVec3::from(v.pos.map(f64::from)) - mid)
                        .as_vec3()
                        .to_array()
                });
                q
            };
            let shape = m.shape_lods(
                vec![
                    PieceLod {
                        mesh: own(fine),
                        min_px: 90.0,
                    },
                    PieceLod {
                        mesh: own(far),
                        min_px: 0.0,
                    },
                ],
                Stuff::Leaf,
            );
            m.place(shape, mid, bevy_math::DMat3::IDENTITY, DVec3::ONE);
        }
        (m.bears, m.tint) = was;
    }
}

/// Half of an ivy leaf from the stalk to its tip, as (across, along) for a leaf 1 wide.
const HALF: [[f64; 2]; 8] = [
    [0.0, 0.10],
    [0.20, -0.06],
    [0.33, 0.02],
    [0.30, 0.20],
    [0.50, 0.34],
    [0.27, 0.52],
    [0.13, 0.66],
    [0.0, 1.02],
];

/// One leaf: five lobes folded along the middle, seen from both sides. `uv` lies in the leaf with
/// the stalk at 0; `edge` carries its shade.
fn leaf(m: &mut PieceMesh, at: DVec3, face: DVec3, down: DVec3, size: f64, shade: f64, fine: bool) {
    let side = face.cross(down);
    let base = m.vertices.len() as u32;
    let put = |m: &mut PieceMesh, x: f64, y: f64| {
        let fold = 0.16 * x.abs() - 0.22 * (y - 0.35).max(0.0).powi(2);
        let p = at + (side * x + down * y + face * fold) * size;
        let n = (face - side * x.signum() * 0.16 * f64::from(u8::from(x != 0.0))
            + down * 0.35 * (y - 0.35).max(0.0))
        .normalize();
        m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.as_vec3().to_array(),
            uv: DVec2::new(x, y).as_vec2().to_array(),
            edge: shade as f32,
        });
    };
    if fine {
        put(m, 0.0, 0.34);
        for [x, y] in HALF {
            put(m, x, y);
        }
        for [x, y] in &HALF[1..7] {
            put(m, -x, *y);
        }
        let ring = |i: u32| base + 1 + i;
        let right: Vec<u32> = (0..8).map(ring).collect();
        let left: Vec<u32> = [0].into_iter().chain(8..14).chain([7]).map(ring).collect();
        for w in right.windows(2) {
            m.indices.extend([base, w[1], w[0]]);
        }
        for w in left.windows(2) {
            m.indices.extend([base, w[0], w[1]]);
        }
    } else {
        for [x, y] in [[0.0, 0.0], [0.46, 0.28], [0.0, 1.0], [-0.46, 0.28]] {
            put(m, x, y);
        }
        m.indices.extend([0, 2, 1, 0, 3, 2].map(|i| base + i));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall with a ledge, a buttress and a window, over a floor.
    fn corner() -> (BuildingModel, TouchIndex) {
        let mut m = BuildingModel::default();
        let v = DVec3::new;
        m.block(v(-4.0, -0.2, -1.0), v(4.0, 0.0, 3.0), 0.0, Stuff::Granite);
        for j in 0..10 {
            for i in 0..8 {
                let (x, y) = (-4.0 + f64::from(i), 0.4 * f64::from(j));
                m.block(
                    v(x, y, -0.6),
                    v(x + 0.995, y + 0.395, 0.0),
                    0.01,
                    Stuff::Limestone,
                );
            }
        }
        m.block(
            v(-4.0, 2.4, 0.0),
            v(4.0, 2.55, 0.25),
            0.01,
            Stuff::Limestone,
        );
        m.block(v(1.0, 0.0, 0.0), v(1.6, 3.4, 0.6), 0.01, Stuff::Limestone);
        m.block(v(-2.0, 0.9, -0.02), v(-1.0, 2.1, 0.02), 0.0, Stuff::Glass);
        let s = TouchIndex::new(&m, v(-5.0, -1.0, -2.0), v(5.0, 6.0, 4.0), 0.15);
        (m, s)
    }

    #[test]
    fn ivy_climbs_and_leaves_the_window_clear() {
        let (mut m, s) = corner();
        let spec = IvySpec::default();
        let roots = [DVec3::new(-1.5, 0.05, 0.1), DVec3::new(0.8, 0.05, 0.1)];
        let p = Ivy::grow(&s, &roots, &spec);
        assert!(p.nodes.len() > 3000, "{} nodes", p.nodes.len());
        assert_eq!(p, Ivy::grow(&s, &roots, &spec), "same seed, same plant");
        let top = p.nodes.iter().map(|n| n.at.y).fold(0.0, f64::max);
        assert!(top > 3.0, "climbs to {top}");
        for (i, n) in p.nodes.iter().enumerate() {
            assert!(n.at.is_finite() && n.normal.is_normalized());
            if n.free == 0.0 {
                assert!(
                    s.ray(n.at + n.normal * 0.02, -n.normal, 0.05).is_some(),
                    "holds on"
                );
                let on = n.at.x > -1.98
                    && n.at.x < -1.02
                    && n.at.y > 0.92
                    && n.at.y < 2.08
                    && n.at.z > 0.0;
                assert!(!on, "on the window at {}", n.at);
            }
            assert!(n.free <= spec.free);
            if let Some(q) = n.parent {
                let q = &p.nodes[q as usize];
                assert!(
                    (q.born - n.born).abs() < spec.step * 1.01
                        && q.radius >= n.radius
                        && n.parent.is_some_and(|q| (q as usize) < i)
                );
                assert!(
                    q.at.distance(n.at) < spec.step * 2.0 + 0.1,
                    "jump of {}",
                    q.at.distance(n.at)
                );
            }
        }
        // on the ledge, round the buttress
        assert!(p.nodes.iter().any(|n| n.normal.y > 0.9 && n.at.y > 2.0));
        assert!(
            p.nodes
                .iter()
                .any(|n| n.normal.x.abs() > 0.9 && n.at.z > 0.1)
        );
        // and some ends hang over the ledge
        assert!(p.nodes.iter().any(|n| n.free > 0.2));
        let before = m.pieces.len();
        p.put(&mut m, &spec, p.age());
        println!(
            "{} nodes, {} chains, {} pieces, {} triangles, top {top:.2}",
            p.nodes.len(),
            p.chains().len(),
            m.pieces.len() - before,
            m.shapes[before..]
                .iter()
                .map(|s| s.lods[0].mesh.indices.len() / 3)
                .sum::<usize>()
        );
    }

    #[test]
    fn ivy_survives_bad_input() {
        let (mut m, s) = corner();
        let spec = IvySpec::default();
        assert!(
            Ivy::grow(&s, &[DVec3::splat(f64::NAN), DVec3::splat(40.0)], &spec)
                .nodes
                .is_empty()
        );
        assert!(
            Ivy::grow(&TouchIndex::default(), &[DVec3::ZERO], &spec)
                .nodes
                .is_empty()
        );
        Ivy::default().put(&mut m, &spec, 1.0);
    }
}
