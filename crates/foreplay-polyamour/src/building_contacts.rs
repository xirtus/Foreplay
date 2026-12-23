// SPDX-License-Identifier: MPL-2.0
//! Finds where the pieces of a building really touch (`foreplay-polyamour::building_contacts`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Boxes show how beams and slabs meet, but not arch stones, ribs, vault webs or the shell of a
//! dome. Here every piece is covered with small patches; from each patch a short ray looks for the
//! face of another piece in front of it, or for the solid it is stuck in. The patches that find the
//! same neighbour make one [`Contact`] with their shared area. Copies of a shape share one search
//! tree, so a cathedral takes seconds.

use crate::building_model::{
    BuildingModel, Contact, ModelBox, ModelPiece, ModelShape, Storey, Stuff,
};
use crate::demolish::FOOT;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;

/// How far one piece may be sunk into another and still show the two faces to each other.
const SUNK: f64 = 0.12;
/// Distance over which a patch inside another solid looks for its way out.
const OUT: f64 = 0.8;
/// Patches on one piece at most, and what one of them covers at least.
const PATCHES: usize = 320;
const PATCH: f64 = 0.0016;
/// Shapes with more triangles than this use a coarser level, if they have one.
const FINE: usize = 6000;

/// Triangles of one shape in a tree of boxes.
struct Solid {
    tris: Vec<[DVec3; 3]>,
    nodes: Vec<Node>,
    /// Sums of the areas of the triangles.
    run: Vec<f64>,
}

struct Node {
    lo: DVec3,
    hi: DVec3,
    /// Leaf: first triangle and number. Fork: right child (the left one follows) and 0.
    at: u32,
    n: u32,
}

impl Solid {
    fn new(s: &ModelShape) -> Self {
        let lod = s
            .lods
            .iter()
            .find(|l| l.mesh.indices.len() / 3 <= FINE)
            .or(s.lods.last());
        let mut tris: Vec<[DVec3; 3]> = lod.map_or_else(Vec::new, |l| {
            let p = |i: u32| DVec3::from(l.mesh.vertices[i as usize].pos.map(f64::from));
            l.mesh
                .indices
                .chunks_exact(3)
                .map(|t| [p(t[0]), p(t[1]), p(t[2])])
                .filter(|t| (t[1] - t[0]).cross(t[2] - t[0]).length_squared() > 1e-18)
                .collect()
        });
        let mut nodes = Vec::new();
        if !tris.is_empty() {
            let n = tris.len();
            grow(&mut tris, 0, n, &mut nodes);
        }
        let mut sum = 0.0;
        let run = tris
            .iter()
            .map(|t| {
                sum += (t[1] - t[0]).cross(t[2] - t[0]).length() * 0.5;
                sum
            })
            .collect();
        Self { tris, nodes, run }
    }

    /// Every crossing of the ray `from + dir t` for t in `span`: t and whether it goes in there.
    fn cross(&self, from: DVec3, dir: DVec3, span: [f64; 2], out: &mut Vec<(f64, bool)>) {
        let inv = dir.recip();
        let mut todo = [0u32; 64];
        let mut top = usize::from(!self.nodes.is_empty());
        while top > 0 {
            top -= 1;
            let k = todo[top] as usize;
            let node = &self.nodes[k];
            let (a, b) = ((node.lo - from) * inv, (node.hi - from) * inv);
            // a flat box seen along its plane gives NaN, which min and max pass over
            let (near, far) = (0..3).fold((span[0], span[1]), |(n, f), i| {
                (n.max(a[i].min(b[i])), f.min(a[i].max(b[i])))
            });
            if near > far + 1e-9 {
                continue;
            }
            if node.n == 0 {
                todo[top] = node.at;
                todo[top + 1] = k as u32 + 1;
                top += 2;
                continue;
            }
            for q in &self.tris[node.at as usize..(node.at + node.n) as usize] {
                let (e, f) = (q[1] - q[0], q[2] - q[0]);
                let h = dir.cross(f);
                let det = e.dot(h);
                if det.abs() < 1e-14 {
                    continue;
                }
                let s = (from - q[0]) / det;
                let u = s.dot(h);
                let g = s.cross(e);
                let v = dir.dot(g);
                let t = f.dot(g);
                if u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9 && t >= span[0] && t <= span[1] {
                    out.push((t, det > 0.0));
                }
            }
        }
    }
}

fn grow(tris: &mut [[DVec3; 3]], from: usize, to: usize, nodes: &mut Vec<Node>) {
    let part = &mut tris[from..to];
    let (lo, hi) = part
        .iter()
        .flatten()
        .fold((DVec3::MAX, DVec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let k = nodes.len();
    nodes.push(Node {
        lo,
        hi,
        at: from as u32,
        n: (to - from) as u32,
    });
    if part.len() <= 4 {
        return;
    }
    let d = hi - lo;
    let axis = if d.x >= d.y && d.x >= d.z {
        0
    } else if d.y >= d.z {
        1
    } else {
        2
    };
    let mid = part.len() / 2;
    part.select_nth_unstable_by(mid, |a, b| {
        (a[0][axis] + a[1][axis] + a[2][axis]).total_cmp(&(b[0][axis] + b[1][axis] + b[2][axis]))
    });
    grow(tris, from, from + mid, nodes);
    nodes[k].at = nodes.len() as u32;
    nodes[k].n = 0;
    grow(tris, from + mid, to, nodes);
}

#[derive(Clone, Copy, Default)]
struct Patches {
    area: f64,
    point: DVec3,
    normal: DVec3,
    /// Shortest way to the other piece, and its direction.
    gap: f64,
    way: DVec3,
}

/// Where the pieces of `m` touch: faces at most `gap` metres apart that look at each other, and
/// parts of a piece that are sunk into another. Sorted by the numbers of the pieces, `a < b`.
pub fn contacts(m: &BuildingModel, gap: f64) -> Vec<Contact> {
    let gap = if gap.is_finite() {
        gap.clamp(0.0, 0.5)
    } else {
        0.0
    };
    let boxes = m.boxes();
    // both sides measured the same joint: the smaller piece did it with the finer patches
    let mut joints: HashMap<(u32, u32), [Patches; 2]> = HashMap::new();
    for (i, list) in probe(m, &boxes, gap, None).into_iter().enumerate() {
        for (j, p) in list {
            let i = i as u32;
            joints.entry((i.min(j), i.max(j))).or_default()[usize::from(i > j)] = p;
        }
    }
    let size = |i: u32| boxes[i as usize].half.element_product();
    let mut out: Vec<Contact> = joints
        .into_iter()
        .map(|((a, b), s)| {
            let first = if s[0].area > 0.0 && (s[1].area == 0.0 || size(a) <= size(b)) {
                0
            } else {
                1
            };
            let p = s[first];
            let way = if first == 0 { 1.0 } else { -1.0 };
            let apart =
                (boxes[b as usize].center - boxes[a as usize].center).normalize_or(DVec3::Y);
            Contact {
                a,
                b,
                point: p.point / p.area,
                normal: (p.normal / p.area * way)
                    .try_normalize()
                    .filter(|_| p.normal.length() > p.area * 0.05)
                    .unwrap_or(apart),
                area: p.area,
            }
        })
        .collect();
    out.sort_by_key(|c| (c.a, c.b));
    out
}

/// What the patches of every piece, or of those in `only`, find on other pieces.
fn probe(
    m: &BuildingModel,
    boxes: &[ModelBox],
    gap: f64,
    only: Option<&[bool]>,
) -> Vec<Vec<(u32, Patches)>> {
    let mut used = vec![false; m.shapes.len()];
    for p in &m.pieces {
        if let Some(u) = used.get_mut(p.shape as usize) {
            *u = true;
        }
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let solids: Vec<Option<Solid>> = shared(m.shapes.len(), threads, |i| {
        used[i].then(|| Solid::new(&m.shapes[i]))
    });
    let round: Vec<(DVec3, DVec3)> = boxes
        .iter()
        .map(|b| {
            let r = (0..3).map(|i| b.axes[i].abs() * b.half[i]).sum::<DVec3>() + gap + 1e-6;
            (b.center - r, b.center + r)
        })
        .collect();
    let near = neighbours(&round);
    let place: Vec<Option<(DMat3, DVec3, DMat3)>> = m
        .pieces
        .iter()
        .map(|p| {
            let c = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
            let a = DMat3::from_cols(c(0), c(1), c(2));
            (a.determinant().abs() > 1e-12 && a.is_finite() && c(3).is_finite())
                .then(|| (a, c(3), a.inverse()))
        })
        .collect();
    shared(m.pieces.len(), threads, |i| {
        let mut out: Vec<(u32, Patches)> = Vec::new();
        let (Some(solid), Some((turn, at, _))) = (
            solids
                .get(m.pieces[i].shape as usize)
                .and_then(Option::as_ref),
            place[i],
        ) else {
            return out;
        };
        if near[i].is_empty() || solid.tris.is_empty() || only.is_some_and(|o| !o[i]) {
            return out;
        }
        let flip = turn.determinant().signum();
        let whole = solid.run[solid.run.len() - 1];
        let scale = turn.determinant().abs().cbrt();
        let n = ((whole * scale * scale / PATCH) as usize).clamp(24, PATCHES);
        let mut hits = Vec::new();
        for k in 0..n {
            // evenly over the area, and spread inside each triangle
            let want = whole * (k as f64 + 0.5) / n as f64;
            let t = solid
                .run
                .partition_point(|r| *r < want)
                .min(solid.tris.len() - 1);
            let q = solid.tris[t].map(|v| turn * v + at);
            let (mut u, mut v) = (
                (k as f64 * 0.754_877_666_246_693).fract(),
                (k as f64 * 0.569_840_290_998_053).fract(),
            );
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let p = q[0] + (q[1] - q[0]) * u + (q[2] - q[0]) * v;
            let normal = ((q[1] - q[0]).cross(q[2] - q[0]) * flip).normalize_or_zero();
            let area = whole * scale * scale / n as f64;
            for &j in &near[i] {
                let b = &boxes[j as usize];
                let d = p - b.center;
                if (0..3).any(|a| d.dot(b.axes[a]).abs() > b.half[a] + gap + 1e-6) {
                    continue;
                }
                let (Some(other), Some((_, to, back))) = (
                    solids
                        .get(m.pieces[j as usize].shape as usize)
                        .and_then(Option::as_ref),
                    place[j as usize],
                ) else {
                    continue;
                };
                hits.clear();
                other.cross(back * (p - to), back * normal, [-SUNK, OUT], &mut hits);
                hits.sort_by(|a, b| a.0.total_cmp(&b.0));
                // a mirrored copy turns inside and outside round
                let mirrored = back.determinant() < 0.0;
                let faces = hits.iter().any(|h| (h.1 != mirrored) && h.0 <= gap + 1e-6);
                let inside = hits
                    .iter()
                    .find(|h| h.0 > 0.0)
                    .is_some_and(|h| h.1 == mirrored);
                if !(faces || inside) {
                    continue;
                }
                let e = match out.iter_mut().position(|o| o.0 == j) {
                    Some(e) => &mut out[e].1,
                    None => {
                        out.push((j, Patches::default()));
                        let last = out.len() - 1;
                        &mut out[last].1
                    }
                };
                let way = hits
                    .iter()
                    .filter(|h| h.1 != mirrored)
                    .map(|h| h.0.max(0.0))
                    .fold(f64::INFINITY, f64::min);
                if e.area == 0.0 || way < e.gap {
                    (e.gap, e.way) = (way, normal);
                }
                e.area += area;
                e.point += p * area;
                e.normal += normal * area;
            }
        }
        out
    })
}

/// For each piece, whether a chain of touching pieces carries it to one that stands within `reach`
/// metres of the height `ground`.
pub fn grounded(m: &BuildingModel, joints: &[Contact], ground: f64, reach: f64) -> Vec<bool> {
    let boxes = m.boxes();
    let mut to = vec![Vec::new(); boxes.len()];
    for c in joints {
        if (c.a.max(c.b) as usize) < to.len() {
            to[c.a as usize].push(c.b);
            to[c.b as usize].push(c.a);
        }
    }
    let mut held: Vec<bool> = boxes
        .iter()
        .map(|b| {
            b.center.y - (0..3).map(|i| b.axes[i].y.abs() * b.half[i]).sum::<f64>()
                <= ground + reach
        })
        .collect();
    let mut todo: Vec<u32> = (0..held.len() as u32)
        .filter(|i| held[*i as usize])
        .collect();
    while let Some(i) = todo.pop() {
        for &j in &to[i as usize] {
            if !std::mem::replace(&mut held[j as usize], true) {
                todo.push(j);
            }
        }
    }
    held
}

/// Groups of touching pieces that hang in the air, each sorted, the largest first.
pub fn floating(held: &[bool], joints: &[Contact]) -> Vec<Vec<u32>> {
    fn root(g: &mut [u32], mut i: u32) -> u32 {
        while g[i as usize] != i {
            g[i as usize] = g[g[i as usize] as usize];
            i = g[i as usize];
        }
        i
    }
    let mut group: Vec<u32> = (0..held.len() as u32).collect();
    for j in joints {
        let (a, b) = (root(&mut group, j.a), root(&mut group, j.b));
        group[a.max(b) as usize] = a.min(b);
    }
    let mut sets: HashMap<u32, Vec<u32>> = HashMap::new();
    for i in (0..held.len() as u32).filter(|i| !held[*i as usize]) {
        sets.entry(root(&mut group, i)).or_default().push(i);
    }
    let mut sets: Vec<_> = sets.into_values().collect();
    sets.sort_by_key(|s| (std::cmp::Reverse(s.len()), s[0]));
    sets
}

/// What is laid from parts a crane can lift. Beams, rails and ropes of other stuff are long by
/// nature.
fn laid_in_parts(s: Stuff, middle: f64) -> bool {
    use Stuff::*;
    match s {
        Marble | Limestone | Travertine | Sandstone | Granite | Brick | Adobe | Concrete
        | Mortar | GlazedTile | Terracotta | Plaster | Stucco | Slate | Lead | Zinc | Verdigris
        | Paving => true,
        Timber | PaintedWood => middle > 2.5,
        _ => false,
    }
}

impl BuildingModel {
    /// Cuts walls, floors, roofs and paving longer than `limit` metres into the blocks, panels and
    /// sheets they are laid from, see [`crate::take_apart::cut`]; all else stays as it is.
    /// Contacts of the cut pieces are dropped, so [`BuildingModel::make_solid`] comes after.
    pub fn cut_large(&mut self, limit: f64) -> usize {
        let large: Vec<bool> = self
            .boxes()
            .iter()
            .map(|b| {
                let mut h = (b.half * 2.0).to_array();
                h.sort_by(f64::total_cmp);
                h[2] > limit && h[0] > 1e-3 && laid_in_parts(b.stuff, h[1])
            })
            .collect();
        let n = large.iter().filter(|l| **l).count();
        if n == 0 {
            return 0;
        }
        let mut whole = Self::default();
        for (p, _) in self.pieces.iter().zip(&large).filter(|x| *x.1) {
            // drawn where it stands, so that stretched shapes are cut too
            let col = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
            let (t, at) = (DMat3::from_cols(col(0), col(1), col(2)), col(3));
            let turn = t.inverse().transpose();
            let s = &self.shapes[p.shape as usize];
            let Some(l) = s.lods.first() else { continue };
            let mut mesh = l.mesh.clone();
            for v in &mut mesh.vertices {
                v.pos = (t * DVec3::from(v.pos.map(f64::from)) + at)
                    .as_vec3()
                    .to_array();
                v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
                    .normalize_or(DVec3::Y)
                    .as_vec3()
                    .to_array();
            }
            if t.determinant() < 0.0 {
                mesh.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
            }
            (whole.tint, whole.bears, whole.storey) = (p.tint, p.bears, p.storey);
            whole.once(mesh, s.stuff);
        }
        let parts = crate::take_apart::cut(&whole, &crate::take_apart::Blocks::coarse());
        let mut i = 0;
        self.drop_pieces(|_, _| {
            i += 1;
            large[i - 1]
        });
        // `append` would count the storeys twice
        let shapes = self.shapes.len() as u32;
        self.shapes.extend(parts.shapes);
        self.pieces
            .extend(parts.pieces.into_iter().map(|p| ModelPiece {
                shape: p.shape + shapes,
                ..p
            }));
        n
    }

    /// Leaves out the pieces that `out` picks; the others keep their order and joints.
    fn drop_pieces(&mut self, mut out: impl FnMut(&ModelPiece, Stuff) -> bool) {
        let mut kept = 0u32;
        let mut to = Vec::with_capacity(self.pieces.len());
        let shapes = &self.shapes;
        self.pieces.retain(|p| {
            let keep = !out(p, shapes[p.shape as usize].stuff);
            to.push(keep.then_some(kept));
            kept += u32::from(keep);
            keep
        });
        if to.len() > self.pieces.len() {
            self.contacts = self
                .contacts
                .iter()
                .filter_map(|c| {
                    Some(Contact {
                        a: to[c.a as usize]?,
                        b: to[c.b as usize]?,
                        ..*c
                    })
                })
                .collect();
        }
    }

    /// Makes the model fit to be taken apart: closes open pieces, moves groups that hang up to
    /// `reach` metres from what should carry them until they touch it, and replaces the contacts
    /// by the real ones. [`Stuff::Dark`] is left out and water carries nothing. Returns the pieces that still hang in the air.
    pub fn make_solid(&mut self, reach: f64) -> Vec<u32> {
        // painted darkness behind windows is nothing one could break
        self.drop_pieces(|_, s| s == Stuff::Dark);
        self.seal();
        self.number_storeys();
        for p in &mut self.pieces {
            p.bears &= self.shapes[p.shape as usize].stuff != Stuff::Water;
        }
        let foot =
            |b: &ModelBox| b.center.y - (0..3).map(|k| b.axes[k].y.abs() * b.half[k]).sum::<f64>();
        let lowest = |any: bool| {
            self.boxes()
                .iter()
                .filter(|b| any || b.bears)
                .map(foot)
                .fold(f64::INFINITY, f64::min)
        };
        // as `demolish::Structure` has it
        let ground = Some(lowest(false))
            .filter(|y| y.is_finite())
            .unwrap_or_else(|| lowest(true))
            .max(0.0);
        for round in 0..6 {
            self.contacts = contacts(self, JOINT);
            let held = grounded(self, &self.contacts, ground, FOOT);
            let groups = floating(&held, &self.contacts);
            if groups.is_empty() {
                self.mark_carriers(ground);
                return Vec::new();
            }
            let loose: Vec<bool> = held.iter().map(|h| !h).collect();
            let near = probe(self, &self.boxes(), reach.clamp(0.0, 0.5), Some(&loose));
            let mut moved = false;
            for g in &groups {
                let best = g
                    .iter()
                    .flat_map(|i| &near[*i as usize])
                    .filter(|n| held[n.0 as usize] && n.1.gap.is_finite())
                    .min_by(|a, b| a.1.gap.total_cmp(&b.1.gap));
                if let Some((_, p)) = best {
                    let d = p.way * (p.gap + 0.001);
                    for i in g {
                        for r in 0..3 {
                            self.pieces[*i as usize].m[r][3] += d[r] as f32;
                        }
                    }
                    moved = true;
                }
            }
            if !moved || round == 5 {
                break;
            }
        }
        // what a move does not help, a pin does; a group may hang on another that was just held
        self.contacts = contacts(self, JOINT);
        loop {
            let held = grounded(self, &self.contacts, ground, FOOT);
            let groups = floating(&held, &self.contacts);
            let n = groups.len();
            let left = self.pin(groups, &held, reach);
            if n == 0 || left.len() == held.iter().filter(|h| !**h).count() {
                self.mark_carriers(ground);
                return left;
            }
        }
    }

    /// Structure that rests on something noted as ornament, such as a drum on a cornice: what lies
    /// between it and the ground bears too.
    fn mark_carriers(&mut self, ground: f64) {
        let boxes = self.boxes();
        let mut to = vec![Vec::new(); boxes.len()];
        for c in &self.contacts {
            to[c.a as usize].push(c.b);
            to[c.b as usize].push(c.a);
        }
        // the way down with the fewest ornaments on it
        let mut cost = vec![u32::MAX; boxes.len()];
        let mut below: Vec<Option<u32>> = vec![None; boxes.len()];
        let mut todo = std::collections::VecDeque::new();
        for (i, b) in boxes.iter().enumerate() {
            if b.center.y - (0..3).map(|k| b.axes[k].y.abs() * b.half[k]).sum::<f64>()
                <= ground + FOOT
            {
                cost[i] = u32::from(!self.pieces[i].bears);
                if cost[i] == 0 {
                    todo.push_front(i as u32)
                } else {
                    todo.push_back(i as u32)
                }
            }
        }
        while let Some(i) = todo.pop_front() {
            for &j in &to[i as usize] {
                if self.shapes[self.pieces[j as usize].shape as usize].stuff == Stuff::Water {
                    continue;
                }
                let step = u32::from(!self.pieces[j as usize].bears);
                if cost[i as usize] + step < cost[j as usize] {
                    cost[j as usize] = cost[i as usize] + step;
                    below[j as usize] = Some(i);
                    if step == 0 {
                        todo.push_front(j)
                    } else {
                        todo.push_back(j)
                    }
                }
            }
        }
        for i in 0..boxes.len() {
            if !self.pieces[i].bears || cost[i] == 0 || cost[i] == u32::MAX {
                continue;
            }
            let mut at = i;
            while let Some(b) = below[at] {
                at = b as usize;
                self.pieces[at].bears = true;
            }
            self.pieces[at].bears = true;
        }
    }

    /// Gives pieces without a storey the one at their height. A model without any becomes a single
    /// storey over its whole ground.
    fn number_storeys(&mut self) {
        let Some((lo, hi)) = self.bounds() else {
            return;
        };
        if self.storeys.is_empty() {
            let outline = vec![
                DVec2::new(lo.x, -hi.z),
                DVec2::new(hi.x, -hi.z),
                DVec2::new(hi.x, -lo.z),
                DVec2::new(lo.x, -lo.z),
            ];
            self.storeys.push(Storey {
                outline,
                holes: vec![],
                elevation: lo.y,
                height: hi.y - lo.y,
            });
        }
        let boxes = self.boxes();
        for (p, b) in self.pieces.iter_mut().zip(&boxes) {
            if usize::from(p.storey) >= self.storeys.len() {
                let below = self
                    .storeys
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.elevation <= b.center.y);
                p.storey = below
                    .max_by(|a, b| a.1.elevation.total_cmp(&b.1.elevation))
                    .map_or(0, |s| s.0 as u16);
            }
        }
    }

    /// Holds groups that cannot be moved onto anything at the nearest piece: where the two stand
    /// against each other by a joint of a fifth of the smaller one's width, else by an iron pin of
    /// 2 by 2 cm, as masons do. Returns the pieces further than `reach` from everything.
    fn pin(&mut self, groups: Vec<Vec<u32>>, held: &[bool], reach: f64) -> Vec<u32> {
        let boxes = self.boxes();
        let size = |b: &ModelBox| {
            DVec3::from(
                [0, 1, 2].map(|r| (0..3).map(|k| b.axes[k][r].abs() * b.half[k]).sum::<f64>()),
            )
        };
        let extent: Vec<DVec3> = boxes.iter().map(size).collect();
        let mut left = Vec::new();
        for g in groups {
            let mut best = (f64::INFINITY, 0, 0);
            for &i in &g {
                let (b, e) = (&boxes[i as usize], extent[i as usize]);
                for j in (0..boxes.len()).filter(|j| held[*j]) {
                    let d = ((boxes[j].center - b.center).abs() - e - extent[j])
                        .max(DVec3::ZERO)
                        .length();
                    // of several that touch, the one that is closest to the middle
                    let d = d + 1e-3 * boxes[j].center.distance(b.center);
                    if d < best.0 {
                        best = (d, i, j as u32);
                    }
                }
            }
            if best.0 > reach {
                left.extend(g);
                continue;
            }
            let (a, b) = (boxes[best.1 as usize].center, boxes[best.2 as usize].center);
            let seat = [best.1, best.2]
                .map(|i| (2.0 * boxes[i as usize].half.min_element()).powi(2))
                .into_iter()
                .fold(f64::INFINITY, f64::min)
                * 0.2;
            let area = if best.0 < 0.02 { seat.max(4e-4) } else { 4e-4 };
            let (from, to) = (best.1.min(best.2), best.1.max(best.2));
            let normal = (b - a).normalize_or(DVec3::Y) * if from == best.1 { 1.0 } else { -1.0 };
            self.contacts.push(Contact {
                a: from,
                b: to,
                point: (a + b) * 0.5,
                normal,
                area,
            });
        }
        left
    }
}

/// Widest joint over which two faces count as touching.
pub const JOINT: f64 = 0.004;

/// Edges of the finest level that do not have a partner running the other way: 0 for a closed
/// solid. Points closer than a hundredth of a millimetre count as one.
pub fn open_edges(s: &ModelShape) -> usize {
    let Some(l) = s.lods.first() else { return 0 };
    let key = |i: u32| {
        l.mesh.vertices[i as usize]
            .pos
            .map(|x| (f64::from(x) * 1e5).round() as i64)
    };
    let mut ids = HashMap::new();
    let of: Vec<u32> = (0..l.mesh.vertices.len() as u32)
        .map(|i| {
            let n = ids.len() as u32;
            *ids.entry(key(i)).or_insert(n)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in l.mesh.indices.chunks_exact(3) {
        let t = [of[t[0] as usize], of[t[1] as usize], of[t[2] as usize]];
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a != b {
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
    }
    edges.values().map(|n| n.unsigned_abs() as usize).sum()
}

/// Volume of the finest level in cubic metres; below 0 when it is inside out.
pub fn volume(s: &ModelShape) -> f64 {
    let Some(l) = s.lods.first() else { return 0.0 };
    let p = |i: u32| DVec3::from(l.mesh.vertices[i as usize].pos.map(f64::from));
    l.mesh
        .indices
        .chunks_exact(3)
        .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))))
        .sum::<f64>()
        / 6.0
}

/// `f(0..n)` on some threads, results in order.
fn shared<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, Vec<T>)> = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let a = next.fetch_add(64, std::sync::atomic::Ordering::Relaxed);
                        if a >= n {
                            return mine;
                        }
                        mine.push((a, (a..(a + 64).min(n)).map(&f).collect::<Vec<T>>()));
                    }
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    parts.sort_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

/// Pieces whose upright boxes meet, for every piece.
fn neighbours(b: &[(DVec3, DVec3)]) -> Vec<Vec<u32>> {
    let mut order: Vec<u32> = (0..b.len() as u32)
        .filter(|i| b[*i as usize].0.is_finite() && b[*i as usize].1.is_finite())
        .collect();
    // sweep along the longest side of the building
    let (lo, hi) = order.iter().fold((DVec3::MAX, DVec3::MIN), |(l, h), i| {
        (l.min(b[*i as usize].0), h.max(b[*i as usize].1))
    });
    let d = hi - lo;
    let axis = if d.x >= d.y && d.x >= d.z {
        0
    } else if d.z >= d.y {
        2
    } else {
        1
    };
    order.sort_by(|x, y| b[*x as usize].0[axis].total_cmp(&b[*y as usize].0[axis]));
    let mut out = vec![Vec::new(); b.len()];
    let mut live: Vec<u32> = Vec::new();
    for i in order {
        let (l, h) = b[i as usize];
        live.retain(|j| b[*j as usize].1[axis] >= l[axis]);
        for &j in &live {
            let (p, q) = b[j as usize];
            if p.cmple(h).all() && l.cmple(q).all() {
                out[i as usize].push(j);
                out[j as usize].push(i);
            }
        }
        live.push(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_model::Stuff;
    use crate::landmark_set::landmarks;

    #[test]
    fn contacts_find_faces_sunk_ends_and_gaps() {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        let v = DVec3::new;
        m.block(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 0.005, Stuff::Limestone);
        m.block(
            v(0.0, 1.002, 0.0),
            v(1.0, 2.0, 0.5),
            0.005,
            Stuff::Limestone,
        );
        // sunk 0.3 m into the second
        m.block(v(0.4, 1.4, 0.2), v(0.6, 1.6, 3.0), 0.002, Stuff::Timber);
        // 5 cm above the second: does not touch
        m.block(v(0.0, 2.05, 0.0), v(1.0, 2.5, 0.5), 0.005, Stuff::Limestone);
        // beside the first, corner to corner in the box only
        m.block(v(1.0, 1.02, 0.0), v(2.0, 2.0, 1.0), 0.005, Stuff::Limestone);
        let c = contacts(&m, 0.004);
        let pairs: Vec<_> = c.iter().map(|c| (c.a, c.b)).collect();
        assert_eq!(pairs, [(0, 1), (1, 2), (1, 4)], "{c:?}");
        assert!(
            (c[0].area - 0.5).abs() < 0.06 && c[0].normal.y > 0.99,
            "{:?}",
            c[0]
        );
        assert!(c[0].point.distance(v(0.5, 1.0, 0.25)) < 0.05, "{:?}", c[0]);
        assert_eq!(grounded(&m, &c, 0.0, 0.05), [true, true, true, false, true]);
        assert!(
            m.shapes
                .iter()
                .all(|s| open_edges(s) == 0 && volume(s) > 0.0)
        );
        assert!(contacts(&BuildingModel::default(), f64::NAN).is_empty());
        // the one in the air comes down
        assert!(m.make_solid(0.3).is_empty());
        assert!(
            (m.bounds().unwrap().1.y - 2.45).abs() < 0.003,
            "{:?}",
            m.bounds()
        );
    }

    #[test]
    fn long_walls_become_blocks_and_stand() {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        m.storeys.push(Storey {
            outline: vec![],
            holes: vec![],
            elevation: 0.0,
            height: 4.0,
        });
        m.block(
            DVec3::ZERO,
            DVec3::new(2.0, 0.5, 0.6),
            0.0,
            Stuff::Limestone,
        );
        m.block(
            DVec3::new(0.0, 0.5, 0.0),
            DVec3::new(16.0, 4.5, 0.6),
            0.0,
            Stuff::Limestone,
        );
        // a beam is long by nature
        m.block(
            DVec3::new(0.0, 4.5, 0.2),
            DVec3::new(16.0, 4.8, 0.5),
            0.0,
            Stuff::Steel,
        );
        let all = |m: &BuildingModel| {
            m.pieces
                .iter()
                .map(|p| volume(&m.shapes[p.shape as usize]))
                .sum::<f64>()
        };
        let before = all(&m);
        assert_eq!(m.cut_large(7.0), 1);
        assert!(m.pieces.len() > 20, "{} pieces", m.pieces.len());
        assert!(
            (all(&m) - before).abs() < 0.02 * before,
            "{} of {before}",
            all(&m)
        );
        assert!(
            m.boxes()
                .iter()
                .filter(|b| b.stuff == Stuff::Limestone)
                .all(|b| b.half.max_element() < 3.0)
        );
        assert!(m.make_solid(0.5).is_empty());
        assert_eq!(m.storeys.len(), 1);
    }

    #[test]
    fn landmarks_can_be_made_solid() {
        for id in ["roman_temple", "arch_of_titus"] {
            let m = landmarks()
                .find(|l| l.id == id)
                .unwrap()
                .build_solid()
                .unwrap();
            assert!(m.shapes.iter().all(|s| volume(s) > 0.0), "{id}");
            assert!(
                m.pieces
                    .iter()
                    .all(|p| usize::from(p.storey) < m.storeys.len()),
                "{id}"
            );
            let ground = m.bounds().unwrap().0.y.max(0.0);
            assert!(
                grounded(&m, &m.contacts, ground, 0.10).iter().all(|h| *h),
                "{id}"
            );
        }
    }

    /// What still has to be done: `AUDIT=gothic cargo test -- --ignored audit_landmarks`.
    #[test]
    #[ignore = "prints a table"]
    fn audit_landmarks() {
        let want = std::env::var("AUDIT").unwrap_or_default();
        for l in landmarks().filter(|l| want.is_empty() || want.split(',').any(|w| l.id == w)) {
            let Ok(mut m) = (l.build)() else { continue };
            let t = std::time::Instant::now();
            let open = m.shapes.iter().filter(|s| open_edges(s) > 0).count();
            let cut = m.cut_large(7.0);
            println!("{}: {cut} large pieces cut", l.id);
            let was = m.pieces.clone();
            m.make_solid(0.5);
            let moved = was
                .iter()
                .zip(&m.pieces)
                .filter(|(a, b)| a.m != b.m)
                .count();
            let left: Vec<u32> = (0..m.shapes.len() as u32)
                .filter(|i| volume(&m.shapes[*i as usize]) <= 1e-9)
                .collect();
            println!(
                "{} shapes, {open} open, {} cannot be closed, {moved} pieces moved, {:.1} s",
                m.shapes.len(),
                left.len(),
                t.elapsed().as_secs_f64()
            );
            for i in left.iter().step_by(left.len() / 8 + 1) {
                let s = &m.shapes[*i as usize];
                let n = m.pieces.iter().filter(|p| p.shape == *i).count();
                let at = m
                    .pieces
                    .iter()
                    .find(|p| p.shape == *i)
                    .map(|p| [p.m[0][3], p.m[1][3], p.m[2][3]]);
                let bears = m.pieces.iter().any(|p| p.shape == *i && p.bears);
                println!(
                    "   {:?} x{n} bears {bears} {:.2} {:.2} {} triangles, volume {:.5} at {at:?}",
                    s.stuff,
                    s.lo,
                    s.hi,
                    s.lods[0].mesh.indices.len() / 3,
                    volume(s)
                );
            }
            let t = std::time::Instant::now();
            let c = std::mem::take(&mut m.contacts);
            let s = t.elapsed().as_secs_f64();
            let foot = m.bounds().map_or(0.0, |b| b.0.y);
            let held = grounded(&m, &c, foot.max(0.0), 0.10);
            let mut open: HashMap<Stuff, [usize; 2]> = HashMap::new();
            let shut: Vec<bool> = m
                .shapes
                .iter()
                .map(|s| open_edges(s) == 0 && volume(s) > 0.0)
                .collect();
            let mut loose: HashMap<Stuff, [usize; 2]> = HashMap::new();
            for (i, p) in m.pieces.iter().enumerate() {
                let k = usize::from(p.bears);
                let stuff = m.shapes[p.shape as usize].stuff;
                if !shut[p.shape as usize] {
                    open.entry(stuff).or_default()[k] += 1;
                }
                if !held[i] {
                    loose.entry(stuff).or_default()[k] += 1;
                }
            }
            // the groups that hang in the air, largest first, by their lowest piece
            let boxes = m.boxes();
            let sets = floating(&held, &c);
            println!("   {} groups in the air", sets.len());
            for g in sets.iter().take(8) {
                let foot = |i: u32| {
                    let b = &boxes[i as usize];
                    b.center.y - (0..3).map(|k| b.axes[k].y.abs() * b.half[k]).sum::<f64>()
                };
                let low = *g
                    .iter()
                    .min_by(|a, b| foot(**a).total_cmp(&foot(**b)))
                    .unwrap();
                let b = &boxes[low as usize];
                println!(
                    "   {} pieces, lowest {:?} #{low} at {:.2} half {:.2} foot {:.3} bears {}",
                    g.len(),
                    b.stuff,
                    b.center,
                    b.half,
                    foot(low),
                    b.bears
                );
                let reach = |b: &ModelBox, r: usize| {
                    (0..3).map(|k| b.axes[k][r].abs() * b.half[k]).sum::<f64>()
                };
                let mut near: Vec<(f64, usize)> = (0..boxes.len())
                    .filter(|i| held[*i])
                    .map(|i| {
                        let o = &boxes[i];
                        (
                            DVec3::from([0, 1, 2].map(|r| {
                                ((o.center[r] - b.center[r]).abs() - reach(o, r) - reach(b, r))
                                    .max(0.0)
                            }))
                            .length(),
                            i,
                        )
                    })
                    .collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (d, i) in near.iter().take(3) {
                    let o = &boxes[*i];
                    println!(
                        "      {d:.3} away {:?} #{i} at {:.2} half {:.2}",
                        o.stuff,
                        o.center,
                        DVec3::new(reach(o, 0), reach(o, 1), reach(o, 2))
                    );
                }
            }
            let bears = m.pieces.iter().filter(|p| p.bears).count();
            println!(
                "{}: {} pieces, {bears} bear, {} contacts in {s:.1} s\n   not closed [skin, bearing] {open:?}\n   not held [skin, bearing] {loose:?}",
                l.id,
                m.pieces.len(),
                c.len()
            );
        }
    }
}
