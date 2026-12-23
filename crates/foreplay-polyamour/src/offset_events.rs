// SPDX-License-Identifier: MPL-2.0
//! Offset fronts with collision events (`foreplay-polyamour::offset_events`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Shared by the bevel ([`crate::bevel`]), the extrude ([`crate::extrude`]) and roof building.
//! Two engines, both event driven and both written from published ideas:
//!
//! * [`grow`]: points that move linearly in 3D around closed fronts. The first time two
//!   neighbours meet, or a front touches itself, the points involved freeze ([`StopPolicy`]).
//!   Topology never changes.
//! * [`propagate`]: a planar wavefront of a polygon with holes whose edges move inwards at their
//!   own speed. Edges vanish, fronts split and merge. This is the weighted straight skeleton
//!   (Aichholzer and Aurenhammer 1996). [`roof_from_footprint`] turns it into roof faces.
//!
//! Everything runs in `f64` with ordered containers, so results repeat bit for bit.

use bevy_math::{DVec2, DVec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

// ---------------------------------------------------------------------------------------------
// 3D fronts that freeze on contact
// ---------------------------------------------------------------------------------------------

/// What stops when two offset points meet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopPolicy {
    /// Ignore collisions (surfaces may overlap).
    Never,
    /// Only the points that touched stop.
    #[default]
    Pair,
    /// Every point of the front that had the collision stops.
    Loop,
    /// Everything stops at the first collision.
    All,
}

/// Why a front stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrontEventKind {
    /// A front edge shrank to zero length.
    EdgeCollapse,
    /// A point reached the end of the edge it slides along.
    SlideEnd,
    /// A front corner ran into another part of the same front.
    FrontContact,
}

/// One collision found by [`grow`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontEvent {
    pub kind: FrontEventKind,
    /// Offset distance at which it happens.
    pub at: f64,
    /// Index of the front in the input list.
    pub front: usize,
    /// Owners (see [`Front::key`]) of the points involved.
    pub owners: Vec<u32>,
}

/// A closed front. Point `i` is at `pos[i] + vel[i] * d` until its owner freezes.
#[derive(Clone, Debug, Default)]
pub struct Front {
    pub pos: Vec<DVec3>,
    pub vel: Vec<DVec3>,
    /// Owner of each point. All points of one owner freeze together, on every front.
    pub key: Vec<u32>,
    /// Unit normal; the inside is to the left of each edge seen from its tip.
    pub normal: DVec3,
}

/// Result of [`grow`].
#[derive(Clone, Debug, Default)]
pub struct Growth {
    /// Distance reached by each owner that stopped before the target.
    pub frozen: BTreeMap<u32, f64>,
    /// Collisions at or below the target, in rising order.
    pub events: Vec<FrontEvent>,
    /// First collision even when it lies beyond the target: the largest safe distance.
    pub first_event: Option<f64>,
}

impl Growth {
    /// Distance reached by `owner`.
    pub fn reached(&self, owner: u32, target: f64) -> f64 {
        self.frozen.get(&owner).copied().unwrap_or(target)
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Timed<K>(f64, K);

/// Fronts one thread takes at least.
const FEW: usize = 256;

impl<K: PartialEq> Eq for Timed<K> {}
impl<K: Ord> PartialOrd for Timed<K> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl<K: Ord> Ord for Timed<K> {
    /// Reversed, so that `BinaryHeap` pops the earliest event first.
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then_with(|| o.1.cmp(&self.1))
    }
}

/// Grows every front to `target`, freezing points at collisions according to `policy`.
pub fn grow(fronts: &[Front], target: f64, policy: StopPolicy) -> Growth {
    let mut out = Growth::default();
    // (owner, front, point), sorted
    let mut slots: Vec<(u32, usize, usize)> =
        Vec::with_capacity(fronts.iter().map(|f| f.pos.len()).sum());
    // (front, reflex corner) pairs that need contact tests
    let turned = |f: &Front| {
        let n = f.pos.len();
        let mut r = Vec::new();
        for i in 0..n {
            let prev = (1..n)
                .map(|k| f.pos[i] - f.pos[(i + n - k) % n])
                .find(|d| d.length_squared() > 0.0);
            let next = (1..n)
                .map(|k| f.pos[(i + k) % n] - f.pos[i])
                .find(|d| d.length_squared() > 0.0);
            if let (Some(a), Some(b)) = (prev, next)
                && a.cross(b).dot(f.normal) < -1e-9 * a.length() * b.length()
            {
                r.push(i);
            }
        }
        r
    };
    let reflex: Vec<Vec<usize>> = fronts.par_iter().with_min_len(FEW).map(turned).collect();
    for (fi, f) in fronts.iter().enumerate() {
        slots.extend(f.key.iter().enumerate().map(|(i, k)| (*k, fi, i)));
    }
    slots.par_sort_unstable();
    let frozen_at = |frozen: &BTreeMap<u32, f64>, k: u32| frozen.get(&k).copied();
    let state = |frozen: &BTreeMap<u32, f64>, fi: usize, i: usize, t: f64| -> (DVec3, DVec3) {
        let f = &fronts[fi];
        match frozen_at(frozen, f.key[i]) {
            Some(s) if s <= t => (f.pos[i] + f.vel[i] * s, DVec3::ZERO),
            _ => (f.pos[i] + f.vel[i] * t, f.vel[i]),
        }
    };
    let collapse = |frozen: &BTreeMap<u32, f64>, fi: usize, i: usize, now: f64| -> Option<f64> {
        let f = &fronts[fi];
        let j = (i + 1) % f.pos.len();
        if f.key[i] == f.key[j] {
            return None;
        }
        let u = (f.pos[j] - f.pos[i]).normalize_or_zero();
        if u == DVec3::ZERO {
            return Some(now);
        }
        let ((pi, vi), (pj, vj)) = (state(frozen, fi, i, now), state(frozen, fi, j, now));
        let rate = (vj - vi).dot(u);
        (rate < -1e-12).then(|| now + (pj - pi).dot(u).max(0.0) / -rate)
    };
    let contact = |frozen: &BTreeMap<u32, f64>, fi: usize, i: usize, j: usize, now: f64| {
        let f = &fronts[fi];
        let n = f.pos.len();
        let k = (j + 1) % n;
        if f.key[i] == f.key[j] || f.key[i] == f.key[k] {
            return None;
        }
        let u = (f.pos[k] - f.pos[j]).normalize_or_zero();
        if u == DVec3::ZERO {
            return None;
        }
        let m = f.normal.cross(u);
        let (p, v) = state(frozen, fi, i, now);
        let (a, va) = state(frozen, fi, j, now);
        let (b, vb) = state(frozen, fi, k, now);
        let gap = (p - a).dot(m);
        let rate = (v - va).dot(m);
        if gap < 0.0 || rate > -1e-12 {
            return None;
        }
        let dt = gap / -rate;
        let hit = p + v * dt;
        let (a, b) = (a + va * dt, b + vb * dt);
        let len = (b - a).dot(u);
        let s = (hit - a).dot(u);
        (s > -1e-9 && s < len + 1e-9).then_some(now + dt)
    };
    type Key = (usize, usize, usize);
    const EDGE: usize = usize::MAX;
    // Growth ends at the first event past the target, so one of those is enough.
    let first = |fi: usize| {
        let n = fronts[fi].pos.len();
        let mut found: Vec<Timed<Key>> = Vec::new();
        let mut past: Option<Timed<Key>> = None;
        let mut add = |t: f64, key: Key| {
            let e = Timed(t, key);
            if !(t > target) {
                found.push(e);
            } else if past.as_ref().is_none_or(|p| e > *p) {
                past = Some(e);
            }
        };
        for i in 0..n {
            if let Some(t) = collapse(&out.frozen, fi, i, 0.0) {
                add(t, (fi, i, EDGE));
            }
        }
        for &i in &reflex[fi] {
            for j in 0..n {
                if let Some(t) = contact(&out.frozen, fi, i, j, 0.0) {
                    add(t, (fi, i, j));
                }
            }
        }
        (found, past)
    };
    let begun: Vec<_> = (0..fronts.len())
        .into_par_iter()
        .with_min_len(FEW)
        .map(first)
        .collect();
    let mut heap: BinaryHeap<Timed<Key>> = BinaryHeap::new();
    let mut past = None;
    for (found, late) in begun {
        heap.extend(found);
        past = past.max(late);
    }
    heap.extend(past);
    while let Some(Timed(t, (fi, i, j))) = heap.pop() {
        out.first_event.get_or_insert(t);
        if t > target || policy == StopPolicy::Never || !t.is_finite() {
            break;
        }
        // The motion may have changed since this entry was pushed.
        let probe = if j == EDGE {
            collapse(&out.frozen, fi, i, 0.0_f64.max(last_freeze(&out)))
        } else {
            contact(&out.frozen, fi, i, j, 0.0_f64.max(last_freeze(&out)))
        };
        match probe {
            None => continue,
            Some(p) if p > t + 1e-12 * (1.0 + t) => {
                heap.push(Timed(p, (fi, i, j)));
                continue;
            }
            _ => {}
        }
        let f = &fronts[fi];
        let n = f.pos.len();
        let mut owners = vec![f.key[i]];
        if j == EDGE {
            owners.push(f.key[(i + 1) % n]);
        } else {
            owners.extend([f.key[j], f.key[(j + 1) % n]]);
        }
        let still = owners.iter().any(|&k| {
            f.key
                .iter()
                .zip(&f.vel)
                .any(|(&q, v)| q == k && *v == DVec3::ZERO)
        });
        let kind = match (j == EDGE, still) {
            (true, true) => FrontEventKind::SlideEnd,
            (true, false) => FrontEventKind::EdgeCollapse,
            _ => FrontEventKind::FrontContact,
        };
        let stop: Vec<u32> = match policy {
            StopPolicy::Loop => f.key.clone(),
            StopPolicy::All => {
                let mut all: Vec<u32> = slots.iter().map(|s| s.0).collect();
                all.dedup();
                all
            }
            _ => owners.clone(),
        };
        out.events.push(FrontEvent {
            kind,
            at: t,
            front: fi,
            owners,
        });
        let mut fresh = Vec::new();
        for k in stop {
            if let std::collections::btree_map::Entry::Vacant(e) = out.frozen.entry(k) {
                e.insert(t);
                fresh.push(k);
            }
        }
        if policy == StopPolicy::All {
            break;
        }
        for k in fresh {
            let from = slots.partition_point(|s| s.0 < k);
            for &(_, fi, i) in slots[from..].iter().take_while(|s| s.0 == k) {
                let n = fronts[fi].pos.len();
                for e in [i, (i + n - 1) % n] {
                    if let Some(t2) = collapse(&out.frozen, fi, e, t) {
                        heap.push(Timed(t2, (fi, e, EDGE)));
                    }
                }
                for &r in &reflex[fi] {
                    for e in 0..n {
                        if (r == i || e == i || (e + 1) % n == i)
                            && let Some(t2) = contact(&out.frozen, fi, r, e, t)
                        {
                            heap.push(Timed(t2, (fi, r, e)));
                        }
                    }
                }
            }
        }
    }
    out
}

fn last_freeze(g: &Growth) -> f64 {
    g.events.last().map(|e| e.at).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------------------------
// Planar wavefront (weighted straight skeleton)
// ---------------------------------------------------------------------------------------------

/// Second face of an arc that lies on the stopped front rather than between two edges.
const CAP: usize = usize::MAX;

/// Errors of [`propagate`] and [`roof_from_footprint`]. Each says what to change.
#[derive(Clone, Debug, PartialEq, thiserror::Error, Serialize, Deserialize)]
pub enum OffsetError {
    #[error("loop {0} has fewer than 3 distinct points; remove it or add points")]
    TooFewPoints(usize),
    #[error("loop {loop_index} has a coordinate that is not a finite number at point {point}")]
    NotFinite { loop_index: usize, point: usize },
    #[error("loop {0} encloses no area; check for repeated or collinear points")]
    ZeroArea(usize),
    #[error(
        "edge {a:?} crosses edge {b:?} (loop, edge); fix the outline so that no two edges cross"
    )]
    SelfIntersection {
        a: (usize, usize),
        b: (usize, usize),
    },
    #[error("hole {0} is not inside the outer loop; move it inside or drop it")]
    HoleOutside(usize),
    #[error(
        "slope {slope_deg} deg on loop {loop_index} edge {edge}: use more than 0 and at most 90 (90 = gable wall)"
    )]
    BadSlope {
        loop_index: usize,
        edge: usize,
        slope_deg: f64,
    },
    #[error(
        "loop {loop_index}: edges {edge} and the next one are in one straight line but have different slopes; give both the same slope or move the shared point"
    )]
    MixedSlopeOnStraightCorner { loop_index: usize, edge: usize },
    #[error("expected one slope per edge: loop {loop_index} has {edges} edges but {slopes} slopes")]
    SlopeCount {
        loop_index: usize,
        edges: usize,
        slopes: usize,
    },
    #[error(
        "every edge is a gable wall (90 deg), so the roof never closes; give at least one edge a slope below 90 or set a maximum height"
    )]
    NeverCloses,
    #[error("the wavefront did not finish after {0} events; simplify the outline")]
    NotConverged(usize),
}

/// Skeleton node: position in the plane and the time (offset) at which the front was there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontNode {
    pub pos: DVec2,
    pub time: f64,
}

/// One corner of a stopped front: `edge` is the source edge that leaves it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontCorner {
    pub node: usize,
    pub edge: usize,
}

/// Swept area of one source edge.
#[derive(Clone, Debug, PartialEq)]
pub struct SweptFace {
    /// Flat source edge number: edges of loop 0 first, then loop 1, and so on.
    pub edge: usize,
    /// Node ring, wound like the source polygon. The first two nodes are the source edge.
    pub nodes: Vec<usize>,
}

/// Result of [`propagate`].
#[derive(Clone, Debug, Default)]
pub struct Wavefront {
    pub nodes: Vec<FrontNode>,
    pub faces: Vec<SweptFace>,
    /// Front loops still alive at the end time.
    pub fronts: Vec<Vec<FrontCorner>>,
    /// Times of topology changes, rising.
    pub event_times: Vec<f64>,
    /// Arcs that could not be placed in a face ring (0 on valid input).
    pub stray_arcs: usize,
}

#[derive(Clone, Copy, Debug)]
struct WVert {
    p: DVec2,
    t0: f64,
    v: DVec2,
    /// Source edges before and after the vertex.
    a: usize,
    b: usize,
    prev: usize,
    next: usize,
    node: usize,
    alive: bool,
}

struct Sim {
    /// Unit direction and inward normal of each source edge, a point on it, and its speed.
    dir: Vec<DVec2>,
    nrm: Vec<DVec2>,
    base: Vec<DVec2>,
    speed: Vec<f64>,
    verts: Vec<WVert>,
    /// Active vertices whose outgoing edge is the source edge.
    on_edge: Vec<Vec<usize>>,
    nodes: Vec<FrontNode>,
    arcs: Vec<(usize, usize, usize, usize)>,
    heap: BinaryHeap<Timed<(u8, usize, usize)>>,
    eps: f64,
    t_max: f64,
}

impl Sim {
    fn at(&self, i: usize, t: f64) -> DVec2 {
        let v = &self.verts[i];
        v.p + v.v * (t - v.t0)
    }

    fn node(&mut self, pos: DVec2, time: f64) -> usize {
        self.nodes.push(FrontNode { pos, time });
        self.nodes.len() - 1
    }

    /// Ends vertex `i` at `node` and records its arc.
    fn end(&mut self, i: usize, node: usize) {
        let v = self.verts[i];
        self.verts[i].alive = false;
        self.on_edge[v.b].retain(|&x| x != i);
        if v.a != v.b {
            self.arcs.push((v.a, v.b, v.node, node));
        }
    }

    fn push_collapse(&mut self, i: usize, now: f64) {
        let (x, y) = (self.verts[i], self.verts[self.verts[i].next]);
        let u = self.dir[x.b];
        let gap = (self.at(x.next, now) - self.at(i, now)).dot(u);
        let rate = (y.v - x.v).dot(u);
        let t = if rate < -1e-13 {
            now + gap.max(0.0) / -rate
        } else if gap <= self.eps && rate < 1e-9 {
            now
        } else {
            return;
        };
        if t <= self.t_max {
            self.heap.push(Timed(t, (0, i, x.next)));
        }
    }

    fn push_splits(&mut self, i: usize, now: f64) {
        let v = self.verts[i];
        if self.dir[v.a].perp_dot(self.dir[v.b]) >= -1e-12 {
            return;
        }
        for e in 0..self.dir.len() {
            if e == v.a || e == v.b || self.on_edge[e].is_empty() {
                continue;
            }
            let gap = (v.p - self.base[e]).dot(self.nrm[e]) - self.speed[e] * now;
            let rate = v.v.dot(self.nrm[e]) - self.speed[e];
            if rate < -1e-13 && gap > -self.eps {
                let t = now + gap.max(0.0) / -rate;
                if t <= self.t_max {
                    self.heap.push(Timed(t, (1, i, e)));
                }
            }
        }
    }

    /// Links a vertex between source edges `a` and `b` into `prev .. next` at `pos`.
    /// Resolves closed two-vertex loops, rejoined edges and folded (zero width) tips.
    fn spawn(
        &mut self,
        mut a: usize,
        mut b: usize,
        mut prev: usize,
        mut next: usize,
        mut pos: DVec2,
        mut node: usize,
        now: f64,
    ) {
        loop {
            if prev == next {
                // two-corner loop: only the ridge between them is left
                let other = prev;
                let q = self.at(other, now);
                let m = if q.distance(pos) <= self.eps {
                    node
                } else {
                    self.node(q, now)
                };
                self.end(other, m);
                if m != node && a != b {
                    self.arcs.push((a, b, node, m));
                }
                return;
            }
            if a == b {
                // both sides are parts of one source edge: they join up again
                self.verts[prev].next = next;
                self.verts[next].prev = prev;
                self.push_collapse(prev, now);
                return;
            }
            let (na, nb) = (self.nrm[a], self.nrm[b]);
            let cross = na.perp_dot(nb);
            let vel = if cross.abs() > 1e-9 {
                // v . na = wa, v . nb = wb
                let (wa, wb) = (self.speed[a], self.speed[b]);
                DVec2::new(wa * nb.y - wb * na.y, wb * na.x - wa * nb.x) / cross
            } else if na.dot(nb) > 0.0 {
                na * 0.5 * (self.speed[a] + self.speed[b])
            } else {
                let (pa, pb) = (self.at(prev, now), self.at(next, now));
                let (da, db) = (pa.distance(pos), pb.distance(pos));
                let near = if da <= db { pa } else { pb };
                let m = if near.distance(pos) <= self.eps {
                    node
                } else {
                    let m = self.node(near, now);
                    self.arcs.push((a, b, node, m));
                    m
                };
                let both = (da - db).abs() <= self.eps;
                let (old_prev, old_next) = (prev, next);
                if both || da < db {
                    a = self.verts[old_prev].a;
                    prev = self.verts[old_prev].prev;
                    self.end(old_prev, m);
                }
                if both || db < da {
                    b = self.verts[old_next].b;
                    next = self.verts[old_next].next;
                    self.end(old_next, m);
                }
                if both && prev == old_next {
                    return; // triangle folded flat
                }
                pos = near;
                node = m;
                continue;
            };
            let id = self.verts.len();
            self.verts.push(WVert {
                p: pos,
                t0: now,
                v: vel,
                a,
                b,
                prev,
                next,
                node,
                alive: true,
            });
            self.verts[prev].next = id;
            self.verts[next].prev = id;
            self.on_edge[b].push(id);
            self.push_collapse(prev, now);
            self.push_collapse(id, now);
            self.push_splits(id, now);
            return;
        }
    }
}

/// Moves every edge of a polygon with holes inwards until `t_max`.
///
/// `loops[0]` and any other island must be counter-clockwise and holes clockwise, so that the
/// inside is always on the left. `speeds` has one non-negative value per edge (edge `i` runs
/// from point `i` to point `i + 1`). With `stop_at_first` the run ends at the first event.
/// Outward growth is the same call with every loop reversed.
pub fn propagate(
    loops: &[Vec<DVec2>],
    speeds: &[Vec<f64>],
    t_max: f64,
    stop_at_first: bool,
) -> Result<Wavefront, OffsetError> {
    let mut sim = Sim {
        dir: Vec::new(),
        nrm: Vec::new(),
        base: Vec::new(),
        speed: Vec::new(),
        verts: Vec::new(),
        on_edge: Vec::new(),
        nodes: Vec::new(),
        arcs: Vec::new(),
        heap: BinaryHeap::new(),
        eps: 0.0,
        t_max,
    };
    let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
    for (li, lp) in loops.iter().enumerate() {
        for (pi, p) in lp.iter().enumerate() {
            if !p.is_finite() {
                return Err(OffsetError::NotFinite {
                    loop_index: li,
                    point: pi,
                });
            }
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
    }
    let size = (hi - lo).max_element().max(1e-300);
    sim.eps = 1e-9 * size;
    let mut flat = 0;
    let mut spans: Vec<(usize, usize)> = Vec::new(); // vertices of source edge
    for (li, lp) in loops.iter().enumerate() {
        let n = lp.len();
        // keep only edges with length; a zero edge keeps its number but gets no face
        let kept: Vec<usize> = (0..n)
            .filter(|&i| lp[i].distance(lp[(i + 1) % n]) > sim.eps)
            .collect();
        if kept.len() < 3 {
            return Err(OffsetError::TooFewPoints(li));
        }
        for i in 0..n {
            let d = (lp[(i + 1) % n] - lp[i]).normalize_or_zero();
            sim.dir.push(d);
            sim.nrm.push(d.perp());
            sim.base.push(lp[i]);
            sim.speed.push(speeds[li][i].max(0.0));
            sim.on_edge.push(Vec::new());
            spans.push((usize::MAX, usize::MAX));
        }
        let first = sim.verts.len();
        let m = kept.len();
        for (k, &e) in kept.iter().enumerate() {
            let a = flat + kept[(k + m - 1) % m];
            let b = flat + e;
            let (na, nb) = (sim.nrm[a], sim.nrm[b]);
            let cross = na.perp_dot(nb);
            let (wa, wb) = (sim.speed[a], sim.speed[b]);
            let v = if cross.abs() > 1e-9 {
                DVec2::new(wa * nb.y - wb * na.y, wb * na.x - wa * nb.x) / cross
            } else if na.dot(nb) > 0.0 {
                if (wa - wb).abs() > 1e-9 * (wa + wb) {
                    return Err(OffsetError::MixedSlopeOnStraightCorner {
                        loop_index: li,
                        edge: a - flat,
                    });
                }
                na * wa
            } else {
                return Err(OffsetError::ZeroArea(li));
            };
            let node = sim.node(lp[e], 0.0);
            let id = first + k;
            sim.verts.push(WVert {
                p: lp[e],
                t0: 0.0,
                v,
                a,
                b,
                prev: first + (k + m - 1) % m,
                next: first + (k + 1) % m,
                node,
                alive: true,
            });
            sim.on_edge[b].push(id);
            spans[b].0 = node;
            spans[a].1 = node;
        }
        flat += n;
    }
    let count = sim.verts.len();
    for i in 0..count {
        sim.push_collapse(i, 0.0);
        sim.push_splits(i, 0.0);
    }
    let mut out = Wavefront::default();
    let mut now = 0.0f64;
    let budget = 40 * (count + 10);
    while let Some(Timed(t, (kind, i, j))) = sim.heap.pop() {
        if !sim.verts[i].alive {
            continue;
        }
        let t = t.max(now);
        if kind == 0 {
            if !sim.verts[j].alive || sim.verts[i].next != j {
                continue;
            }
            now = t;
            out.event_times.push(t);
            if stop_at_first {
                break;
            }
            let (x, y) = (sim.verts[i], sim.verts[j]);
            let pos = (sim.at(i, t) + sim.at(j, t)) * 0.5;
            let node = sim.node(pos, t);
            sim.end(i, node);
            sim.end(j, node);
            if x.prev == j {
                continue;
            }
            sim.spawn(x.a, y.b, x.prev, y.next, pos, node, t);
        } else {
            // reflex corner i reaches the line of edge j: find the live part it hits
            let v = sim.verts[i];
            let pos = sim.at(i, t);
            let u = sim.dir[j];
            let hit = sim.on_edge[j].iter().copied().find(|&p| {
                let q = sim.verts[p].next;
                if p == i || q == i {
                    return false;
                }
                let (pp, qq) = (sim.at(p, t), sim.at(q, t));
                let s = (pos - pp).dot(u);
                s >= -sim.eps && s <= (qq - pp).dot(u) + sim.eps
            });
            let Some(p) = hit else { continue };
            now = t;
            out.event_times.push(t);
            if stop_at_first {
                break;
            }
            let q = sim.verts[p].next;
            let node = sim.node(pos, t);
            sim.end(i, node);
            // split: prev(i) -> (a, j) -> q   and   p -> (j, b) -> next(i)
            // Link the second part first so that both chains stay valid while spawning.
            sim.verts[p].next = usize::MAX;
            sim.link_split(v, j, p, q, pos, node, t);
        }
        if out.event_times.len() > budget {
            return Err(OffsetError::NotConverged(budget));
        }
    }
    let end = if stop_at_first {
        out.event_times.first().copied().unwrap_or(t_max)
    } else {
        t_max
    };
    // ---- close the front ----
    let alive: Vec<usize> = (0..sim.verts.len())
        .filter(|&i| sim.verts[i].alive)
        .collect();
    if end.is_finite() {
        let mut end_node = BTreeMap::new();
        for &i in &alive {
            let p = sim.at(i, end);
            let n = sim.node(p, end);
            end_node.insert(i, n);
            let v = sim.verts[i];
            sim.arcs.push((v.a, v.b, v.node, n));
        }
        let mut seen = vec![false; sim.verts.len()];
        for &i in &alive {
            if seen[i] {
                continue;
            }
            let mut lp = Vec::new();
            let mut c = i;
            while !seen[c] {
                seen[c] = true;
                let v = sim.verts[c];
                sim.arcs.push((v.b, CAP, end_node[&c], end_node[&v.next]));
                lp.push(FrontCorner {
                    node: end_node[&c],
                    edge: v.b,
                });
                c = v.next;
            }
            out.fronts.push(lp);
        }
    } else if !alive.is_empty() {
        return Err(OffsetError::NeverCloses);
    }
    // ---- faces: walk the arcs around each source edge ----
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); sim.dir.len()];
    for (k, &(a, b, _, _)) in sim.arcs.iter().enumerate() {
        inc[a].push(k);
        if b != CAP {
            inc[b].push(k);
        }
    }
    for (e, &(start, stop)) in spans.iter().enumerate() {
        if start == usize::MAX || stop == usize::MAX {
            continue;
        }
        let mut left = inc[e].clone();
        let mut nodes = vec![start, stop];
        let mut cur = stop;
        while cur != start {
            let Some(k) = left.iter().position(|&k| {
                let (_, _, n0, n1) = sim.arcs[k];
                n0 == cur || n1 == cur
            }) else {
                break;
            };
            let (_, _, n0, n1) = sim.arcs[left.remove(k)];
            cur = if n0 == cur { n1 } else { n0 };
            if cur != start {
                nodes.push(cur);
            }
        }
        out.stray_arcs += left.len();
        if cur != start {
            out.stray_arcs += 1;
        }
        out.faces.push(SweptFace { edge: e, nodes });
    }
    out.nodes = sim.nodes;
    Ok(out)
}

impl Sim {
    /// Rewires the front after corner `v` hit edge `e` between `p` and `q`.
    #[allow(clippy::too_many_arguments)]
    fn link_split(
        &mut self,
        v: WVert,
        e: usize,
        p: usize,
        q: usize,
        pos: DVec2,
        node: usize,
        now: f64,
    ) {
        // Both chains are made consistent before either corner is resolved, because resolving
        // one may already remove `p`, `q` or their neighbours on the other side.
        let hold = self.verts.len();
        self.verts.push(WVert {
            p: pos,
            t0: now,
            v: DVec2::ZERO,
            a: e,
            b: v.b,
            prev: p,
            next: v.next,
            node,
            alive: true,
        });
        self.on_edge[v.b].push(hold);
        self.verts[p].next = hold;
        self.verts[v.next].prev = hold;
        // chain 1: prev(v) -> (v.a, e) -> q
        self.verts[v.prev].next = q;
        self.verts[q].prev = v.prev;
        self.spawn(v.a, e, v.prev, q, pos, node, now);
        // chain 2: replace the placeholder
        if self.verts[hold].alive {
            let h = self.verts[hold];
            self.verts[hold].alive = false;
            self.on_edge[h.b].retain(|&x| x != hold);
            if h.prev == hold {
                return;
            }
            self.spawn(h.a, h.b, h.prev, h.next, pos, node, now);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Polygon helpers
// ---------------------------------------------------------------------------------------------

/// Signed area (positive = counter-clockwise).
pub fn signed_area(p: &[DVec2]) -> f64 {
    let n = p.len();
    (0..n)
        .map(|i| (p[i] - p[0]).perp_dot(p[(i + 1) % n] - p[0]))
        .sum::<f64>()
        * 0.5
}

/// First pair of edges that properly cross, as `(loop, edge)` pairs. Edges that only touch
/// within `eps` are not reported.
pub fn find_crossing(loops: &[Vec<DVec2>], eps: f64) -> Option<((usize, usize), (usize, usize))> {
    let mut edges: Vec<(f64, f64, DVec2, DVec2, (usize, usize))> = Vec::new();
    for (li, lp) in loops.iter().enumerate() {
        for i in 0..lp.len() {
            let (a, b) = (lp[i], lp[(i + 1) % lp.len()]);
            edges.push((a.x.min(b.x), a.x.max(b.x), a, b, (li, i)));
        }
    }
    edges.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.4.cmp(&y.4)));
    for (k, e) in edges.iter().enumerate() {
        for f in edges[k + 1..].iter().take_while(|f| f.0 <= e.1) {
            if segments_cross(e.2, e.3, f.2, f.3, eps) {
                return Some((e.4.min(f.4), e.4.max(f.4)));
            }
        }
    }
    None
}

fn segments_cross(a: DVec2, b: DVec2, c: DVec2, d: DVec2, eps: f64) -> bool {
    let (ab, cd) = (b - a, d - c);
    let (la, lc) = (ab.length(), cd.length());
    if la <= eps || lc <= eps {
        return false;
    }
    let side = |p: DVec2, o: DVec2, dir: DVec2, len: f64| dir.perp_dot(p - o) / len;
    let (s0, s1) = (side(c, a, ab, la), side(d, a, ab, la));
    let (r0, r1) = (side(a, c, cd, lc), side(b, c, cd, lc));
    let opposite = |x: f64, y: f64| (x > eps && y < -eps) || (x < -eps && y > eps);
    opposite(s0, s1) && opposite(r0, r1)
}

fn inside(p: DVec2, lp: &[DVec2]) -> bool {
    let mut c = false;
    for i in 0..lp.len() {
        let (a, b) = (lp[i], lp[(i + 1) % lp.len()]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            c = !c;
        }
    }
    c
}

// ---------------------------------------------------------------------------------------------
// Roofs
// ---------------------------------------------------------------------------------------------

/// Slope of the roof plane above each wall, in degrees from horizontal. 90 makes a gable:
/// the plane is the wall itself, extended upwards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RoofSlopes {
    Uniform(f64),
    /// One list per loop: the outer loop first, then each hole. Edge `i` runs from point `i`
    /// to point `i + 1` in the order the points were given.
    PerEdge(Vec<Vec<f64>>),
}

/// Building outline for [`roof_from_footprint`]. Either winding is accepted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoofFootprint {
    pub outer: Vec<[f64; 2]>,
    /// Courtyards. Their edges get roof planes that rise away from the courtyard.
    pub holes: Vec<Vec<[f64; 2]>>,
    pub slopes: RoofSlopes,
    /// Cut the roof flat at this height above the walls.
    pub max_height: Option<f64>,
}

/// One planar roof face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoofFace {
    /// 0 = outer loop, `k + 1` = hole `k`.
    pub loop_index: usize,
    /// Edge number within that loop, in the caller's point order.
    pub edge_index: usize,
    pub slope_deg: f64,
    /// Indices into [`Roof::vertices`], counter-clockwise seen from above. The first two are
    /// the wall edge. A gable is a vertical face seen from outside.
    pub vertices: Vec<u32>,
}

/// Roof made by [`roof_from_footprint`]. Faces share vertices, so the surface has no cracks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Roof {
    /// `[x, y, height]`: footprint coordinates and height above the walls.
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<RoofFace>,
    /// Flat loops left at `max_height`. Counter-clockwise loops are areas, clockwise ones holes.
    pub flat_top: Vec<Vec<u32>>,
    pub ridge_height: f64,
}

/// Builds a hip roof (or gables, or a flat-topped roof) over a footprint with courtyards.
///
/// Every face is planar, has the slope asked for, and names the wall edge it belongs to.
pub fn roof_from_footprint(fp: &RoofFootprint) -> Result<Roof, OffsetError> {
    let mut loops: Vec<Vec<DVec2>> = Vec::new();
    // flat edge -> (loop, caller's edge, slope)
    let mut origin: Vec<(usize, usize, f64)> = Vec::new();
    let mut speeds = Vec::new();
    for (li, raw) in std::iter::once(&fp.outer).chain(&fp.holes).enumerate() {
        let mut p: Vec<DVec2> = raw.iter().map(|c| DVec2::from_array(*c)).collect();
        if let Some(i) = p.iter().position(|q| !q.is_finite()) {
            return Err(OffsetError::NotFinite {
                loop_index: li,
                point: i,
            });
        }
        let n = p.len();
        if n < 3 {
            return Err(OffsetError::TooFewPoints(li));
        }
        let area = signed_area(&p);
        let size = p.iter().fold(0.0f64, |m, q| m.max(q.distance(p[0])));
        if area.abs() <= 1e-12 * size * size {
            return Err(OffsetError::ZeroArea(li));
        }
        let flip = (area > 0.0) != (li == 0);
        if flip {
            p.reverse();
        }
        let mut w = Vec::with_capacity(n);
        for k in 0..n {
            let e = if flip { (2 * n - 2 - k) % n } else { k };
            let slope = match &fp.slopes {
                RoofSlopes::Uniform(s) => *s,
                RoofSlopes::PerEdge(all) => {
                    let list = all.get(li).map(Vec::as_slice).unwrap_or(&[]);
                    if list.len() != n {
                        return Err(OffsetError::SlopeCount {
                            loop_index: li,
                            edges: n,
                            slopes: list.len(),
                        });
                    }
                    list[e]
                }
            };
            if !(slope > 0.01 && slope <= 90.0) {
                return Err(OffsetError::BadSlope {
                    loop_index: li,
                    edge: e,
                    slope_deg: slope,
                });
            }
            origin.push((li, e, slope));
            w.push(if slope >= 90.0 - 1e-9 {
                0.0
            } else {
                1.0 / slope.to_radians().tan()
            });
        }
        loops.push(p);
        speeds.push(w);
    }
    let size = loops[0]
        .iter()
        .fold(0.0f64, |m, q| m.max(q.distance(loops[0][0])));
    let caller = |(l, k): (usize, usize)| {
        let base: usize = loops[..l].iter().map(Vec::len).sum();
        (l, origin[base + k].1)
    };
    if let Some((a, b)) = find_crossing(&loops, 1e-9 * size) {
        return Err(OffsetError::SelfIntersection {
            a: caller(a),
            b: caller(b),
        });
    }
    for (h, lp) in loops.iter().enumerate().skip(1) {
        if !inside(lp[0], &loops[0]) {
            return Err(OffsetError::HoleOutside(h - 1));
        }
    }
    let t_max = match fp.max_height {
        Some(h) if h.is_finite() && h > 0.0 => h,
        _ => f64::INFINITY,
    };
    let wf = propagate(&loops, &speeds, t_max, false)?;
    // ---- weld nodes joined by zero-length arcs ----
    let eps = 1e-7 * size;
    let ids = weld_nodes(&wf, eps);
    let mut roof = Roof::default();
    let mut index: BTreeMap<usize, u32> = BTreeMap::new();
    let mut vid = |n: usize, roof: &mut Roof| -> u32 {
        *index.entry(ids[n]).or_insert_with(|| {
            let q = &wf.nodes[ids[n]];
            roof.vertices.push([q.pos.x, q.pos.y, q.time]);
            (roof.vertices.len() - 1) as u32
        })
    };
    let ring = |nodes: &mut dyn Iterator<Item = usize>,
                roof: &mut Roof,
                vid: &mut dyn FnMut(usize, &mut Roof) -> u32| {
        let mut v: Vec<u32> = Vec::new();
        for n in nodes {
            let i = vid(n, roof);
            if v.last() != Some(&i) {
                v.push(i);
            }
        }
        while v.len() > 1 && v.first() == v.last() {
            v.pop();
        }
        v
    };
    for f in &wf.faces {
        let v = ring(&mut f.nodes.iter().copied(), &mut roof, &mut vid);
        if v.len() >= 3 {
            let (loop_index, edge_index, slope_deg) = origin[f.edge];
            roof.faces.push(RoofFace {
                loop_index,
                edge_index,
                slope_deg,
                vertices: v,
            });
        }
    }
    for lp in &wf.fronts {
        let v = ring(&mut lp.iter().map(|c| c.node), &mut roof, &mut vid);
        if v.len() >= 3 {
            roof.flat_top.push(v);
        }
    }
    roof.ridge_height = roof.vertices.iter().fold(0.0, |m, v| v[2].max(m));
    Ok(roof)
}

/// Representative of each node after joining nodes closer than `eps` along an arc.
pub(crate) fn weld_nodes(wf: &Wavefront, eps: f64) -> Vec<usize> {
    let mut id: Vec<usize> = (0..wf.nodes.len()).collect();
    fn root(id: &mut [usize], mut i: usize) -> usize {
        while id[i] != i {
            id[i] = id[id[i]];
            i = id[i];
        }
        i
    }
    let rings = wf
        .faces
        .iter()
        .map(|f| f.nodes.clone())
        .chain(wf.fronts.iter().map(|f| f.iter().map(|c| c.node).collect()));
    for nodes in rings {
        for i in 0..nodes.len() {
            let (a, b) = (nodes[i], nodes[(i + 1) % nodes.len()]);
            let (p, q) = (wf.nodes[a], wf.nodes[b]);
            if p.pos.distance(q.pos) <= eps && (p.time - q.time).abs() <= eps {
                let (a, b) = (root(&mut id, a), root(&mut id, b));
                id[a.max(b)] = a.min(b);
            }
        }
    }
    (0..id.len()).map(|i| root(&mut id, i)).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub(crate) fn f(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Random simple polygon: even seeds are star shaped, odd ones are untangled random tours.
    pub(crate) fn random_polygon(seed: u64) -> Vec<DVec2> {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        for _ in 0..8 {
            r.f();
        }
        let n = 4 + (r.f() * 14.0) as usize;
        let mut p: Vec<DVec2> = if seed % 2 == 0 {
            (0..n)
                .map(|i| {
                    let a = (i as f64 + 0.9 * r.f()) / n as f64 * std::f64::consts::TAU;
                    DVec2::from_angle(a) * (0.15 + 0.85 * r.f())
                })
                .collect()
        } else {
            (0..n).map(|_| DVec2::new(r.f(), r.f())).collect()
        };
        for _ in 0..10_000 {
            match find_crossing(std::slice::from_ref(&p), 0.0) {
                Some(((_, i), (_, j))) => p[i + 1..=j].reverse(),
                None => break,
            }
        }
        if signed_area(&p) < 0.0 {
            p.reverse();
        }
        p
    }

    fn unit_speeds(l: &[Vec<DVec2>]) -> Vec<Vec<f64>> {
        l.iter().map(|p| vec![1.0; p.len()]).collect()
    }

    fn ring_pos(wf: &Wavefront, r: &[usize]) -> Vec<DVec2> {
        r.iter().map(|&n| wf.nodes[n].pos).collect()
    }

    /// Checks crossings of the front and that faces plus front tile the polygon.
    fn check_tiling(loops: &[Vec<DVec2>], wf: &Wavefront, what: &str) {
        let total: f64 = loops.iter().map(|l| signed_area(l)).sum();
        let fronts: Vec<Vec<DVec2>> = wf
            .fronts
            .iter()
            .map(|f| f.iter().map(|c| wf.nodes[c.node].pos).collect())
            .collect();
        assert_eq!(find_crossing(&fronts, 1e-7), None, "{what}: crossing front");
        let front: f64 = fronts.iter().map(|f| signed_area(f)).sum();
        let mut faces = 0.0;
        for f in &wf.faces {
            let a = signed_area(&ring_pos(wf, &f.nodes));
            assert!(a > -1e-7, "{what}: inverted face {} area {a}", f.edge);
            faces += a;
        }
        assert_eq!(wf.stray_arcs, 0, "{what}: stray arcs");
        assert!(
            (front + faces - total).abs() < 1e-6 * total.abs().max(1.0),
            "{what}: front {front} + faces {faces} != {total}"
        );
    }

    #[test]
    fn rectangle_inset_and_full_skeleton() {
        let r = vec![vec![
            DVec2::new(0.0, 0.0),
            DVec2::new(1.0, 0.0),
            DVec2::new(1.0, 0.2),
            DVec2::new(0.0, 0.2),
        ]];
        let wf = propagate(&r, &unit_speeds(&r), 0.09, false).unwrap();
        let p: Vec<_> = wf.fronts[0].iter().map(|c| wf.nodes[c.node].pos).collect();
        let w = p.iter().fold(0.0f64, |m, q| m.max(q.x)) - p.iter().fold(1.0f64, |m, q| m.min(q.x));
        let h = p.iter().fold(0.0f64, |m, q| m.max(q.y)) - p.iter().fold(1.0f64, |m, q| m.min(q.y));
        assert!((w - 0.82).abs() < 1e-12 && (h - 0.02).abs() < 1e-12);
        let first = propagate(&r, &unit_speeds(&r), f64::INFINITY, true).unwrap();
        assert!((first.event_times[0] - 0.1).abs() < 1e-12);
        let full = propagate(&r, &unit_speeds(&r), f64::INFINITY, false).unwrap();
        assert!(full.fronts.is_empty());
        check_tiling(&r, &full, "rectangle");
    }

    #[test]
    fn thousand_random_polygons_never_cross_from_zero_to_collapse() {
        for seed in 1..=1000u64 {
            let l = vec![random_polygon(seed)];
            let sp = unit_speeds(&l);
            let full = propagate(&l, &sp, f64::INFINITY, false)
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            check_tiling(&l, &full, &format!("seed {seed} full"));
            let last = *full.event_times.last().unwrap();
            for k in 1..=6 {
                let t = last * k as f64 / 5.0;
                let wf = propagate(&l, &sp, t, false).unwrap();
                check_tiling(&l, &wf, &format!("seed {seed} t {t}"));
            }
        }
    }

    #[test]
    fn random_weights_and_holes_tile_the_footprint() {
        let mut valid = 0;
        for seed in 1..=400u64 {
            let l = vec![random_polygon(seed * 2)];
            let mut r = Rng(seed * 77 + 5);
            let sp = vec![(0..l[0].len()).map(|_| 0.3 + r.f()).collect::<Vec<_>>()];
            let wf = propagate(&l, &sp, f64::INFINITY, false)
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            check_tiling(&l, &wf, &format!("weighted {seed}"));
            // annulus: a wobbly ring with two random holes
            let mut hole = random_polygon(seed);
            hole.reverse();
            let outer: Vec<DVec2> = random_polygon(seed * 2 + 2)
                .iter()
                .map(|p| p.normalize() * (3.0 + p.length()))
                .collect();
            let l = vec![
                outer,
                hole.iter().map(|p| *p * 0.8 + DVec2::X).collect(),
                hole.iter().map(|p| *p * 0.7 - DVec2::X).collect(),
            ];
            // a coarse outer ring may cut the holes; that is not a valid footprint
            if find_crossing(&l, 0.0).is_some() || l[1..].iter().any(|h| !inside(h[0], &l[0])) {
                continue;
            }
            valid += 1;
            let wf = propagate(&l, &unit_speeds(&l), f64::INFINITY, false)
                .unwrap_or_else(|e| panic!("holes {seed}: {e}"));
            check_tiling(&l, &wf, &format!("holes {seed}"));
        }
        assert!(valid > 200, "only {valid} valid footprints with holes");
    }

    fn face_slope(r: &Roof, f: &RoofFace) -> f64 {
        let p: Vec<DVec3> = f
            .vertices
            .iter()
            .map(|&v| DVec3::from_array(r.vertices[v as usize]))
            .collect();
        let mut n = DVec3::ZERO;
        for i in 1..p.len() - 1 {
            n += (p[i] - p[0]).cross(p[i + 1] - p[0]);
        }
        let n = n.normalize();
        for q in &p {
            assert!((*q - p[0]).dot(n).abs() < 1e-7, "face is not planar");
        }
        n.z.clamp(-1.0, 1.0).acos().to_degrees()
    }

    fn assert_closed_over_footprint(r: &Roof, walls: usize) {
        let mut he: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for v in r.faces.iter().map(|f| &f.vertices).chain(&r.flat_top) {
            for i in 0..v.len() {
                *he.entry((v[i], v[(i + 1) % v.len()])).or_default() += 1;
            }
        }
        assert!(he.values().all(|&c| c == 1), "edge used twice");
        let open = he
            .keys()
            .filter(|(a, b)| !he.contains_key(&(*b, *a)))
            .count();
        assert_eq!(open, walls, "only the wall edges may be open");
    }

    #[test]
    fn l_shaped_roof_has_exact_slopes_and_source_edges() {
        let outer = vec![
            [0.0, 0.0],
            [8.0, 0.0],
            [8.0, 4.0],
            [4.0, 4.0],
            [4.0, 10.0],
            [0.0, 10.0],
        ];
        let mut fp = RoofFootprint {
            outer: outer.clone(),
            holes: vec![],
            slopes: RoofSlopes::Uniform(45.0),
            max_height: None,
        };
        let r = roof_from_footprint(&fp).unwrap();
        assert_eq!(r.faces.len(), 6);
        assert_closed_over_footprint(&r, 6);
        for (i, f) in r.faces.iter().enumerate() {
            assert_eq!((f.loop_index, f.edge_index), (0, i));
            assert!((face_slope(&r, f) - 45.0).abs() < 0.01);
            let a = r.vertices[f.vertices[0] as usize];
            assert_eq!([a[0], a[1]], outer[i]);
        }
        assert!((r.ridge_height - 2.0).abs() < 1e-9);
        // reversed input keeps the caller's edge numbers
        fp.outer.reverse();
        for f in &roof_from_footprint(&fp).unwrap().faces {
            let (a, b) = (
                r_xy(&fp, f.edge_index),
                r_xy(&fp, (f.edge_index + 1) % fp.outer.len()),
            );
            let q = roof_from_footprint(&fp).unwrap();
            let got = |k: usize| {
                let v = q.vertices[f.vertices[k] as usize];
                [v[0], v[1]]
            };
            assert_eq!((got(0), got(1)), (b, a));
        }
    }
    fn r_xy(fp: &RoofFootprint, i: usize) -> [f64; 2] {
        fp.outer[i]
    }

    /// Right-angled plans on a whole-number grid: many events happen at the same instant.
    #[test]
    fn grid_aligned_plans_with_simultaneous_events() {
        for seed in 1..=600u64 {
            let mut r = Rng(seed * 7919);
            for _ in 0..5 {
                r.f();
            }
            let cols = 1 + (r.f() * 7.0) as usize;
            let mut int = |m: f64| 1.0 + (r.f() * m).floor();
            let (up, down): (Vec<f64>, Vec<f64>) = (0..cols).map(|_| (int(4.0), int(4.0))).unzip();
            let mut p = Vec::new();
            for (i, d) in down.iter().enumerate() {
                p.push(DVec2::new(i as f64, -d));
                p.push(DVec2::new(i as f64 + 1.0, -d));
            }
            for (i, u) in up.iter().enumerate().rev() {
                p.push(DVec2::new(i as f64 + 1.0, *u));
                p.push(DVec2::new(i as f64, *u));
            }
            p.dedup();
            let l = vec![p];
            let sp = unit_speeds(&l);
            for t in [0.3, 0.5, 0.7, 1.0, 1.3, f64::INFINITY] {
                let wf = propagate(&l, &sp, t, false)
                    .unwrap_or_else(|e| panic!("grid {seed} t {t}: {e}"));
                check_tiling(&l, &wf, &format!("grid {seed} t {t}"));
            }
            let roof = roof_from_footprint(&RoofFootprint {
                outer: l[0].iter().map(|p| p.to_array()).collect(),
                holes: vec![],
                slopes: RoofSlopes::Uniform(40.0),
                max_height: None,
            })
            .unwrap();
            assert_eq!(roof.faces.len(), l[0].len(), "grid {seed}");
            assert_closed_over_footprint(&roof, l[0].len());
            for f in &roof.faces {
                assert!((face_slope(&roof, f) - 40.0).abs() < 0.01);
            }
        }
    }

    #[test]
    fn gables_courtyard_flat_top_and_errors() {
        let rect = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 6.0], [0.0, 6.0]];
        // two gable ends: ridge at full length, height 3 tan 30
        let gable = roof_from_footprint(&RoofFootprint {
            outer: rect.clone(),
            holes: vec![],
            slopes: RoofSlopes::PerEdge(vec![vec![30.0, 90.0, 30.0, 90.0]]),
            max_height: None,
        })
        .unwrap();
        assert_eq!(gable.faces.len(), 4);
        assert_closed_over_footprint(&gable, 4);
        assert!((gable.ridge_height - 3.0 * 30f64.to_radians().tan()).abs() < 1e-9);
        for f in &gable.faces {
            assert!((face_slope(&gable, f) - f.slope_deg).abs() < 0.01);
            assert_eq!(f.vertices.len(), if f.slope_deg == 90.0 { 3 } else { 4 });
        }
        // courtyard: ring of width 2 all round, ridge height 1 at 45 deg
        let yard = roof_from_footprint(&RoofFootprint {
            outer: rect.clone(),
            holes: vec![vec![[2.0, 2.0], [8.0, 2.0], [8.0, 4.0], [2.0, 4.0]]],
            slopes: RoofSlopes::Uniform(45.0),
            max_height: None,
        })
        .unwrap();
        assert_eq!(yard.faces.len(), 8);
        assert_eq!(yard.faces.iter().filter(|f| f.loop_index == 1).count(), 4);
        assert_closed_over_footprint(&yard, 8);
        assert!(
            yard.faces
                .iter()
                .all(|f| (face_slope(&yard, f) - 45.0).abs() < 0.01)
        );
        // the sides are 2 wide, so the ridge is 1 high
        assert!((yard.ridge_height - 1.0).abs() < 1e-9);
        let flat = roof_from_footprint(&RoofFootprint {
            outer: rect.clone(),
            holes: vec![],
            slopes: RoofSlopes::Uniform(45.0),
            max_height: Some(1.0),
        })
        .unwrap();
        assert_eq!((flat.faces.len(), flat.flat_top.len()), (4, 1));
        assert_closed_over_footprint(&flat, 4);
        // typed errors
        let err = |outer: Vec<[f64; 2]>, slopes| {
            roof_from_footprint(&RoofFootprint {
                outer,
                holes: vec![],
                slopes,
                max_height: None,
            })
            .unwrap_err()
        };
        let u = RoofSlopes::Uniform;
        assert!(matches!(err(vec![], u(45.0)), OffsetError::TooFewPoints(0)));
        assert!(matches!(
            err(vec![[0.0, f64::NAN], [1.0, 0.0], [0.0, 1.0]], u(45.0)),
            OffsetError::NotFinite { point: 0, .. }
        ));
        assert!(matches!(
            err(
                vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.5]],
                u(45.0)
            ),
            OffsetError::SelfIntersection { .. }
        ));
        assert!(matches!(
            err(rect.clone(), u(0.0)),
            OffsetError::BadSlope { .. }
        ));
        assert_eq!(err(rect, u(90.0)), OffsetError::NeverCloses);
    }

    #[test]
    fn fronts_freeze_in_pairs() {
        // unit square in the xy plane with an extra slider that ends after 0.25
        let sq = |vel: [DVec3; 4]| Front {
            pos: vec![
                DVec3::ZERO,
                DVec3::X,
                DVec3::new(1.0, 0.2, 0.0),
                DVec3::Y * 0.2,
            ],
            vel: vel.to_vec(),
            key: vec![0, 1, 2, 3],
            normal: DVec3::Z,
        };
        let d = |x: f64, y: f64| DVec3::new(x, y, 0.0);
        let f = sq([d(1., 1.), d(-1., 1.), d(-1., -1.), d(1., -1.)]);
        let g = grow(std::slice::from_ref(&f), 0.3, StopPolicy::Pair);
        assert!((g.first_event.unwrap() - 0.1).abs() < 1e-12);
        assert_eq!(g.frozen.len(), 4);
        // below the target nothing freezes but the limit is still reported
        let g = grow(std::slice::from_ref(&f), 0.05, StopPolicy::Pair);
        assert!(g.frozen.is_empty() && g.first_event.is_some());
    }
}
