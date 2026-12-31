//! Walkable network for the townsfolk: town radials and rings, island roads,
//! the harbour boardwalk and piers, resampled into a graph and searched with
//! A*. Heights always come from the world (or the timber deck where the
//! walkway is a boardwalk), so routines stay on the ground.

use crate::layout::{Layout, RoadKind};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::WorldQuery;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Spacing of graph nodes along every walkway (m).
const STEP: f32 = 5.0;
/// Nodes closer than this are joined (crossings of two walkways).
const JOIN: f32 = 3.2;

/// A timber walkway segment (boardwalk or pier) with its deck height.
#[derive(Clone, Copy, Debug)]
struct Deck {
    a: Vec3,
    b: Vec3,
    half_w: f32,
}

/// The walk graph plus the deck segments used for standing height.
#[derive(Debug, Default)]
pub struct NavGraph {
    pub nodes: Vec<Vec2>,
    pub adj: Vec<Vec<(u32, f32)>>,
    decks: Vec<Deck>,
    /// The fountain in the middle of the square, and how far from there people stay.
    fountain: (Vec2, f32),
    /// Uniform bucket grid over node positions for nearest-node queries.
    grid_min: Vec2,
    grid_cell: f32,
    grid_dim: (usize, usize),
    grid: Vec<Vec<u32>>,
}

fn seg_dist2(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    ((a + ab * t - p).length_squared(), t)
}

impl NavGraph {
    /// Build from the island layout. Walkway samples that fall in the sea
    /// (and are not on a deck) are dropped, which splits roads at fords.
    pub fn build(lay: &Layout) -> Self {
        let mut g = NavGraph::default();
        // Its rim lies 3.7 m from the middle (`town::plaza_grind_lines`).
        g.fountain = (Vec2::new(lay.town.plaza.x, lay.town.plaza.z), 4.2);
        for w in lay.harbor.boardwalk.windows(2) {
            g.decks.push(Deck { a: w[0], b: w[1], half_w: 2.2 });
        }
        for &(a, b) in &lay.harbor.piers {
            g.decks.push(Deck { a, b, half_w: 1.4 });
        }
        let mut lines: Vec<(Vec<Vec3>, bool)> = Vec::new();
        for r in &lay.town.radials {
            lines.push((r.clone(), false));
        }
        for r in &lay.town.rings {
            lines.push((r.clone(), true));
        }
        for r in &lay.roads {
            // every kind is walkable; asphalt highways are long but fine for A*
            let _ = matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane | RoadKind::Cobble | RoadKind::Dirt);
            lines.push((r.pts.clone(), r.closed));
        }
        lines.push((lay.harbor.boardwalk.clone(), false));
        for &(a, b) in &lay.harbor.piers {
            lines.push((vec![a, b], false));
        }
        // plaza: a ring of nodes and spokes so the square is crossable
        let pc = lay.town.plaza;
        let pr = lay.town.plaza_radius * 0.75;
        let ring: Vec<Vec3> = (0..12).map(|i| {
            let a = i as f32 / 12.0 * std::f32::consts::TAU;
            pc + Vec3::new(a.cos() * pr, 0.0, a.sin() * pr)
        }).collect();
        lines.push((ring.clone(), true));
        for p in ring.iter().step_by(3) {
            lines.push((vec![pc, *p], false));
        }
        for (pts, closed) in &lines {
            g.add_line(lay, pts, *closed);
        }
        g.index();
        g.join_close();
        g
    }

    fn walkable(&self, lay: &Layout, p: Vec2) -> bool {
        p.distance(self.fountain.0) > self.fountain.1 && (lay.h(p.x, p.y) > 0.25 || self.deck_height(p).is_some())
    }

    /// `p`, or beside the fountain if that is in it.
    pub fn off_fountain(&self, p: Vec2) -> Vec2 {
        let (middle, r) = self.fountain;
        let d = p - middle;
        if d.length() < r { middle + d.normalize_or(Vec2::X) * r } else { p }
    }

    fn add_line(&mut self, lay: &Layout, pts: &[Vec3], closed: bool) {
        if pts.len() < 2 {
            return;
        }
        let mut seq: Vec<Vec2> = Vec::new();
        let n = if closed { pts.len() + 1 } else { pts.len() };
        for i in 0..n - 1 {
            let a = Vec2::new(pts[i % pts.len()].x, pts[i % pts.len()].z);
            let b = Vec2::new(pts[(i + 1) % pts.len()].x, pts[(i + 1) % pts.len()].z);
            let len = (b - a).length();
            let k = (len / STEP).ceil().max(1.0) as usize;
            for s in 0..k {
                seq.push(a.lerp(b, s as f32 / k as f32));
            }
        }
        if !closed {
            let l = pts[pts.len() - 1];
            seq.push(Vec2::new(l.x, l.z));
        }
        let mut prev: Option<u32> = None;
        let first = self.nodes.len() as u32;
        for p in seq {
            if !self.walkable(lay, p) {
                prev = None;
                continue;
            }
            let id = self.nodes.len() as u32;
            self.nodes.push(p);
            self.adj.push(Vec::new());
            if let Some(q) = prev {
                self.link(q, id);
            }
            prev = Some(id);
        }
        if closed && self.nodes.len() as u32 > first + 2 {
            let last = self.nodes.len() as u32 - 1;
            if (self.nodes[last as usize] - self.nodes[first as usize]).length() < STEP * 1.6 {
                self.link(last, first);
            }
        }
    }

    fn link(&mut self, a: u32, b: u32) {
        if a == b || self.adj[a as usize].iter().any(|e| e.0 == b) {
            return;
        }
        let d = (self.nodes[a as usize] - self.nodes[b as usize]).length();
        self.adj[a as usize].push((b, d));
        self.adj[b as usize].push((a, d));
    }

    fn index(&mut self) {
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for p in &self.nodes {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if self.nodes.is_empty() {
            lo = Vec2::ZERO;
            hi = Vec2::ONE;
        }
        self.grid_cell = 24.0;
        self.grid_min = lo - Vec2::splat(1.0);
        let dim = ((hi - self.grid_min) / self.grid_cell).ceil();
        self.grid_dim = (dim.x.max(1.0) as usize + 1, dim.y.max(1.0) as usize + 1);
        self.grid = vec![Vec::new(); self.grid_dim.0 * self.grid_dim.1];
        for (i, p) in self.nodes.iter().enumerate() {
            let c = self.cell(*p);
            self.grid[c.1 * self.grid_dim.0 + c.0].push(i as u32);
        }
    }

    fn cell(&self, p: Vec2) -> (usize, usize) {
        let c = ((p - self.grid_min) / self.grid_cell).floor();
        ((c.x.max(0.0) as usize).min(self.grid_dim.0 - 1), (c.y.max(0.0) as usize).min(self.grid_dim.1 - 1))
    }

    fn join_close(&mut self) {
        let mut pairs = Vec::new();
        for i in 0..self.nodes.len() {
            let p = self.nodes[i];
            self.for_near(p, JOIN, |j| {
                if j as usize > i {
                    pairs.push((i as u32, j));
                }
            });
        }
        for (a, b) in pairs {
            self.link(a, b);
        }
    }

    fn for_near(&self, p: Vec2, r: f32, mut f: impl FnMut(u32)) {
        let lo = self.cell(p - Vec2::splat(r));
        let hi = self.cell(p + Vec2::splat(r));
        for cy in lo.1..=hi.1 {
            for cx in lo.0..=hi.0 {
                for &j in &self.grid[cy * self.grid_dim.0 + cx] {
                    if (self.nodes[j as usize] - p).length_squared() <= r * r {
                        f(j);
                    }
                }
            }
        }
    }

    /// Nearest node within `max_r` metres.
    pub fn nearest(&self, p: Vec2, max_r: f32) -> Option<u32> {
        let mut r = 12.0f32;
        while r <= max_r * 2.0 {
            let mut best: Option<(u32, f32)> = None;
            self.for_near(p, r.min(max_r), |j| {
                let d = (self.nodes[j as usize] - p).length_squared();
                if best.is_none_or(|b| d < b.1) {
                    best = Some((j, d));
                }
            });
            if best.is_some() {
                return best.map(|b| b.0);
            }
            if r >= max_r {
                break;
            }
            r *= 2.0;
        }
        None
    }

    /// Deck height if `p` is on the boardwalk or a pier.
    pub fn deck_height(&self, p: Vec2) -> Option<f32> {
        let mut best: Option<(f32, f32)> = None;
        for d in &self.decks {
            let (d2, t) = seg_dist2(p, Vec2::new(d.a.x, d.a.z), Vec2::new(d.b.x, d.b.z));
            if d2 <= d.half_w * d.half_w && best.is_none_or(|b| d2 < b.0) {
                best = Some((d2, d.a.y + (d.b.y - d.a.y) * t));
            }
        }
        best.map(|b| b.1)
    }

    /// Standing height for a walker at `p`: terrain, or the deck above it.
    pub fn stand_height(&self, world: &dyn WorldQuery, p: Vec2) -> f32 {
        let g = world.height(p.x, p.y);
        match self.deck_height(p) {
            Some(d) if d > g - 0.3 => d.max(g),
            _ => g,
        }
    }

    /// A* route from `from` to `to`: the end points plus the graph nodes in
    /// between. Falls back to a straight line when either end is far from
    /// the network or the two are not connected.
    pub fn route(&self, from: Vec2, to: Vec2) -> Vec<Vec2> {
        let direct = vec![from, to];
        if (to - from).length() < 14.0 {
            return direct;
        }
        let (Some(s), Some(e)) = (self.nearest(from, 60.0), self.nearest(to, 60.0)) else {
            return direct;
        };
        if s == e {
            return direct;
        }
        #[derive(PartialEq)]
        struct Open(f32, u32);
        impl Eq for Open {}
        impl PartialOrd for Open {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Open {
            fn cmp(&self, o: &Self) -> Ordering {
                o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal).then(o.1.cmp(&self.1))
            }
        }
        let n = self.nodes.len();
        let mut gs = vec![f32::INFINITY; n];
        let mut came = vec![u32::MAX; n];
        let goal = self.nodes[e as usize];
        let mut open = BinaryHeap::new();
        gs[s as usize] = 0.0;
        open.push(Open((self.nodes[s as usize] - goal).length(), s));
        let mut found = false;
        while let Some(Open(_, u)) = open.pop() {
            if u == e {
                found = true;
                break;
            }
            let gu = gs[u as usize];
            for &(v, w) in &self.adj[u as usize] {
                let ng = gu + w;
                if ng < gs[v as usize] {
                    gs[v as usize] = ng;
                    came[v as usize] = u;
                    open.push(Open(ng + (self.nodes[v as usize] - goal).length(), v));
                }
            }
        }
        if !found {
            return direct;
        }
        let mut ids = vec![e];
        let mut c = e;
        while c != s {
            c = came[c as usize];
            ids.push(c);
        }
        ids.reverse();
        let mut out = vec![from];
        out.extend(ids.iter().map(|&i| self.nodes[i as usize]));
        out.push(to);
        // skip the first node if it lies behind us, the last if past the goal
        if out.len() > 3 && (out[2] - from).length() < (out[1] - from).length() + (out[2] - out[1]).length() * 0.5 {
            out.remove(1);
        }
        let l = out.len();
        if l > 3 && (to - out[l - 3]).length() < (out[l - 2] - out[l - 3]).length() {
            out.remove(l - 2);
        }
        out
    }
}
