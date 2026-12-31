// SPDX-License-Identifier: MPL-2.0
//! Crash solver for thin sheet metal.
//!
//! Every triangle of sheet stretches and shears elastically up to the yield stress of its metal
//! and flows after that; every fold line between two triangles bends elastically up to its
//! plastic moment and then stays bent. Parts are held together by welds and bolts of known
//! strength, touch each other and themselves, and castings move as solid bodies. Time runs in
//! small explicit steps, the way crash laboratories do it.

use crate::vehicle::{Matter, MatterKind};
use bevy_math::{DQuat, DVec3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

/// A part as the solver sees it.
#[derive(Clone, Debug, Default)]
pub struct Stuff {
    pub matter: Matter,
    /// Metres.
    pub thickness: f32,
    /// Moves as one solid lump, with this mass in kilograms.
    pub solid: Option<f32>,
    /// Kilograms spread evenly over the sheet, on top of its own.
    pub extra: f32,
}

/// What holds a node to a triangle.
#[derive(Clone, Copy, Debug)]
pub struct Tie {
    pub node: u32,
    pub tri: u32,
    pub bary: Vec3,
    /// Offset from the seat: along the first edge, across it, along the normal.
    pub offset: Vec3,
    /// Newtons it takes to break.
    pub strength: f32,
}

impl Tie {
    /// Hold node `node`, at `p`, to triangle `tri` with corners `c`, at the place `bary`.
    #[must_use]
    pub fn between(node: u32, tri: u32, p: Vec3, c: [Vec3; 3], bary: Vec3, strength: f32) -> Self {
        let (a, b, n, l, ..) = frame(c);
        let offset = if l > 0.0 && p.is_finite() && bary.is_finite() {
            let o = p - (c[0] * bary.x + c[1] * bary.y + c[2] * bary.z);
            Vec3::new(o.dot(a), o.dot(b), o.dot(n))
        } else {
            Vec3::ZERO
        };
        Self { node, tri, bary, offset, strength }
    }
}

/// Everything before the crash.
#[derive(Clone, Debug, Default)]
pub struct Setup {
    pub points: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub part: Vec<u32>,
    pub stuff: Vec<Stuff>,
    pub ties: Vec<Tie>,
    /// Metres per second, for each node.
    pub velocity: Vec<Vec3>,
    pub walls: Vec<Wall>,
    pub gravity: f32,
    /// Seconds per step.
    pub dt: f32,
}

/// An endless flat face, or one of limited size; heavy ones move.
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    pub at: Vec3,
    /// Points towards the car.
    pub normal: Vec3,
    /// Half width and half height for a limited face, the second along world up.
    pub half: Option<(f32, f32)>,
    pub velocity: Vec3,
    /// Kilograms; infinite stands still.
    pub mass: f32,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Sheet {
    n: [u32; 3],
    part: u32,
    /// Stress in the triangle's own frame: along the first edge, across it, shear.
    s: [f32; 3],
    /// Plastic strain so far.
    ep: f32,
    t: f32,
    area: f32,
    /// Stress at which it flows; 0 when it has to be worked out again.
    holds: f32,
    /// Share of its strength already used by stretching.
    load: f32,
    alive: bool,
}

#[derive(Clone, Copy, Debug)]
struct Fold {
    /// Two far corners, then the two ends of the fold.
    n: [u32; 4],
    tris: [u32; 2],
    part: u32,
    rest: f32,
    stiff: f32,
    len: f32,
    /// Width of sheet that bends.
    wide: f32,
    /// Moment it takes to go on bending; 0 when it has to be worked out again.
    holds: f32,
    ep: f32,
    alive: bool,
}

#[derive(Clone, Debug, Default)]
struct Lump {
    nodes: Vec<u32>,
    arm: Vec<DVec3>,
    mass: f64,
    /// Principal-axis inertia is overkill for a gearbox: this is the full tensor at rest, inverted.
    inv: bevy_math::DMat3,
    tensor: bevy_math::DMat3,
    at: DVec3,
    v: DVec3,
    turn: DQuat,
    spin: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct Touch {
    tri: u32,
    side: f32,
    /// Distance kept now; grows gently to `full`. Negative while the node is off the triangle.
    gap: f32,
    full: f32,
}

#[derive(Clone, Copy, Debug)]
struct Hit {
    node: u32,
    on: [u32; 3],
    bary: Vec3,
    normal: Vec3,
    deep: f32,
}

/// Reusable working buffers so steady-state steps and neighbour rebuilds avoid
/// per-step and per-triangle heap allocations.
#[derive(Debug, Default)]
struct SolverScratch {
    /// Counting-sort CSR grid entries `(node_idx, position)` for `look_around`.
    cells: Vec<(u32, Vec3)>,
    /// CSR bucket prefix offsets (`buckets + 1`) for `look_around`.
    start: Vec<u32>,
    /// Per-bucket write cursors during counting sort in `look_around`.
    cursor: Vec<u32>,
    /// Per-node grid bucket hash (`u32::MAX` when node is not `whole`).
    node_hash: Vec<u32>,
    /// Active sheet-to-sheet contact hits for `touch`.
    hits: Vec<Hit>,
    /// Per-lump wall contact counts for `lean`.
    wall_many: Vec<f32>,
}

/// Where the energy is, in joules.
#[derive(Clone, Copy, Debug, Default)]
pub struct Energy {
    pub moving: f64,
    /// Spent bending and stretching metal for good, plus what springs still hold.
    pub crushed: f64,
    pub rubbed: f64,
}

/// A crash in progress.
#[derive(Debug)]
pub struct Crash {
    pub time: f64,
    pub x: Vec<DVec3>,
    rest: Vec<Vec3>,
    pub v: Vec<Vec3>,
    m: Vec<f32>,
    force: Vec<Vec3>,
    sheets: Vec<Sheet>,
    folds: Vec<Fold>,
    /// Panes of toughened glass still whole, each with its triangles.
    panes: Vec<(bool, Vec<u32>)>,
    lumps: Vec<Lump>,
    lump_of: Vec<u32>,
    stuff: Vec<Stuff>,
    ties: Vec<(Tie, bool, f32)>,
    pub walls: Vec<Wall>,
    /// Force on each wall, newtons, smoothed over half a millisecond.
    pub wall_force: Vec<f32>,
    gravity: f32,
    pub dt: f32,
    // node -> its shares of element forces
    share_at: Vec<u32>,
    share: Vec<u32>,
    near: Vec<Vec<Touch>>,
    node_part: Vec<u32>,
    node_wide: Vec<f32>,
    used: Vec<bool>,
    /// Nodes that still hold on to some sheet.
    whole: Vec<bool>,
    crowd: Vec<f32>,
    /// How many ties lean on each node.
    tie_crowd: Vec<f32>,
    /// Where everything was when neighbours were last looked for, and how far the furthest had gone at the last check.
    seen: Vec<DVec3>,
    travel: f64,
    /// How often neighbours have been looked for.
    pub looks: u64,
    crushed: f64,
    rubbed: f64,
    tick: u64,
    sf: Vec<[Vec3; 3]>,
    ff: Vec<[Vec3; 4]>,
    scratch: SolverScratch,
}

const REACH: f32 = 0.012;
/// Steps between checks whether the list of neighbours has gone stale.
const CHECK: u64 = 8;

fn frame(p: [Vec3; 3]) -> (Vec3, Vec3, Vec3, f32, f32, f32) {
    let (e, g) = (p[1] - p[0], p[2] - p[0]);
    let l = e.length();
    if !l.is_finite() || l <= 1e-12 {
        return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0, 0.0, 0.0);
    }
    let a = e / l;
    let n = e.cross(g);
    let twice = n.length();
    if !twice.is_finite() || twice <= 1e-12 {
        return (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0, 0.0, 0.0);
    }
    let n = n / twice;
    let b = n.cross(a);
    // corners: (0,0), (l,0), (cx,cy)
    (a, b, n, l, g.dot(a), g.dot(b))
}

impl Crash {
    /// # Panics
    /// When a triangle names a node or part that is not there.
    #[must_use]
    pub fn new(s: Setup) -> Self {
        let n = s.points.len();
        let mut m = vec![0.0f32; n];
        let mut node_part = vec![u32::MAX; n];
        let mut node_wide = vec![0.0f32; n];
        let mut area = vec![0.0f32; s.stuff.len()];
        let tri_area = |t: &[u32; 3]| {
            let c = t.map(|i| s.points[i as usize]);
            (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5
        };
        for (t, &p) in s.tris.iter().zip(&s.part) {
            area[p as usize] += tri_area(t);
        }
        let mut sheets = Vec::with_capacity(s.tris.len());
        for (t, &p) in s.tris.iter().zip(&s.part) {
            let a = tri_area(t);
            let k = &s.stuff[p as usize];
            let part_area = area[p as usize];
            let kg = if part_area > 1e-12 {
                match k.solid {
                    Some(all) => all * a / part_area,
                    None => a * (k.thickness * k.matter.density + k.extra / part_area),
                }
            } else {
                0.0
            };
            for &i in t {
                m[i as usize] += kg / 3.0;
                node_part[i as usize] = p;
                node_wide[i as usize] = node_wide[i as usize].max(k.thickness);
            }
            let [p0, p1, p2] = t.map(|i| s.points[i as usize]);
            sheets.push(Sheet { n: *t, part: p, s: [0.0; 3], ep: 0.0, t: k.thickness, area: a, holds: 0.0, load: 0.0, alive: true });
            let long = p0.distance(p1).max(p1.distance(p2)).max(p2.distance(p0));
            if a < 1e-9 || 2.0 * a / long < (0.02 * long).max(4e-4) {
                // a needle: carries weight, and neither force nor touch
                let s = sheets.last_mut().unwrap_or_else(|| unreachable!());
                (s.alive, s.ep) = (false, -1.0);
            }
        }
        // small or stiff triangles would need smaller steps: give their corners more mass instead, but
        // never so much that the car gets heavy; what is left over is made softer as it goes
        let most: Vec<f32> = m.iter().map(|m| m * 2.5).collect();
        for (t, sh) in s.tris.iter().zip(&sheets) {
            let k = &s.stuff[sh.part as usize];
            if k.solid.is_some() || !sh.alive {
                continue;
            }
            let c = t.map(|i| s.points[i as usize]);
            let long = (0..3).map(|j| c[j].distance(c[(j + 1) % 3])).fold(0.0, f32::max);
            let high = 2.0 * sh.area / long;
            let e = k.matter.young / (1.0 - k.matter.poisson.powi(2));
            // largest frequency of a constant-strain triangle, with a margin for its neighbours
            let need = 1.7 * e * sh.t * sh.area / (high * high) * s.dt * s.dt;
            for &i in t {
                m[i as usize] = m[i as usize].max(need.min(most[i as usize]));
            }
        }
        let mut edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (i, t) in s.tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edge.entry((a.min(b), a.max(b))).or_default().push(i as u32);
            }
        }
        let mut keys: Vec<_> = edge.into_iter().filter(|(_, l)| l.len() >= 2).collect();
        keys.sort_unstable();
        let mut folds = vec![];
        for ((a, b), l) in keys {
            for w in l.windows(2) {
                let part = s.part[w[0] as usize];
                let k = &s.stuff[part as usize];
                if k.solid.is_some() || part != s.part[w[1] as usize] || !sheets[w[0] as usize].alive || !sheets[w[1] as usize].alive {
                    continue;
                }
                let far = |t: u32| s.tris[t as usize].into_iter().find(|i| *i != a && *i != b).unwrap_or(a);
                let q = [far(w[0]), far(w[1]), a, b];
                let p = q.map(|i| s.points[i as usize]);
                let len = p[2].distance(p[3]);
                if len < 1e-7 {
                    continue;
                }
                let wide = 2.0 * (sheets[w[0] as usize].area + sheets[w[1] as usize].area) / len / 3.0;
                let d = k.matter.young * k.thickness.powi(3) / (12.0 * (1.0 - k.matter.poisson.powi(2)));
                let Some((rest, u)) = bend(p) else { continue };
                let stiff = d * len / wide;
                for (i, u) in q.iter().zip(u) {
                    m[*i as usize] = m[*i as usize].max((4.0 * stiff * u.length_squared() * s.dt * s.dt).min(most[*i as usize]));
                }
                folds.push(Fold { n: q, tris: [w[0], w[1]], part, rest, stiff, len, wide, holds: 0.0, ep: 0.0, alive: true });
            }
        }
        // solid lumps
        let mut lumps = vec![];
        let mut lump_of = vec![u32::MAX; n];
        for (p, k) in s.stuff.iter().enumerate() {
            let Some(mass) = k.solid else { continue };
            let nodes: Vec<u32> = (0..n as u32).filter(|&i| node_part[i as usize] == p as u32).collect();
            if nodes.is_empty() {
                continue;
            }
            let all: f64 = nodes.iter().map(|&i| f64::from(m[i as usize])).sum();
            if all <= 0.0 {
                continue;
            }
            let at = nodes.iter().map(|&i| s.points[i as usize].as_dvec3() * f64::from(m[i as usize])).sum::<DVec3>() / all;
            let v = nodes.iter().map(|&i| s.velocity[i as usize].as_dvec3() * f64::from(m[i as usize])).sum::<DVec3>() / all;
            let mut inertia = bevy_math::DMat3::ZERO;
            let mut arm = vec![];
            for &i in &nodes {
                let r = s.points[i as usize].as_dvec3() - at;
                let w = f64::from(m[i as usize]);
                inertia += bevy_math::DMat3::from_diagonal(DVec3::splat(r.length_squared() * w)) - bevy_math::DMat3::from_cols(r * r.x, r * r.y, r * r.z) * w;
                arm.push(r);
                lump_of[i as usize] = lumps.len() as u32;
            }
            // castings are full inside, the skin alone overstates their inertia; also keep thin rods sane
            let tensor = inertia * 0.7 + bevy_math::DMat3::from_diagonal(DVec3::splat(f64::from(mass) * 4e-4));
            lumps.push(Lump { nodes, arm, mass: f64::from(mass), inv: tensor.inverse(), tensor, at, v, turn: DQuat::IDENTITY, spin: DVec3::ZERO });
        }
        // who feels which element
        let mut count = vec![0u32; n + 1];
        for t in &sheets {
            for &i in &t.n {
                count[i as usize + 1] += 1;
            }
        }
        for f in &folds {
            for &i in &f.n {
                count[i as usize + 1] += 1;
            }
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let mut put = count.clone();
        let mut share = vec![0u32; count[n] as usize];
        for (k, t) in sheets.iter().enumerate() {
            for (c, &i) in t.n.iter().enumerate() {
                share[put[i as usize] as usize] = (k * 3 + c) as u32;
                put[i as usize] += 1;
            }
        }
        let base = sheets.len() * 3;
        for (k, f) in folds.iter().enumerate() {
            for (c, &i) in f.n.iter().enumerate() {
                share[put[i as usize] as usize] = (base + k * 4 + c) as u32;
                put[i as usize] += 1;
            }
        }
        for v in &mut m {
            *v = v.max(1e-7);
        }
        let mut tie_crowd = vec![0.0f32; n];
        for t in &s.ties {
            tie_crowd[t.node as usize] += 1.0;
            for (k, i) in s.tris[t.tri as usize].iter().enumerate() {
                tie_crowd[*i as usize] += t.bary[k].max(0.0);
            }
        }
        for c in &mut tie_crowd {
            *c = c.max(1.0);
        }
        let mut panes: HashMap<u32, Vec<u32>> = HashMap::new();
        for (i, t) in sheets.iter().enumerate() {
            let k = &s.stuff[t.part as usize];
            if k.solid.is_none() && k.matter.kind == MatterKind::Glass {
                panes.entry(t.part).or_default().push(i as u32);
            }
        }
        let mut panes: Vec<_> = panes.into_values().map(|l| (false, l)).collect();
        panes.sort_unstable();
        let used = node_part.iter().map(|p| *p != u32::MAX).collect();
        let mut c = Self {
            time: 0.0,
            x: s.points.iter().map(|p| p.as_dvec3()).collect(),
            rest: s.points,
            v: s.velocity,
            force: vec![Vec3::ZERO; n],
            sf: vec![[Vec3::ZERO; 3]; sheets.len()],
            ff: vec![[Vec3::ZERO; 4]; folds.len()],
            m, sheets, folds, panes, lumps, lump_of,
            stuff: s.stuff,
            ties: s.ties.into_iter().map(|t| (t, true, 0.0)).collect(),
            wall_force: vec![0.0; s.walls.len()],
            walls: s.walls,
            gravity: s.gravity,
            dt: s.dt,
            share_at: count,
            share,
            near: vec![Vec::new(); n],
            node_part, node_wide, used,
            crowd: vec![0.0; n],
            tie_crowd,
            whole: vec![true; n],
            seen: vec![],
            travel: 0.0,
            looks: 0,
            crushed: 0.0,
            rubbed: 0.0,
            tick: 0,
            scratch: SolverScratch::default(),
        };
        c.look_around();
        c
    }

    /// Where a solid lump has gone: its middle at rest, its middle now, and how it has turned.
    #[must_use]
    pub fn lump(&self, part: u32) -> Option<(Vec3, Vec3, bevy_math::Quat)> {
        let l = self.lumps.iter().find(|l| self.node_part[l.nodes[0] as usize] == part)?;
        let mid = self.rest[l.nodes[0] as usize].as_dvec3() - l.arm[0];
        Some((mid.as_vec3(), l.at.as_vec3(), l.turn.as_quat()))
    }

    /// Total mass, kilograms.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.m.iter().zip(&self.lump_of).zip(&self.used).filter(|((_, l), u)| **l == u32::MAX && **u).map(|((m, _), _)| f64::from(*m)).sum::<f64>() + self.lumps.iter().map(|l| l.mass).sum::<f64>()
    }

    #[must_use]
    pub fn energy(&self) -> Energy {
        let mut e = 0.0;
        for i in 0..self.m.len() {
            if self.lump_of[i] == u32::MAX && self.used[i] {
                e += 0.5 * f64::from(self.m[i]) * f64::from(self.v[i].length_squared());
            }
        }
        for l in &self.lumps {
            let w = l.turn.inverse() * l.spin;
            e += 0.5 * l.mass * l.v.length_squared() + 0.5 * w.dot(l.tensor * w);
        }
        for w in &self.walls {
            if w.mass.is_finite() {
                e += 0.5 * f64::from(w.mass) * f64::from(w.velocity.length_squared());
            }
        }
        Energy { moving: e, crushed: self.crushed, rubbed: self.rubbed }
    }

    /// Mean velocity of the whole vehicle.
    #[must_use]
    pub fn drift(&self) -> DVec3 {
        let mut p = DVec3::ZERO;
        for i in 0..self.m.len() {
            if self.lump_of[i] == u32::MAX && self.used[i] {
                p += self.v[i].as_dvec3() * f64::from(self.m[i]);
            }
        }
        for l in &self.lumps {
            p += l.v * l.mass;
        }
        p / self.mass().max(1e-9)
    }

    /// Mean velocity of the sheet metal that was built behind `z`: what the people in it feel.
    #[must_use]
    pub fn drift_behind(&self, z: f32) -> DVec3 {
        let (p, m) = (0..self.m.len())
            .filter(|&i| self.lump_of[i] == u32::MAX && self.whole[i] && self.rest[i].z < z)
            .fold((DVec3::ZERO, 0.0), |(p, m), i| (p + self.v[i].as_dvec3() * f64::from(self.m[i]), m + f64::from(self.m[i])));
        p / m.max(1e-9)
    }

    #[must_use]
    pub fn points(&self) -> Vec<Vec3> {
        self.x.iter().map(|p| p.as_vec3()).collect()
    }

    /// Send the whole car off at `v`, turning at `spin` (radians per second) about its middle.
    pub fn throw(&mut self, v: Vec3, spin: Vec3) {
        let mut mid = DVec3::ZERO;
        for i in 0..self.m.len() {
            if self.lump_of[i] == u32::MAX && self.used[i] {
                mid += self.x[i] * f64::from(self.m[i]);
            }
        }
        for l in &self.lumps {
            mid += l.at * l.mass;
        }
        let mass = self.mass();
        if mass > 0.0 {
            mid /= mass;
        }
        for (x, u) in self.x.iter().zip(&mut self.v) {
            *u = v + spin.cross((*x - mid).as_vec3());
        }
        for l in &mut self.lumps {
            l.v = v.as_dvec3() + spin.as_dvec3().cross(l.at - mid);
            l.spin = spin.as_dvec3();
        }
    }

    /// Put up another wall, still or moving.
    pub fn add_wall(&mut self, w: Wall) {
        self.walls.push(w);
        self.wall_force.push(0.0);
    }

    /// The three nodes of a triangle.
    #[must_use]
    pub fn corners(&self, tri: u32) -> [u32; 3] {
        self.sheets[tri as usize].n
    }

    /// Which triangles still hold, and how far each has been strained for good.
    pub fn state(&self) -> impl Iterator<Item = (bool, f32)> + '_ {
        self.sheets.iter().map(|s| (s.alive || s.ep < 0.0, s.ep.max(0.0)))
    }

    /// Whether triangle `tri` still holds (alive sheet or needle placeholder).
    #[must_use]
    pub(crate) fn tri_holds(&self, tri: u32) -> bool {
        let s = &self.sheets[tri as usize];
        s.alive || s.ep < 0.0
    }

    #[must_use]
    pub fn broken_ties(&self) -> usize {
        self.ties.iter().filter(|t| !t.1).count()
    }

    #[must_use]
    pub fn tie_holds(&self, i: usize) -> bool {
        self.ties[i].1
    }

    /// Run for `seconds`.
    pub fn run(&mut self, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 || !self.dt.is_finite() || self.dt <= 0.0 {
            return;
        }
        let end = self.time + seconds;
        if !end.is_finite() {
            return;
        }
        while self.time < end - f64::from(self.dt) * 0.5 {
            let before = self.time;
            self.step();
            if self.time <= before {
                break;
            }
        }
    }

    /// One time step.
    pub fn step(&mut self) {
        let dt = self.dt;
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let (x, v) = (&self.x, &self.v);
        let (stuff, mass) = (&self.stuff, &self.m);
        let work: f64 = self
            .sheets
            .par_iter_mut()
            .zip(&mut self.sf)
            .with_min_len(2048)
            .map(|(s, f)| {
                *f = [Vec3::ZERO; 3];
                if !s.alive || stuff[s.part as usize].solid.is_some() { 0.0 } else { stretch(s, f, x, v, mass, &stuff[s.part as usize].matter, dt) }
            })
            .sum::<f64>();
        let sheets = &self.sheets;
        let work2: f64 = self
            .folds
            .par_iter_mut()
            .zip(&mut self.ff)
            .with_min_len(2048)
            .map(|(b, f)| {
                *f = [Vec3::ZERO; 4];
                if !b.alive {
                    return 0.0;
                }
                if !(sheets[b.tris[0] as usize].alive && sheets[b.tris[1] as usize].alive) {
                    b.alive = false;
                    return 0.0;
                }
                {
                    // metal already flowing in stretch has little left to resist bending
                    let l = sheets[b.tris[0] as usize].load.max(sheets[b.tris[1] as usize].load);
                    hinge(b, f, x, v, mass, &stuff[b.part as usize], (1.0 - l * l).max(0.08), dt)
                }
            })
            .sum::<f64>();
        self.crushed += work + work2;
        // toughened glass goes all at once
        for (k, l) in &mut self.panes {
            if l.iter().any(|t| !self.sheets[*t as usize].alive && self.sheets[*t as usize].ep >= 0.0) {
                *k = true;
                for t in &*l {
                    self.sheets[*t as usize].alive = false;
                }
            }
        }
        self.panes.retain(|p| !p.0);
        // gather, with weight
        let (at, share, sf, ff) = (&self.share_at, &self.share, &self.sf, &self.ff);
        let base = (self.sheets.len() * 3) as u32;
        let g = self.gravity;
        let m = &self.m;
        self.force.par_iter_mut().enumerate().with_min_len(2048).for_each(|(i, f)| {
            let mut s = Vec3::new(0.0, -g * m[i], 0.0);
            for &k in &share[at[i] as usize..at[i + 1] as usize] {
                s += if k < base { sf[(k / 3) as usize][(k % 3) as usize] } else { ff[((k - base) / 4) as usize][((k - base) % 4) as usize] };
            }
            *f = s;
        });
        self.hold();
        self.touch();
        self.lean();
        // move
        let (force, lump, m) = (&self.force, &self.lump_of, &self.m);
        let fast = self
            .x
            .par_iter_mut()
            .zip(&mut self.v)
            .enumerate()
            .with_min_len(4096)
            .map(|(i, (x, v))| {
                if lump[i] == u32::MAX {
                    *v += force[i] / m[i] * dt;
                    *x += (*v * dt).as_dvec3();
                }
                v.length_squared()
            })
            .reduce(|| 0.0, f32::max)
            .sqrt();
        assert!(fast.is_finite(), "the crash has blown up at {} s", self.time);
        let step = f64::from(dt);
        for l in &mut self.lumps {
            let (mut f, mut t) = (DVec3::ZERO, DVec3::ZERO);
            for &i in &l.nodes {
                let p = self.force[i as usize].as_dvec3();
                f += p;
                t += (self.x[i as usize] - l.at).cross(p);
            }
            // gravity was shared out by node mass, which mass scaling does not touch in lumps
            l.v += f / l.mass * step;
            let w = l.turn.inverse() * l.spin;
            let t = l.turn.inverse() * t - w.cross(l.tensor * w);
            l.spin += l.turn * (l.inv * t) * step;
            l.at += l.v * step;
            l.turn = (DQuat::from_scaled_axis(l.spin * step) * l.turn).normalize();
            for (&i, r) in l.nodes.iter().zip(&l.arm) {
                let r = l.turn * *r;
                self.x[i as usize] = l.at + r;
                self.v[i as usize] = (l.v + l.spin.cross(r)).as_vec3();
            }
        }
        for (w, f) in self.walls.iter_mut().zip(&self.wall_force) {
            if w.mass.is_finite() {
                w.velocity -= w.normal * (*f / w.mass * dt);
                w.at += w.velocity * dt;
            }
        }
        self.time += step;
        self.tick += 1;
        if self.tick.is_multiple_of(CHECK) {
            // only motion of one part against another brings new neighbours, not the drive itself
            let (x, was, whole) = (&self.x, &self.seen, &self.whole);
            // crumbs that have flown off must not drag the mean along
            let all = whole.iter().filter(|u| **u).count().max(1) as f64;
            let mean = x.par_iter().zip(was).zip(whole).with_min_len(4096).map(|((x, w), u)| if *u { *x - *w } else { DVec3::ZERO }).reduce(|| DVec3::ZERO, |a, b| a + b) / all;
            let far = x.par_iter().zip(was).zip(whole).with_min_len(4096).map(|((x, w), u)| if *u { (*x - *w - mean).length_squared() } else { 0.0 }).reduce(|| 0.0, f64::max).sqrt();
            // room for what may still happen before the next check
            if far + (far - self.travel).max(0.0) > f64::from(REACH) * 0.45 {
                self.look_around();
            } else {
                self.travel = far;
            }
        }
    }

    /// Welds, bolts and hinges.
    fn hold(&mut self) {
        let dt = self.dt;
        for (t, whole, load) in &mut self.ties {
            if !*whole {
                continue;
            }
            let s = &self.sheets[t.tri as usize];
            if !s.alive {
                *whole = false;
                continue;
            }
            let n = s.n.map(|i| i as usize);
            let o = self.x[n[0]];
            let p = [0, 1, 2].map(|k| (self.x[n[k]] - o).as_vec3());
            let (a, b, c, ..) = frame(p);
            let seat = p[0] * t.bary.x + p[1] * t.bary.y + p[2] * t.bary.z + a * t.offset.x + b * t.offset.y + c * t.offset.z;
            let q = (self.x[t.node as usize] - o).as_vec3();
            let gap = seat - q;
            let slow = self.v[n[0]] * t.bary.x + self.v[n[1]] * t.bary.y + self.v[n[2]] * t.bary.z - self.v[t.node as usize];
            // how easily the two ends give, the lever from a far seat included
            let m = n.map(|i| self.m[i]);
            let mut give = 1.0 / self.m[t.node as usize];
            for k in 0..3 {
                give += t.bary[k] * t.bary[k] / m[k];
            }
            let off2 = t.offset.length_squared();
            if off2 > 0.0 {
                let denom = m[0].min(m[1]).min(m[2]) * 1.2 * s.area;
                if denom > 1e-24 {
                    give += off2 / denom;
                }
            }
            let mr = 1.0 / (give * self.tie_crowd[t.node as usize].max(self.tie_crowd[n[0]]).max(self.tie_crowd[n[1]]).max(self.tie_crowd[n[2]]));
            let f = gap * (0.10 * mr / (dt * dt)) + slow * (0.12 * mr / dt);
            *load += (f.length() - *load) * (dt / 1.5e-4).min(1.0);
            if *load > t.strength {
                *whole = false;
                continue;
            }
            self.force[t.node as usize] += f;
            for k in 0..3 {
                self.force[n[k]] -= f * t.bary[k];
            }
            // the lever between node and seat must not make spin out of nothing
            let arm = seat - (p[0] * t.bary.x + p[1] * t.bary.y + p[2] * t.bary.z);
            if arm.length_squared() > 1e-10 {
                let couple = arm.cross(-f);
                twist(&mut self.force, n, p, couple);
            }
        }
    }

    /// Find what lies near what.
    fn look_around(&mut self) {
        self.looks += 1;
        self.travel = 0.0;
        self.seen.clone_from(&self.x);
        // crumbs whose every triangle is gone fly on, but push on nothing
        self.whole.fill(false);
        for s in self.sheets.iter().filter(|s| s.alive) {
            for i in s.n {
                self.whole[i as usize] = true;
            }
        }
        const CELL: f32 = 0.045;
        let key = |p: Vec3| (p / CELL).floor().as_ivec3();
        let mix = |k: bevy_math::IVec3| (k.x.wrapping_mul(73_856_093) ^ k.y.wrapping_mul(19_349_663) ^ k.z.wrapping_mul(83_492_791)) as u32;
        let n = self.x.len();
        let buckets = (n.max(1024) * 2).next_power_of_two();
        let bits = (buckets - 1) as u32;
        // counting-sort CSR grid: entries within each bucket stay in ascending node order
        let scratch = &mut self.scratch;
        scratch.node_hash.clear();
        scratch.node_hash.resize(n, u32::MAX);
        scratch.start.clear();
        scratch.start.resize(buckets + 1, 0);
        for i in 0..n {
            if self.whole[i] {
                let p = self.x[i].as_vec3();
                if p.is_finite() {
                    let h = mix(key(p)) & bits;
                    scratch.node_hash[i] = h;
                    scratch.start[h as usize + 1] += 1;
                }
            }
        }
        for h in 0..buckets {
            scratch.start[h + 1] += scratch.start[h];
        }
        let total = scratch.start[buckets] as usize;
        scratch.cursor.clear();
        scratch.cursor.extend_from_slice(&scratch.start[..buckets]);
        scratch.cells.resize(total, (0, Vec3::ZERO));
        for i in 0..n {
            let h = scratch.node_hash[i];
            if h != u32::MAX {
                let dst = scratch.cursor[h as usize] as usize;
                scratch.cursor[h as usize] += 1;
                scratch.cells[dst] = (i as u32, self.x[i].as_vec3());
            }
        }
        let cells = scratch.cells.as_slice();
        let start = scratch.start.as_slice();
        let (x, lump, stuff, rest) = (&self.x, &self.lump_of, &self.stuff, &self.rest);
        let (parts, near, wide) = (&self.node_part, &self.near, &self.node_wide);
        let chunks: Vec<Vec<(u32, Touch)>> = self
            .sheets
            .par_iter()
            .enumerate()
            .with_min_len(256)
            .fold(
                || (Vec::<(u32, Touch)>::new(), Vec::<u32>::new()),
                |mut acc, (k, s)| {
                    if !s.alive {
                        return acc;
                    }
                    let p = s.n.map(|i| x[i as usize].as_vec3());
                    if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                        return acc;
                    }
                    let reach = Vec3::splat(REACH);
                    let (lo, hi) = (p[0].min(p[1]).min(p[2]) - reach, p[0].max(p[1]).max(p[2]) + reach);
                    let (a, b) = (key(lo), key(hi));
                    if b.saturating_sub(a).max_element() >= 12 {
                        return acc;
                    }
                    let (e0, e1) = (p[1] - p[0], p[2] - p[0]);
                    let nrm = e0.cross(e1).normalize_or_zero();
                    let (out, seen_overflow) = &mut acc;
                    let mut seen_stack = [0u32; 32];
                    let mut seen_len = 0usize;
                    if !seen_overflow.is_empty() {
                        seen_overflow.clear();
                    }
                    for cx in a.x..=b.x {
                        for cy in a.y..=b.y {
                            for cz in a.z..=b.z {
                                let h = mix(bevy_math::IVec3::new(cx, cy, cz)) & bits;
                                if seen_stack[..seen_len].contains(&h) {
                                    continue;
                                }
                                if seen_len < seen_stack.len() {
                                    seen_stack[seen_len] = h;
                                    seen_len += 1;
                                } else {
                                    if seen_overflow.contains(&h) {
                                        continue;
                                    }
                                    seen_overflow.push(h);
                                }
                                let lo_idx = start[h as usize] as usize;
                                let hi_idx = start[h as usize + 1] as usize;
                                for &(i, q) in &cells[lo_idx..hi_idx] {
                                    if q.cmplt(lo).any() || q.cmpgt(hi).any() || (q - p[0]).dot(nrm).abs() > REACH || s.n.contains(&i) {
                                        continue;
                                    }
                                    // a solid does not touch itself
                                    let l = lump[i as usize];
                                    if l != u32::MAX && l == lump[s.n[0] as usize] {
                                        continue;
                                    }
                                    // next to each other in the same sheet: the folds between keep them apart
                                    if parts[i as usize] == s.part {
                                        let r = s.n.map(|k| rest[k as usize]);
                                        let long = r[0].distance_squared(r[1]).max(r[1].distance_squared(r[2])).max(r[2].distance_squared(r[0]));
                                        if ((r[0] + r[1] + r[2]) / 3.0).distance_squared(rest[i as usize]) < 1.7 * long {
                                            continue;
                                        }
                                    }
                                    let d = (q - p[0]).dot(nrm);
                                    let w = crate::coarse::nearest(q, p);
                                    if (p[0] * w.x + p[1] * w.y + p[2] * w.z).distance_squared(q) > REACH * REACH {
                                        continue;
                                    }
                                    let old = near[i as usize]
                                        .binary_search_by_key(&(k as u32), |t| t.tri)
                                        .ok()
                                        .map(|idx| near[i as usize][idx]);
                                    let t = old.unwrap_or_else(|| {
                                        let full = 0.5 * (wide[i as usize].max(0.0008) + stuff[s.part as usize].thickness.max(0.0008)) + 0.0006;
                                        Touch { tri: k as u32, side: if d < 0.0 { -1.0 } else { 1.0 }, gap: -1.0, full }
                                    });
                                    out.push((i, t));
                                }
                            }
                        }
                    }
                    acc
                },
            )
            .map(|(out, _)| {
                let mut v = Vec::with_capacity(usize::from(!out.is_empty()));
                if !out.is_empty() {
                    v.push(out);
                }
                v
            })
            .reduce(Vec::new, |mut a, mut b| {
                a.append(&mut b);
                a
            });
        for l in &mut self.near {
            l.clear();
        }
        for chunk in chunks {
            for (i, t) in chunk {
                self.near[i as usize].push(t);
            }
        }
    }

    /// Sheets pushing on sheets.
    fn touch(&mut self) {
        let dt = self.dt;
        let (x, v, m, sheets, near, hits) = (&self.x, &self.v, &self.m, &self.sheets, &mut self.near, &mut self.scratch.hits);
        let fresh = self.tick == 0;
        hits.clear();
        hits.par_extend(
            near.par_iter_mut()
                .enumerate()
                .with_min_len(2048)
                .flat_map_iter(|(i, l)| {
                    l.iter_mut().filter_map(move |t| {
                        let s = &sheets[t.tri as usize];
                        if !s.alive {
                            return None;
                        }
                        let n = s.n.map(|k| k as usize);
                        let o = x[n[0]];
                        let (e0, e1, q) = ((x[n[1]] - o).as_vec3(), (x[n[2]] - o).as_vec3(), (x[i] - o).as_vec3());
                        let c = e0.cross(e1);
                        let nn = c.length_squared();
                        if !nn.is_finite() || nn <= 1e-18 {
                            t.gap = -1.0;
                            return None;
                        }
                        let nl = nn.sqrt();
                        if !nl.is_finite() || nl <= 1e-12 {
                            t.gap = -1.0;
                            return None;
                        }
                        let mut high = t.side * q.dot(c) / nl;
                        if high > t.full {
                            return None;
                        }
                        let b2 = e0.cross(q).dot(c) / nn;
                        let b1 = q.cross(e1).dot(c) / nn;
                        let b0 = 1.0 - b1 - b2;
                        if b0 < -0.02 || b1 < -0.02 || b2 < -0.02 {
                            t.gap = -1.0;
                            return None;
                        }
                        // parts drawn closer than they are thick start at peace, and so does a node that
                        // comes round an edge: no push out of nothing
                        if t.gap < 0.0 {
                            if high < 0.0 {
                                t.side = -t.side;
                                high = -high;
                            }
                            t.gap = high.min(t.full);
                        }
                        // what was built touching stays as built; the rest is eased apart to its thickness
                        if !fresh {
                            t.gap = (t.gap + 0.4 * dt).min(t.full);
                        } else if t.full > t.gap {
                            t.full = t.gap;
                        }
                        let deep = t.gap - high;
                        if deep <= 0.0 || deep > REACH {
                            return None;
                        }
                        Some(Hit { node: i as u32, on: s.n, bary: Vec3::new(b0, b1, b2), normal: c * (t.side / nl), deep })
                    })
                }),
        );
        // a node pressed from many sides shares one budget of stiffness, or the step is too long for it
        self.crowd.fill(0.0);
        for h in &self.scratch.hits {
            self.crowd[h.node as usize] += 1.0;
            for k in 0..3 {
                self.crowd[h.on[k] as usize] += h.bary[k].max(0.0);
            }
        }
        for &h in &self.scratch.hits {
            let (i, n, b) = (h.node as usize, h.on.map(|k| k as usize), h.bary);
            let crowd = (self.crowd[i]).max(self.crowd[n[0]]).max(self.crowd[n[1]]).max(self.crowd[n[2]]).max(1.0);
            let slow = v[i] - (v[n[0]] * b.x + v[n[1]] * b.y + v[n[2]] * b.z);
            let mt = 1.0 / (b.x * b.x / m[n[0]] + b.y * b.y / m[n[1]] + b.z * b.z / m[n[2]] + 1.0 / m[i]) / crowd;
            let into = slow.dot(h.normal);
            let k = (0.12 * mt / (dt * dt)).min(6.0e6);
            let f = (k * h.deep.min(0.003) - (0.6 * (k * mt).sqrt()).min(0.35 * mt / dt) * into).max(0.0);
            let slip = slow - h.normal * into;
            let sl = slip.length();
            let rub = (0.2 * f).min(0.3 * mt / dt * sl);
            let push = h.normal * f - if sl > 1e-6 { slip / sl * rub } else { Vec3::ZERO };
            self.force[i] += push;
            for k in 0..3 {
                self.force[n[k]] -= push * b[k];
            }
            self.rubbed += f64::from(rub * sl * dt);
        }
    }

    /// Everything pushing on walls and the road.
    fn lean(&mut self) {
        let dt = self.dt;
        let ease = (dt / 5e-4).min(1.0);
        for k in 0..self.walls.len() {
            let w = self.walls[k];
            let at = w.at.as_dvec3();
            let nrm = w.normal;
            let across = nrm.cross(Vec3::Y).normalize_or_zero();
            // nodes of a lump that press together share the lump's mass between them
            self.scratch.wall_many.clear();
            self.scratch.wall_many.resize(self.lumps.len(), 0.0);
            for (l, c) in self.lumps.iter().zip(&mut self.scratch.wall_many) {
                for &i in &l.nodes {
                    let deep = -(self.x[i as usize] - at).as_vec3().dot(nrm);
                    *c += f32::from(u8::from(deep > 0.0 && deep < 0.25));
                }
            }
            let (x, v, m, used, solids, lump, many) = (&self.x, &self.v, &self.m, &self.used, &self.lumps, &self.lump_of, self.scratch.wall_many.as_slice());
            let total: (f64, f64) = self
                .force
                .par_iter_mut()
                .enumerate()
                .with_min_len(4096)
                .map(|(i, f)| {
                    if !used[i] {
                        return (0.0, 0.0);
                    }
                    let r = (x[i] - at).as_vec3();
                    let deep = -r.dot(nrm);
                    if deep <= 0.0 || deep > 0.25 {
                        return (0.0, 0.0);
                    }
                    if let Some((a, b)) = w.half
                        && (r.dot(across).abs() > a || r.y.abs() > b) {
                            return (0.0, 0.0);
                        }
                    let slow = v[i] - w.velocity;
                    let into = slow.dot(nrm);
                    // a lump's node speaks for its share of the lump
                    let mass = if lump[i] == u32::MAX { m[i] } else { solids[lump[i] as usize].mass as f32 * 0.3 / many[lump[i] as usize].max(8.0) };
                    let p = (0.06 * mass / (dt * dt) * deep.min(0.004) - 0.2 * mass / dt * into).max(0.0);
                    let slip = slow - nrm * into;
                    let sl = slip.length();
                    let rub = (w.friction * p).min(0.3 * mass / dt * sl);
                    *f += nrm * p - if sl > 1e-6 { slip / sl * rub } else { Vec3::ZERO };
                    (f64::from(p), f64::from(rub * sl * dt))
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            self.wall_force[k] += (total.0 as f32 - self.wall_force[k]) * ease;
            self.rubbed += total.1;
        }
    }
}

/// Turn a couple into forces on the three corners of a triangle.
fn twist(force: &mut [Vec3], n: [usize; 3], p: [Vec3; 3], couple: Vec3) {
    let mid = (p[0] + p[1] + p[2]) / 3.0;
    let r = p.map(|p| p - mid);
    let mut i = bevy_math::Mat3::ZERO;
    for r in r {
        i += bevy_math::Mat3::from_diagonal(Vec3::splat(r.length_squared())) - bevy_math::Mat3::from_cols(r * r.x, r * r.y, r * r.z);
    }
    if i.determinant().abs() < 1e-24 {
        return;
    }
    let w = i.inverse() * couple;
    for k in 0..3 {
        force[n[k]] += w.cross(r[k]);
    }
}

/// Stretch and shear of one triangle; returns the work done on it.
fn stretch(s: &mut Sheet, f: &mut [Vec3; 3], x: &[DVec3], v: &[Vec3], m: &[f32], k: &Matter, dt: f32) -> f64 {
    let n = s.n.map(|i| i as usize);
    let o = x[n[0]];
    let p = [Vec3::ZERO, (x[n[1]] - o).as_vec3(), (x[n[2]] - o).as_vec3()];
    let (a, b, _, l, cx, cy) = frame(p);
    if !(l > 1e-6 && cy > 1e-6) {
        s.alive = false;
        return 0.0;
    }
    let area = 0.5 * l * cy;
    let (d1, d2) = (v[n[1]] - v[n[0]], v[n[2]] - v[n[0]]);
    // velocity gradient in the triangle's frame; its first edge does not turn there
    let (u1, w1) = (d1.dot(a), d1.dot(b));
    let (u2, w2) = (d2.dot(a), d2.dot(b));
    let xx = u1 / l;
    let yx = w1 / l;
    let xy = (u2 - xx * cx) / cy;
    let yy = (w2 - yx * cx) / cy;
    // the frame turns with yx: what is left of the shear is xy + yx
    let de = [xx * dt, yy * dt, (xy + yx) * dt];
    // a crumpled triangle rings faster than the step can follow: let it be softer instead
    let long = l.max(p[2].length()).max(p[2].distance(p[1]));
    let high = 2.0 * area / long;
    let light = m[n[0]].min(m[n[1]]).min(m[n[2]]);
    let full = k.young / (1.0 - k.poisson * k.poisson);
    let soft = (light * high * high / (3.0 * full * s.t * area * dt * dt)).min(1.0);
    let young = k.young * soft;
    let e = full * soft;
    let g = 0.5 * young / (1.0 + k.poisson);
    let old = s.s;
    // the material turns by half the shear relative to the first edge
    let spin = 0.5 * (xy + yx) * dt;
    let (s0, s1, s2) = (old[0] + 2.0 * old[2] * spin, old[1] - 2.0 * old[2] * spin, old[2] + (old[1] - old[0]) * spin);
    let mut t = [s0 + e * (de[0] + k.poisson * de[1]), s1 + e * (de[1] + k.poisson * de[0]), s2 + g * de[2]];
    let mises = (t[0] * t[0] - t[0] * t[1] + t[1] * t[1] + 3.0 * t[2] * t[2]).sqrt();
    match k.kind {
        MatterKind::Glass => {
            let mean = 0.5 * (t[0] + t[1]);
            let top = mean + (0.25 * (t[0] - t[1]).powi(2) + t[2] * t[2]).sqrt();
            if top > k.yield_curve.first().map_or(6e7, |y| y[1]) {
                s.alive = false;
                return 0.0;
            }
        }
        MatterKind::Rubber | MatterKind::Elastic => {}
        _ => {
            if s.holds == 0.0 {
                s.holds = k.flow(s.ep);
            }
            let mut y = s.holds;
            if k.rate_c > 0.0 && mises > y {
                let rate = ((de[0] * de[0] + de[1] * de[1] + de[0] * de[1] + 0.25 * de[2] * de[2]) * 4.0 / 3.0).sqrt() / dt;
                y *= 1.0 + (rate.min(500.0) / k.rate_c).powf(1.0 / k.rate_p);
            }
            s.load = (mises / y).min(1.0);
            if mises > y {
                let hard = (k.flow(s.ep + 0.01) - k.flow(s.ep)).max(0.0) * 100.0;
                let more = (mises - y) / (3.0 * g + hard);
                s.ep += more;
                s.holds = 0.0;
                let r = (y + hard * more) / mises;
                t = t.map(|t| t * r);
                // plastic flow keeps volume: what the sheet gains in area it loses in thickness
                let springy = (t[0] + t[1] - old[0] - old[1]) * (1.0 - k.poisson) / young;
                s.t *= 1.0 - (de[0] + de[1] - springy).clamp(-0.02, 0.02);
                if s.ep > k.fail_strain {
                    s.alive = false;
                    return 0.0;
                }
            }
        }
    }
    let work = 0.5 * ((old[0] + t[0]) * de[0] + (old[1] + t[1]) * de[1] + (old[2] + t[2]) * de[2]) * area * s.t;
    s.s = t;
    // forces from stress, with a little damping of ringing
    let damp = 0.02 * (young * k.density).sqrt() * high;
    let q = [t[0] + damp * xx, t[1] + damp * yy, t[2] + damp * 0.5 * (xy + yx)];
    let h = s.t * 0.5;
    // edge normals of the triangle (0,0) (l,0) (cx,cy)
    let f1 = a * (q[0] * cy - q[2] * cx) + b * (q[2] * cy - q[1] * cx);
    let f2 = a * (q[2] * l) + b * (q[1] * l);
    f[1] = f1 * -h;
    f[2] = f2 * -h;
    f[0] = -(f[1] + f[2]);
    f64::from(work)
}

/// Angle of a fold and the directions its four points push in.
fn bend(p: [Vec3; 4]) -> Option<(f32, [Vec3; 4])> {
    let e = p[3] - p[2];
    let n1 = (p[0] - p[2]).cross(p[0] - p[3]);
    let n2 = (p[1] - p[3]).cross(p[1] - p[2]);
    let (l, a, b) = (e.length(), n1.length_squared(), n2.length_squared());
    if l < 1e-7 || a < 1e-16 || b < 1e-16 {
        return None;
    }
    let (g1, g2) = (n1 / a, n2 / b);
    let u = [g1 * l, g2 * l, (g1 * (p[0] - p[3]).dot(e) + g2 * (p[1] - p[3]).dot(e)) / l, -(g1 * (p[0] - p[2]).dot(e) + g2 * (p[1] - p[2]).dot(e)) / l];
    let s = n2.cross(n1).dot(e) / l;
    Some((turn(s, n1.dot(n2)), u))
}

/// `atan2` to about a hundred-thousandth of a radian, several times quicker.
fn turn(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (a, b) = (y.abs(), x.abs());
    let (lo, hi) = (a.min(b), a.max(b));
    if hi == 0.0 {
        return 0.0;
    }
    let r = lo / hi;
    let q = r * r;
    let t = r * (0.999_977_26 + q * (-0.332_623_47 + q * (0.193_543_46 + q * (-0.116_432_87 + q * (0.052_653_32 - q * 0.011_721_2)))));
    let t = if a > b { FRAC_PI_2 - t } else { t };
    let t = if x < 0.0 { PI - t } else { t };
    if y < 0.0 { -t } else { t }
}

/// Moment of one fold; returns the work done on it.
#[allow(clippy::too_many_arguments)]
fn hinge(b: &mut Fold, f: &mut [Vec3; 4], x: &[DVec3], v: &[Vec3], m: &[f32], k: &Stuff, left: f32, dt: f32) -> f64 {
    let n = b.n.map(|i| i as usize);
    let o = x[n[2]];
    let Some((angle, u)) = bend([(x[n[0]] - o).as_vec3(), (x[n[1]] - o).as_vec3(), Vec3::ZERO, (x[n[3]] - o).as_vec3()]) else { return 0.0 };
    let rate = (0..4).map(|i| u[i].dot(v[n[i]])).sum::<f32>();
    let need = (0..4).map(|i| u[i].length_squared() / m[n[i]]).fold(0.0, f32::max) * 20.0 * dt * dt;
    let stiff = b.stiff.min(1.0 / need);
    let wrap = |a: f32| {
        use std::f32::consts::{PI, TAU};
        if a > PI { a - TAU } else if a < -PI { a + TAU } else { a }
    };
    let mut off = wrap(angle - b.rest);
    let mut lost = 0.0;
    let t = k.thickness;
    if !matches!(k.matter.kind, MatterKind::Glass | MatterKind::Rubber | MatterKind::Elastic) {
        // thin sheet bends wide and flat: plane strain adds 2/sqrt(3)
        if b.holds == 0.0 {
            b.holds = 1.155 * k.matter.flow(b.ep) * t * t * 0.25 * b.len;
        }
        let mut limit = b.holds * left;
        if k.matter.rate_c > 0.0 && off.abs() * stiff > limit {
            let quick = 0.5 * t * rate.abs() / b.wide;
            limit *= 1.0 + (quick.min(500.0) / k.matter.rate_c).powf(1.0 / k.matter.rate_p);
        }
        let most = limit / stiff;
        if off.abs() > most {
            let slip = off - most * off.signum();
            b.rest = wrap(b.rest + slip);
            b.ep += slip.abs() * t * 0.25 / b.wide;
            b.holds = 0.0;
            off -= slip;
            lost = f64::from(limit * slip.abs());
        }
    }
    let moment = -stiff * off - rate * stiff * dt * 0.8;
    for i in 0..4 {
        f[i] = u[i] * moment;
    }
    lost
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_turn_agrees_with_atan2() {
        for k in 0..2000 {
            let a = (k as f32 - 1000.0) * 0.00314;
            assert!((turn(a.sin() * 3.0, a.cos() * 3.0) - a).abs() < 2e-5, "{a}");
        }
    }

    use crate::shape::Mesh;
    use bevy_math::Vec2;

    fn steel(flow: f32) -> Matter {
        Matter { kind: MatterKind::Metal, density: 7850.0, young: 2.1e11, poisson: 0.3, yield_curve: vec![[0.0, flow]], fail_strain: f32::INFINITY, ..Matter::default() }
    }

    fn setup(m: Mesh, k: Matter, t: f32, v: impl Fn(Vec3) -> Vec3) -> Setup {
        Setup { velocity: m.points.iter().map(|p| v(*p)).collect(), part: vec![0; m.tris.len()], points: m.points, tris: m.tris, stuff: vec![Stuff { matter: k, thickness: t, ..Stuff::default() }], dt: 1.5e-6, ..Setup::default() }
    }

    #[test]
    fn a_strip_pulls_with_its_yield_stress() {
        // both ends drawn apart steadily: the force through the middle is yield times section
        let m = Mesh::grid(20, 4, |a, b| Vec3::new(a * 0.4, 0.0, b * 0.08));
        let pull = |p: Vec3| Vec3::X * (p.x - 0.2) * 5.0;
        let mut c = Crash::new(setup(m, steel(2.0e8), 0.001, pull));
        let steady = c.v.clone();
        for _ in 0..2000 {
            c.step();
            for (v, s) in c.v.iter_mut().zip(&steady) {
                // free to narrow, driven along its length
                v.x = s.x;
            }
        }
        let s: Vec<_> = c.sheets.iter().filter(|s| s.area > 0.0).collect();
        let ep = s.iter().map(|s| s.ep).sum::<f32>() / s.len() as f32;
        assert!((0.010..0.016).contains(&ep), "{ep}");
        let thin = s.iter().map(|s| s.t).sum::<f32>() / s.len() as f32;
        assert!(thin < 0.0010 && thin > 0.00096, "{thin}");
    }

    #[test]
    fn spinning_free_neither_gains_nor_loses() {
        let m = Mesh::block(Vec3::new(0.1, 0.05, 0.2), 0.01).weld(0.004);
        let mut c = Crash::new(setup(m, steel(3.0e8), 0.001, |p| Vec3::new(3.0, 1.0, 0.0) + Vec3::new(4.0, 9.0, 2.0).cross(p)));
        let (e, p) = (c.energy().moving, c.drift());
        c.run(0.02);
        assert!((c.energy().moving / e - 1.0).abs() < 0.02, "{} {e}", c.energy().moving);
        assert!((c.drift() - p).length() < 1e-3);
    }

    #[test]
    fn a_fold_pushes_along_the_slope_of_its_angle() {
        let p = [Vec3::new(0.02, 0.013, 0.002), Vec3::new(-0.017, 0.008, 0.006), Vec3::new(0.001, 0.0, 0.0), Vec3::new(0.0, 0.03, 0.001)];
        let (_, u) = bend(p).expect("a proper fold");
        for i in 0..4 {
            for d in [Vec3::X, Vec3::Y, Vec3::Z] {
                let (mut a, mut b) = (p, p);
                a[i] += d * 1e-4;
                b[i] -= d * 1e-4;
                let slope = (bend(a).expect("fold").0 - bend(b).expect("fold").0) / 2e-4;
                assert!((slope - u[i].dot(d)).abs() < 0.5, "{i} {d}: {slope} {}", u[i].dot(d));
            }
        }
    }

    /// Square steel tube, 80 mm wide, struck end on by a heavy plate. The mean force of such a
    /// tube folding up is known: 52.2 M0 (b/t)^(1/3), with M0 = flow stress t^2 / 4
    /// (Wierzbicki and Abramowicz 1983), before any credit for speed.
    fn tube(cell: f32) -> (f64, f64, f64) {
        let (b, t, h, flow) = (0.080f32, 0.0016f32, 0.32f32, 3.0e8f32);
        let n = (b / cell).round() as usize * 4;
        let m = Mesh::grid((h / cell).round() as usize, n, |u, v| {
            let q = v * 4.0;
            let (k, f) = (q.floor() as i32 % 4, q.fract() * b - b * 0.5);
            let c = b * 0.5;
            let p = [Vec2::new(f, -c), Vec2::new(c, f), Vec2::new(-f, c), Vec2::new(-c, -f)][k as usize];
            // a slight dent starts the first fold, as a real trigger bead does
            let dent = 0.0015 * (-((u - 0.85) / 0.05).powi(2)).exp() * if k % 2 == 0 { 1.0 } else { -1.0 } * (1.0 - (f / c).powi(2));
            Vec3::new(p.x * (1.0 + dent / c), u * h, p.y * (1.0 + dent / c))
        });
        let mut s = setup(m, steel(flow), t, |_| Vec3::ZERO);
        s.dt = 1.2e-6;
        s.walls = vec![
            Wall { at: Vec3::ZERO, normal: Vec3::Y, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction: 0.5 },
            Wall { at: Vec3::Y * (h + 0.0002), normal: Vec3::NEG_Y, half: None, velocity: Vec3::NEG_Y * 12.0, mass: 120.0, friction: 0.5 },
        ];
        let mut c = Crash::new(s);
        let e0 = c.energy().moving;
        while c.walls[1].velocity.y < -0.5 && c.time < 0.04 {
            c.run(0.0005);
        }
        let e = c.energy();
        let gone = f64::from(h - c.walls[1].at.y);
        let balance = (e.moving + e.crushed + e.rubbed) / e0;
        ((e0 - e.moving) / gone, gone, balance)
    }

    #[test]
    fn a_square_tube_folds_with_the_known_force() {
        let m0 = 3.0e8 * 0.0016f64.powi(2) / 4.0;
        let theory = 52.2 * m0 * 50.0f64.powf(1.0 / 3.0);
        let (mean, gone, balance) = tube(0.016);
        eprintln!("mean {:.1} kN, theory {:.1} kN, crushed {:.0} mm, energy {balance:.3}", mean / 1e3, theory / 1e3, gone * 1e3);
        assert!((0.75..1.35).contains(&(mean / theory)));
        assert!((0.96..1.04).contains(&balance));
    }

    #[test]
    fn degenerate_triangles_and_ties_never_produce_nan() {
        // Direct frame() guards on collapsed edge, collinear points, tiny area, and non-finite coords.
        let bad_tris = [
            [Vec3::ZERO, Vec3::ZERO, Vec3::X],
            [Vec3::ZERO, Vec3::X * 1e-13, Vec3::Y * 0.1],
            [Vec3::ZERO, Vec3::X * 0.1, Vec3::X * 0.2],
            [Vec3::ZERO, Vec3::X * 0.1, Vec3::new(0.05, 1e-13, 0.0)],
            [Vec3::ZERO, Vec3::NAN, Vec3::Y],
        ];
        for tri in bad_tris {
            let (a, b, n, l, cx, cy) = frame(tri);
            assert!(a.is_finite() && b.is_finite() && n.is_finite());
            assert!(l.is_finite() && cx.is_finite() && cy.is_finite());
            assert_eq!((l, cy), (0.0, 0.0));
            let tie = Tie::between(0, 0, Vec3::new(0.01, 0.02, 0.03), tri, Vec3::splat(1.0 / 3.0), 1e4);
            assert!(tie.offset.is_finite());
        }

        // Degenerate-only mesh setup (part_area == 0.0) must not yield NaN mass or panic.
        let deg_setup = Setup {
            points: vec![Vec3::ZERO, Vec3::ZERO, Vec3::ZERO],
            tris: vec![[0, 1, 2]],
            part: vec![0],
            stuff: vec![Stuff { matter: steel(3.0e8), thickness: 0.001, ..Stuff::default() }],
            velocity: vec![Vec3::ZERO; 3],
            dt: 1.5e-6,
            ..Setup::default()
        };
        let mut deg_crash = Crash::new(deg_setup);
        deg_crash.step();
        assert!(deg_crash.x.iter().all(|p| p.is_finite()));
        assert!(deg_crash.v.iter().all(|v| v.is_finite()));

        // A solid lump triangle collapsed to collinearity at runtime while another sheet's node
        // touches it AND a tie is attached to it must never produce NaN or panic in step().
        let s = Setup {
            points: vec![
                // part 0: solid triangle (tri 0)
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.05, 0.0, 0.0),
                Vec3::new(0.0, 0.05, 0.0),
                // part 1: sheet triangle sitting within REACH above tri 0
                Vec3::new(0.01, 0.01, 0.002),
                Vec3::new(0.06, 0.01, 0.002),
                Vec3::new(0.01, 0.06, 0.002),
            ],
            tris: vec![[0, 1, 2], [3, 4, 5]],
            part: vec![0, 1],
            stuff: vec![
                Stuff { matter: steel(3.0e8), thickness: 0.002, solid: Some(10.0), extra: 0.0 },
                Stuff { matter: steel(3.0e8), thickness: 0.001, solid: None, extra: 0.0 },
            ],
            ties: vec![Tie::between(
                3,
                0,
                Vec3::new(0.01, 0.01, 0.002),
                [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.05, 0.0, 0.0), Vec3::new(0.0, 0.05, 0.0)],
                Vec3::new(0.6, 0.2, 0.2),
                1.0e5,
            )],
            velocity: vec![Vec3::ZERO; 6],
            dt: 1.5e-6,
            ..Setup::default()
        };
        let mut c = Crash::new(s);
        assert!(!c.near[3].is_empty(), "node 3 should track tri 0 as a contact neighbour");
        // Collapse tri 0 to a collinear line (nn == 0, twice == 0) while keeping it alive.
        c.x[2] = c.x[1];
        c.step();
        assert!(c.x.iter().all(|p| p.is_finite()));
        assert!(c.v.iter().all(|v| v.is_finite()));
        assert!(c.force.iter().all(|f| f.is_finite()));
        // Collapse tri 0 to a single point (l == 0, nn == 0) and step again.
        c.x[1] = c.x[0];
        c.x[2] = c.x[0];
        c.step();
        assert!(c.x.iter().all(|p| p.is_finite()));
        assert!(c.v.iter().all(|v| v.is_finite()));
        assert!(c.force.iter().all(|f| f.is_finite()));
    }

    #[test]
    fn run_guards_non_finite_and_non_positive_seconds_or_dt() {
        let m = Mesh::grid(2, 2, |a, b| Vec3::new(a * 0.04, 0.0, b * 0.04));
        let mut c = Crash::new(setup(m, steel(3.0e8), 0.001, |_| Vec3::X));
        let t0 = c.time;
        let x0 = c.x.clone();
        for bad in [0.0, -1.0, -1e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            c.run(bad);
            assert_eq!(c.time, t0);
            assert_eq!(c.x, x0);
        }
        let saved_dt = c.dt;
        for bad_dt in [0.0, -1e-6, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            c.dt = bad_dt;
            c.run(0.01);
            c.step();
            assert_eq!(c.time, t0);
            assert_eq!(c.x, x0);
        }
        c.dt = saved_dt;
        c.run(f64::from(saved_dt) * 3.0);
        assert!(c.time > t0);
    }

    /// Reference implementation of the original `look_around` algorithm (sorted cells,
    /// per-triangle `Vec` dedup, linear `near[i].iter().find`) for bit-exact parity testing.
    fn look_around_reference(c: &Crash, prev_near: &[Vec<Touch>]) -> Vec<Vec<Touch>> {
        let mut whole = vec![false; c.x.len()];
        for s in c.sheets.iter().filter(|s| s.alive) {
            for i in s.n {
                whole[i as usize] = true;
            }
        }
        const CELL: f32 = 0.045;
        let key = |p: Vec3| (p / CELL).floor().as_ivec3();
        let mix = |k: bevy_math::IVec3| (k.x.wrapping_mul(73_856_093) ^ k.y.wrapping_mul(19_349_663) ^ k.z.wrapping_mul(83_492_791)) as u32;
        let n = c.x.len();
        let bits = (n.max(1024) * 2).next_power_of_two() as u32 - 1;
        let mut cells: Vec<(u32, u32, Vec3)> = (0..n as u32)
            .filter(|&i| whole[i as usize])
            .map(|i| {
                let p = c.x[i as usize].as_vec3();
                (mix(key(p)) & bits, i, p)
            })
            .collect();
        cells.sort_unstable_by_key(|c| (c.0, c.1));
        let mut start = vec![u32::MAX; bits as usize + 2];
        for (k, (cell, ..)) in cells.iter().enumerate().rev() {
            start[*cell as usize] = k as u32;
        }
        let mut out_near = vec![Vec::new(); n];
        for (k, s) in c.sheets.iter().enumerate() {
            if !s.alive {
                continue;
            }
            let p = s.n.map(|i| c.x[i as usize].as_vec3());
            let reach = Vec3::splat(REACH);
            let (lo, hi) = (p[0].min(p[1]).min(p[2]) - reach, p[0].max(p[1]).max(p[2]) + reach);
            let (a, b) = (key(lo), key(hi));
            if (b - a).max_element() >= 12 {
                continue;
            }
            let (e0, e1) = (p[1] - p[0], p[2] - p[0]);
            let nrm = e0.cross(e1).normalize_or_zero();
            let mut seen: Vec<u32> = vec![];
            for cx in a.x..=b.x {
                for cy in a.y..=b.y {
                    for cz in a.z..=b.z {
                        let h = mix(bevy_math::IVec3::new(cx, cy, cz)) & bits;
                        if seen.contains(&h) {
                            continue;
                        }
                        seen.push(h);
                        let mut j = start[h as usize] as usize;
                        while j < cells.len() && cells[j].0 == h {
                            let (_, i, q) = cells[j];
                            j += 1;
                            if q.cmplt(lo).any() || q.cmpgt(hi).any() || (q - p[0]).dot(nrm).abs() > REACH || s.n.contains(&i) {
                                continue;
                            }
                            let l = c.lump_of[i as usize];
                            if l != u32::MAX && l == c.lump_of[s.n[0] as usize] {
                                continue;
                            }
                            if c.node_part[i as usize] == s.part {
                                let r = s.n.map(|k| c.rest[k as usize]);
                                let long = r[0].distance_squared(r[1]).max(r[1].distance_squared(r[2])).max(r[2].distance_squared(r[0]));
                                if ((r[0] + r[1] + r[2]) / 3.0).distance_squared(c.rest[i as usize]) < 1.7 * long {
                                    continue;
                                }
                            }
                            let d = (q - p[0]).dot(nrm);
                            let w = crate::coarse::nearest(q, p);
                            if (p[0] * w.x + p[1] * w.y + p[2] * w.z).distance_squared(q) > REACH * REACH {
                                continue;
                            }
                            let old = prev_near[i as usize].iter().find(|t| t.tri == k as u32);
                            let t = old.copied().unwrap_or_else(|| {
                                let full = 0.5 * (c.node_wide[i as usize].max(0.0008) + c.stuff[s.part as usize].thickness.max(0.0008)) + 0.0006;
                                Touch { tri: k as u32, side: if d < 0.0 { -1.0 } else { 1.0 }, gap: -1.0, full }
                            });
                            out_near[i as usize].push(t);
                        }
                    }
                }
            }
        }
        out_near
    }

    fn assert_near_bit_exact(got: &[Vec<Touch>], want: &[Vec<Touch>]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.len(), w.len(), "node {i} neighbour count mismatch");
            assert!(g.windows(2).all(|p| p[0].tri < p[1].tri), "node {i} near not strictly sorted");
            for (a, b) in g.iter().zip(w) {
                assert_eq!(
                    (a.tri, a.side.to_bits(), a.gap.to_bits(), a.full.to_bits()),
                    (b.tri, b.side.to_bits(), b.gap.to_bits(), b.full.to_bits()),
                    "node {i} touch mismatch"
                );
            }
        }
    }

    #[test]
    fn look_around_csr_matches_reference_bit_exact_and_reuses_scratch() {
        // Combine: (0) fine sheet plate, (1) colliding sheet plate within REACH,
        // (2) large triangle spanning >32 cells (6x6x1 = 36+ cells to exercise stack+overflow dedup),
        // (3) solid lump pressing a wall to exercise wall_many scratch reuse.
        let p0 = Mesh::grid(10, 10, |a, b| Vec3::new(a * 0.20, 0.0, b * 0.20));
        let p1 = Mesh::grid(10, 10, |a, b| Vec3::new(a * 0.20, 0.004, b * 0.20));
        let lump_mesh = Mesh::block(Vec3::new(0.06, 0.06, 0.06), 0.03);
        let mut points = Vec::new();
        let mut tris = Vec::new();
        let mut part = Vec::new();
        let mut add = |m: &Mesh, id: u32, shift: Vec3| {
            let base = points.len() as u32;
            points.extend(m.points.iter().map(|&p| p + shift));
            tris.extend(m.tris.iter().map(|t| t.map(|i| i + base)));
            part.extend(std::iter::repeat_n(id, m.tris.len()));
        };
        add(&p0, 0, Vec3::ZERO);
        add(&p1, 1, Vec3::ZERO);
        add(&lump_mesh, 3, Vec3::new(0.10, 0.025, 0.10));
        // Large triangle spanning ~0.28 m x 0.28 m (~7x7 = 49 > 32 grid cells) near p0/p1.
        let big_base = points.len() as u32;
        points.extend([
            Vec3::new(-0.02, 0.008, -0.02),
            Vec3::new(0.26, 0.008, -0.02),
            Vec3::new(-0.02, 0.008, 0.26),
        ]);
        tris.push([big_base, big_base + 1, big_base + 2]);
        part.push(2);

        let mut velocity = vec![Vec3::ZERO; points.len()];
        for (i, v) in velocity.iter_mut().enumerate() {
            if i >= p0.points.len() && i < p0.points.len() + p1.points.len() {
                *v = Vec3::NEG_Y * 6.0;
            }
        }
        let s = Setup {
            points,
            tris,
            part,
            stuff: vec![
                Stuff { matter: steel(3.0e8), thickness: 0.001, ..Stuff::default() },
                Stuff { matter: steel(3.0e8), thickness: 0.001, ..Stuff::default() },
                Stuff { matter: steel(3.0e8), thickness: 0.0015, ..Stuff::default() },
                Stuff { matter: steel(3.0e8), thickness: 0.002, solid: Some(5.0), extra: 0.0 },
            ],
            velocity,
            walls: vec![Wall { at: Vec3::NEG_Y * 0.002, normal: Vec3::Y, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction: 0.4 }],
            dt: 1.5e-6,
            ..Setup::default()
        };
        let mut c = Crash::new(s);
        let initial_total_near: usize = c.near.iter().map(Vec::len).sum();
        assert!(initial_total_near > 100, "expected substantial contact pairs, got {initial_total_near}");
        let expected0 = look_around_reference(&c, &vec![Vec::new(); c.x.len()]);
        assert_near_bit_exact(&c.near, &expected0);

        // Run steps so touch() populates hits and mutates Touch::gap/side/full, and lean() fills wall_many.
        for _ in 0..40 {
            c.step();
        }
        let prev_near = c.near.clone();
        let cells_cap = c.scratch.cells.capacity();
        let start_cap = c.scratch.start.capacity();
        let cursor_cap = c.scratch.cursor.capacity();
        let hash_cap = c.scratch.node_hash.capacity();
        let wall_cap = c.scratch.wall_many.capacity();
        let cells_ptr = c.scratch.cells.as_ptr();
        let start_ptr = c.scratch.start.as_ptr();
        let wall_ptr = c.scratch.wall_many.as_ptr();

        let expected1 = look_around_reference(&c, &prev_near);
        c.look_around();
        assert_near_bit_exact(&c.near, &expected1);

        // Verify steady-state scratch reuse (no reallocations on repeat rebuilds / steps).
        assert_eq!(c.scratch.cells.capacity(), cells_cap);
        assert_eq!(c.scratch.cells.as_ptr(), cells_ptr);
        assert_eq!(c.scratch.start.capacity(), start_cap);
        assert_eq!(c.scratch.start.as_ptr(), start_ptr);
        assert_eq!(c.scratch.cursor.capacity(), cursor_cap);
        assert_eq!(c.scratch.node_hash.capacity(), hash_cap);
        assert_eq!(c.scratch.wall_many.capacity(), wall_cap);
        assert_eq!(c.scratch.wall_many.as_ptr(), wall_ptr);
        assert!(c.scratch.hits.capacity() > 0, "hits scratch should retain capacity after contact steps");
    }
}
