// SPDX-License-Identifier: MPL-2.0
//! Roofs over polygon footprints (`foreplay-polyamour::building_roof`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A roof surface is one height field over the footprint grown by its overhangs. It is swept in
//! stages by the weighted straight skeleton ([`crate::offset_events::propagate`]): every wall
//! edge has a slope per stage and 90 degrees keeps it standing as a gable. One stage gives hip
//! and gable roofs, two give gambrel, mansard and half-hip. The covering is that surface closed
//! by a copy of itself moved straight down, so it is watertight whatever the footprint, and the
//! planes pass exactly through the tops of the walls.

use crate::building_mesh::{
    BuildingMaterial as Mat, PartMesh, PartTag, point_inside, triangulate_region,
};
use crate::offset_events::{OffsetError, propagate, signed_area, weld_nodes};
use bevy_math::{DVec2, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How the roof meets one wall.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RoofEdge {
    /// Sloped plane all the way up.
    Slope { deg: f64 },
    /// The wall goes up to the roof.
    Gable,
    /// Steep plane up to `break_height`, a flatter one above it.
    TwoSlopes { low_deg: f64, high_deg: f64 },
    /// Gable up to `break_height`, sloped above it.
    HalfHip { deg: f64 },
}

/// Whole-roof shapes. [`BuildingRoof::edges`] changes single walls.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RoofShape {
    /// Flat deck behind a wall of this height; 0 gives a plain deck with overhang.
    Flat {
        parapet: f64,
    },
    /// One plane that rises away from the entry wall.
    Shed {
        deg: f64,
    },
    Hip {
        deg: f64,
    },
    /// Gables on the narrow ends found from the outline.
    Gable {
        deg: f64,
    },
    /// Gables cut by a small hip; `cut` is the share of the height that stays gable.
    HalfHip {
        deg: f64,
        cut: f64,
    },
    /// Two slopes on the long sides, gables on the ends.
    Gambrel {
        low_deg: f64,
        high_deg: f64,
        break_height: f64,
    },
    /// Two slopes all round.
    Mansard {
        low_deg: f64,
        high_deg: f64,
        break_height: f64,
    },
}

/// Roof settings in metres and degrees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildingRoof {
    pub shape: RoofShape,
    /// Per wall changes: loop (0 = outline, k + 1 = courtyard k), edge, treatment.
    pub edges: Vec<(u32, u32, RoofEdge)>,
    /// Horizontal overhang at the lowest-sloped eave.
    pub eaves: f64,
    /// Overhang past gable walls.
    pub rake: f64,
    /// Vertical thickness of the covering.
    pub thickness: f64,
    /// Ridge, hip and valley pieces, gutters and rake boards.
    pub trims: bool,
    /// Gable walls (loop, edge) where the roof stops at the wall, as beside a higher building.
    #[serde(default)]
    pub flush: Vec<(u32, u32)>,
    /// Cuts the roof flat at this height above the walls. `None` cuts only runaway ridges.
    pub max_height: Option<f64>,
}

impl Default for BuildingRoof {
    fn default() -> Self {
        Self {
            shape: RoofShape::Hip { deg: 35.0 },
            edges: Vec::new(),
            eaves: 0.4,
            rake: 0.25,
            thickness: 0.16,
            trims: true,
            flush: Vec::new(),
            max_height: None,
        }
    }
}

/// Class of a roof edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RoofEdgeClass {
    Eave,
    Ridge,
    Hip,
    Valley,
    Rake,
    /// Level fold between two slopes of one side.
    Break,
}

/// One planar roof face; `wall` is the flat footprint edge it rises from, `None` a flat top.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceFace {
    pub ring: Vec<u32>,
    pub wall: Option<usize>,
    pub slope_deg: f64,
}

/// Height field over the grown footprint; heights count from the wall tops.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoofSurface {
    pub points: Vec<DVec3>,
    pub faces: Vec<SurfaceFace>,
    /// True if some of the roof had to be simplified (runaway ridge or failed upper stage).
    pub simplified: bool,
}

/// Classed edge from `a` to `b`. `left` and `right` are the faces beside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassedEdge {
    pub a: u32,
    pub b: u32,
    pub left: usize,
    pub right: Option<usize>,
    pub class: RoofEdgeClass,
}

fn cot(deg: f64) -> f64 {
    if deg >= 90.0 - 1e-9 {
        0.0
    } else {
        1.0 / deg.to_radians().tan()
    }
}

/// Offsets every loop: `dist[l][i]` moves edge `i` of loop `l` to its right (outwards).
pub(crate) fn offset_loops(loops: &[Vec<DVec2>], dist: &[Vec<f64>]) -> Vec<Vec<DVec2>> {
    loops
        .iter()
        .zip(dist)
        .map(|(p, d)| {
            let n = p.len();
            (0..n)
                .map(|i| {
                    let h = (i + n - 1) % n;
                    let na = -(p[i] - p[h]).normalize_or_zero().perp();
                    let nb = -(p[(i + 1) % n] - p[i]).normalize_or_zero().perp();
                    let c = na.perp_dot(nb);
                    if c.abs() < 1e-9 {
                        return p[i] + nb * d[i];
                    }
                    p[i] + DVec2::new(d[h] * nb.y - d[i] * na.y, d[i] * na.x - d[h] * nb.x) / c
                })
                .collect()
        })
        .collect()
}

/// Share of the outward offset `dist` that stays clear of any collision (at most 1).
pub(crate) fn outward_room(loops: &[Vec<DVec2>], dist: &[Vec<f64>]) -> Result<f64, OffsetError> {
    if dist.iter().flatten().all(|d| *d <= 0.0) {
        return Ok(1.0);
    }
    let rev: Vec<Vec<DVec2>> = loops
        .iter()
        .map(|l| l.iter().rev().copied().collect())
        .collect();
    let spd: Vec<Vec<f64>> = dist
        .iter()
        .map(|d| {
            let n = d.len();
            (0..n).map(|j| d[(2 * n - 2 - j) % n]).collect()
        })
        .collect();
    let wf = propagate(&rev, &spd, 2.5, true)?;
    Ok(wf.event_times.first().map_or(1.0, |t| (0.45 * t).min(1.0)))
}

/// Narrow ends of a footprint: convex at both corners, with neighbours that run back to back,
/// and not longer than those neighbours. No two chosen edges touch.
pub fn gable_ends(loops: &[Vec<DVec2>]) -> Vec<Vec<bool>> {
    let mut out: Vec<Vec<bool>> = loops.iter().map(|l| vec![false; l.len()]).collect();
    let Some(p) = loops.first() else { return out };
    let n = p.len();
    let dir = |i: usize| p[(i + 1) % n] - p[i % n];
    let mut found: Vec<(f64, usize)> = (0..n)
        .filter_map(|i| {
            let (a, b, c) = (dir(i + n - 1), dir(i), dir(i + 1));
            let (la, lb, lc) = (a.length(), b.length(), c.length());
            let ok = a.perp_dot(b) > 0.3 * la * lb
                && b.perp_dot(c) > 0.3 * lb * lc
                && a.dot(c) < -0.93 * la * lc
                && lb <= 0.5 * (la + lc) * 1.0001;
            ok.then_some((2.0 * lb / (la + lc), i))
        })
        .collect();
    // equal shares (squares) go by edge number, whatever the rounding
    found.sort_by(|x, y| {
        let q = |v: f64| (v * 1e6).round();
        q(x.0).total_cmp(&q(y.0)).then(x.1.cmp(&y.1))
    });
    for (_, i) in found {
        if !out[0][(i + 1) % n] && !out[0][(i + n - 1) % n] {
            out[0][i] = true;
        }
    }
    out
}

/// Sweeps `loops` (outline counter-clockwise, courtyards clockwise) upwards. Each stage holds
/// one slope per edge and the height at which it ends; what is left at the end is flat.
pub fn sweep_roof(
    loops: &[Vec<DVec2>],
    stages: &[(Vec<Vec<f64>>, f64)],
) -> Result<RoofSurface, OffsetError> {
    let mut s = RoofSurface::default();
    let mut cur: Vec<Vec<u32>> = Vec::new();
    // flat source edge that leaves each corner
    let mut src: Vec<Vec<usize>> = Vec::new();
    let mut flat = 0;
    for l in loops {
        cur.push((0..l.len()).map(|i| (s.points.len() + i) as u32).collect());
        s.points.extend(l.iter().map(|p| p.extend(0.0)));
        src.push((flat..flat + l.len()).collect());
        flat += l.len();
    }
    let size = s
        .points
        .iter()
        .fold(0.0f64, |m, p| m.max(p.distance(s.points[0])));
    let mut z0 = 0.0;
    for (si, (slopes, until)) in stages.iter().enumerate() {
        if cur.is_empty() || *until <= z0 {
            continue;
        }
        let deg: Vec<f64> = slopes.iter().flatten().copied().collect();
        let pts: Vec<Vec<DVec2>> = cur
            .iter()
            .map(|r| r.iter().map(|&i| s.points[i as usize].truncate()).collect())
            .collect();
        let speeds: Vec<Vec<f64>> = src
            .iter()
            .map(|r| r.iter().map(|&e| cot(deg[e])).collect())
            .collect();
        let wf = match propagate(&pts, &speeds, until - z0, false) {
            Ok(w) if w.stray_arcs == 0 => w,
            Ok(_) | Err(_) if si > 0 => {
                s.simplified = true;
                break;
            }
            Ok(_) => return Err(OffsetError::NotConverged(0)),
            Err(e) => return Err(e),
        };
        let weld = weld_nodes(&wf, 1e-7 * size);
        // start nodes come first, in loop order, for every edge that has length
        let eps = {
            let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
            for p in pts.iter().flatten() {
                (lo, hi) = (lo.min(*p), hi.max(*p));
            }
            1e-9 * (hi - lo).max_element()
        };
        let mut start: Vec<u32> = Vec::new();
        for (r, p) in cur.iter().zip(&pts) {
            for i in 0..r.len() {
                if p[i].distance(p[(i + 1) % r.len()]) > eps {
                    start.push(r[i]);
                }
            }
        }
        let mut ids: BTreeMap<usize, u32> = BTreeMap::new();
        let mut vid = |n: usize, s: &mut RoofSurface| -> u32 {
            let k = weld[n];
            *ids.entry(k).or_insert_with(|| {
                start.get(k).copied().unwrap_or_else(|| {
                    let q = &wf.nodes[k];
                    s.points.push(q.pos.extend(z0 + q.time));
                    (s.points.len() - 1) as u32
                })
            })
        };
        let edge_of: Vec<usize> = src.iter().flatten().copied().collect();
        for f in &wf.faces {
            let mut ring: Vec<u32> = Vec::new();
            for &n in &f.nodes {
                let i = vid(n, &mut s);
                if ring.last() != Some(&i) {
                    ring.push(i);
                }
            }
            while ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            let e = edge_of[f.edge];
            // standing (gable) faces are left open: the wall fills them
            if ring.len() >= 3 && deg[e] < 90.0 - 1e-9 {
                s.faces.push(SurfaceFace {
                    ring,
                    wall: Some(e),
                    slope_deg: deg[e],
                });
            }
        }
        cur.clear();
        let mut next_src = Vec::new();
        for lp in &wf.fronts {
            let (mut r, mut e): (Vec<u32>, Vec<usize>) = (Vec::new(), Vec::new());
            for c in lp {
                let i = vid(c.node, &mut s);
                if r.last() == Some(&i) {
                    // the short edge is gone; the corner now leaves by this one
                    if let Some(l) = e.last_mut() {
                        *l = edge_of[c.edge];
                    }
                } else {
                    r.push(i);
                    e.push(edge_of[c.edge]);
                }
            }
            while r.len() > 1 && r.first() == r.last() {
                r.pop();
                e.pop();
            }
            if r.len() >= 3 {
                cur.push(r);
                next_src.push(e);
            }
        }
        src = next_src;
        z0 = *until;
    }
    if !cur.is_empty() {
        let pts: Vec<Vec<DVec2>> = cur
            .iter()
            .map(|r| r.iter().map(|&i| s.points[i as usize].truncate()).collect())
            .collect();
        let ids: Vec<u32> = cur.iter().flatten().copied().collect();
        for t in triangulate_region(&pts) {
            s.faces.push(SurfaceFace {
                ring: t.map(|i| ids[i as usize]).to_vec(),
                wall: None,
                slope_deg: 0.0,
            });
        }
    }
    Ok(s)
}

impl RoofSurface {
    /// Unit normal, pointing up.
    pub fn normal(&self, f: usize) -> DVec3 {
        let r = &self.faces[f].ring;
        let o = self.points[r[0] as usize];
        let mut n = DVec3::ZERO;
        for w in r[1..].windows(2) {
            n += (self.points[w[0] as usize] - o).cross(self.points[w[1] as usize] - o);
        }
        n.normalize_or(DVec3::Z)
    }

    pub fn top(&self) -> f64 {
        self.points.iter().fold(0.0, |m, p| p.z.max(m))
    }

    /// Edges with their class. Folds of less than half a degree are left out.
    pub fn classed_edges(&self) -> Vec<ClassedEdge> {
        let normals: Vec<DVec3> = (0..self.faces.len()).map(|f| self.normal(f)).collect();
        let mut dir: Vec<(u32, u32, usize)> = Vec::new();
        for (f, face) in self.faces.iter().enumerate() {
            let r = &face.ring;
            for i in 0..r.len() {
                dir.push((r[i], r[(i + 1) % r.len()], f));
            }
        }
        let mut sorted = dir.clone();
        sorted.sort_unstable();
        let mut out = Vec::new();
        for (a, b, f) in dir {
            let k = sorted.partition_point(|x| (x.0, x.1) < (b, a));
            let other = sorted.get(k).filter(|x| (x.0, x.1) == (b, a)).map(|x| x.2);
            let (pa, pb) = (self.points[a as usize], self.points[b as usize]);
            let d = pb - pa;
            let level = d.z.abs() <= 0.02 * d.length();
            let class = match other {
                None if level && self.faces[f].wall.is_some() => {
                    // a level border is an eave where the face rises from it
                    let up = normals[f].cross(d);
                    if up.z >= -1e-12 {
                        RoofEdgeClass::Eave
                    } else {
                        RoofEdgeClass::Rake
                    }
                }
                None if level => RoofEdgeClass::Eave,
                None => RoofEdgeClass::Rake,
                Some(g) => {
                    if a > b {
                        continue;
                    }
                    let (nf, ng) = (normals[f], normals[g]);
                    if nf.dot(ng) > 0.5f64.to_radians().cos() {
                        continue;
                    }
                    let convex = nf.cross(ng).dot(d) > 0.0;
                    let (hf, hg) = (nf.truncate(), ng.truncate());
                    match (convex, level) {
                        (false, _) => RoofEdgeClass::Valley,
                        (true, false) => RoofEdgeClass::Hip,
                        (true, true)
                            if hf.dot(hg) > 1e-9 || hf.length() < 1e-9 || hg.length() < 1e-9 =>
                        {
                            RoofEdgeClass::Break
                        }
                        (true, true) => RoofEdgeClass::Ridge,
                    }
                }
            };
            out.push(ClassedEdge {
                a,
                b,
                left: f,
                right: other,
                class,
            });
        }
        out
    }

    /// Height at a point of the plan, if it lies on the roof.
    pub fn height_at(&self, p: DVec2) -> Option<f64> {
        self.faces.iter().enumerate().find_map(|(f, face)| {
            let ring = face
                .ring
                .iter()
                .map(|&i| self.points[i as usize].truncate());
            point_inside(p, ring).then(|| {
                let (n, o) = (self.normal(f), self.points[face.ring[0] as usize]);
                o.z - (n.x * (p.x - o.x) + n.y * (p.y - o.y)) / n.z
            })
        })
    }

    /// Heights above the straight line from `a` to `b`, as (distance from `a`, height).
    pub fn section(&self, a: DVec2, b: DVec2) -> Vec<DVec2> {
        let len = a.distance(b);
        let d = (b - a) / len;
        let eps = 1e-7 * len;
        let mut hits: Vec<DVec2> = Vec::new();
        for face in &self.faces {
            for i in 0..face.ring.len() {
                let p = self.points[face.ring[i] as usize];
                let q = self.points[face.ring[(i + 1) % face.ring.len()] as usize];
                let (sp, sq) = (d.perp_dot(p.truncate() - a), d.perp_dot(q.truncate() - a));
                let mut push = |v: DVec3| {
                    let u = d.dot(v.truncate() - a);
                    if u > -eps && u < len + eps {
                        hits.push(DVec2::new(u.clamp(0.0, len), v.z));
                    }
                };
                if sp.abs() <= eps {
                    push(p);
                } else if sp * sq < 0.0 && sq.abs() > eps {
                    push(p + (q - p) * (sp / (sp - sq)));
                }
            }
        }
        for (u, p) in [(0.0, a), (len, b)] {
            if let Some(z) = self.height_at(p) {
                hits.push(DVec2::new(u, z));
            }
        }
        hits.sort_by(|x, y| x.x.total_cmp(&y.x).then(x.y.total_cmp(&y.y)));
        let mut out: Vec<DVec2> = Vec::new();
        for h in hits {
            match out.last_mut() {
                Some(l) if h.x - l.x < 1e-4 => l.y = l.y.min(h.y),
                _ => out.push(h),
            }
        }
        // the ends must be there; drop points on a straight run
        if let (Some(f), Some(l)) = (out.first().copied(), out.last().copied()) {
            if f.x > 1e-4 {
                out.insert(0, DVec2::new(0.0, f.y));
            }
            if l.x < len - 1e-4 {
                out.push(DVec2::new(len, l.y));
            }
        }
        let mut i = 1;
        while i + 1 < out.len() {
            let (p, q, r) = (out[i - 1], out[i], out[i + 1]);
            if (r - p).perp_dot(q - p).abs() < 1e-6 * (r - p).length().max(1.0) {
                out.remove(i);
            } else {
                i += 1;
            }
        }
        out
    }

    /// Adds the covering: this surface moved up by `lift`, closed `thickness` below.
    pub fn add_covering(
        &self,
        m: &mut PartMesh,
        lift: f64,
        thickness: f64,
        wall_id: &dyn Fn(usize) -> i32,
    ) {
        let first = m.face_count();
        let n = self.points.len() as u32;
        let base = m.points.len() as u32;
        for z in [lift, lift - thickness] {
            m.points
                .extend(self.points.iter().map(|p| *p + DVec3::Z * z));
        }
        let tag = PartTag::new(Mat::Roof, "roof_top");
        let mut ring = Vec::new();
        for f in &self.faces {
            let t = f.wall.map_or(tag, |w| tag.wall(wall_id(w)));
            ring.clear();
            ring.extend(f.ring.iter().map(|&i| base + i));
            m.add(&ring, t);
            ring.clear();
            ring.extend(f.ring.iter().rev().map(|&i| base + n + i));
            m.add(
                &ring,
                PartTag {
                    material: Mat::Trim,
                    part: "roof_under",
                    ..t
                },
            );
        }
        for (a, b) in self.border() {
            m.add(
                &[base + n + a, base + n + b, base + b, base + a],
                PartTag::new(Mat::RoofTrim, "fascia"),
            );
        }
        m.finish_solid(first);
    }

    /// Directed edges used by one face only.
    pub fn border(&self) -> Vec<(u32, u32)> {
        let mut all: Vec<(u32, u32)> = Vec::new();
        for f in &self.faces {
            for i in 0..f.ring.len() {
                all.push((f.ring[i], f.ring[(i + 1) % f.ring.len()]));
            }
        }
        let mut sorted = all.clone();
        sorted.sort_unstable();
        all.retain(|&(a, b)| sorted.binary_search(&(b, a)).is_err());
        all
    }

    /// Adds ridge, hip and valley pieces, gutters along eaves and boards along rakes.
    pub fn add_trims(&self, m: &mut PartMesh, lift: f64, thickness: f64) {
        let edges = self.classed_edges();
        let normals: Vec<DVec3> = (0..self.faces.len()).map(|f| self.normal(f)).collect();
        let at = |i: u32| self.points[i as usize] + DVec3::Z * lift;
        // border edges by their start and end, for mitred corners
        let mut after: BTreeMap<u32, usize> = BTreeMap::new();
        let mut before: BTreeMap<u32, usize> = BTreeMap::new();
        for (k, e) in edges.iter().enumerate().filter(|e| e.1.right.is_none()) {
            after.entry(e.a).or_insert(k);
            before.entry(e.b).or_insert(k);
        }
        for e in &edges {
            let (a, b) = (at(e.a), at(e.b));
            let len = a.distance(b);
            if len < 0.03 {
                continue;
            }
            let d = (b - a) / len;
            let down = |f: usize, sign: f64| {
                let w = normals[f].cross(d) * sign;
                w.normalize_or(DVec3::NEG_Z)
            };
            match (e.class, e.right) {
                (RoofEdgeClass::Eave | RoofEdgeClass::Rake, _) => {
                    let out = DVec3::new(d.y, -d.x, 0.0).normalize_or(DVec3::X);
                    // cut both ends on the bisecting plane when the same class goes on
                    let mitre = |k: Option<&usize>, own: DVec3| -> DVec3 {
                        let Some(o) = k.map(|k| edges[*k]).filter(|o| o.class == e.class) else {
                            return own;
                        };
                        let od = (at(o.b) - at(o.a)).normalize_or(own);
                        let n = (own + od).normalize_or(own);
                        if n.dot(own) < 0.45 { own } else { n }
                    };
                    let (na, nb) = (mitre(before.get(&e.a), d), mitre(after.get(&e.b), d));
                    // section as (outwards, up)
                    let (section, tag): (Vec<[f64; 2]>, PartTag) = if e.class == RoofEdgeClass::Eave
                    {
                        let r = 0.065;
                        let c = [r + 0.002, -0.03];
                        let arc = |q: f64| {
                            (0..=6).map(move |i| {
                                let t = std::f64::consts::PI * (1.0 + f64::from(i) / 6.0);
                                [c[0] + q * t.cos(), c[1] + q * t.sin()]
                            })
                        };
                        (
                            arc(r).chain(arc(r - 0.012)).collect(),
                            PartTag::new(Mat::Gutter, "gutter"),
                        )
                    } else {
                        (
                            vec![
                                [-0.02, 0.03],
                                [0.03, 0.03],
                                [0.03, -thickness - 0.04],
                                [-0.02, 0.004],
                                [0.004, 0.004],
                                [0.004, -thickness - 0.04],
                            ],
                            PartTag::new(Mat::Trim, "rake_board"),
                        )
                    };
                    let row = |p: DVec3, n: DVec3| -> Vec<DVec3> {
                        section
                            .iter()
                            .map(|s| {
                                let o = out * s[0] + DVec3::Z * s[1];
                                p + o - d * (o.dot(n) / d.dot(n))
                            })
                            .collect()
                    };
                    m.strip_bar(&[row(a, na), row(b, nb)], tag);
                }
                (class, Some(g)) => {
                    // strip folded over the edge, lying on both faces
                    let (wl, wr) = (down(e.left, 1.0), down(g, -1.0));
                    let (nl, nr) = (normals[e.left], normals[g]);
                    let up = (nl + nr).normalize_or(DVec3::Z);
                    let k = 1.0 / up.dot(nl).max(0.35);
                    let (width, high, tag) = match class {
                        RoofEdgeClass::Valley => {
                            (0.14, 0.012, PartTag::new(Mat::Metal, "valley_trim"))
                        }
                        RoofEdgeClass::Ridge => {
                            (0.13, 0.04, PartTag::new(Mat::RoofTrim, "ridge_trim"))
                        }
                        RoofEdgeClass::Hip => {
                            (0.12, 0.035, PartTag::new(Mat::RoofTrim, "hip_trim"))
                        }
                        _ => (0.08, 0.02, PartTag::new(Mat::RoofTrim, "break_trim")),
                    };
                    let low = -0.01;
                    let row = |p: DVec3| {
                        vec![
                            p + wl * width + nl * high,
                            p + up * (high * k),
                            p + wr * width + nr * high,
                            p + wl * width + nl * low,
                            p + up * (low * k),
                            p + wr * width + nr * low,
                        ]
                    };
                    m.strip_bar(&[row(a), row(b)], tag);
                }
                _ => {}
            }
        }
    }
}

/// Finished roof plan over a footprint: surface heights count from the wall tops.
#[derive(Clone, Debug)]
pub struct RoofPlan {
    pub surface: RoofSurface,
    /// Grown footprint.
    pub outline: Vec<Vec<DVec2>>,
}

/// Slope pair (below and above the break) of an edge treatment.
fn stage_slopes(e: RoofEdge) -> [f64; 2] {
    match e {
        RoofEdge::Slope { deg } => [deg; 2],
        RoofEdge::Gable => [90.0; 2],
        RoofEdge::TwoSlopes { low_deg, high_deg } => [low_deg, high_deg],
        RoofEdge::HalfHip { deg } => [90.0, deg],
    }
}

/// Builds the roof surface of `roof` over `loops`; `None` for a flat roof with parapet.
/// `entry` is the edge of the outline a shed roof rises from.
pub fn plan_roof(
    loops: &[Vec<DVec2>],
    roof: &BuildingRoof,
    entry: usize,
) -> Result<Option<RoofPlan>, OffsetError> {
    let plain =
        |e: RoofEdge| -> Vec<Vec<RoofEdge>> { loops.iter().map(|l| vec![e; l.len()]).collect() };
    let with_ends = |side: RoofEdge, end: RoofEdge| -> Vec<Vec<RoofEdge>> {
        gable_ends(loops)
            .iter()
            .map(|l| l.iter().map(|g| if *g { end } else { side }).collect())
            .collect()
    };
    let (lo, hi) = loops[0]
        .iter()
        .fold((DVec2::MAX, DVec2::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let short = (hi - lo).min_element();
    let mut break_height = f64::INFINITY;
    let mut edges = match roof.shape {
        RoofShape::Flat { parapet } if parapet > 0.0 => return Ok(None),
        RoofShape::Flat { .. } | RoofShape::Shed { .. } => {
            return plane_roof(loops, roof, entry).map(Some);
        }
        RoofShape::Hip { deg } => plain(RoofEdge::Slope { deg }),
        RoofShape::Gable { deg } => with_ends(RoofEdge::Slope { deg }, RoofEdge::Gable),
        RoofShape::HalfHip { deg, cut } => {
            // width of the widest gable end sets the height to share
            let ends = gable_ends(loops);
            let n = loops[0].len();
            let wide = (0..n)
                .filter(|&i| ends[0][i])
                .map(|i| loops[0][i].distance(loops[0][(i + 1) % n]))
                .fold(0.0, f64::max);
            break_height =
                0.5 * wide.max(0.2 * short) * deg.to_radians().tan() * cut.clamp(0.05, 0.95);
            with_ends(RoofEdge::Slope { deg }, RoofEdge::HalfHip { deg })
        }
        RoofShape::Gambrel {
            low_deg,
            high_deg,
            break_height: b,
        } => {
            break_height = b;
            with_ends(RoofEdge::TwoSlopes { low_deg, high_deg }, RoofEdge::Gable)
        }
        RoofShape::Mansard {
            low_deg,
            high_deg,
            break_height: b,
        } => {
            break_height = b;
            plain(RoofEdge::TwoSlopes { low_deg, high_deg })
        }
    };
    for &(l, e, t) in &roof.edges {
        if let Some(slot) = edges
            .get_mut(l as usize)
            .and_then(|r| r.get_mut(e as usize))
        {
            *slot = t;
            if !break_height.is_finite()
                && matches!(t, RoofEdge::TwoSlopes { .. } | RoofEdge::HalfHip { .. })
            {
                break_height = 0.35 * short;
            }
        }
    }
    let slopes = |k: usize| -> Vec<Vec<f64>> {
        edges
            .iter()
            .map(|l| l.iter().map(|e| stage_slopes(*e)[k]).collect())
            .collect()
    };
    let (low, high) = (slopes(0), slopes(1));
    for (li, l) in low.iter().chain(&high).enumerate() {
        for (i, s) in l.iter().enumerate() {
            if !(*s >= 1.0 && *s <= 90.0) {
                return Err(OffsetError::BadSlope {
                    loop_index: li % loops.len(),
                    edge: i,
                    slope_deg: *s,
                });
            }
        }
    }
    // The planes go on below the wall tops by one common drop, so the flattest eave gets the
    // overhang asked for and steeper ones less.
    let flattest = low
        .iter()
        .flatten()
        .filter(|s| **s < 90.0 - 1e-9)
        .fold(0.0, |m: f64, s| m.max(cot(*s)));
    let mut drop = if flattest > 0.0 {
        roof.eaves.max(0.0) / flattest
    } else {
        0.0
    };
    drop = drop.min(1.2);
    let reach = |drop: f64, rake: f64| -> Vec<Vec<f64>> {
        low.iter()
            .enumerate()
            .map(|(li, l)| {
                l.iter()
                    .enumerate()
                    .map(|(i, s)| {
                        if *s >= 90.0 - 1e-9 && roof.flush.contains(&(li as u32, i as u32)) {
                            0.0
                        } else if *s >= 90.0 - 1e-9 {
                            rake
                        } else {
                            drop * cot(*s)
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let room = outward_room(loops, &reach(drop, roof.rake.max(0.0)))?;
    drop *= room;
    let outline = offset_loops(loops, &reach(drop, roof.rake.max(0.0) * room));
    let steep = high
        .iter()
        .chain(&low)
        .flatten()
        .filter(|s| **s < 90.0 - 1e-9)
        .fold(0.0, |m: f64, s| m.max(s.to_radians().tan()));
    // runaway ridges between nearly parallel walls end here
    let cap = roof
        .max_height
        .filter(|h| h.is_finite() && *h > 0.0)
        .unwrap_or(0.75 * short * steep.max(0.2))
        + drop;
    let stages = [(low, (break_height + drop).min(cap)), (high, cap)];
    let mut surface = sweep_roof(&outline, &stages)?;
    for p in &mut surface.points {
        p.z -= drop;
    }
    Ok(Some(RoofPlan { surface, outline }))
}

/// Single plane: level for a flat deck, rising from the entry wall for a shed.
fn plane_roof(
    loops: &[Vec<DVec2>],
    roof: &BuildingRoof,
    entry: usize,
) -> Result<RoofPlan, OffsetError> {
    let deg = match roof.shape {
        RoofShape::Shed { deg } if (0.0..=75.0).contains(&deg) => deg,
        RoofShape::Shed { deg } => {
            return Err(OffsetError::BadSlope {
                loop_index: 0,
                edge: entry,
                slope_deg: deg,
            });
        }
        _ => 0.0,
    };
    let dist: Vec<Vec<f64>> = loops
        .iter()
        .map(|l| vec![roof.eaves.max(0.0); l.len()])
        .collect();
    let room = outward_room(loops, &dist)?;
    let dist: Vec<Vec<f64>> = dist
        .iter()
        .map(|l| l.iter().map(|d| d * room).collect())
        .collect();
    let outline = offset_loops(loops, &dist);
    let n = loops[0].len();
    let entry = entry % n;
    let inward = (loops[0][(entry + 1) % n] - loops[0][entry])
        .normalize_or_zero()
        .perp();
    let low = loops[0]
        .iter()
        .map(|p| p.dot(inward))
        .fold(f64::MAX, f64::min);
    let t = deg.to_radians().tan();
    let mut s = RoofSurface::default();
    for p in outline.iter().flatten() {
        s.points.push(p.extend((p.dot(inward) - low) * t));
    }
    if outline.len() == 1 && is_convex(&outline[0]) {
        s.faces.push(SurfaceFace {
            ring: (0..n as u32).collect(),
            wall: Some(entry),
            slope_deg: deg,
        });
    } else {
        for t in triangulate_region(&outline) {
            s.faces.push(SurfaceFace {
                ring: t.to_vec(),
                wall: Some(entry),
                slope_deg: deg,
            });
        }
    }
    Ok(RoofPlan {
        surface: s,
        outline,
    })
}

fn is_convex(p: &[DVec2]) -> bool {
    let n = p.len();
    signed_area(p) > 0.0
        && (0..n).all(|i| (p[(i + 1) % n] - p[i]).perp_dot(p[(i + 2) % n] - p[(i + 1) % n]) > 0.0)
}
