// SPDX-License-Identifier: MPL-2.0
//! Puts a built car into the crash solver, and brings the finely drawn car back out of it.

use crate::coarse::{Coarse, Seat, Sheets, coarsen, nearest};
use crate::shape::Mesh;
use crate::solver::{Crash, Setup, Stuff, Tie, Wall};
use crate::vehicle::{Matter, MatterKind};
use bevy_math::{EulerRot, Quat, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

/// How a part takes part in a crash.
#[derive(Clone, Debug, PartialEq)]
pub enum Role {
    /// Sheet that folds, of this material.
    Sheet(Matter),
    /// Belongs to a solid lump of this name. The flag says whether it can be touched; small
    /// things in a lump need not be.
    Lump(String, bool),
    /// Too small to matter; fixed to another part and goes where that goes.
    Rides(String),
}

/// One part as handed to the rig.
#[derive(Clone, Debug)]
pub struct Item {
    pub name: String,
    pub mesh: Mesh,
    pub sheet: f32,
    pub mass: f32,
    pub role: Role,
    /// A plain stand-in to do the crashing where the drawn part is too fussy: fins, tyre tread.
    pub cage: Option<Mesh>,
}

/// How two parts are held together.
#[derive(Clone, Debug)]
pub enum Fix {
    /// Spot welds or glue every `pitch` wherever `a` comes within `reach` of `b`.
    Seam { a: String, b: String, reach: f32, pitch: f32, strength: f32 },
    /// One bolt, hinge or latch at a place. The bracket it sits on spans at most `bridge` metres.
    Pin { a: String, b: String, at: Vec3, strength: f32, bridge: f32 },
}

#[derive(Clone, Debug)]
enum Way {
    Sheet { points: std::ops::Range<usize>, coarse: Box<Coarse>, first: u32 },
    Lump(u32),
    Rides { on: usize, seats: Vec<Seat> },
}

/// A car in the solver.
#[derive(Debug)]
pub struct Rig {
    pub crash: Crash,
    /// The two parts each tie of the solver joins.
    pub joints: Vec<(u32, u32)>,
    /// Where each tie sits on the new car, and the newtons it holds.
    pub spots: Vec<(Vec3, f32)>,
    /// Glass that has fallen out of its frame.
    pub crumbs: Vec<Crumb>,
    items: Vec<Item>,
    /// Points spread evenly over each part; none for those that never touch anything.
    pub(crate) nets: Vec<Vec<Vec3>>,
    ways: Vec<Way>,
    /// Glass triangles still whole at the last look: where they are in the solver.
    panes: Vec<u32>,
    floor: f32,
}

/// The car at one moment, small enough to keep hundreds of.
#[derive(Clone, Debug, Default)]
pub struct Moment {
    pub time: f64,
    points: Vec<Vec3>,
    state: Vec<(bool, f32)>,
    /// For each part that rides a solid lump: from, to, turn.
    lumps: Vec<(Vec3, Vec3, Quat)>,
    pub crumbs: Vec<Crumb>,
    /// Where each wall stands.
    pub walls: Vec<Vec3>,
}

/// A crumb of toughened glass, a cube a few millimetres wide.
#[derive(Clone, Copy, Debug)]
pub struct Crumb {
    pub at: Vec3,
    pub v: Vec3,
    pub size: f32,
    /// Tumbling, a turn for each metre travelled.
    pub turn: Vec3,
}

/// One part as it stands now.
#[derive(Clone, Debug, Default)]
pub struct Posed {
    pub points: Vec<Vec3>,
    /// Triangles still there.
    pub tris: Vec<[u32; 3]>,
    /// How far each of them has been strained for good.
    pub worn: Vec<f32>,
}

fn grid_key(p: Vec3, cell: f32) -> [i32; 3] {
    (p / cell).floor().as_ivec3().to_array()
}

/// Nearest triangle of a mesh to a point, with its corner weights and the squared distance.
fn seat_on(p: Vec3, points: &[Vec3], tris: &[[u32; 3]]) -> Option<(usize, Vec3, f32)> {
    let mut best: Option<(usize, Vec3, f32)> = None;
    for (k, t) in tris.iter().enumerate() {
        let c = t.map(|i| points[i as usize]);
        // cheap reject
        if let Some((_, _, d)) = best {
            let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
            if p.clamp(lo, hi).distance_squared(p) >= d {
                continue;
            }
        }
        let b = nearest(p, c);
        let d = (c[0] * b.x + c[1] * b.y + c[2] * b.z).distance_squared(p);
        if best.is_none_or(|x| d < x.2) {
            best = Some((k, b, d));
        }
    }
    best
}

impl Rig {
    /// Build the solver's car. `cell` is the size of a sheet triangle, `speed` the velocity of
    /// every part, `dt` the time step.
    /// # Panics
    /// When a joint names a part that is not there, or its two parts do not meet.
    #[must_use]
    pub fn new(items: Vec<Item>, fixes: &[Fix], walls: Vec<Wall>, speed: Vec3, cell: f32, dt: f32) -> Self {
        let mut s = Setup { walls, gravity: 9.81, dt, ..Setup::default() };
        let mut ways: Vec<Option<Way>> = vec![None; items.len()];
        let index: HashMap<&str, usize> = items.iter().enumerate().map(|(i, p)| (p.name.as_str(), i)).collect();
        // sheets, each thinned to the solver's size
        let coarse: Vec<Option<Coarse>> = items
            .par_iter()
            .with_max_len(1)
            .map(|p| {
                let size = match p.role {
                    Role::Sheet(_) => cell,
                    Role::Lump(_, true) => cell * 1.6,
                    _ => return None,
                };
                if let Some(c) = &p.cage {
                    let m = c.clone().refine(size);
                    let mut c = coarsen(&Sheets { part: vec![0; m.tris.len()], points: m.points, tris: m.tris }, |_| size);
                    c.near.clear();
                    c.seats = p.mesh.points.par_iter().map(|q| seat_on(*q, &c.sheets.points, &c.sheets.tris).map_or(Seat { tri: u32::MAX, ..Seat::default() }, |(t, b, _)| Seat { tri: t as u32, bary: b, lift: 0.0 })).collect();
                    return Some(c);
                }
                // big flat faces of a casting need points on them to be bolted by and touched by
                let mesh = if matches!(p.role, Role::Lump(..)) { p.mesh.clone().refine(size) } else { p.mesh.clone() };
                let fine = Sheets { part: vec![0; mesh.tris.len()], points: mesh.points, tris: mesh.tris };
                // a part smaller than a triangle must not vanish
                let mut size = size;
                loop {
                    let c = coarsen(&fine, |_| size);
                    if c.sheets.tris.len() >= fine.tris.len().min(4) || size < 1e-3 {
                        return Some(c);
                    }
                    size *= 0.5;
                }
            })
            .collect();
        let nets = coarse.iter().map(|c| c.as_ref().map_or_else(Vec::new, |c| c.sheets.points.clone())).collect();
        let mut lumps: HashMap<&String, u32> = HashMap::new();
        let mut first: Vec<(u32, u32)> = vec![(0, 0); items.len()];
        for (i, (p, c)) in items.iter().zip(coarse).enumerate() {
            let part = match &p.role {
                Role::Sheet(m) => {
                    let c0 = c.as_ref().map_or(0.0, |c| area(&c.sheets));
                    // trim and fittings that ride on this part add their weight to it
                    let own = c0 * p.sheet * m.density;
                    s.stuff.push(Stuff { matter: m.clone(), thickness: p.sheet, solid: None, extra: (p.mass - own).max(0.0) });
                    s.stuff.len() as u32 - 1
                }
                Role::Lump(n, _) => {
                    let k = *lumps.entry(n).or_insert_with(|| {
                        s.stuff.push(Stuff { solid: Some(0.0), thickness: 0.002, ..Stuff::default() });
                        s.stuff.len() as u32 - 1
                    });
                    let m = &mut s.stuff[k as usize].solid;
                    *m = Some(m.unwrap_or(0.0) + p.mass);
                    k
                }
                Role::Rides(_) => continue,
            };
            let (pb, tb) = (s.points.len(), s.tris.len() as u32);
            if let Some(c) = c {
                first[i] = (tb, c.sheets.tris.len() as u32);
                s.points.extend(&c.sheets.points);
                s.tris.extend(c.sheets.tris.iter().map(|t| t.map(|i| i + pb as u32)));
                s.part.extend(std::iter::repeat_n(part, c.sheets.tris.len()));
                ways[i] = Some(match p.role {
                    Role::Sheet(_) => Way::Sheet { points: pb..s.points.len(), coarse: Box::new(c), first: tb },
                    _ => Way::Lump(part),
                });
            } else {
                ways[i] = Some(Way::Lump(part));
            }
        }
        // riders sit on the nearest place of their parent
        for (i, p) in items.iter().enumerate() {
            let Role::Rides(on) = &p.role else { continue };
            let j = *index.get(on.as_str()).unwrap_or_else(|| panic!("{} rides on {on}, which is not on the car", p.name));
            ways[i] = Some(match &ways[j] {
                Some(Way::Sheet { coarse, .. }) => {
                    if let Some(k) = s.part.get(first[j].0 as usize) {
                        s.stuff[*k as usize].extra += p.mass;
                    }
                    // the whole rider hangs from one spot, so that it stays in one piece
                    let mid = p.mesh.points.iter().sum::<Vec3>() / p.mesh.points.len().max(1) as f32;
                    let size = p.mesh.points.iter().map(|q| q.distance(mid)).fold(0.0, f32::max);
                    let c = &coarse.sheets;
                    let one = seat_on(mid, &c.points, &c.tris);
                    let seats = p.mesh.points.par_iter().map(|q| {
                        let at = if size < 0.12 { one } else { seat_on(*q, &c.points, &c.tris) };
                        at.map_or(Seat { tri: u32::MAX, ..Seat::default() }, |(t, b, _)| Seat { tri: t as u32, bary: b, lift: 0.0 })
                    }).collect();
                    Way::Rides { on: j, seats }
                }
                Some(Way::Lump(k)) => Way::Lump(*k),
                _ => panic!("{} rides on {on}, which rides itself", p.name),
            });
        }
        // welds and bolts
        let nodes: Vec<Vec<u32>> = (0..items.len()).into_par_iter().map(|i| {
            let (a, n) = first[i];
            let mut v: Vec<u32> = s.tris[a as usize..(a + n) as usize].iter().flatten().copied().collect();
            v.sort_unstable();
            v.dedup();
            v
        }).collect();
        let find = |n: &str| *index.get(n).unwrap_or_else(|| panic!("no part called {n}"));
        let made: Vec<Result<Vec<Tie>, String>> = fixes
            .par_iter()
            .map(|f| {
                let (a, b, spots, strength) = match f {
                    Fix::Seam { a, b, reach, pitch, strength } => {
                        let (a, b) = (find(a), find(b));
                        let (tb, n) = first[b];
                        let tris = &s.tris[tb as usize..(tb + n) as usize];
                        let mut near: Vec<(f32, u32)> = nodes[a].iter().copied().filter_map(|i| {
                            seat_on(s.points[i as usize], &s.points, tris).filter(|x| x.2 < reach * reach).map(|x| (x.2, i))
                        }).collect();
                        near.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                        // closest first, none nearer to another than the pitch
                        let mut taken: HashMap<[i32; 3], Vec<Vec3>> = HashMap::new();
                        let mut spots = vec![];
                        for (_, i) in near {
                            let p = s.points[i as usize];
                            let k = grid_key(p, *pitch);
                            let crowded = (-1..=1).any(|x| (-1..=1).any(|y| (-1..=1).any(|z| taken.get(&[k[0] + x, k[1] + y, k[2] + z]).is_some_and(|l| l.iter().any(|q| q.distance_squared(p) < pitch * pitch)))));
                            if !crowded {
                                taken.entry(k).or_default().push(p);
                                spots.push(i);
                            }
                        }
                        (a, b, spots, *strength)
                    }
                    Fix::Pin { a, b, at, strength, .. } => {
                        let (a, b) = (find(a), find(b));
                        let i = nodes[a].iter().copied().min_by(|x, y| s.points[*x as usize].distance_squared(*at).total_cmp(&s.points[*y as usize].distance_squared(*at)));
                        (a, b, i.into_iter().collect(), *strength)
                    }
                };
                let (tb, n) = first[b];
                let tris = &s.tris[tb as usize..(tb + n) as usize];
                if spots.is_empty() {
                    let gap = nodes[a].iter().copied().filter_map(|i| seat_on(s.points[i as usize], &s.points, tris)).map(|x| x.2.sqrt()).fold(f32::MAX, f32::min);
                    return Err(format!("{} is {:.0} mm away from {}", items[a].name, gap * 1e3, items[b].name));
                }
                // a bracket can bridge a hand's width or two; more than that is a drawing mistake
                if let Fix::Pin { at, bridge, .. } = f {
                    let p = s.points[spots[0] as usize];
                    let gap = seat_on(p, &s.points, tris).map_or(f32::MAX, |x| x.2.sqrt());
                    if gap > *bridge || p.distance(*at) > 0.12_f32.max(0.5 * bridge) {
                        return Err(format!("bolt at {at}: {} is {:.0} mm off it, then {:.0} mm to {}", items[a].name, p.distance(*at) * 1e3, gap * 1e3, items[b].name));
                    }
                }
                Ok(spots.into_iter().filter_map(|i| {
                    let p = s.points[i as usize];
                    let (t, bary, _) = seat_on(p, &s.points, tris)?;
                    Some(Tie::between(i, tb + t as u32, p, tris[t].map(|k| s.points[k as usize]), bary, strength))
                }).collect())
            })
            .collect();
        let wrong: Vec<&String> = made.iter().filter_map(|m| m.as_ref().err()).collect();
        assert!(wrong.is_empty(), "{} joints do not reach: {:#?}", wrong.len(), &wrong[..wrong.len().min(20)]);
        let joints = fixes.iter().zip(&made).flat_map(|(f, m)| {
            let (Fix::Seam { a, b, .. } | Fix::Pin { a, b, .. }) = f;
            std::iter::repeat_n((find(a) as u32, find(b) as u32), m.as_ref().map_or(0, Vec::len))
        }).collect();
        s.ties = made.into_iter().flatten().flatten().collect();
        let spots = s.ties.iter().map(|t| (s.points[t.node as usize], t.strength)).collect();
        s.velocity = vec![speed; s.points.len()];
        let ways = ways.into_iter().map(|w| w.unwrap_or(Way::Lump(u32::MAX))).collect();
        let panes = (0..s.tris.len() as u32).filter(|t| {
            let k = &s.stuff[s.part[*t as usize] as usize];
            k.solid.is_none() && k.matter.kind == MatterKind::Glass
        }).collect();
        let floor = s.walls.iter().filter(|w| w.normal.y > 0.9).map(|w| w.at.y).fold(f32::MIN, f32::max);
        Self { crumbs: vec![], panes, floor, crash: Crash::new(s), joints, spots, nets, items, ways }
    }

    /// Run for `seconds`, breaking glass into crumbs and letting them fall.
    pub fn run(&mut self, seconds: f64) {
        const TICK: f64 = 2.5e-4;
        if !seconds.is_finite() || seconds <= 0.0 || !self.crash.dt.is_finite() || self.crash.dt <= 0.0 {
            return;
        }
        let end = self.crash.time + seconds;
        if !end.is_finite() {
            return;
        }
        // half a step of the solver short is there
        while self.crash.time < end - 0.51 * f64::from(self.crash.dt) {
            let dt = TICK.max(f64::from(self.crash.dt)).min(end - self.crash.time);
            let before = self.crash.time;
            self.crash.run(dt);
            if self.crash.time <= before {
                break;
            }
            let dt = dt as f32;
            for c in &mut self.crumbs {
                c.v.y -= 9.81 * dt;
                let step = c.v * dt;
                c.turn += step.length() * Vec3::new(31.0, 17.0, 23.0) * (c.size * 200.0);
                c.at += step;
                if c.at.y < self.floor + 0.5 * c.size {
                    c.at.y = self.floor + 0.5 * c.size;
                    c.v = Vec3::new(c.v.x * 0.55, if c.v.y < -0.3 { -c.v.y * 0.25 } else { 0.0 }, c.v.z * 0.55);
                    if c.v.length_squared() < 0.02 {
                        c.v = Vec3::ZERO;
                    }
                }
            }
            if !self.panes.is_empty() {
                let (crash, crumbs) = (&self.crash, &mut self.crumbs);
                self.panes.retain(|&t| {
                    if crash.tri_holds(t) {
                        return true;
                    }
                    let n = crash.corners(t).map(|i| i as usize);
                    let p = n.map(|i| crash.x[i].as_vec3());
                    let area = (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5;
                    let nrm = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                    let mut seed = t.wrapping_mul(0x9e37_79b9) | 1;
                    let mut dice = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed as f32 / u32::MAX as f32
                    };
                    for _ in 0..(area / 7.0e-5).min(400.0) as u32 {
                        let (mut a, mut b) = (dice(), dice());
                        if a + b > 1.0 {
                            (a, b) = (1.0 - a, 1.0 - b);
                        }
                        let w = Vec3::new(1.0 - a - b, a, b);
                        let v = crash.v[n[0]] * w.x + crash.v[n[1]] * w.y + crash.v[n[2]] * w.z;
                        // stored stress throws them apart
                        let kick = Vec3::new(dice() - 0.5, dice() - 0.5, dice() - 0.5) * 2.4 + nrm * (dice() - 0.5) * 3.0;
                        crumbs.push(Crumb { at: p[0] * w.x + p[1] * w.y + p[2] * w.z, v: v.clamp_length_max(25.0) + kick, size: 0.004 + 0.005 * dice() * dice(), turn: Vec3::new(dice(), dice(), dice()) * 6.0 });
                    }
                    false
                });
            }
        }
    }

}

impl Moment {
    /// Where most of the car is; what flew off doesn't count.
    #[must_use]
    pub fn middle(&self) -> Vec3 {
        let half = |f: fn(&Vec3) -> f32| {
            let mut v: Vec<f32> = self.points.iter().map(f).collect();
            let k = v.len() / 2;
            *v.select_nth_unstable_by(k, f32::total_cmp).1
        };
        Vec3::new(half(|p| p.x), half(|p| p.y), half(|p| p.z))
    }

    /// The crumbs of glass as little cubes.
    #[must_use]
    pub fn crumb_mesh(&self) -> Mesh {
        let mut m = Mesh::default();
        for c in &self.crumbs {
            let q = Quat::from_euler(EulerRot::XYZ, c.turn.x, c.turn.y, c.turn.z);
            let from = m.points.len() as u32;
            for k in 0..8u32 {
                let s = Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32) - 0.5;
                m.points.push(c.at + q * (s * c.size));
            }
            for t in [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]] {
                m.tris.push(t.map(|i| i + from));
            }
        }
        m
    }
}

impl Rig {
    /// Fastest node of every sheet part, against the car as a whole; and how many have run away.
    #[must_use]
    pub fn speeds(&self) -> Vec<(f32, &str, u32)> {
        let all = self.crash.drift().as_vec3();
        self.items.iter().zip(&self.ways).filter_map(|(p, w)| {
            let Way::Sheet { points, .. } = w else { return None };
            let v = &self.crash.v[points.clone()];
            let fast = v.iter().map(|v| v.distance(all)).fold(0.0, f32::max);
            Some((fast, p.name.as_str(), v.iter().filter(|v| v.distance(all) > 0.5 * fast).count() as u32))
        }).collect()
    }

    #[must_use]
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// Every part, finely drawn, where the crash has left it.
    #[must_use]
    pub fn pose(&self) -> Vec<Posed> {
        self.pose_at(&self.moment())
    }

    /// Everything needed to draw this moment later on.
    #[must_use]
    pub fn moment(&self) -> Moment {
        let lumps = self.ways.iter().map(|w| match w {
            Way::Lump(k) => self.crash.lump(*k).unwrap_or_default(),
            _ => Default::default(),
        }).collect();
        Moment { time: self.crash.time, points: self.crash.points(), state: self.crash.state().collect(), lumps, crumbs: self.crumbs.clone(), walls: self.crash.walls.iter().map(|w| w.at).collect() }
    }

    /// [`pose`](Self::pose) at a moment kept from before.
    #[must_use]
    pub fn pose_at(&self, m: &Moment) -> Vec<Posed> {
        let (now, state) = (&m.points, &m.state);
        self.items
            .par_iter()
            .zip(&self.ways)
            .zip(&m.lumps)
            .with_max_len(1)
            .map(|((p, w), lump)| {
                let sheet = |coarse: &Coarse, points: &std::ops::Range<usize>, first: u32, fine: &[Vec3]| {
                    let points = coarse.carry(fine, &now[points.clone()]);
                    let of = |i: u32| {
                        let t = coarse.seats[i as usize].tri;
                        if t == u32::MAX { (true, 0.0) } else { state[(first + t) as usize] }
                    };
                    let (tris, worn) = p.mesh.tris.iter().filter_map(|t| {
                        let c = t.map(of);
                        (c.iter().filter(|c| !c.0).count() < 2 && !pulled(fine, &points, *t)).then(|| (*t, c.iter().map(|c| c.1).sum::<f32>() / 3.0))
                    }).unzip();
                    Posed { points, tris, worn }
                };
                match w {
                    Way::Sheet { points, coarse, first } => {
                        sheet(coarse, points, *first, &p.mesh.points)
                    }
                    Way::Rides { on, seats } => {
                        let Way::Sheet { points, coarse, .. } = &self.ways[*on] else { return Posed::default() };
                        let c = Coarse { sheets: coarse.sheets.clone(), seats: seats.clone(), near: vec![] };
                        let points = c.carry(&p.mesh.points, &now[points.clone()]);
                        let tris = p.mesh.tris.iter().copied().filter(|t| !pulled(&p.mesh.points, &points, *t)).collect();
                        Posed { points, tris, worn: vec![] }
                    }
                    Way::Lump(_) => {
                        let (from, to, q) = *lump;
                        Posed { points: p.mesh.points.iter().map(|p| to + q * (*p - from)).collect(), tris: p.mesh.tris.clone(), worn: vec![] }
                    }
                }
            })
            .collect()
    }
}

/// Whether a drawn triangle hangs on to something that has flown off without it.
fn pulled(rest: &[Vec3], now: &[Vec3], t: [u32; 3]) -> bool {
    [(0, 1), (1, 2), (2, 0)].iter().any(|(a, b)| {
        let (a, b) = (t[*a] as usize, t[*b] as usize);
        now[a].distance(now[b]) > 2.5 * rest[a].distance(rest[b]) + 0.03
    })
}

fn area(s: &Sheets) -> f32 {
    s.tris.iter().map(|t| {
        let c = t.map(|i| s.points[i as usize]);
        (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5
    }).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_with_a_corner_that_flew_off_is_not_drawn() {
        let rest = [Vec3::ZERO, Vec3::X * 0.02, Vec3::Y * 0.02];
        assert!(!pulled(&rest, &rest.map(|p| p * 1.6), [0, 1, 2]), "stretched steel stays");
        assert!(pulled(&rest, &[rest[0], rest[1], Vec3::Y * 0.4], [0, 1, 2]));
    }

    #[test]
    fn rig_run_guards_non_finite_and_handles_empty_panes() {
        let matter = Matter {
            kind: MatterKind::Metal,
            density: 7850.0,
            young: 2.1e11,
            poisson: 0.3,
            yield_curve: vec![[0.0, 3.0e8]],
            fail_strain: f32::INFINITY,
            ..Matter::default()
        };
        let item = Item {
            name: "panel".to_owned(),
            mesh: Mesh::grid(4, 4, |a, b| Vec3::new(a * 0.2, 0.1, b * 0.2)),
            sheet: 0.001,
            mass: 0.4,
            role: Role::Sheet(matter),
            cage: None,
        };
        let walls = vec![Wall { at: Vec3::ZERO, normal: Vec3::Y, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction: 0.5 }];
        let mut rig = Rig::new(vec![item], &[], walls, Vec3::Z * 5.0, 0.05, 5.0e-6);
        assert!(rig.panes.is_empty());

        let t0 = rig.crash.time;
        for bad in [0.0, -0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            rig.run(bad);
            assert_eq!(rig.crash.time, t0);
        }
        let saved_dt = rig.crash.dt;
        for bad_dt in [0.0, -5.0e-6, f32::NAN, f32::INFINITY] {
            rig.crash.dt = bad_dt;
            rig.run(0.01);
            assert_eq!(rig.crash.time, t0);
        }
        // Large dt (> TICK) must still terminate cleanly without stalling.
        rig.crash.dt = 1.0e-3;
        rig.run(2.0e-3);
        assert!(rig.crash.time >= 1.5e-3);

        // Normal step advances cleanly with empty panes.
        rig.crash.dt = saved_dt;
        let t1 = rig.crash.time;
        rig.run(5.0e-4);
        assert!(rig.crash.time > t1);
        assert!(rig.crash.x.iter().all(|p| p.is_finite()));
    }
}
