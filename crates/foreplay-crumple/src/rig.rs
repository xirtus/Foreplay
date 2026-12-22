// SPDX-License-Identifier: MPL-2.0
//! Puts a built car into the crash solver, and brings the finely drawn car back out of it.

use crate::coarse::{Coarse, Seat, Sheets, coarsen, nearest};
use crate::shape::Mesh;
use crate::solver::{Crash, Setup, Stuff, Tie, Wall};
use crate::vehicle::Matter;
use bevy_math::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;

/// How a part takes part in a crash.
#[derive(Clone, Debug, PartialEq)]
pub enum Role {
    /// Sheet that folds, of this material.
    Sheet(Matter),
    /// Belongs to a solid lump of this name. The flag says whether it can be touched; small
    /// things in a lump need not be.
    Lump(&'static str, bool),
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
    /// One bolt, hinge or latch at a place.
    Pin { a: String, b: String, at: Vec3, strength: f32 },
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
    items: Vec<Item>,
    ways: Vec<Way>,
}

/// One part as it stands now.
#[derive(Clone, Debug, Default)]
pub struct Posed {
    pub points: Vec<Vec3>,
    /// Triangles still there.
    pub tris: Vec<[u32; 3]>,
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
        let clock = std::time::Instant::now();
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
                Some(coarsen(&Sheets { part: vec![0; mesh.tris.len()], points: mesh.points, tris: mesh.tris }, |_| size))
            })
            .collect();
        eprintln!("thinned {:?}", clock.elapsed());
        if std::env::var("QUALITY").is_ok() {
            for (p, c) in items.iter().zip(&coarse) {
                let (Some(c), Role::Sheet(_)) = (c, &p.role) else { continue };
                let mut h: Vec<f32> = c.sheets.tris.iter().map(|t| {
                    let c = t.map(|i| c.sheets.points[i as usize]);
                    let l = c[0].distance(c[1]).max(c[1].distance(c[2])).max(c[2].distance(c[0]));
                    (c[1] - c[0]).cross(c[2] - c[0]).length() / l * 1e3
                }).collect();
                h.sort_unstable_by(f32::total_cmp);
                let mut e: HashMap<(u32, u32), u32> = HashMap::new();
                for t in &c.sheets.tris { for k in 0..3 { let (a, b) = (t[k], t[(k + 1) % 3]); *e.entry((a.min(b), a.max(b))).or_default() += 1; } }
                println!("Q {:26} {:5} tris, height mm least {:.2} tenth {:.1} middle {:.1}; edges with 3+ {}", p.name, h.len(), h[0], h[h.len() / 10], h[h.len() / 2], e.values().filter(|n| **n > 2).count());
            }
        }
        let mut lumps: HashMap<&str, u32> = HashMap::new();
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
        let nodes = |i: usize| -> Vec<u32> {
            let (a, n) = first[i];
            let mut v: Vec<u32> = s.tris[a as usize..(a + n) as usize].iter().flatten().copied().collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let find = |n: &str| *index.get(n).unwrap_or_else(|| panic!("no part called {n}"));
        let made: Vec<Result<Vec<Tie>, String>> = fixes
            .par_iter()
            .map(|f| {
                let (a, b, spots, strength) = match f {
                    Fix::Seam { a, b, reach, pitch, strength } => {
                        let (a, b) = (find(a), find(b));
                        let (tb, n) = first[b];
                        let tris = &s.tris[tb as usize..(tb + n) as usize];
                        let mut near: Vec<(f32, u32)> = nodes(a).into_iter().filter_map(|i| {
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
                    Fix::Pin { a, b, at, strength } => {
                        let (a, b) = (find(a), find(b));
                        let i = nodes(a).into_iter().min_by(|x, y| s.points[*x as usize].distance_squared(*at).total_cmp(&s.points[*y as usize].distance_squared(*at)));
                        (a, b, i.into_iter().collect(), *strength)
                    }
                };
                let (tb, n) = first[b];
                let tris = &s.tris[tb as usize..(tb + n) as usize];
                if spots.is_empty() {
                    let gap = nodes(a).into_iter().filter_map(|i| seat_on(s.points[i as usize], &s.points, tris)).map(|x| x.2.sqrt()).fold(f32::MAX, f32::min);
                    return Err(format!("{} is {:.0} mm away from {}", items[a].name, gap * 1e3, items[b].name));
                }
                // a bracket can bridge a hand's width or two; more than that is a drawing mistake
                if let Fix::Pin { at, .. } = f {
                    let p = s.points[spots[0] as usize];
                    let gap = seat_on(p, &s.points, tris).map_or(f32::MAX, |x| x.2.sqrt());
                    if gap > 0.36 || p.distance(*at) > 0.12 {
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
        assert!(wrong.is_empty(), "joints that do not reach: {wrong:#?}");
        let joints = fixes.iter().zip(&made).flat_map(|(f, m)| {
            let (Fix::Seam { a, b, .. } | Fix::Pin { a, b, .. }) = f;
            std::iter::repeat_n((find(a) as u32, find(b) as u32), m.as_ref().map_or(0, Vec::len))
        }).collect();
        eprintln!("joined {:?}", clock.elapsed());
        s.ties = made.into_iter().flatten().flatten().collect();
        s.velocity = vec![speed; s.points.len()];
        let ways = ways.into_iter().map(|w| w.unwrap_or(Way::Lump(u32::MAX))).collect();
        Self { crash: Crash::new(s), joints, items, ways }
    }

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
        let now = self.crash.points();
        let alive: Vec<bool> = self.crash.state().map(|s| s.0).collect();
        self.items
            .par_iter()
            .zip(&self.ways)
            .with_max_len(1)
            .map(|(p, w)| {
                let sheet = |coarse: &Coarse, points: &std::ops::Range<usize>, first: u32, fine: &[Vec3]| {
                    let points = coarse.carry(fine, &now[points.clone()]);
                    let gone = |i: u32| {
                        let t = coarse.seats[i as usize].tri;
                        t != u32::MAX && !alive[(first + t) as usize]
                    };
                    (points, p.mesh.tris.iter().filter(|t| t.iter().filter(|i| gone(**i)).count() < 2).copied().collect::<Vec<_>>())
                };
                match w {
                    Way::Sheet { points, coarse, first } => {
                        let (points, tris) = sheet(coarse, points, *first, &p.mesh.points);
                        Posed { points, tris }
                    }
                    Way::Rides { on, seats } => {
                        let Way::Sheet { points, coarse, .. } = &self.ways[*on] else { return Posed::default() };
                        let c = Coarse { sheets: coarse.sheets.clone(), seats: seats.clone(), near: vec![] };
                        Posed { points: c.carry(&p.mesh.points, &now[points.clone()]), tris: p.mesh.tris.clone() }
                    }
                    Way::Lump(k) => {
                        let (from, to, q) = self.crash.lump(*k).unwrap_or_default();
                        Posed { points: p.mesh.points.iter().map(|p| to + q * (*p - from)).collect(), tris: p.mesh.tris.clone() }
                    }
                }
            })
            .collect()
    }
}

fn area(s: &Sheets) -> f32 {
    s.tris.iter().map(|t| {
        let c = t.map(|i| s.points[i as usize]);
        (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5
    }).sum()
}
