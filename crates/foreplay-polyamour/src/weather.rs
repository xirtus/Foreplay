// SPDX-License-Identifier: MPL-2.0
//! Ages the stone of a finished building (`foreplay-polyamour::weather`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`weather`] works on any [`BuildingModel`], whatever recipe made it. It looks at every stone where
//! it stands: edges in the open are rounded and chipped, faces lose a few millimetres along their
//! beds, weak blocks more than their neighbours. Joints stay closed behind the worn edge, so an aged
//! building still stands and still comes apart into closed solids.
//!
//! It also notes where dirt belongs, from the building itself: crust in the shelter under ledges,
//! streaks below the places where water drips off, damp at the foot. A material finds the notes in
//! the vertices, see [`Marks`].

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::touch_index::TouchIndex;
use bevy_math::{DMat3, DVec3};
use std::collections::HashMap;

/// How old the stone gets. Lengths in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct Weather {
    pub seed: u64,
    /// 0 is fresh from the mason, 0.4 a cared-for cathedral, 1 a ruin's wall.
    pub amount: f64,
    /// Size of the finest detail.
    pub cell: f64,
    /// Detail gets coarser away from this point, by the distance over 6 m.
    pub eye: Option<DVec3>,
    /// Height of the ground, where damp rises from.
    pub ground: f64,
    /// Size on screen in pixels under which a stone is drawn as it was before.
    pub min_px: f32,
}

impl Default for Weather {
    fn default() -> Self {
        Self {
            seed: 1,
            amount: 0.4,
            cell: 0.028,
            eye: None,
            ground: 0.0,
            min_px: 24.0,
        }
    }
}

/// What the weather left on a vertex. Written into `edge` as 2 + `worn` and into `uv` as
/// `[dirt, damp]`; unaged pieces keep `edge` within 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Marks {
    /// 1 where the old skin has broken off and pale stone shows.
    pub worn: f64,
    pub dirt: f64,
    pub damp: f64,
}

fn dice(k: DVec3, seed: u64) -> f64 {
    let mut h = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k.x as i64 as u64).wrapping_mul(0x8da6_b343)
        ^ (k.y as i64 as u64).wrapping_mul(0xd816_3841_a5a5)
        ^ (k.z as i64 as u64).wrapping_mul(0xcb1a_b31f_1234_5601);
    h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h ^ (h >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Smooth noise from 0 to 1, one bump a unit.
fn noise(p: DVec3, seed: u64) -> f64 {
    let i = p.floor();
    let t = p - i;
    let s = t * t * (DVec3::splat(3.0) - t * 2.0);
    let h = |x: f64, y: f64, z: f64| dice(i + DVec3::new(x, y, z), seed);
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let row = |y: f64, z: f64| mix(h(0.0, y, z), h(1.0, y, z), s.x);
    mix(
        mix(row(0.0, 0.0), row(1.0, 0.0), s.y),
        mix(row(0.0, 1.0), row(1.0, 1.0), s.y),
        s.z,
    )
}

fn ease(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn wears(s: Stuff) -> bool {
    use Stuff::*;
    matches!(
        s,
        Marble
            | Limestone
            | Travertine
            | Sandstone
            | Granite
            | Concrete
            | Brick
            | Terracotta
            | Stucco
            | Adobe
            | Plaster
    )
}

/// Triangles over shared points.
struct Net {
    at: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    /// Triangles that nobody can see.
    shut: Vec<bool>,
}

impl Net {
    fn weld(m: &PieceMesh, to: impl Fn(DVec3) -> DVec3) -> Self {
        let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
        let mut at = Vec::new();
        let of: Vec<u32> = m
            .vertices
            .iter()
            .map(|v| {
                *ids.entry(v.pos.map(|x| (f64::from(x) * 2.0e4).round() as i64))
                    .or_insert_with(|| {
                        at.push(to(DVec3::from(v.pos.map(f64::from))));
                        at.len() as u32 - 1
                    })
            })
            .collect();
        let tris = m
            .indices
            .chunks_exact(3)
            .map(|t| [of[t[0] as usize], of[t[1] as usize], of[t[2] as usize]])
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
            .collect();
        let shut = Vec::new();
        Self { at, tris, shut }
    }
    fn face(&self, t: &[u32; 3]) -> DVec3 {
        let [a, b, c] = t.map(|i| self.at[i as usize]);
        (b - a).cross(c - a)
    }
    /// Edges that stick out and turn by more than about 25 degrees.
    fn ridges(&self) -> Vec<[DVec3; 2]> {
        let mut sides: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (k, t) in self.tris.iter().enumerate() {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                sides.entry((a.min(b), a.max(b))).or_default().push(k);
            }
        }
        let mut out: Vec<((u32, u32), [DVec3; 2])> = sides
            .into_iter()
            .filter_map(|((a, b), s)| {
                let [i, j] = s[..] else { return None };
                let (n, o) = (
                    self.face(&self.tris[i]).normalize_or_zero(),
                    self.face(&self.tris[j]).normalize_or_zero(),
                );
                let far = self.tris[j].iter().find(|k| **k != a && **k != b)?;
                let bent_out = (self.at[*far as usize] - self.at[a as usize]).dot(n) < 0.0;
                (n.dot(o) < 0.905 && bent_out)
                    .then(|| ((a, b), [self.at[a as usize], self.at[b as usize]]))
            })
            .collect();
        out.sort_by_key(|e| e.0);
        out.into_iter().map(|e| e.1).collect()
    }
    /// Halves every edge that `long` finds too long, until none is left.
    fn refine(&mut self, most: usize, long: &dyn Fn(DVec3, DVec3, bool) -> bool) {
        for _ in 0..12 {
            let mut half: HashMap<(u32, u32), Option<u32>> = HashMap::new();
            let mut seen: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
            for (t, shut) in self.tris.iter().zip(&self.shut) {
                if !shut {
                    seen.extend(
                        [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
                            .map(|(a, b)| (a.min(b), a.max(b))),
                    );
                }
            }
            let mut cut = |at: &mut Vec<DVec3>, a: u32, b: u32| -> Option<u32> {
                *half.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (p, q) = (at[a.min(b) as usize], at[a.max(b) as usize]);
                    long(p, q, seen.contains(&(a.min(b), a.max(b)))).then(|| {
                        at.push((p + q) * 0.5);
                        at.len() as u32 - 1
                    })
                })
            };
            let was = self.tris.len();
            let mut out = Vec::with_capacity(was * 2);
            let mut shut = Vec::with_capacity(was * 2);
            for (t, dark) in std::mem::take(&mut self.tris)
                .into_iter()
                .zip(std::mem::take(&mut self.shut))
            {
                let [a, b, c] = t;
                let m = [
                    cut(&mut self.at, a, b),
                    cut(&mut self.at, b, c),
                    cut(&mut self.at, c, a),
                ];
                match m {
                    [None, None, None] => out.push(t),
                    [Some(x), Some(y), Some(z)] => {
                        out.extend([[a, x, z], [x, b, y], [z, y, c], [x, y, z]])
                    }
                    _ => {
                        // turned so that the first edge is cut and the last is not
                        let k = (0..3)
                            .find(|k| m[*k].is_some() && m[(k + 2) % 3].is_none())
                            .unwrap_or(0);
                        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                        match (m[k], m[(k + 1) % 3]) {
                            (Some(x), Some(y)) => out.extend([[x, b, y], [a, x, y], [a, y, c]]),
                            (Some(x), None) => out.extend([[a, x, c], [x, b, c]]),
                            _ => out.push(t),
                        }
                    }
                }
                shut.resize(out.len(), dark);
            }
            (self.tris, self.shut) = (out, shut);
            if self.tris.len() == was || self.tris.len() > most {
                break;
            }
        }
    }
}

/// Distance to the nearest of some segments, up to `far`.
struct Ridges {
    cells: HashMap<[i32; 3], Vec<u32>>,
    all: Vec<[DVec3; 2]>,
    far: f64,
}

impl Ridges {
    fn new(all: Vec<[DVec3; 2]>, far: f64) -> Self {
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (k, [a, b]) in all.iter().enumerate() {
            let n = (a.distance(*b) / (far * 0.5)).ceil().max(1.0) as u32;
            let mut last = Vec::new();
            for i in 0..=n {
                let c = (a.lerp(*b, f64::from(i) / f64::from(n)) / far)
                    .floor()
                    .as_ivec3();
                for x in -1..=1 {
                    for y in -1..=1 {
                        for z in -1..=1 {
                            let q = [c.x + x, c.y + y, c.z + z];
                            if !last.contains(&q) {
                                last.push(q);
                                cells.entry(q).or_default().push(k as u32);
                            }
                        }
                    }
                }
                if last.len() > 200 {
                    last.drain(..100);
                }
            }
        }
        Self { cells, all, far }
    }
    fn near(&self, p: DVec3) -> f64 {
        let c = (p / self.far).floor().as_ivec3();
        self.cells
            .get(&[c.x, c.y, c.z])
            .into_iter()
            .flatten()
            .fold(self.far, |d, k| {
                let [a, b] = self.all[*k as usize];
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
                d.min(p.distance(a + ab * t))
            })
    }
}

/// Rounding and chips reach this far from an edge.
const REACH: f64 = 0.10;

struct Aged {
    piece: usize,
    mid: DVec3,
    mesh: PieceMesh,
}

fn age(m: &BuildingModel, k: usize, touch: &TouchIndex, w: &Weather) -> Option<Aged> {
    let p = &m.pieces[k];
    let shape = &m.shapes[p.shape as usize];
    let mesh = &shape.lods.first()?.mesh;
    // carvings keep the mason's hand
    if mesh.indices.len() / 3 > 5000 {
        return None;
    }
    let to = |q: DVec3| {
        DVec3::from([0, 1, 2].map(|r| {
            f64::from(p.m[r][0]) * q.x
                + f64::from(p.m[r][1]) * q.y
                + f64::from(p.m[r][2]) * q.z
                + f64::from(p.m[r][3])
        }))
    };
    let mut net = Net::weld(mesh, to);
    let (lo, hi) = net
        .at
        .iter()
        .fold((DVec3::MAX, DVec3::MIN), |(l, h), q| (l.min(*q), h.max(*q)));
    let mid = (lo + hi) * 0.5;
    let least = (hi - lo).min_element();
    let ridges = Ridges::new(net.ridges(), REACH);
    let coarse = w.eye.map_or(1.0, |e| (mid.distance(e) / 6.0).max(1.0));
    let fine = w.cell * coarse;
    {
        net.shut = net
            .tris
            .iter()
            .map(|t| {
                let n = net.face(t).normalize_or_zero();
                let q = t.map(|i| net.at[i as usize]);
                [
                    [4.0, 1.0, 1.0],
                    [1.0, 4.0, 1.0],
                    [1.0, 1.0, 4.0],
                    [2.0, 2.0, 2.0],
                    [3.0, 3.0, 0.4],
                    [0.4, 3.0, 3.0],
                    [3.0, 0.4, 3.0],
                ]
                .iter()
                .all(|k| {
                    touch
                        .ray(
                            (q[0] * k[0] + q[1] * k[1] + q[2] * k[2]) / (k[0] + k[1] + k[2])
                                + n * 0.003,
                            n,
                            0.05,
                        )
                        .is_some()
                })
            })
            .collect();
        net.refine(16_000, &|a, b, seen| {
            let (l, q) = (a.distance(b), (a + b) * 0.5);
            if l <= fine {
                return false;
            }
            let d = ridges.near(q);
            if !seen {
                return d < 0.04 && l > fine * 3.0;
            }
            l > if d < 0.035 {
                fine
            } else if d < REACH * 0.95 {
                fine * 1.7
            } else {
                fine * 3.2
            }
        });
    }
    if !net.shut.is_empty() && net.shut.iter().all(|s| *s) {
        return None;
    }
    let mut n = vec![DVec3::ZERO; net.at.len()];
    for t in &net.tris {
        let f = net.face(t);
        t.iter().for_each(|i| n[*i as usize] += f);
    }
    // some blocks come from a softer bed
    let own = dice(mid * 97.0, w.seed);
    let weak = 0.55 + 0.9 * own + 1.6 * ease(0.90, 0.99, own);
    let shift = DVec3::new(own * 91.0, own * 37.0, own * 53.0);
    let room = (least * 0.16).min(0.05);
    let mut marks = vec![Marks::default(); net.at.len()];
    let was = net.at.clone();
    for i in 0..was.len() {
        let (q, n) = (was[i], n[i].normalize_or_zero());
        if n == DVec3::ZERO {
            continue;
        }
        let d = ridges.near(q);
        let open = touch.ray(q + n * 0.003, n, 0.035).is_none();
        let high = q.y - w.ground;
        // splashing rain and rising salt gnaw at the foot
        let a = w.amount * weak * (1.0 + 0.9 * ease(1.6, 0.2, high));
        let r = (0.010 + 0.030 * a) * (0.45 + 1.1 * noise(q * 2.3 + shift, w.seed ^ 3));
        let mut lost = if d < r {
            (r - d).powi(2) / (1.6 * r)
        } else {
            0.0
        };
        // chips: broken places along the edges
        let spot = ease(
            0.72 - 0.16 * a.min(1.0),
            0.86 - 0.12 * a.min(1.0),
            noise(q * 4.3 + shift, w.seed ^ 5),
        );
        let size = 0.035 + 0.05 * noise(q * 1.7, w.seed ^ 7);
        let mut worn = 0.0;
        if spot > 0.0 && d < size {
            let rough = 0.75 + 0.5 * noise(q * 31.0, w.seed ^ 9);
            lost += spot * (0.35 + 0.65 * a.min(1.4)) * 0.030 * (1.0 - d / size).powf(1.3) * rough;
            worn = spot * (1.0 - d / size);
        }
        if open {
            let u = q + shift;
            let bed = noise(
                DVec3::new(
                    u.x * 0.9,
                    u.y * 17.0 + noise(u * 1.4, w.seed) * 2.0,
                    u.z * 0.9,
                ),
                w.seed ^ 11,
            );
            let broad = noise(u * 2.6, w.seed ^ 13);
            let pits = ease(0.70, 0.84, noise(u * 21.0, w.seed ^ 15)) * ease(0.35, 0.7, broad);
            lost += a * (0.007 * bed * broad + 0.006 * broad + 0.007 * pits);
            // a weak block lies back behind its neighbours, most in its middle
            lost += w.amount * ease(0.88, 0.98, own) * 0.022 * ease(0.0, REACH, d) * (0.5 + broad);
        } else {
            // the joint stays closed behind the worn edge
            lost *= ease(0.05, 0.02, d);
        }
        net.at[i] = q - n * lost.min(room);
        let flat = 1.0 - n.y.abs();
        let from = q + n * 0.03;
        let mut dirt: f64 = 0.0;
        if open || d < 0.02 {
            let near = 1.0 - touch.open(from, n, 7, 0.35);
            dirt = 0.55 * ease(0.15, 0.75, near);
            let across = DVec3::new(q.x, 0.0, q.z);
            let run = |f: f64, s: u64| noise(across * f + DVec3::Y * q.y * 0.22, w.seed ^ s);
            if flat > 0.3 {
                if let Some(t) = touch.ray(from, (DVec3::Y + n * 0.04).normalize(), 5.0) {
                    // black crust where no rain comes, then the streaks of what drips off
                    let shelter = (-t.t / (0.10 + 0.22 * noise(across * 3.0, w.seed ^ 21))).exp();
                    let streak = ease(0.50, 0.74, 0.65 * run(9.0, 23) + 0.35 * run(23.0, 25))
                        * (-t.t / (0.7 + 2.2 * run(5.0, 27))).exp();
                    dirt = dirt.max(0.85 * shelter).max(0.80 * streak);
                } else {
                    dirt = dirt.max(0.35 * ease(0.62, 0.80, run(6.0, 29)));
                }
            } else if n.y > 0.0 {
                dirt = dirt.max(0.55 * ease(0.35, 0.65, noise(q * 3.1, w.seed ^ 31)));
            } else {
                dirt = dirt.max(0.75);
            }
        }
        let rise = 0.35 + 0.9 * noise(DVec3::new(q.x * 0.8, 0.0, q.z * 0.8), w.seed ^ 33);
        marks[i] = Marks {
            worn: worn.clamp(0.0, 1.0),
            dirt: (dirt * (0.45 + w.amount)).clamp(0.0, 1.0),
            damp: ease(rise, 0.0, high),
        };
    }
    Some(Aged {
        piece: k,
        mid,
        mesh: dress(&net, &marks, mid),
    })
}

/// Back to a mesh: smooth over gentle turns, sharp over steep ones.
fn dress(net: &Net, marks: &[Marks], mid: DVec3) -> PieceMesh {
    let faces: Vec<DVec3> = net.tris.iter().map(|t| net.face(t)).collect();
    let mut round: Vec<Vec<u32>> = vec![Vec::new(); net.at.len()];
    for (k, t) in net.tris.iter().enumerate() {
        t.iter().for_each(|i| round[*i as usize].push(k as u32));
    }
    let mut m = PieceMesh::default();
    let mut ids: HashMap<(u32, [i16; 3]), u32> = HashMap::new();
    for (k, t) in net.tris.iter().enumerate() {
        let own = faces[k].normalize_or_zero();
        for &i in t {
            let n = round[i as usize]
                .iter()
                .map(|f| faces[*f as usize])
                .filter(|f| f.normalize_or_zero().dot(own) > 0.70)
                .sum::<DVec3>()
                .normalize_or(own);
            let key = (i, n.to_array().map(|x| (x * 400.0).round() as i16));
            let id = *ids.entry(key).or_insert_with(|| {
                let w = marks[i as usize];
                m.vertices.push(PieceVertex {
                    pos: (net.at[i as usize] - mid).as_vec3().to_array(),
                    normal: n.as_vec3().to_array(),
                    uv: [w.dirt as f32, w.damp as f32],
                    edge: 2.0 + w.worn as f32,
                });
                m.vertices.len() as u32 - 1
            });
            m.indices.push(id);
        }
    }
    m
}

/// Ages the stones whose middle lies between `lo` and `hi`. Returns how many. The far look of a
/// stone stays what it was; carvings of more than 5000 triangles are left alone.
pub fn weather(m: &mut BuildingModel, lo: DVec3, hi: DVec3, w: &Weather) -> usize {
    let boxes = m.boxes();
    let jobs: Vec<usize> = (0..m.pieces.len())
        .filter(|k| {
            let b = &boxes[*k];
            wears(b.stuff)
                && b.center.cmpge(lo).all()
                && b.center.cmple(hi).all()
                && b.half.min_element() > 0.012
        })
        .collect();
    if jobs.is_empty() || w.amount <= 0.0 {
        return 0;
    }
    let touch = TouchIndex::new(
        m,
        lo - DVec3::splat(1.0),
        hi + DVec3::new(1.0, 5.0, 1.0),
        0.2,
    );
    let n = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let mut aged: Vec<Aged> = std::thread::scope(|sc| {
        let hands: Vec<_> = (0..n)
            .map(|h| {
                let (jobs, touch, m) = (&jobs, &touch, &*m);
                sc.spawn(move || {
                    jobs.iter()
                        .skip(h)
                        .step_by(n)
                        .filter_map(|k| age(m, *k, touch, w))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    aged.sort_by_key(|a| a.piece);
    let count = aged.len();
    for a in aged {
        let p = m.pieces[a.piece];
        // the old look, turned into the new frame, for the distance
        let shape = &m.shapes[p.shape as usize];
        let t = DMat3::from_cols_array(
            &[0, 1, 2]
                .map(|c| [0, 1, 2].map(|r| f64::from(p.m[r][c])))
                .concat()
                .try_into()
                .unwrap_or([0.0; 9]),
        );
        let at = DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][3])));
        let turn = t.inverse().transpose();
        let mut far = shape
            .lods
            .last()
            .map(|l| l.mesh.clone())
            .unwrap_or_default();
        for v in &mut far.vertices {
            v.pos = (t * DVec3::from(v.pos.map(f64::from)) + at - a.mid)
                .as_vec3()
                .to_array();
            v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
                .normalize_or(DVec3::Y)
                .as_vec3()
                .to_array();
        }
        if t.determinant() < 0.0 {
            far.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        }
        let stuff = shape.stuff;
        let id = m.shape_lods(
            vec![
                PieceLod {
                    mesh: a.mesh,
                    min_px: w.min_px,
                },
                PieceLod {
                    mesh: far,
                    min_px: 0.0,
                },
            ],
            stuff,
        );
        let q = &mut m.pieces[a.piece];
        q.shape = id;
        q.m = [0, 1, 2].map(|r| {
            let mut row = [0.0; 4];
            row[r] = 1.0;
            row[3] = a.mid[r] as f32;
            row
        });
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_contacts::{contacts, open_edges, volume};

    /// Two courses of three blocks under a ledge.
    fn wall() -> BuildingModel {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        for j in 0..2 {
            for i in 0..3 {
                let at = DVec3::new(f64::from(i) * 0.8, f64::from(j) * 0.5, 0.0);
                m.block(at, at + DVec3::new(0.8, 0.5, 0.6), 0.0, Stuff::Limestone);
            }
        }
        m.block(
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(2.4, 1.2, 0.9),
            0.01,
            Stuff::Limestone,
        );
        m
    }

    #[test]
    fn old_stones_are_worn_closed_and_still_touch() {
        let fresh = wall();
        let mut old = fresh.clone();
        assert_eq!(
            weather(
                &mut old,
                DVec3::splat(-1.0),
                DVec3::splat(3.0),
                &Weather::default()
            ),
            7
        );
        let all = |m: &BuildingModel| {
            m.pieces
                .iter()
                .map(|p| volume(&m.shapes[p.shape as usize]))
                .sum::<f64>()
        };
        let lost = 1.0 - all(&old) / all(&fresh);
        assert!((0.002..0.05).contains(&lost), "{lost} of the stone is gone");
        assert!(
            old.pieces
                .iter()
                .all(|p| open_edges(&old.shapes[p.shape as usize]) == 0)
        );
        let pairs = |m: &BuildingModel| {
            let mut v: Vec<_> = contacts(m, 0.004)
                .iter()
                .map(|c| (c.a.min(c.b), c.a.max(c.b)))
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        for p in [(0, 1), (0, 3), (3, 6)] {
            assert!(pairs(&old).contains(&p), "{p:?} still touch");
        }
        // dirt gathers under the ledge, damp at the foot
        let mean = |m: &BuildingModel, k: usize, f: &dyn Fn(&PieceVertex) -> f32| {
            let v = &m.shapes[m.pieces[k].shape as usize].lods[0].mesh.vertices;
            let v: Vec<_> = v.iter().filter(|v| v.normal[2] > 0.8).collect();
            v.iter().map(|v| f(v)).sum::<f32>() / v.len() as f32
        };
        assert!(mean(&old, 1, &|v| v.uv[1]) > mean(&old, 4, &|v| v.uv[1]) + 0.1);
        assert!(mean(&old, 4, &|v| v.uv[0]) > mean(&old, 1, &|v| v.uv[0]));
        let mut again = fresh;
        weather(
            &mut again,
            DVec3::splat(-1.0),
            DVec3::splat(3.0),
            &Weather::default(),
        );
        assert_eq!(old, again);
    }
}
