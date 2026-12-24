// SPDX-License-Identifier: MPL-2.0
//! From a finished grid to what a game draws and swims round.

use bevy_math::Vec3;
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::{Soup, coarser, coarser_held, nets};
use foreplay_quarry::{GroundGrid, Lod, Vertex, seat};

/// A finished piece of reef. Its origin is on the sea floor, near the middle of its foot.
#[derive(Clone, Debug)]
pub struct Piece {
    /// Number for `ReefAt::kind` in the look.
    pub kind: u32,
    /// Finest first. `uv.x` depends on the kind, `uv.y` is the share of the open water above
    /// that the point sees, and `aux` how open its close surroundings are.
    pub lods: Vec<Lod>,
    /// Signed distance along the sea floor to the piece, metres: negative under it.
    pub footprint: GroundGrid,
    /// Height of its top above the sea floor, `NO_ROCK` beside it.
    pub top: GroundGrid,
    /// Signed distance in open water, metres, on a coarse grid: keep swimmers and fish out of the
    /// rock with it, and let them through an arch.
    pub solid: Grid,
    /// Largest distance of a vertex from the origin.
    pub reach: f32,
}

/// Turn air that has no way out into rock, so there are no unseen skins inside.
pub(crate) fn fill_voids(g: &mut Grid) {
    let [nx, ny, nz] = g.n;
    let mut seen = vec![false; g.v.len()];
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(k) = stack.pop() {
        let (x, y, z) = (k % nx, k / nx % ny, k / (nx * ny));
        let mut go = |ok: bool, q: usize| {
            if ok && !seen[q] && g.v[q] >= 0.0 {
                seen[q] = true;
                stack.push(q);
            }
        };
        go(x > 0, k.wrapping_sub(1));
        go(x + 1 < nx, k + 1);
        go(y > 0, k.wrapping_sub(nx));
        go(y + 1 < ny, k + nx);
        go(z > 0, k.wrapping_sub(nx * ny));
        go(z + 1 < nz, k + nx * ny);
    }
    for (v, s) in g.v.iter_mut().zip(seen) {
        if *v >= 0.0 && !s {
            *v = -*v - 1e-6;
        }
    }
}

/// True distances from a grid whose sign is right but whose values are only good near the skin.
#[must_use]
pub fn distances(g: &Grid) -> Grid {
    let [nx, ny, nz] = g.n;
    let far = 1.0e6;
    let mut d: Vec<f32> =
        g.v.iter()
            .map(|v| if v.abs() < g.h { v.abs() } else { far })
            .collect();
    // two sweeps through the 26 neighbours
    let near: Vec<([isize; 3], f32)> = (0..27)
        .map(|k| [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1])
        .filter(|c| c[0] + 3 * c[1] + 9 * c[2] < 0)
        .map(|c| {
            (
                c,
                g.h * ((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) as f32).sqrt(),
            )
        })
        .collect();
    for back in [false, true] {
        for i in 0..d.len() {
            let i = if back { d.len() - 1 - i } else { i };
            let c = [i % nx, i / nx % ny, i / (nx * ny)].map(|v| v as isize);
            for (o, w) in &near {
                let s = if back { -1 } else { 1 };
                let q = [c[0] + s * o[0], c[1] + s * o[1], c[2] + s * o[2]];
                if q[0] < 0
                    || q[1] < 0
                    || q[2] < 0
                    || q[0] >= nx as isize
                    || q[1] >= ny as isize
                    || q[2] >= nz as isize
                {
                    continue;
                }
                let k = q[0] as usize + nx * (q[1] as usize + ny * q[2] as usize);
                d[i] = d[i].min(d[k] + w);
            }
        }
    }
    Grid {
        v: d.iter()
            .zip(&g.v)
            .map(|(d, v)| if *v < 0.0 { -d } else { *d })
            .collect(),
        ..g.clone()
    }
}

/// Share of the light from above that reaches a point on the skin, 0..1.
fn skylight(solid: &Grid, p: Vec3, n: Vec3, from: f32, far: f32) -> f32 {
    let (mut got, mut all) = (0.0, 0.0);
    for i in 0..18 {
        // even over the upper half, more weight to straight up, as light under water has
        let t = (i as f32 + 0.5) / 18.0;
        let a = i as f32 * 2.399_963;
        let y = 0.12 + 0.88 * t;
        let r = (1.0 - y * y).sqrt();
        let d = Vec3::new(r * libm::cosf(a), y, r * libm::sinf(a));
        let w = y * y;
        all += w;
        if n.dot(d) <= 0.0 {
            continue;
        }
        let mut s = from;
        let mut free = 1.0f32;
        while s < far {
            let e = solid.sample(p + n * from + d * s);
            free = free.min(0.5 + e * 2.5 / (s + from));
            if free <= 0.0 {
                break;
            }
            s += e.abs().max(solid.h * 0.7);
        }
        got += w * free.clamp(0.0, 1.0);
    }
    got / all
}

/// Light and shelter round a piece, for the channels of its vertices.
pub(crate) struct Surroundings<'a> {
    g: &'a Grid,
    rough: &'a Grid,
    near: Vec<f32>,
    mid: Vec<f32>,
    l: f32,
}

impl<'a> Surroundings<'a> {
    /// `rough` holds true distances of the same thing, on cells that may be wider.
    pub(crate) fn new(g: &'a Grid, rough: &'a Grid, l: f32) -> Self {
        Self {
            near: g.solid((l * 0.008).max(g.h * 1.6)),
            mid: g.solid(l * 0.035),
            g,
            rough,
            l,
        }
    }
    pub(crate) fn vertex(&self, p: Vec3, n: Vec3, own: f32) -> Vertex {
        let shut = |f: &[f32]| 1.0 - (self.g.sample_of(f, p) - 0.5).max(0.0) * 2.0;
        Vertex {
            pos: p.to_array(),
            normal: n.to_array(),
            uv: [
                own.clamp(0.0, 1.0),
                skylight(self.rough, p, n, self.rough.h * 1.1, self.l),
            ],
            aux: (shut(&self.near) * shut(&self.mid)).clamp(0.0, 1.0),
        }
    }
}

/// [`coarser`] for a large skin: slabs are thinned side by side with their seams held, then the
/// whole once more.
fn thin_out(m: &Soup, target: usize, far: f32) -> Vec<Soup> {
    const SLABS: usize = 4;
    let count = m.i.len() / 3;
    if count < 4 * target {
        return coarser(m, &[target], far);
    }
    let (lo, hi) =
        m.p.iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
                (a.min(*p), b.max(*p))
            });
    let axis = if hi.x - lo.x > hi.z - lo.z { 0 } else { 2 };
    let mid = |t: &[u32]| t.iter().map(|i| m.p[*i as usize][axis]).sum::<f32>();
    let mut order: Vec<f32> = m.i.chunks_exact(3).map(mid).collect();
    order.sort_unstable_by(f32::total_cmp);
    let cuts: Vec<f32> = (1..SLABS).map(|k| order[k * count / SLABS]).collect();
    let slab = |t: &[u32]| cuts.iter().filter(|c| mid(t) >= **c).count();
    // the slabs a vertex belongs to, one bit each
    let mut owners = vec![0u8; m.p.len()];
    for t in m.i.chunks_exact(3) {
        for i in t {
            owners[*i as usize] |= 1 << slab(t);
        }
    }
    let parts: Vec<Soup> = std::thread::scope(|scope| {
        let work: Vec<_> = (0..SLABS)
            .map(|k| {
                let (owners, slab) = (&owners, &slab);
                scope.spawn(move || {
                    let mut to = vec![u32::MAX; m.p.len()];
                    let mut s = Soup::default();
                    let mut held = Vec::new();
                    for t in m.i.chunks_exact(3).filter(|t| slab(t) == k) {
                        for i in t {
                            let i = *i as usize;
                            if to[i] == u32::MAX {
                                to[i] = s.p.len() as u32;
                                s.p.push(m.p[i]);
                                held.push(owners[i].count_ones() > 1);
                            }
                            s.i.push(to[i]);
                        }
                    }
                    let goal = target * 3 / 2 / SLABS + held.iter().filter(|h| **h).count();
                    coarser_held(&s, &[goal], far, &held).pop().unwrap_or(s)
                })
            })
            .collect();
        work.into_iter()
            .map(|w| w.join().expect("thinning"))
            .collect()
    });
    // Sew them together again: held vertices have kept their exact places.
    let mut seen = std::collections::HashMap::new();
    let mut whole = Soup::default();
    for s in parts {
        for i in s.i {
            let p = s.p[i as usize];
            let k = *seen
                .entry(p.to_array().map(f32::to_bits))
                .or_insert_with(|| {
                    whole.p.push(p);
                    whole.p.len() as u32 - 1
                });
            whole.i.push(k);
        }
    }
    coarser(&whole, &[target], far)
}

/// Mesh the grid at each number of triangles, finest first, and work out the light.
/// `own` gives `uv.x` at a point of the skin. `thin` keeps slender branches at every level.
pub(crate) fn finish(
    g: &Grid,
    kind: u32,
    targets: &[usize],
    thin: bool,
    own: &(dyn Fn(Vec3) -> f32 + Sync),
) -> Piece {
    let (lo, hi) = g.bounds();
    let l = (hi - lo).max_element();
    let fine = nets(g);
    let mut wide = g.third();
    wide.close();
    let rough = distances(&wide);
    let mut soups = if fine.i.len() / 3 <= targets[0] {
        Vec::new()
    } else {
        thin_out(&fine, targets[0], l * 0.01)
    };
    if soups.is_empty() {
        soups.push(fine);
    }
    let mut targets = targets;
    if thin {
        // Branches would melt away on wider cells, and they have no tunnels: thin the skin itself.
        let more = coarser(&soups[0], &targets[1..], l * 0.05);
        soups.extend(more);
        targets = &targets[soups.len() - 1..];
    }
    // From further off nobody sees the holes, and their tunnels would only be in the way:
    // each next level is cut from a blurred, wider grid and swollen back to the same volume.
    let full = soups[0].volume();
    for (i, target) in targets[1..].iter().enumerate() {
        if i > 0 {
            wide = wide.third();
        }
        let s = wide.solid(wide.h * 1.3);
        let mut soft = Grid {
            v: s.iter().map(|s| (0.5 - s) * 3.0 * wide.h).collect(),
            ..wide.clone()
        };
        fill_voids(&mut soft);
        soft.close();
        let thin = nets(&soft);
        let swell = (full - thin.volume()) / thin.area().max(1e-6);
        for d in &mut soft.v {
            *d -= swell.clamp(-wide.h, wide.h);
        }
        soft.close();
        let m = nets(&soft);
        if m.i.len() / 3 <= *target {
            soups.push(m);
        } else {
            soups.extend(coarser(&m, &[*target], l * 0.08));
        }
    }

    let air = Surroundings::new(g, &rough, l);
    let dress = |s: &Soup| {
        let n = s.normals();
        let mut vertices = vec![Vertex::default(); s.p.len()];
        layers(&mut vertices, 1, |i, v| {
            v[0] = air.vertex(s.p[i], n[i], own(s.p[i]));
        });
        Lod {
            vertices,
            indices: s.i.clone(),
        }
    };
    let (footprint, top) = seat(g, l);
    Piece {
        kind,
        reach: soups[0].p.iter().fold(0.0, |m, p| m.max(p.length())),
        lods: soups.iter().map(dress).collect(),
        footprint,
        top,
        solid: rough,
    }
}
