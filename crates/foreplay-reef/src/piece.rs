// SPDX-License-Identifier: MPL-2.0
//! From a finished grid to what a game draws and swims round.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use bevy_math::Vec3;
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::{Soup, coarser_held, nets};
use foreplay_quarry::{GroundGrid, Lod, Vertex, seat};

/// Non-cryptographic hash for internal edge/cell/vertex maps (replaces SipHash overhead).
#[derive(Default)]
pub(crate) struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0 ^ u64::from(i as u32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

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
    let slice = nx * ny;
    let mut seen = vec![false; g.v.len()];
    let mut stack = Vec::with_capacity(slice.min(4096));
    stack.push((0usize, 0usize, 0usize, 0usize));
    seen[0] = true;
    while let Some((x, y, z, k)) = stack.pop() {
        let mut go = |ok: bool, nx_: usize, ny_: usize, nz_: usize, q: usize| {
            if ok && !seen[q] && g.v[q] >= 0.0 {
                seen[q] = true;
                stack.push((nx_, ny_, nz_, q));
            }
        };
        go(x > 0, x.wrapping_sub(1), y, z, k.wrapping_sub(1));
        go(x + 1 < nx, x + 1, y, z, k + 1);
        go(y > 0, x, y.wrapping_sub(1), z, k.wrapping_sub(nx));
        go(y + 1 < ny, x, y + 1, z, k + nx);
        go(z > 0, x, y, z.wrapping_sub(1), k.wrapping_sub(slice));
        go(z + 1 < nz, x, y, z + 1, k + slice);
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
    let slice = nx * ny;
    let far = 1.0e6;
    let mut d: Vec<f32> = g
        .v
        .iter()
        .map(|v| if v.abs() < g.h { v.abs() } else { far })
        .collect();
    // Precompute the 13 forward/backward chamfer neighbor offsets and exact weights.
    let mut near = [([0isize; 3], 0.0f32); 13];
    let mut m = 0usize;
    for k in 0..27 {
        let c = [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1];
        if c[0] + 3 * c[1] + 9 * c[2] < 0 {
            near[m] = (
                c,
                g.h * ((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) as f32).sqrt(),
            );
            m += 1;
        }
    }
    let off_fwd: [(isize, f32); 13] =
        near.map(|(o, w)| (o[0] + nx as isize * (o[1] + ny as isize * o[2]), w));
    let off_bwd: [(isize, f32); 13] = off_fwd.map(|(off, w)| (-off, w));

    // Forward pass: border rows checked, interior uses direct stride offsets with 0 divisions.
    let (nxi, nyi, nzi) = (nx as isize, ny as isize, nz as isize);
    for z in 0..nz {
        let z_ok = z > 0 && z + 1 < nz;
        let zb = z * slice;
        for y in 0..ny {
            let y_ok = y > 0 && y + 1 < ny;
            let row = zb + y * nx;
            if z_ok && y_ok && nx >= 3 {
                let i0 = row;
                let mut best0 = d[i0];
                for &(o, w) in &near {
                    let qx = o[0];
                    if qx >= 0 {
                        let q = (qx + nxi * ((y as isize + o[1]) + nyi * (z as isize + o[2]))) as usize;
                        best0 = best0.min(d[q] + w);
                    }
                }
                d[i0] = best0;
                for i in row + 1..row + nx - 1 {
                    let mut best = d[i];
                    for &(off, w) in &off_fwd {
                        let q = (i as isize + off) as usize;
                        best = best.min(d[q] + w);
                    }
                    d[i] = best;
                }
                let ix = row + nx - 1;
                let mut bestx = d[ix];
                for &(o, w) in &near {
                    let qx = nxi - 1 + o[0];
                    if qx < nxi {
                        let q = (qx + nxi * ((y as isize + o[1]) + nyi * (z as isize + o[2]))) as usize;
                        bestx = bestx.min(d[q] + w);
                    }
                }
                d[ix] = bestx;
            } else {
                for x in 0..nx {
                    let i = row + x;
                    let mut best = d[i];
                    for &(o, w) in &near {
                        let (qx, qy, qz) = (x as isize + o[0], y as isize + o[1], z as isize + o[2]);
                        if qx >= 0 && qy >= 0 && qz >= 0 && qx < nxi && qy < nyi && qz < nzi {
                            let q = (qx + nxi * (qy + nyi * qz)) as usize;
                            best = best.min(d[q] + w);
                        }
                    }
                    d[i] = best;
                }
            }
        }
    }

    // Backward pass: exact reverse order matching original chamfer sweep.
    for z in (0..nz).rev() {
        let z_ok = z > 0 && z + 1 < nz;
        let zb = z * slice;
        for y in (0..ny).rev() {
            let y_ok = y > 0 && y + 1 < ny;
            let row = zb + y * nx;
            if z_ok && y_ok && nx >= 3 {
                let ix = row + nx - 1;
                let mut bestx = d[ix];
                for &(o, w) in &near {
                    let qx = nxi - 1 - o[0];
                    if qx < nxi {
                        let q = (qx + nxi * ((y as isize - o[1]) + nyi * (z as isize - o[2]))) as usize;
                        bestx = bestx.min(d[q] + w);
                    }
                }
                d[ix] = bestx;
                for i in (row + 1..row + nx - 1).rev() {
                    let mut best = d[i];
                    for &(off, w) in &off_bwd {
                        let q = (i as isize + off) as usize;
                        best = best.min(d[q] + w);
                    }
                    d[i] = best;
                }
                let i0 = row;
                let mut best0 = d[i0];
                for &(o, w) in &near {
                    let qx = -o[0];
                    if qx >= 0 {
                        let q = (qx + nxi * ((y as isize - o[1]) + nyi * (z as isize - o[2]))) as usize;
                        best0 = best0.min(d[q] + w);
                    }
                }
                d[i0] = best0;
            } else {
                for x in (0..nx).rev() {
                    let i = row + x;
                    let mut best = d[i];
                    for &(o, w) in &near {
                        let (qx, qy, qz) = (x as isize - o[0], y as isize - o[1], z as isize - o[2]);
                        if qx >= 0 && qy >= 0 && qz >= 0 && qx < nxi && qy < nyi && qz < nzi {
                            let q = (qx + nxi * (qy + nyi * qz)) as usize;
                            best = best.min(d[q] + w);
                        }
                    }
                    d[i] = best;
                }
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

fn sky_rays() -> &'static ([(Vec3, f32); 18], f32) {
    static RAYS: OnceLock<([(Vec3, f32); 18], f32)> = OnceLock::new();
    RAYS.get_or_init(|| {
        let mut all = 0.0f32;
        let mut arr = [(Vec3::ZERO, 0.0f32); 18];
        for (i, slot) in arr.iter_mut().enumerate() {
            let t = (i as f32 + 0.5) / 18.0;
            let a = i as f32 * 2.399_963;
            let y = 0.12 + 0.88 * t;
            let r = (1.0 - y * y).sqrt();
            let w = y * y;
            all += w;
            *slot = (Vec3::new(r * libm::cosf(a), y, r * libm::sinf(a)), w);
        }
        (arr, 1.0 / all)
    })
}

/// Share of the light from above that reaches a point on the skin, 0..1.
fn skylight(solid: &Grid, p: Vec3, n: Vec3, from: f32, far: f32) -> f32 {
    let (rays, inv_all) = sky_rays();
    let origin = p + n * from;
    let step_min = solid.h * 0.7;
    let mut got = 0.0f32;
    for &(d, w) in rays {
        if n.dot(d) <= 0.0 {
            continue;
        }
        let mut s = from;
        let mut free = 1.0f32;
        while s < far {
            let e = solid.sample(origin + d * s);
            free = free.min(0.5 + e * 2.5 / (s + from));
            if free <= 0.0 {
                break;
            }
            s += e.abs().max(step_min);
        }
        got += w * free.clamp(0.0, 1.0);
    }
    got * inv_all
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

/// One parallel slab thinning pass: cuts `m` into `slabs` slices along `axis`, decimates each
/// slab with seam vertices held, and welds the surviving seams back into a closed mesh.
fn thin_pass(m: &Soup, axis: usize, slabs: usize, goal_total: usize, far: f32) -> Soup {
    let count = m.i.len() / 3;
    let mid = |t: &[u32]| t.iter().map(|i| m.p[*i as usize][axis]).sum::<f32>();
    let mut order: Vec<f32> = m.i.chunks_exact(3).map(mid).collect();
    order.sort_unstable_by(f32::total_cmp);
    let cuts: Vec<f32> = (1..slabs).map(|k| order[k * count / slabs]).collect();
    let slab = |t: &[u32]| cuts.iter().filter(|c| mid(t) >= **c).count();
    let mut owners = vec![0u16; m.p.len()];
    for t in m.i.chunks_exact(3) {
        let bit = 1u16 << slab(t);
        for i in t {
            owners[*i as usize] |= bit;
        }
    }
    let parts: Vec<Soup> = std::thread::scope(|scope| {
        let work: Vec<_> = (0..slabs)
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
                    let goal = goal_total / slabs + held.iter().filter(|h| **h).count();
                    coarser_held(&s, &[goal], far, &held).pop().unwrap_or(s)
                })
            })
            .collect();
        work.into_iter()
            .map(|w| w.join().expect("thinning"))
            .collect()
    });
    let mut seen: FastMap<[u32; 3], u32> =
        FastMap::with_capacity_and_hasher(m.p.len(), Default::default());
    let mut whole = Soup::default();
    whole.p.reserve(goal_total);
    whole.i.reserve(goal_total * 3);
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
    whole
}

/// [`foreplay_quarry::mesh::coarser_held`] for a large skin: two staggered 8-slab parallel passes unlock every
/// pass-1 seam across all threads before a tiny residual touch-up.
fn thin_out(m: &Soup, target: usize, far: f32) -> Vec<Soup> {
    const SLABS: usize = 8;
    let count = m.i.len() / 3;
    if count < 3 * target {
        return coarser_held(m, &[target], far, &[]);
    }
    let (lo, hi) =
        m.p.iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
                (a.min(*p), b.max(*p))
            });
    let axis0 = if hi.x - lo.x > hi.z - lo.z { 0 } else { 2 };
    let axis1 = 2 - axis0;
    let mid = thin_pass(m, axis0, SLABS, target * 11 / 10, far);
    let mid2 = if mid.i.len() / 3 > target * 21 / 20 {
        thin_pass(&mid, axis1, SLABS, target, far)
    } else {
        mid
    };
    if mid2.i.len() / 3 <= target {
        vec![mid2]
    } else {
        coarser_held(&mid2, &[target], far, &[])
    }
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
        let more = coarser_held(&soups[0], &targets[1..], l * 0.05, &[]);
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
            soups.extend(coarser_held(&m, &[*target], l * 0.08, &[]));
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
