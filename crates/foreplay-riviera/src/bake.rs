// SPDX-License-Identifier: MPL-2.0
//! A model made into one mesh, with the light its corners lose.

use bevy_math::{Vec2, Vec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceVertex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

/// Non-cryptographic hash for internal vertex-deduplication maps (replaces SipHash overhead).
#[derive(Default)]
struct FastHasher(u64);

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
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0 ^ u64::from(i as u32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.0 = (self.0 ^ u64::from(i as u8)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

mod wide;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub pos: Vec3,
    pub normal: Vec3,
    /// Metres.
    pub uv: Vec2,
    pub stuff: Stuff,
    /// Colour choice of its piece, 0 to 1.
    pub tint: f32,
    /// A number of its own for every piece, 0 to 1.
    pub own: f32,
    /// As its piece says: how worn its edge is.
    pub edge: f32,
    /// Share of the sky it sees.
    pub open: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Baked {
    pub points: Vec<Point>,
    pub indices: Vec<u32>,
}

/// Triangles in a box tree, for rays.
#[derive(Debug)]
pub struct Tree {
    tris: Vec<[Vec3; 3]>,
    /// Lowest corner, highest corner, and either (first child, 0) or (first triangle, count).
    nodes: Vec<(Vec3, Vec3, u32, u32)>,
}

impl Tree {
    #[must_use]
    pub fn new(mut tris: Vec<[Vec3; 3]>) -> Self {
        let mut nodes = Vec::with_capacity(tris.len() / 2 + 16);
        if !tris.is_empty() {
            Self::build_range(&mut tris, 0, &mut nodes);
        } else {
            nodes.push((Vec3::ZERO, Vec3::ZERO, 0, 0));
        }
        Self { tris, nodes }
    }

    fn split_sah(mine: &mut [[Vec3; 3]]) -> (Vec3, Vec3, usize) {
        const BINS: usize = 16;
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        let (mut clo, mut chi) = (Vec3::MAX, Vec3::MIN);
        for t in mine.iter() {
            for p in t {
                (lo, hi) = (lo.min(*p), hi.max(*p));
            }
            let c = (t[0] + t[1] + t[2]) * (1.0 / 3.0);
            (clo, chi) = (clo.min(c), chi.max(c));
        }
        let count = mine.len();
        // Keep leaves to a single 4-wide SIMD packet for tighter bounds and half the leaf fetch.
        if count <= 4 {
            return (lo, hi, 0);
        }
        let size = chi - clo;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split = 0.0f32;
        let mut found = false;
        if count >= 12 {
            for ax in 0..3 {
                let ext = size[ax];
                if ext <= 1e-6 {
                    continue;
                }
                let inv_ext = (BINS as f32) / ext;
                let origin = clo[ax];
                let mut b_lo = [Vec3::MAX; BINS];
                let mut b_hi = [Vec3::MIN; BINS];
                let mut b_cnt = [0usize; BINS];
                for t in mine.iter() {
                    let c = (t[0][ax] + t[1][ax] + t[2][ax]) * (1.0 / 3.0);
                    let bin = (((c - origin) * inv_ext) as usize).min(BINS - 1);
                    b_cnt[bin] += 1;
                    b_lo[bin] = b_lo[bin].min(t[0]).min(t[1]).min(t[2]);
                    b_hi[bin] = b_hi[bin].max(t[0]).max(t[1]).max(t[2]);
                }
                let mut l_area = [0.0f32; BINS - 1];
                let mut l_cnt = [0usize; BINS - 1];
                let (mut acc_lo, mut acc_hi, mut acc_c) = (Vec3::MAX, Vec3::MIN, 0usize);
                for i in 0..BINS - 1 {
                    if b_cnt[i] > 0 {
                        acc_lo = acc_lo.min(b_lo[i]);
                        acc_hi = acc_hi.max(b_hi[i]);
                        acc_c += b_cnt[i];
                    }
                    let d = acc_hi - acc_lo;
                    l_area[i] = if acc_c > 0 { d.x * (d.y + d.z) + d.y * d.z } else { 0.0 };
                    l_cnt[i] = acc_c;
                }
                let (mut acc_lo, mut acc_hi, mut acc_c) = (Vec3::MAX, Vec3::MIN, 0usize);
                for i in (1..BINS).rev() {
                    if b_cnt[i] > 0 {
                        acc_lo = acc_lo.min(b_lo[i]);
                        acc_hi = acc_hi.max(b_hi[i]);
                        acc_c += b_cnt[i];
                    }
                    let lc = l_cnt[i - 1];
                    if lc == 0 || acc_c == 0 {
                        continue;
                    }
                    let d = acc_hi - acc_lo;
                    let r_area = d.x * (d.y + d.z) + d.y * d.z;
                    let cost = l_area[i - 1] * lc as f32 + r_area * acc_c as f32;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = ax;
                        best_split = origin + (i as f32) * (ext / BINS as f32);
                        found = true;
                    }
                }
            }
        }
        let half = if found {
            let mut left = 0usize;
            let mut right = count;
            while left < right {
                let c = (mine[left][0][best_axis]
                    + mine[left][1][best_axis]
                    + mine[left][2][best_axis])
                    * (1.0 / 3.0);
                if c < best_split {
                    left += 1;
                } else {
                    right -= 1;
                    mine.swap(left, right);
                }
            }
            if left == 0 || left == count {
                let ax = if size.x > size.y && size.x > size.z { 0 } else if size.y > size.z { 1 } else { 2 };
                let h = count / 2;
                mine.select_nth_unstable_by(h, |a, b| (a[0][ax] + a[1][ax] + a[2][ax]).total_cmp(&(b[0][ax] + b[1][ax] + b[2][ax])));
                h
            } else {
                left
            }
        } else {
            let ax = if size.x > size.y && size.x > size.z { 0 } else if size.y > size.z { 1 } else { 2 };
            let h = count / 2;
            mine.select_nth_unstable_by(h, |a, b| (a[0][ax] + a[1][ax] + a[2][ax]).total_cmp(&(b[0][ax] + b[1][ax] + b[2][ax])));
            h
        };
        (lo, hi, half)
    }

    /// Parallel top-down SAH BVH build; subtrees merge linearly with shifted child indices.
    fn build_range(mine: &mut [[Vec3; 3]], base: usize, out: &mut Vec<(Vec3, Vec3, u32, u32)>) {
        let count = mine.len();
        let (lo, hi, half) = Self::split_sah(mine);
        if half == 0 {
            out.push((lo, hi, base as u32, count as u32));
            return;
        }
        let my_idx = out.len();
        out.push((lo, hi, 0, 0));
        if count >= 4096 {
            let (left_tris, right_tris) = mine.split_at_mut(half);
            let mut left_nodes = Vec::with_capacity(half / 2 + 16);
            let mut right_nodes = Vec::with_capacity((count - half) / 2 + 16);
            rayon::join(
                || Self::build_range(left_tris, base, &mut left_nodes),
                || Self::build_range(right_tris, base + half, &mut right_nodes),
            );
            let l_base = out.len() as u32;
            for node in &mut left_nodes {
                if node.3 == 0 {
                    node.2 += l_base;
                }
            }
            out.append(&mut left_nodes);
            let r_base = out.len() as u32;
            for node in &mut right_nodes {
                if node.3 == 0 {
                    node.2 += r_base;
                }
            }
            out.append(&mut right_nodes);
            // Place direct child slot pairs contiguously? Tree::nodes stores (first, 0) where
            // children are at `first` and `first + 1`, so hoist both child roots together.
            let pair = out.len() as u32;
            let l_root = out[l_base as usize];
            let r_root = out[r_base as usize];
            out.push(l_root);
            out.push(r_root);
            out[my_idx] = (lo, hi, pair, 0);
        } else {
            let k = out.len() as u32;
            let (left_tris, right_tris) = mine.split_at_mut(half);
            out.push((Vec3::ZERO, Vec3::ZERO, 0, 0));
            out.push((Vec3::ZERO, Vec3::ZERO, 0, 0));
            out[my_idx] = (lo, hi, k, 0);
            Self::build_iter(left_tris, base, k as usize, out);
            Self::build_iter(right_tris, base + half, (k + 1) as usize, out);
        }
    }

    fn build_iter(mine: &mut [[Vec3; 3]], base: usize, root: usize, nodes: &mut Vec<(Vec3, Vec3, u32, u32)>) {
        nodes[root] = (Vec3::ZERO, Vec3::ZERO, base as u32, mine.len() as u32);
        let mut todo = vec![root];
        while let Some(n) = todo.pop() {
            let (first, count) = (nodes[n].2 as usize, nodes[n].3 as usize);
            let slice = &mut mine[first - base..first - base + count];
            let (lo, hi, half) = Self::split_sah(slice);
            if half == 0 {
                nodes[n] = (lo, hi, first as u32, count as u32);
                continue;
            }
            let k = nodes.len();
            nodes.push((Vec3::ZERO, Vec3::ZERO, first as u32, half as u32));
            nodes.push((Vec3::ZERO, Vec3::ZERO, (first + half) as u32, (count - half) as u32));
            nodes[n] = (lo, hi, k as u32, 0);
            todo.extend([k, k + 1]);
        }
    }

    #[must_use]
    pub fn triangle(&self, k: u32) -> [Vec3; 3] {
        self.tris[k as usize]
    }

    /// Nearest hit before `far`: distance and triangle. With `any`, the first one found.
    #[must_use]
    pub fn hit(&self, from: Vec3, dir: Vec3, mut far: f32, any: bool) -> Option<(f32, u32)> {
        if self.tris.is_empty() {
            return None;
        }
        let inv = dir.recip();
        let mut stack = [0u32; 96];
        let (mut top, mut best) = (1, None);
        while top > 0 {
            top -= 1;
            let (lo, hi, first, count) = self.nodes[stack[top] as usize];
            let (a, b) = ((lo - from) * inv, (hi - from) * inv);
            if a.min(b).max_element().max(0.0) > a.max(b).min_element().min(far) {
                continue;
            }
            if count == 0 {
                (stack[top], stack[top + 1]) = (first, first + 1);
                top += 2;
                continue;
            }
            for k in first..first + count {
                let [p, q, r] = self.tris[k as usize];
                let (e, f) = (q - p, r - p);
                let h = dir.cross(f);
                let det = e.dot(h);
                if det.abs() < 1e-12 {
                    continue;
                }
                let s = (from - p) / det;
                let u = s.dot(h);
                let c = s.cross(e);
                let v = dir.dot(c);
                let t = f.dot(c);
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && t < far {
                    far = t;
                    best = Some((t, k));
                    if any {
                        return best;
                    }
                }
            }
        }
        best
    }
}

/// Pieces up to this size, in metres, are lit side by side and not corner by corner.
const SMALL: f32 = 0.16;

/// Directions spread evenly over the ball.
fn rays(n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - y * y).sqrt();
            let a = i as f32 * 2.399_963;
            Vec3::new(a.cos() * r, y, a.sin() * r)
        })
        .collect()
}

/// Normals that run on over the flats of a round thing: corners at one place that differ by less
/// than about 25 degrees share theirs, sharper edges stay.
fn rounded(v: &[PieceVertex]) -> Vec<Vec3> {
    let key = |p: [f32; 3]| p.map(|x| (x * 5000.0).round() as i32);
    // Link coincident corners in input order. The previous bucket per distinct position
    // allocated one small Vec each, then hashed all positions again to retrieve the neighbours.
    // Inserting backwards keeps the exact order of every floating-point sum.
    let mut at = FastMap::with_capacity_and_hasher(v.len(), Default::default());
    let mut next = vec![u32::MAX; v.len()];
    for (i, q) in v.iter().enumerate().rev() {
        if let Some(old) = at.insert(key(q.pos), i as u32) {
            next[i] = old;
        }
    }
    let linked = |first| std::iter::successors(Some(first), |&i| {
        let j = next[i as usize];
        (j != u32::MAX).then_some(j)
    });
    let mut smooth = vec![Vec3::ZERO; v.len()];
    for first in at.into_values() {
        for i in linked(first) {
            let n = Vec3::from(v[i as usize].normal);
            let near = linked(first).map(|j| Vec3::from(v[j as usize].normal));
            smooth[i as usize] = near.filter(|m| m.dot(n) > 0.90).sum::<Vec3>().normalize_or(n);
        }
    }
    smooth
}

/// How much care the light gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Care {
    /// Light counts as lost when something stands in its way within so many metres.
    pub reach: f32,
    pub rays: usize,
    /// Pieces of one shape share the light of the first: right for things that always sit alike,
    /// such as the shutters of a house.
    pub alike: bool,
}

/// Keeps the light of finished bakes, so that a later start need not follow the rays again.
pub trait LightBook: Send + Sync {
    /// The [`Point::open`] of every point, under the name of all that decides it.
    fn find(&self, name: u64) -> Option<Vec<f32>>;
    fn keep(&self, name: u64, light: Vec<f32>);
}

static BOOK: OnceLock<Box<dyn LightBook>> = OnceLock::new();

/// Every later bake looks its light up in this book first. The first book stays.
pub fn set_book(book: Box<dyn LightBook>) {
    let _ = BOOK.set(book);
}

/// Names the code here, for the names of books that outlive the program.
#[must_use]
pub fn code_id() -> u64 {
    let mut h = Name::new();
    h.0 = include_bytes!("bake.rs").iter().chain(include_bytes!("bake/wide.rs")).fold(h.0, |a, b| (a ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3));
    h.0
}

/// A running number out of everything it was told.
struct Name(u64);

impl Name {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn tell(&mut self, word: u32) {
        self.0 = (self.0 ^ u64::from(word)).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    }
}

/// All that the light of a bake hangs on: the shape, how it falls into pieces, and the care.
fn name(b: &Baked, starts: &[(usize, bool, u32)], care: Care) -> u64 {
    let mut n = Name::new();
    n.tell(care.reach.to_bits());
    n.tell(care.rays as u32);
    n.tell(u32::from(care.alike));
    for &(first, small, shape) in starts {
        // which shape it is matters only where pieces of one shape share their light
        [first as u32, u32::from(small), if care.alike { shape } else { 0 }].into_iter().for_each(|w| n.tell(w));
    }
    for p in &b.points {
        for x in p.pos.to_array().into_iter().chain(p.normal.to_array()) {
            n.tell(x.to_bits());
        }
        n.tell(u32::from(p.stuff == Stuff::Stucco));
    }
    b.indices.iter().for_each(|&i| n.tell(i));
    n.0
}

/// Bakes the finest level of every piece, with much care. The ground at height 0 shades too.
#[must_use]
pub fn bake(model: &BuildingModel, reach: f32) -> Baked {
    bake_with(model, Care { reach, rays: 80, alike: false })
}

/// Walls look for shade from this far out: what hangs on them would else smear over their wide
/// triangles.
const WALL_LIFT: f32 = 0.2;

#[must_use]
pub fn bake_with(model: &BuildingModel, care: Care) -> Baked {
    let reach = care.reach;
    let inv_reach = 1.0 / reach;
    let (mut points, mut indices) = (0, 0);
    for p in &model.pieces {
        if let Some(lod) = model.shapes[p.shape as usize].lods.first() {
            points += lod.mesh.vertices.len();
            indices += lod.mesh.indices.len();
        }
    }
    let mut out = Baked { points: Vec::with_capacity(points), indices: Vec::with_capacity(indices) };
    // first point of every piece, and whether it is so small that its sides are lit evenly
    let mut starts: Vec<(usize, bool, u32)> = Vec::new();
    let soft: Vec<Vec<Vec3>> = model.shapes.par_iter().map(|s| s.lods.first().map_or_else(Vec::new, |l| rounded(&l.mesh.vertices))).collect();
    for p in &model.pieces {
        let shape = &model.shapes[p.shape as usize];
        let Some(lod) = shape.lods.first() else { continue };
        let row = |r: usize| Vec3::new(p.m[r][0], p.m[r][1], p.m[r][2]);
        let c = [0, 1, 2].map(|k| Vec3::new(p.m[0][k], p.m[1][k], p.m[2][k]));
        // normals turn with the cofactors, so stretched pieces keep right ones
        let cof = [c[1].cross(c[2]), c[2].cross(c[0]), c[0].cross(c[1])];
        let flip = c[0].dot(cof[0]) < 0.0;
        let long = c.map(Vec3::length);
        let grow = (long[0] + long[1] + long[2]) / 3.0;
        starts.push((out.points.len(), grow * (shape.hi - shape.lo).max_element() as f32 <= SMALL, p.shape));
        let base = out.points.len() as u32;
        let soft = &soft[p.shape as usize];
        for (v, normal) in lod.mesh.vertices.iter().zip(soft) {
            let q = Vec3::from(v.pos);
            let n = cof[0] * normal.x + cof[1] * normal.y + cof[2] * normal.z;
            out.points.push(Point {
                pos: Vec3::new(row(0).dot(q) + p.m[0][3], row(1).dot(q) + p.m[1][3], row(2).dot(q) + p.m[2][3]),
                normal: if flip { -n } else { n }.normalize_or(Vec3::Y),
                uv: Vec2::from(v.uv) * grow,
                stuff: shape.stuff,
                tint: p.tint,
                own: (p.seed & 0xffff) as f32 / 65536.0,
                edge: v.edge,
                open: 1.0,
            });
        }
        for t in lod.mesh.indices.chunks_exact(3) {
            let t = if flip { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] };
            out.indices.extend(t.map(|i| i + base));
        }
    }
    // The acceleration structure can be larger than the finished model. Release the
    // per-shape corner normals before building it, including on a light-book hit.
    drop(soft);
    let book = BOOK.get().map(|b| (b, name(&out, &starts, care)));
    if let Some(light) = book.as_ref().and_then(|(b, name)| b.find(*name)).filter(|l| l.len() == out.points.len()) {
        out.points.iter_mut().zip(light).for_each(|(p, open)| p.open = open);
        return out;
    }
    let tree = Tree::new(out.triangles());
    let sky = wide::Sky::new(&tree);
    let all: Vec<(Vec3, Vec3, [bool; 3])> = rays(care.rays)
        .into_iter()
        .map(|d| {
            let inv = d.recip();
            (d, inv, [inv.x < 0.0, inv.y < 0.0, inv.z < 0.0])
        })
        .collect();
    let open_at = |p: &Point, scratch: &mut wide::Scratch| {
        let from = p.pos + p.normal * if p.stuff == Stuff::Stucco { WALL_LIFT } else { 0.004 };
        let (mut sum, mut lost) = (0.0f32, 0.0f32);
        for &(d, inv, flip) in &all {
            let w = d.dot(p.normal);
            if w <= 0.05 {
                continue;
            }
            sum += w;
            let ground = if d.y < 0.0 { from.y.max(0.0) / -d.y } else { f32::MAX };
            let near = sky
                .nearest_ray(from, d, inv, flip, reach.min(ground), scratch)
                .unwrap_or(ground);
            if near < reach {
                let r = near * inv_reach;
                lost += w * (1.0 - r * r);
            }
        }
        // light comes back from pale stone
        let open = 1.0 - lost / sum.max(1e-6);
        open + 0.25 * open * (1.0 - open)
    };
    // (points, lit evenly, piece whose light it takes)
    let mut pieces: Vec<(&mut [Point], bool)> = Vec::with_capacity(starts.len());
    let mut borrow: Vec<(usize, usize, usize)> = Vec::new();
    let mut first_of: HashMap<u32, usize> = HashMap::new();
    let total = out.points.len();
    let mut rest = &mut out.points[..];
    for (i, &(first, small, shape)) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map_or(total, |s| s.0);
        let (mine, after) = rest.split_at_mut(end - first);
        rest = after;
        if care.alike {
            if let Some(&from) = first_of.get(&shape) {
                borrow.push((first, from, end - first));
                continue;
            }
            first_of.insert(shape, first);
        }
        pieces.push((mine, small));
    }
    pieces.into_par_iter().for_each_init(wide::Scratch::new, |scratch, (piece, small)| {
        if small {
            // once for each side, at the point that looks that way most
            for side in 0..6 {
                let ax = side / 2;
                let sign = if side % 2 == 0 { 1.0 } else { -1.0 };
                let mine = |p: &Point| p.normal.abs().max_position() == ax && p.normal[ax] * sign > 0.0;
                let Some(best) = piece.iter().filter(|p| mine(p)).max_by(|a, b| (a.normal[ax] * sign).total_cmp(&(b.normal[ax] * sign))) else { continue };
                let open = open_at(best, scratch);
                piece.iter_mut().filter(|p| mine(p)).for_each(|p| p.open = open);
            }
            return;
        }
        // corners at one place that look one way see the same
        let key = |p: &Point| (p.pos.to_array().map(|x| (x * 2000.0).round() as i32), p.normal.to_array().map(|x| (x * 8.0).round() as i8));
        let mut at: FastMap<_, usize> = FastMap::with_capacity_and_hasher(piece.len(), Default::default());
        let mut one: Vec<Point> = Vec::new();
        let which: Vec<usize> = piece
            .iter()
            .map(|p| {
                *at.entry(key(p)).or_insert_with(|| {
                    one.push(*p);
                    one.len() - 1
                })
            })
            .collect();
        let open: Vec<f32> = if one.len() > 2048 {
            one.par_iter().map_init(wide::Scratch::new, |s, p| open_at(p, s)).collect()
        } else {
            one.iter().map(|p| open_at(p, scratch)).collect()
        };
        for (p, k) in piece.iter_mut().zip(which) {
            p.open = open[k];
        }
    });
    for (to, from, n) in borrow {
        for k in 0..n {
            out.points[to + k].open = out.points[from + k].open;
        }
    }
    if let Some((b, name)) = book {
        b.keep(name, out.points.iter().map(|p| p.open).collect());
    }
    out
}

impl Baked {
    /// Leaves out the triangles for which `gone` holds, and the points nobody uses any more.
    pub fn drop_where(&mut self, gone: impl Fn([&Point; 3]) -> bool) {
        let mut new = vec![u32::MAX; self.points.len()];
        let mut points = Vec::with_capacity(self.points.len());
        let mut indices = Vec::with_capacity(self.indices.len());
        for t in self.indices.chunks_exact(3) {
            if gone([0, 1, 2].map(|k| &self.points[t[k] as usize])) {
                continue;
            }
            for &i in t {
                if new[i as usize] == u32::MAX {
                    new[i as usize] = points.len() as u32;
                    points.push(self.points[i as usize]);
                }
                indices.push(new[i as usize]);
            }
        }
        (self.points, self.indices) = (points, indices);
    }

    #[must_use]
    pub fn triangles(&self) -> Vec<[Vec3; 3]> {
        self.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]].map(|i| self.points[i as usize].pos)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::DVec3;

    #[test]
    fn linked_corners_preserve_the_order_and_bits_of_normal_smoothing() {
        let normals = [
            [1.0, 0.0, 0.0], [0.99, 0.12, 0.05], [0.0, -1.0, 0.0],
            [0.99, -0.03, 0.11], [0.95, 0.12, -0.04], [0.0, 0.0, 0.0],
        ];
        let v: Vec<_> = (0..511).map(|i| PieceVertex {
            pos: [(i % 7) as f32, (i % 5) as f32 * 0.000012, 0.0],
            normal: normals[i % normals.len()],
            ..PieceVertex::default()
        }).collect();
        let key = |p: [f32; 3]| p.map(|x| (x * 5000.0).round() as i32);
        for (q, new) in v.iter().zip(rounded(&v)) {
            let n = Vec3::from(q.normal);
            let old = v.iter().filter(|p| key(p.pos) == key(q.pos)).map(|p| Vec3::from(p.normal))
                .filter(|m| m.dot(n) > 0.90).sum::<Vec3>().normalize_or(n);
            assert_eq!(old.to_array().map(f32::to_bits), new.to_array().map(f32::to_bits));
        }
    }

    #[test]
    fn a_corner_is_darker_than_a_top() {
        let mut m = BuildingModel::default();
        m.block(DVec3::new(-1.0, 0.0, -1.0), DVec3::new(1.0, 0.2, 1.0), 0.01, Stuff::Limestone);
        m.block(DVec3::new(-0.2, 0.2, -0.2), DVec3::new(0.2, 1.2, 0.2), 0.01, Stuff::Limestone);
        let b = bake(&m, 1.0);
        let at = |y: f32| b.points.iter().filter(|p| p.pos.x.abs() < 0.21 && p.normal.x > 0.9 && (p.pos.y - y).abs() < 0.03).map(|p| p.open).fold(0.0, f32::max);
        assert!(at(0.2) < at(1.2) - 0.1, "{} {}", at(0.2), at(1.2));
    }
}
