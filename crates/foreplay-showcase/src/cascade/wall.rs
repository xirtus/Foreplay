//! The rock the falls come down over, cut as one volume with RockForge's grid
//! (`foreplay-quarry`), and the granite boulders that lie on it.
//!
//! The cliff is a pile of beds. Upright joints split every bed into blocks; many joints run on
//! through several beds. Each block has broken off a little further out or further back than its
//! neighbours, leans its own way, and has edges worn by the water. Under a brink no block stands
//! out further than the free fall of the water over it, so the sheets pour over rock instead of
//! through it. The tops of one tier's blocks are the ledge under the next.

use super::{Cascade, Rock, BRINK_DZ, TIERS, TIER_V};
use crate::cave::file;
use crate::layout::{LAKE_LEVEL, POOL_LEVEL};
use crate::mesh::{Mesh, Vertex};
use crate::rocks::{pack, unpack, vertex};
use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::Grid;
use foreplay_quarry::noise::{cell, fbm, noise, smooth, Rng};
use foreplay_quarry::{mesh::nets, quarry, Lithology, StoneSpec};
use rayon::prelude::*;

/// Metres of the grid the cliff is cut on; tests in debug builds only need the shape.
const H: f32 = if cfg!(debug_assertions) { 0.5 } else { 0.19 };
const BOULDER_CELLS: u32 = if cfg!(debug_assertions) { 24 } else { 56 };
/// How far the rock goes on past the carved channel on both sides.
const FLANK: f32 = 11.0;
/// How far a falling sheet clears the rock.
const CLEAR: f32 = 0.35;

/// One bed of a buttress: where it lies and where its joints are.
struct Bed {
    lo: f32,
    hi: f32,
    joints: Vec<f32>,
    blocks: Vec<[Block; TIERS]>,
}

/// Noise at a single X coordinate, shared by every point in the column.
/// Keep the setback separate to preserve the order of the two additions.
struct Front {
    brink: f32,
    back: f32,
    speed: f32,
}

impl Front {
    fn new(c: &Cascade, k: usize, x: f32) -> Self {
        let brink = c.brink_z(k, x.clamp(c.x_lo, c.x_hi));
        let out = (c.x_lo - x).max(x - c.x_hi).max(0.0);
        let back = (BRINK_DZ[k] + 2.0) * smooth(1.0, FLANK, out);
        Self { brink, back, speed: TIER_V[k] }
    }

    fn at(&self, d: f32, r: f32) -> f32 {
        let free = (self.speed * (2.0 * d.max(0.0) / 9.81).sqrt() - CLEAR).max(0.0);
        self.brink + free.min(3.2) * (0.15 + 0.85 * r) - self.back
    }
}

struct Column {
    tops: [f32; TIERS],
    fronts: [Front; TIERS],
}

/// Per-block random draws and brink position are independent of the
/// sample. Depth and the actual break planes still vary at every point.
struct Block {
    front: Front,
    out: f32,
    rolls: [f32; 20],
}

/// The cliff between two great joints that run from top to bottom. Each has slipped and tipped
/// its own way, so no bed runs on across the whole cliff like a course of bricks.
struct Buttress {
    lo: f32,
    hi: f32,
    /// Metres sideways per metre of height.
    lean: f32,
    dip: f32,
    beds: Vec<Bed>,
}

pub(super) struct Wall<'a> {
    c: &'a Cascade,
    parts: Vec<Buttress>,
}

const MID_Y: f32 = (POOL_LEVEL + LAKE_LEVEL) * 0.5;

impl<'a> Wall<'a> {
    pub fn new(c: &'a Cascade) -> Self {
        let mut r = Rng::new(0xC11F);
        let (x0, x1) = (c.x_lo - FLANK - 14.0, c.x_hi + FLANK + 14.0);
        let mut parts = Vec::new();
        let mut x = x0;
        while x < x1 {
            let w = r.range(4.5, 12.0);
            parts.push(Buttress { lo: x, hi: x + w, lean: r.s() * 0.10, dip: r.s() * 0.22, beds: Self::beds(w, &mut r) });
            x += w;
        }
        // one great joint, one lean: the two sides of it are parallel
        for i in 1..parts.len() {
            parts[i].lean = parts[i].lean * 0.35 + parts[i - 1].lean * 0.65;
        }
        for (pi, part) in parts.iter_mut().enumerate() {
            let at_x = (part.lo + part.hi) * 0.5;
            for (bi, bed) in part.beds.iter_mut().enumerate() {
                bed.blocks = bed.joints.windows(2).enumerate().map(|(j, ends)| {
                    let mid = (ends[0] + ends[1]) * 0.5;
                    let seed = (j + 1) as i32 * 31 + (ends[0] * 8.0) as i32;
                    std::array::from_fn(|k| {
                        let salt = (k * 97 + bi * 7 + pi * 1201) as u32;
                        let rolls = std::array::from_fn(|s| cell(seed, salt + s as u32 * 1009));
                        let own = cell(pi as i32, 5 + k as u32 * 13);
                        let out = (0.45 * own + 0.55 * rolls[5]).powf(0.8);
                        Block { front: Front::new(c, k, at_x + mid), out, rolls }
                    })
                }).collect();
            }
        }
        Self { c, parts }
    }

    fn beds(w: f32, r: &mut Rng) -> Vec<Bed> {
        let mut beds: Vec<Bed> = Vec::new();
        let mut y = POOL_LEVEL - 14.0 - r.range(0.0, 4.0);
        while y < LAKE_LEVEL + 8.0 {
            // massive beds, with a few thin ones between them
            let t = match r.f() {
                f if f < 0.45 => r.range(3.6, 8.0),
                f if f < 0.75 => r.range(1.8, 3.6),
                _ => r.range(0.6, 1.4),
            };
            let mut full = vec![-0.5 * w - 1.0];
            if let Some(below) = beds.last() {
                full.extend(below.joints[1..below.joints.len() - 1].iter().filter(|_| r.f() < 0.45));
            }
            let mut x = -0.5 * w;
            loop {
                x += (1.6 + t * 0.7) * r.range(0.6, 2.4);
                if x > 0.5 * w - 0.8 {
                    break;
                }
                full.push(x);
            }
            full.push(0.5 * w + 1.0);
            full.sort_by(f32::total_cmp);
            full.dedup_by(|b, a| *b - *a < 0.8);
            beds.push(Bed { lo: y, hi: y + t, joints: full, blocks: Vec::new() });
            y += t;
        }
        beds
    }

    /// Top of tier `k`'s rock at `x`: the ledge inside the channel, the banks beside it.
    fn top(&self, k: usize, x: f32) -> f32 {
        let c = self.c;
        let out = (c.x_lo - x).max(x - c.x_hi);
        let ledge = c.tier_y(k, x.clamp(c.x_lo, c.x_hi));
        if k == 0 {
            ledge + (LAKE_LEVEL + 1.6 - ledge) * smooth(-0.6, 1.8, out)
        } else {
            ledge + 2.5 * smooth(0.5, 5.0, out)
        }
    }

    fn column(&self, x: f32) -> Column {
        Column {
            tops: std::array::from_fn(|k| self.top(k, x)),
            fronts: std::array::from_fn(|k| Front::new(self.c, k, x)),
        }
    }

    /// Signed distance (about): negative in the rock.
    fn at(&self, p: Vec3, column: &Column) -> f32 {
        let mut d = 9.0f32;
        let mut wander = None;
        for k in 0..TIERS {
            let top = column.tops[k];
            let foot = if k + 1 < TIERS { column.tops[k + 1] - 2.0 } else { POOL_LEVEL - 5.0 };
            if p.y > top + 2.0 || p.y < foot - 1.0 {
                continue;
            }
            let zb = column.fronts[k].at(0.0, 0.0);
            // no block stands further out than this
            let front = column.fronts[k].at(top - p.y, 1.0);
            let air = p.z - front - 0.1;
            if air > 0.6 {
                d = d.min(air);
                continue;
            }
            // the solid rock behind the blocks
            let heart = (p.z - zb + 1.3).max(p.y - top + 1.3);
            d = d.min(heart);
            if d < -0.6 {
                return d;
            }
            // the joints wander a little
            let q = *wander.get_or_insert_with(|| p + Vec3::new(0.40 * noise(p * 0.21) + 0.10 * noise(p * 0.8 + 9.0), 0.45 * noise(p * 0.16 + 31.0) + 0.08 * noise(p * 0.8 + 3.0), 0.0));
            let b = self.parts.partition_point(|b| b.hi + b.lean * (q.y - MID_Y) <= q.x).min(self.parts.len() - 1);
            for part in self.parts.iter().take(b + 2).skip(b.saturating_sub(1)) {
                let shift = part.lean * (q.y - MID_Y);
                let half = (part.hi - part.lo) * 0.5;
                let x = q.x - shift - part.lo - half;
                let side = x.abs() - half + 0.05;
                if side > 1.0 {
                    continue;
                }
                d = d.min(self.blocks(k, part, p, x, q.y + part.dip * x, side, top, zb, front + 0.1));
            }
        }
        if d.abs() > 0.45 {
            return d;
        }
        // broken faces: broad waves, then a hackly tear, stronger in places
        let w = p * Vec3::new(1.0, 1.25, 1.0);
        let torn = 0.5 - fbm(w * 1.35 + 5.0, 4, 0.55).abs() * 1.6;
        let rough = 0.35 + 0.65 * smooth(-0.2, 0.35, noise(p * 0.31 + 77.0));
        d + 0.10 * fbm(w * 0.55, 4, 0.5) - 0.16 * rough * torn
    }

    /// The blocks of one buttress near a place: `x` across it, `y` up its own tipped beds, `side`
    /// metres past its great joints, `top` the ledge and `zb` the brink there.
    #[allow(clippy::too_many_arguments)]
    fn blocks(&self, k: usize, part: &Buttress, p: Vec3, x: f32, y: f32, side: f32, top: f32, zb: f32, limit: f32) -> f32 {
        let mut d = 9.0f32;
        let b = part.beds.partition_point(|b| b.hi <= y).min(part.beds.len() - 1);
        for bi in b.saturating_sub(1)..(b + 2).min(part.beds.len()) {
            let bed = &part.beds[bi];
            let j = bed.joints.partition_point(|e| *e <= x).clamp(1, bed.joints.len() - 1);
            for ji in j.saturating_sub(1).max(1)..(j + 2).min(bed.joints.len()) {
                let (xa, xb) = (bed.joints[ji - 1], bed.joints[ji]);
                let block = &bed.blocks[ji - 1][k];
                let r = |s: usize| block.rolls[s];
                let half = Vec2::new(xb - xa, bed.hi - bed.lo) * 0.5;
                let mid = Vec2::new((xa + xb) * 0.5, (bed.lo + bed.hi) * 0.5);
                let (ex, ey) = (x - mid.x, y - mid.y);
                let depth = top - (mid.y - part.dip * mid.x);
                // one in nine has fallen out and left a hole
                let gone = depth > half.y && r(2) < 0.11;
                let zf = if gone { zb - 0.75 } else { block.front.at(depth.max(0.0), block.out) };
                // the break is two planes that meet in a blunt edge, each leaning its own way
                let one = zf + ex * (r(3) - 0.5) * 0.55 + ey * (r(4) - 0.65) * 0.42;
                let two = zf + 0.35 * r(9) + ex * (r(10) - 0.5) * 1.5 + ey * (r(11) - 0.5) * 1.1;
                let zf = one.min(two).min(limit);
                let gap = 0.02 + 0.10 * r(6) * r(6);
                let mut e = Vec3::new(ex.abs() - half.x + gap, ey.abs() - half.y + gap * 0.6, p.z - zf);
                // a corner struck off, or a long edge
                for c in 0..2 {
                    let s = 12 + c * 5;
                    let n = Vec3::new((r(s) - 0.5) * 2.4, (r(s + 1) - 0.35) * 2.0, 0.7).normalize();
                    let corner = Vec3::new(n.x.signum() * half.x, n.y.signum() * half.y, zf);
                    let cut = n.dot(Vec3::new(ex, ey, p.z) - corner) + (0.15 + 0.6 * r(s + 2)) * half.min_element().min(1.6);
                    e.z = e.z.max(cut);
                }
                e.x = e.x.max(side);
                // the ledge is cut level, a little higher or lower on each block
                e.y = e.y.max(p.y - top - 0.40 * (r(1) - 0.75) - ex * (r(7) - 0.5) * 0.12);
                let worn = 0.04 + 0.14 * r(8) + 0.16 * smooth(1.5, 0.0, top - p.y);
                let e = e + worn;
                d = d.min(e.max(Vec3::ZERO).length() + e.max_element().min(0.0) - worn);
            }
        }
        d
    }

    /// Sample the exact grid points used by Grid::update. Whole layers
    /// can stop independently when a window closes. The middle layers
    /// have many more block intersections, so let workers share them.
    fn sample(&self, g: &mut Grid, wanted: &(dyn Fn() -> bool + Sync)) -> Option<()> {
        let [nx, ny, _] = g.n;
        let (origin, h) = (g.origin, g.h);
        let columns: Vec<_> = (0..nx).map(|x| self.column(g.point(x, 0, 0).x)).collect();
        g.v.par_chunks_mut(nx * ny).enumerate().try_for_each(|(z, layer)| {
            wanted().then_some(())?;
            for (y, row) in layer.chunks_exact_mut(nx).enumerate() {
                for (x, (value, column)) in row.iter_mut().zip(&columns).enumerate() {
                    let p = origin + Vec3::new(x as f32, y as f32, z as f32) * h;
                    *value = self.at(p, column);
                }
            }
            Some(())
        })
    }

    /// The cliff's mesh, still without its wetness.
    fn mesh(&self, wanted: &(dyn Fn() -> bool + Sync)) -> Option<Mesh> {
        wanted().then_some(())?;
        let c = self.c;
        let lo = Vec3::new(c.x_lo - FLANK, POOL_LEVEL - 4.0, c.edge_z - 15.0);
        let hi = Vec3::new(c.x_hi + FLANK, LAKE_LEVEL + 3.0, c.edge_z + BRINK_DZ[TIERS - 1] + 7.0);
        let mut g = Grid::new(lo, hi, H);
        self.sample(&mut g, wanted)?;
        wanted().then_some(())?;
        // Water and frost take what stands proud, a second time and wider: corners go, hollows stay.
        let open = g.solid(0.4);
        g.update(|_, i, d| if d.abs() < 0.6 { d + 0.35 * (0.5 - open[i]).max(0.0) } else { d });
        drop(open);
        wanted().then_some(())?;
        g.keep_largest();
        wanted().then_some(())?;
        let near = g.solid(0.35);
        let far = g.solid(1.3);
        wanted().then_some(())?;
        let mut soup = nets(&g);
        wanted().then_some(())?;
        // the back and the ends of the block are inside the hill
        let hid = |p: Vec3| p.z < lo.z + 1.0 || p.y < lo.y + 0.6 || p.x < lo.x + 0.4 || p.x > hi.x - 0.4;
        let i: Vec<u32> = soup.i.chunks_exact(3).filter(|t| !t.iter().any(|i| hid(soup.p[*i as usize]))).flatten().copied().collect();
        soup.i = i;
        let normals = soup.normals();
        let vertices = soup
            .p
            .par_iter()
            .zip(&normals)
            .map(|(p, n)| {
                let shut = |f: &[f32], k: f32| 1.0 - k * (g.sample_of(f, *p) - 0.5).max(0.0) * 2.0;
                let open = (shut(&near, 0.8) * shut(&far, 1.0)).clamp(0.0, 1.0);
                let hard = 0.5 + 0.5 * noise(*p * Vec3::new(0.18, 0.7, 0.18));
                vertex(*p, *n, [hard, 0.12 * smooth(0.1, 0.5, noise(*p * 0.4 + 5.0))], open)
            })
            .collect();
        Some(used(Mesh { vertices, indices: soup.i, ..Default::default() }))
    }
}

/// Without the vertices no triangle uses.
fn used(m: Mesh) -> Mesh {
    let mut to = vec![u32::MAX; m.vertices.len()];
    let mut out = Mesh::new();
    out.vertices.reserve_exact(m.vertices.len());
    out.indices.reserve_exact(m.indices.len());
    for i in m.indices {
        let t = &mut to[i as usize];
        if *t == u32::MAX {
            *t = out.vertices.len() as u32;
            out.vertices.push(m.vertices[i as usize]);
        }
        out.indices.push(*t);
    }
    out
}

/// RockForge's granite boulders, about 1 m in half-size, for the brinks, the ledges and the pool:
/// (fine, coarse).
fn boulders(wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<[Mesh; 2]>> {
    (0..super::PROTOS as u64)
        .into_par_iter()
        .map(|i| {
            wanted().then_some(())?;
            let mut r = Rng::new(900 + i);
            let size = Vec3::new(2.0, r.range(1.35, 1.9), r.range(1.6, 2.0));
            let mut s = StoneSpec::new(Lithology::Granite, size, 40 + i);
            s.buried = 0.3;
            s.wear = r.range(0.2, 0.55);
            s.relief = 1.4;
            s.cells = BOULDER_CELLS;
            let rock = quarry(&s).expect("a boulder");
            Some([0, 1].map(|l| {
                let l = &rock.lods[l.min(rock.lods.len() - 1)];
                let vertices = l.vertices.iter().map(|v| vertex(v.pos.into(), v.normal.into(), v.uv, v.aux)).collect();
                Mesh { vertices, indices: l.indices.clone(), ..Default::default() }
            }))
        })
        .collect()
}

/// Only the dry cliff and unplaced prototypes depend on this recipe.
/// Debug builds use a different grid and coarser boulder meshes.
fn recipe(c: &Cascade, h: f32, cells: u32) -> u64 {
    let mut key = file::hash(foreplay_quarry::cook_id(), include_bytes!("wall.rs"));
    key = file::hash(key, include_bytes!("../cascade.rs"));
    key = file::hash(key, include_bytes!("../noise.rs"));
    key = file::hash(key, include_bytes!("../rocks.rs"));
    key = file::hash(key, bytemuck::cast_slice(&[c.chan_x, c.edge_z, c.x_lo, c.x_hi, LAKE_LEVEL, POOL_LEVEL, h]));
    file::hash(key, &cells.to_le_bytes())
}

pub(super) fn cut(c: &Cascade, wanted: &(dyn Fn() -> bool + Sync)) -> Option<(Mesh, Vec<[Mesh; 2]>)> {
    wanted().then_some(())?;
    let fresh = || {
        let (cliff, stones) = rayon::join(|| Wall::new(c).mesh(wanted), || boulders(wanted));
        wanted().then_some((cliff?, stones?))
    };
    let key = recipe(c, H, BOULDER_CELLS);
    #[cfg(test)]
    {
        static KEPT: std::sync::Mutex<Option<(u64, (Mesh, Vec<[Mesh; 2]>))>> = std::sync::Mutex::new(None);
        let mut kept = KEPT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if kept.as_ref().is_none_or(|k| k.0 != key) {
            *kept = Some((key, fresh()?));
        }
        return wanted().then(|| kept.as_ref().unwrap().1.clone());
    }
    #[cfg(not(test))]
    {
        const NAME: &str = "falls-rock-";
        let path = file::folder().map(|d| d.join(format!("{NAME}{key:016x}.bin")));
        if let Some(path) = &path
            && path.metadata().is_ok_and(|m| m.is_file() && m.len() <= 128 << 20)
            && let Some(all) = file::read(path).and_then(|b| from_bytes(&b))
        {
            return wanted().then_some(all);
        }
        let all = fresh()?;
        if let Some(path) = path {
            let bytes = to_bytes(&all);
            wanted().then_some(())?;
            if let Err(e) = file::write(&path, NAME, &bytes) {
                crate::load_log::note(&format!("[cascade] cliff not kept: {e}"));
            }
        }
        Some(all)
    }
}

/// The cliff comes first.
fn to_bytes((cliff, stones): &(Mesh, Vec<[Mesh; 2]>)) -> Vec<u8> {
    pack(&std::iter::once(cliff).chain(stones.iter().flatten()).collect::<Vec<_>>())
}

fn from_bytes(b: &[u8]) -> Option<(Mesh, Vec<[Mesh; 2]>)> {
    // Check the exact number and size of sections before asking the shared
    // rock decoder to allocate. It validates each index against its own mesh.
    let mut left = b;
    for _ in 0..1 + 2 * super::PROTOS {
        let (head, data) = left.split_at_checked(8)?;
        let nv = u32::from_le_bytes(head[..4].try_into().ok()?) as usize;
        let ni = u32::from_le_bytes(head[4..].try_into().ok()?) as usize;
        if nv == 0 || ni == 0 || !ni.is_multiple_of(3) {
            return None;
        }
        let words = nv.checked_mul(9)?.checked_add(ni)?;
        left = data.get(words.checked_mul(4)?..)?;
    }
    if !left.is_empty() {
        return None;
    }
    let meshes = unpack(b, vertex)?;
    for v in meshes.iter().flat_map(|m| &m.vertices) {
        if !v.pos.into_iter().chain(v.normal).chain(v.uv).all(f32::is_finite) || !v.aux.is_finite() {
            return None;
        }
    }
    let mut all = meshes.into_iter();
    let cliff = all.next()?;
    let stones = (0..super::PROTOS).map(|_| Some([all.next()?, all.next()?])).collect::<Option<Vec<_>>>()?;
    Some((cliff, stones))
}

/// The mesh a rock is drawn with.
pub(super) fn proto<'a>(all: &'a [[Mesh; 2]], r: &Rock) -> &'a Mesh {
    &all[r.proto][usize::from(r.scale.max_element() < 3.2)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_cached_columns_match_grid_samples_and_stop_between_layers() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let c = Cascade::design(20.0, -5.0);
        let wall = Wall::new(&c);
        let lo = Vec3::new(18.31, 44.4, -5.4);
        let mut g = Grid::new(lo, lo + Vec3::new(2.0, 4.0, 2.5), 0.19);
        let calls = AtomicUsize::new(0);
        assert!(wall.sample(&mut g, &|| calls.fetch_add(1, Ordering::Relaxed) == 0).is_none());
        let mut reference = g.clone();
        reference.update(|p, _, _| wall.at(p, &wall.column(p.x)));
        wall.sample(&mut g, &|| true).unwrap();
        assert_eq!(bytemuck::cast_slice::<_, u8>(&g.v), bytemuck::cast_slice::<_, u8>(&reference.v));
    }

    #[test]
    fn cascade_cache_respects_detail_and_rejects_invalid_meshes() {
        let mut c = Cascade::design(20.0, -5.0);
        let key = recipe(&c, 0.19, 56);
        assert_ne!(key, recipe(&c, 0.5, 56));
        assert_ne!(key, recipe(&c, 0.19, 24));
        c.edge_z = c.edge_z.next_up();
        assert_ne!(key, recipe(&c, 0.19, 56));

        let mut triangle = Mesh::new();
        triangle.vertices = [Vec3::ZERO, Vec3::X, Vec3::Z].map(|p| vertex(p, Vec3::Y, [0.1, 0.2], 0.7)).to_vec();
        triangle.indices = vec![0, 2, 1];
        let all = (triangle.clone(), vec![[triangle.clone(), triangle]; super::super::PROTOS]);
        let mut bytes = to_bytes(&all);
        assert_eq!(to_bytes(&from_bytes(&bytes).unwrap()), bytes);
        bytes.push(0);
        assert!(from_bytes(&bytes).is_none());
        bytes.pop();
        bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(from_bytes(&bytes).is_none());
        bytes[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(from_bytes(&bytes).is_none());
    }

    #[test]
    fn the_cliff_clears_the_water_and_comes_back_from_its_file() {
        let lay = crate::layout::Layout::new();
        let c = &lay.cascade;
        let (cliff, stones) = cut(c, &|| true).unwrap();
        assert!(cliff.triangle_count() > 20_000 && stones.len() == super::super::PROTOS);
        // under every brink the rock stays behind the water that leaves it
        let mut through = 0;
        for v in &cliff.vertices {
            let p = Vec3::from(v.pos);
            assert!(p.is_finite());
            for k in 0..TIERS {
                let foot = if k + 1 < TIERS { c.tier_y(k + 1, p.x) + 1.5 } else { POOL_LEVEL };
                let d = c.tier_y(k, p.x) - p.y;
                if p.x > c.x_lo && p.x < c.x_hi && d > 0.5 && p.y > foot && p.z > c.brink_z(k, p.x) + TIER_V[k] * (2.0 * d / 9.81).sqrt() {
                    through += 1;
                }
            }
        }
        assert!(through * 200 < cliff.vertices.len(), "{through} of {} points stand in the water", cliff.vertices.len());
        // the drawn ground stays inside the rock's steps
        let h = |x: f32, z: f32| lay.h(x, z);
        for k in 0..TIERS {
            let z = c.brink_z(k, c.chan_x) + 0.2;
            assert!(c.drawn_ground(c.chan_x, z, &h) < c.tier_y(k, c.chan_x) - 2.0, "tier {k}: the ground shows in front of the rock");
        }
        // the blast door's forecourt and the roads stay clear of it
        let door = Vec2::new(lay.bunker_door.x, lay.bunker_door.z);
        for v in &cliff.vertices {
            let p = Vec2::new(v.pos[0], v.pos[2]);
            if v.pos[1] < lay.h(p.x, p.y) {
                continue;
            }
            assert!(p.distance(door) > 18.0, "rock at {p:?} by the blast door");
            for road in &lay.roads {
                for s in road.pts.windows(2) {
                    let (a, b) = (Vec2::new(s[0].x, s[0].z), Vec2::new(s[1].x, s[1].z));
                    let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-6)).clamp(0.0, 1.0);
                    assert!(p.distance(a + (b - a) * t) > road.width * 0.5, "rock at {p:?} on a road {:?}", road.kind);
                }
            }
        }
        let all = (cliff, stones);
        let back = from_bytes(&to_bytes(&all)).expect("read back");
        assert_eq!(back.0.indices, all.0.indices);
        // to the last bit, or what is made from it and kept is not found again
        let bits = |m: &Mesh| bytemuck::cast_slice::<_, u8>(&m.vertices).to_vec();
        assert!(bits(&back.0) == bits(&all.0));
        assert_eq!(back.1[6][1].indices, all.1[6][1].indices);
        assert!(from_bytes(&to_bytes(&all)[..1000]).is_none());
    }
}
