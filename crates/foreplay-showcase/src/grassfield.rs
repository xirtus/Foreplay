//! Ground foliage placement for the island: where grass, ferns, wildflowers
//! and pebbles grow, and the camera-local instance stream that feeds the
//! engine's ground foliage scatter (`foreplay_render::mst_ground_system`:
//! `generate_ground_scatter_masked` + `GroundFoliageScatterGpu`).
//!
//! [`GrassField`] bakes one packed cover value per 1 m terrain cell from the
//! land masks (road, paving, dirt paths, forest, the no-vegetation `clear`
//! mask), the height-based beach sand, slope, inland water, and a
//! rasterised footprint of every built mesh that sits at ground level
//! (houses, walls, decks, quays). Grass therefore grows on lawns, meadows,
//! open hillsides, forest edges and town gardens, and never on roads, their
//! shoulders, paving, paths, sand, cliffs, water or under buildings and decks.
//! Every channel ramps smoothly, and instances sample it bilinearly, so the
//! edges fade instead of ending on a line.
//!
//! [`GrassStream`] scatters 16 m tiles around the camera on demand (cached),
//! each tile's instances sorted by their thinning rank, and gathers the
//! per-species instance lists with the distance-dependent density prefix
//! the shader fades with (`grass_keep` in `shaders/grass.wgsl`).

use crate::layout::{Layout, CELL, EXT_X, EXT_Z, LAKE_LEVEL};
use crate::mesh::Mesh;
use bevy_math::{Vec2, Vec3};
use foreplay_render::gpu_foliage_cull::GpuFoliageInstance;
use foreplay_render::mst_ground_system::{
    generate_ground_scatter_masked, GroundFoliageVertex, GroundScatterConfig, GroundScatterSite, GROUND_FOLIAGE_SPECIES_COUNT,
};
use std::collections::HashMap;

#[inline]
fn ss(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ------------------------------------------------------------ shader noise (CPU twins)

#[inline]
fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// `hash12` of shaders/common.wgsl.
pub fn hash12(p: Vec2) -> f32 {
    let mut p3 = Vec3::new(fract(p.x * 0.1031), fract(p.y * 0.1031), fract(p.x * 0.1031));
    let d = p3.dot(Vec3::new(p3.y, p3.z, p3.x) + Vec3::splat(33.33));
    p3 += Vec3::splat(d);
    fract((p3.x + p3.y) * p3.z)
}

/// `vnoise` of shaders/common.wgsl.
pub fn vnoise(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + Vec2::new(1.0, 0.0));
    let c = hash12(i + Vec2::new(0.0, 1.0));
    let d = hash12(i + Vec2::new(1.0, 1.0));
    let ab = a + (b - a) * u.x;
    let cd = c + (d - c) * u.x;
    ab + (cd - ab) * u.y
}

/// `fbm2` of shaders/common.wgsl.
pub fn fbm2(p: Vec2, oct: i32) -> f32 {
    let mut s = 0.0;
    let mut a = 0.5;
    let mut q = p;
    for _ in 0..oct {
        s += a * vnoise(q);
        q = Vec2::new(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y);
        a *= 0.5;
    }
    s
}

// ------------------------------------------------------------ cover field

/// Unpacked cover of one spot (all 0..1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cover {
    /// Grass density (lawn, meadow, dune grass).
    pub grass: f32,
    /// Lawn (0) to tall meadow grass (1).
    pub tall: f32,
    /// Green (0) to straw-dry tips (1).
    pub dry: f32,
    /// Ferns and forest-edge undergrowth.
    pub fern: f32,
    /// Pebbles at path edges and on stony slopes.
    pub pebble: f32,
}

impl Cover {
    /// Pack as `grass | tall << 8 | dry << 16 | fern(4 bits) << 24 | pebble(4 bits) << 28`
    /// (the layout `grass_cover` in scene.wgsl decodes).
    pub fn pack(&self) -> u32 {
        let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        let n = |v: f32| (v.clamp(0.0, 1.0) * 15.0).round() as u32;
        b(self.grass) | b(self.tall) << 8 | b(self.dry) << 16 | n(self.fern) << 24 | n(self.pebble) << 28
    }
    pub fn unpack(v: u32) -> Self {
        Self {
            grass: (v & 255) as f32 / 255.0,
            tall: ((v >> 8) & 255) as f32 / 255.0,
            dry: ((v >> 16) & 255) as f32 / 255.0,
            fern: ((v >> 24) & 15) as f32 / 15.0,
            pebble: ((v >> 28) & 15) as f32 / 15.0,
        }
    }
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        let l = |x: f32, y: f32| x + (y - x) * t;
        Self { grass: l(a.grass, b.grass), tall: l(a.tall, b.tall), dry: l(a.dry, b.dry), fern: l(a.fern, b.fern), pebble: l(a.pebble, b.pebble) }
    }
}

/// Ground cover baked per terrain cell (see the module docs).
pub struct GrassField {
    pub nx: usize,
    pub nz: usize,
    /// Packed [`Cover`] per cell (row-major like `Layout::height`).
    pub cover: Vec<u32>,
    height: Vec<f32>,
    /// Scatter this field's own ferns (off when Tessera draws the ferns, see `tryst_floor`).
    pub own_ferns: bool,
}

/// Built-up ground occupancy at 0.5 m: 1 bit where a built mesh touches the
/// ground or roofs it over at deck height (8x smaller than `Vec<u8>`).
struct Occupancy {
    nx: usize,
    nz: usize,
    data: Vec<u64>,
}

const OCC_RES: f32 = 0.5;

impl Occupancy {
    fn build(lay: &Layout, opaque: &Mesh) -> Self {
        // The footprint is a union of bits. Rasterize disjoint triangle
        // batches without locks, then OR the same cells a serial pass sets.
        let workers = crate::workers::pool().map_or(1, |p| p.current_num_threads().min(4));
        let n = opaque.triangle_count();
        if n < 100_000 || workers == 1 {
            return Self::raster(lay, opaque, &opaque.indices);
        }
        Self::parallel(lay, opaque, n.div_ceil(workers))
    }

    fn parallel(lay: &Layout, opaque: &Mesh, batch: usize) -> Self {
        let chunks: Vec<_> = opaque.indices.chunks(batch * 3).collect();
        let mut fields = crate::workers::each(&chunks, |indices| Self::raster(lay, opaque, indices));
        let mut out = fields.pop().expect("one or more triangle batches");
        for f in fields {
            for (target, &word) in out.data.iter_mut().zip(&f.data) {
                *target |= word;
            }
        }
        out
    }

    fn raster(lay: &Layout, opaque: &Mesh, indices: &[u32]) -> Self {
        let nx = (2.0 * EXT_X / OCC_RES) as usize + 1;
        let nz = (2.0 * EXT_Z / OCC_RES) as usize + 1;
        let mut data = vec![0u64; (nx * nz).div_ceil(64)];
        let cell = |x: f32, z: f32| -> (i64, i64) { (((x + EXT_X) / OCC_RES).floor() as i64, ((z + EXT_Z) / OCC_RES).floor() as i64) };
        let mut mark = |i: i64, j: i64| {
            if i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < nz {
                let idx = j as usize * nx + i as usize;
                data[idx >> 6] |= 1u64 << (idx & 63);
            }
        };
        let v = &opaque.vertices;
        for t in indices.chunks_exact(3) {
            let p = [v[t[0] as usize].pos, v[t[1] as usize].pos, v[t[2] as usize].pos];
            let mut lo_rel = f32::MAX;
            let mut hi_rel = f32::MIN;
            for q in &p {
                let r = q[1] - lay.h(q[0], q[2]);
                lo_rel = lo_rel.min(r);
                hi_rel = hi_rel.max(r);
            }
            // ground level up to stilted-deck height; buried foundations and roofs don't count
            if lo_rel > 4.2 || hi_rel < -0.3 {
                continue;
            }
            let a = Vec2::new(p[0][0], p[0][2]);
            let b = Vec2::new(p[1][0], p[1][2]);
            let c = Vec2::new(p[2][0], p[2][2]);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let (i0, j0) = cell(lo.x, lo.y);
            let (i1, j1) = cell(hi.x, hi.y);
            if (i1 - i0 + 1) * (j1 - j0 + 1) > 400_000 {
                continue;
            }
            let area2 = (b - a).perp_dot(c - a);
            if (i1 - i0) <= 2 && (j1 - j0) <= 2 {
                // small: its xz bounding box
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        mark(i, j);
                    }
                }
                continue;
            }
            if area2.abs() < 1e-4 {
                // vertical (walls): walk its edges in xz
                for (s0, s1) in [(a, b), (b, c), (c, a)] {
                    let steps = ((s1 - s0).length() / (OCC_RES * 0.5)).ceil().max(1.0) as i32;
                    for k in 0..=steps {
                        let q = s0 + (s1 - s0) * (k as f32 / steps as f32);
                        let (i, j) = cell(q.x, q.y);
                        mark(i, j);
                    }
                }
                continue;
            }
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let q = Vec2::new(-EXT_X + (i as f32 + 0.5) * OCC_RES, -EXT_Z + (j as f32 + 0.5) * OCC_RES);
                    let w0 = (b - q).perp_dot(c - q);
                    let w1 = (c - q).perp_dot(a - q);
                    let w2 = (a - q).perp_dot(b - q);
                    let inside = (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) || (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0);
                    if inside {
                        mark(i, j);
                    }
                }
            }
        }
        Self { nx, nz, data }
    }

    /// Fraction of built subcells within `r` subcells of the 1 m cell (i, j) (dilated).
    fn near(&self, ci: usize, cj: usize, r: i64) -> f32 {
        let s = (CELL / OCC_RES) as i64;
        let (bi, bj) = ((ci as i64) * s, (cj as i64) * s);
        let mut hit = 0;
        let mut tot = 0;
        for j in bj - r..=bj + r {
            for i in bi - r..=bi + r {
                tot += 1;
                if i >= 0 && j >= 0 && (i as usize) < self.nx && (j as usize) < self.nz {
                    let idx = j as usize * self.nx + i as usize;
                    if (self.data[idx >> 6] >> (idx & 63)) & 1 != 0 {
                        hit += 1;
                    }
                }
            }
        }
        hit as f32 / tot as f32
    }
}

// Include the real ground revision, water, playing fields, all masks
// and the merged mesh. A new building can shade a previously open cell.
fn cover_key(lay: &Layout, over: &[f32], mesh_key: u64) -> u64 {
    use crate::cave::file::hash;
    let key = hash(mesh_key, include_bytes!("grassfield.rs"));
    let key = hash(key, include_bytes!("grounds.rs"));
    let key = hash(key, include_bytes!("layout.rs"));
    let inputs = (
        lay.height.nx, lay.height.nz, lay.height.geometry(), lay.town.plaza, lay.town.radius,
        lay.lake_center, lay.pool_center, lay.pool_radius, lay.pitch, lay.rink, lay.court,
    );
    let key = hash(key, format!("{inputs:?}").as_bytes());
    let key = hash(key, bytemuck::cast_slice(&lay.height.data));
    let key = hash(key, bytemuck::cast_slice(&lay.masks.data));
    let key = hash(key, bytemuck::cast_slice(&lay.clear.data));
    hash(key, bytemuck::cast_slice(over))
}

impl GrassField {
    pub(crate) fn cached(lay: &Layout, opaque: &Mesh, over: &[f32], mesh_key: Option<u64>) -> Self {
        let (Some(dir), Some(key)) = (crate::cave::file::folder(), mesh_key) else {
            return Self::build(lay, opaque, over);
        };
        let key = cover_key(lay, over, key);
        let (nx, nz) = (lay.height.nx, lay.height.nz);
        let name = "island-grass-cover-";
        if let Some(cover) = crate::cooked::load_pod(&dir, name, key, nx * nz * size_of::<u32>())
            && cover.len() == nx * nz
        {
            return Self { nx, nz, cover, height: lay.height.data.clone(), own_ferns: true };
        }
        let field = Self::build(lay, opaque, over);
        if let Err(e) = crate::cooked::store(&dir, name, key, bytemuck::cast_slice(&field.cover)) {
            crate::load_log::note(&format!("[grass] cover cache unavailable: {e}"));
        }
        field
    }

    /// Bake the cover field. `opaque` is the scene's merged static mesh
    /// (buildings, walls, decks); everything built at ground level is kept clear.
    /// `over` is [`Layout::over_water`].
    pub fn build(lay: &Layout, opaque: &Mesh, over: &[f32]) -> Self {
        let t0 = std::time::Instant::now();
        let occ = Occupancy::build(lay, opaque);
        let t_occ = t0.elapsed();
        let (nx, nz) = (lay.height.nx, lay.height.nz);
        let mut cover = vec![0u32; nx * nz];
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 3);
        let rows_per = nz.div_ceil(threads);
        std::thread::scope(|s| {
            for (k, chunk) in cover.chunks_mut(rows_per * nx).enumerate() {
                let occ = &occ;
                s.spawn(move || {
                    for (r, row) in chunk.chunks_mut(nx).enumerate() {
                        let j = k * rows_per + r;
                        for (i, out) in row.iter_mut().enumerate() {
                            *out = cell_cover(lay, occ.near(i, j, 2), over[j * nx + i], i, j).pack();
                        }
                    }
                });
            }
        });
        crate::load_log::note(&format!("[grass] cover field {nx}x{nz} in {:?} (occupancy {:?})", t0.elapsed(), t_occ));
        Self { nx, nz, cover, height: lay.height.data.clone(), own_ferns: true }
    }

    /// Level ground with the same cover everywhere.
    #[cfg(test)]
    pub(crate) fn level(cover: Cover) -> Self {
        let (nx, nz) = ((2.0 * EXT_X / CELL) as usize + 1, (2.0 * EXT_Z / CELL) as usize + 1);
        Self { nx, nz, cover: vec![cover.pack(); nx * nz], height: vec![5.0; nx * nz], own_ferns: true }
    }

    fn at(&self, i: usize, j: usize) -> Cover {
        Cover::unpack(self.cover[j * self.nx + i])
    }

    /// Bilinear cover at a world spot.
    pub fn sample(&self, x: f32, z: f32) -> Cover {
        let fx = ((x + EXT_X) / CELL).clamp(0.0, (self.nx - 1) as f32 - 0.001);
        let fz = ((z + EXT_Z) / CELL).clamp(0.0, (self.nz - 1) as f32 - 0.001);
        let (i, j) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - i as f32, fz - j as f32);
        let a = Cover::lerp(self.at(i, j), self.at(i + 1, j), tx);
        let b = Cover::lerp(self.at(i, j + 1), self.at(i + 1, j + 1), tx);
        Cover::lerp(a, b, tz)
    }

    /// Terrain height (same bilinear grid as `Layout::h`).
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let fx = ((x + EXT_X) / CELL).clamp(0.0, (self.nx - 1) as f32 - 0.001);
        let fz = ((z + EXT_Z) / CELL).clamp(0.0, (self.nz - 1) as f32 - 0.001);
        let (i, j) = (fx as usize, fz as usize);
        let (tx, tz) = (fx - i as f32, fz - j as f32);
        let h = |i: usize, j: usize| self.height[j * self.nx + i];
        let a = h(i, j) + (h(i + 1, j) - h(i, j)) * tx;
        let b = h(i, j + 1) + (h(i + 1, j + 1) - h(i, j + 1)) * tx;
        a + (b - a) * tz
    }

    /// Any cover in the cell box `[i0, i1] x [j0, j1]`.
    fn any_in(&self, i0: usize, i1: usize, j0: usize, j1: usize) -> bool {
        (j0..=j1.min(self.nz - 1)).any(|j| self.cover[j * self.nx + i0..=j * self.nx + i1.min(self.nx - 1)].iter().any(|&c| c != 0))
    }

    /// Scatter site for the masked generator: per-species density, scale and
    /// height/dryness flags at a world spot.
    pub fn site(&self, x: f32, z: f32) -> Option<GroundScatterSite> {
        let c = self.sample(x, z);
        if c.grass + c.fern + c.pebble < 0.004 {
            return None;
        }
        let p = Vec2::new(x, z);
        let n = vnoise(p * 3.1 + Vec2::splat(7.7));
        // meadow flower drifts, a few daisies in the lawns
        let drift = ss(0.45, 0.72, vnoise(p * 0.08 + Vec2::splat(11.0)));
        let flower = c.grass * (c.tall * 0.075 * drift + (1.0 - c.tall) * 0.006) * (1.0 - c.dry * 0.6);
        let grass = c.grass * (1.0 - c.tall * 0.62);
        let fern = if self.own_ferns { c.fern * 0.11 } else { 0.0 };
        let pebble = c.pebble * 0.045;
        // per-site height (m) and dryness; the species pick decides which applies
        let lawn_h = 0.075 + 0.05 * n;
        let meadow_h = 0.38 + 0.34 * vnoise(p * 0.45 + Vec2::splat(2.3));
        let grass_h = lawn_h + (meadow_h - lawn_h) * c.tall;
        let hbyte = ((grass_h / 1.3).clamp(0.0, 1.0) * 255.0) as u32;
        let dry = ((c.dry.clamp(0.0, 1.0)) * 255.0) as u32;
        Some(GroundScatterSite {
            height: self.height(x, z),
            normal: Vec3::Y,
            density: [grass, fern, flower, pebble],
            scale: 1.0 + c.tall * 0.85,
            flags: hbyte << 8 | dry << 16,
        })
    }
}

/// Cover at the 1 m cell nearest a world spot, from the layout alone (no
/// building footprints): for picking camera spots and tests.
pub fn cover_at(lay: &Layout, x: f32, z: f32) -> Cover {
    let i = ((x + EXT_X) / CELL).round().clamp(0.0, (lay.height.nx - 1) as f32) as usize;
    let j = ((z + EXT_Z) / CELL).round().clamp(0.0, (lay.height.nz - 1) as f32) as usize;
    let p = Vec2::new(x, z);
    let river = lay.river.iter().zip(lay.river_width.iter()).map(|(q, w)| (p.distance(Vec2::new(q.x, q.z)) - w * 0.5, q.y)).fold((12.0, f32::MIN), |a, b| if b.0 < a.0 { b } else { a });
    cell_cover(lay, 0.0, if river.1 > f32::MIN { lay.height.data[j * lay.height.nx + i] - river.1 } else { crate::layout::FAR_FROM_WATER }, i, j)
}

/// Cover rules for one 1 m cell.
fn cell_cover(lay: &Layout, built: f32, over_water: f32, i: usize, j: usize) -> Cover {
    let (nx, nz) = (lay.height.nx, lay.height.nz);
    let k = j * nx + i;
    let h = lay.height.data[k];
    if h < 0.5 || i == 0 || j == 0 || i + 1 >= nx || j + 1 >= nz {
        return Cover::default();
    }
    let p = Vec2::new(-EXT_X + i as f32 * CELL, -EXT_Z + j as f32 * CELL);
    let hd = |di: i64, dj: i64| lay.height.data[((j as i64 + dj) as usize) * nx + (i as i64 + di) as usize];
    let n = Vec3::new(-(hd(1, 0) - hd(-1, 0)), 2.0 * CELL, -(hd(0, 1) - hd(0, -1))).normalize();
    let slope = 1.0 - n.y;
    let m = lay.masks.data[k];
    let (road, paved, dirt, forest) = (m[0], m[1], m[2], m[3]);
    let t = &lay.town;
    let town = 1.0 - ss(t.radius - 2.0, t.radius + 6.0, p.distance(Vec2::new(t.plaza.x, t.plaza.z)));
    // Mown grass is lawn, where the bushes were cleared away.
    let mown = lay.mown(p);
    let clear = lay.clear.data[k] * (1.0 - town) * (1.0 - mown);
    // water: sea, lake, plunge pool, river (with a damp margin)
    let lake = Vec2::new(lay.lake_center.x, lay.lake_center.z);
    let pool = Vec2::new(lay.pool_center.x, lay.pool_center.z);
    let mut water = ss(0.5, 1.1, h);
    if p.distance(lake) < 130.0 {
        water *= ss(LAKE_LEVEL + 0.3, LAKE_LEVEL + 1.4, h);
    }
    water *= ss(lay.pool_radius + 1.5, lay.pool_radius + 4.0, p.distance(pool));
    // blades begin where the bank dries, raggedly (`bank` in fs_terrain)
    water *= ss(0.45, 0.95, over_water + (fbm2(p * 0.35 + Vec2::splat(9.0), 2) - 0.5) * 0.7);
    let open = (1.0 - ss(0.0, 0.22, road)) * (1.0 - ss(0.02, 0.2, paved)) * (1.0 - ss(0.08, 0.35, dirt)) * (1.0 - ss(0.15, 0.5, clear)) * (1.0 - ss(0.0, 0.25, built));
    // the terrain's own sand (fs_terrain `beach`) plus a margin
    let macro2 = fbm2(p * 0.07 + Vec2::splat(3.0), 3);
    let beach = (1.0 - ss(1.4, 3.2, h + (macro2 - 0.5) * 0.8)) * (1.0 - ss(0.25, 0.45, slope));
    let sand = (beach + 1.0 - ss(1.0, 2.0, h)).clamp(0.0, 1.0);
    let rocky = ss(0.27, 0.42, slope + (macro2 - 0.5) * 0.08);
    let base = open * water * (1.0 - rocky);
    // lawn / meadow: open land, thinning into the forest; patchy on the wild hills
    let patch = 1.0 - (1.0 - town) * 0.55 * (1.0 - ss(0.18, 0.42, fbm2(p * 0.09 + Vec2::splat(1.3), 2) + 0.12));
    let mut grass = base * (1.0 - ss(0.02, 0.3, sand)) * (1.0 - ss(0.35, 0.8, forest)) * (patch + (1.0 - patch) * mown);
    // meadow: tall grass on the open hills, mown lawn near roads, paths and in town
    let road_near = {
        let mut r: f32 = 0.0;
        for (di, dj) in [(-6i64, 0i64), (6, 0), (0, -6), (0, 6), (-4, -4), (4, 4), (-4, 4), (4, -4)] {
            let (ii, jj) = (i as i64 + di, j as i64 + dj);
            if ii >= 0 && jj >= 0 && (ii as usize) < nx && (jj as usize) < nz {
                let q = lay.masks.data[jj as usize * nx + ii as usize];
                r = r.max(q[0]).max(q[1]).max(q[2] * 0.8);
            }
        }
        r
    };
    let mut tall = (ss(0.4, 0.68, fbm2(p * 0.018 + Vec2::splat(7.0), 3)) + ss(14.0, 45.0, h) * 0.35).clamp(0.0, 1.0);
    tall *= (1.0 - mown) * (1.0 - town) * (1.0 - ss(0.05, 0.45, road_near)) * (1.0 - ss(0.3, 0.6, slope + 0.1)) * (1.0 - ss(0.5, 0.8, forest));
    let mut dry = (ss(0.55, 0.85, fbm2(p * 0.047 + Vec2::splat(3.0), 3)) * 0.75 + tall * 0.25 + ss(0.1, 0.4, slope) * 0.25).clamp(0.0, 1.0);
    dry *= (1.0 - town * 0.6) * (1.0 - 0.6 * mown);
    // sparse dry grass only at the back of the beach dune
    let dune = ss(0.12, 0.35, beach) * (1.0 - ss(0.62, 0.9, beach)) * ss(1.6, 2.2, h) * base;
    let dune_d = dune * ss(0.42, 0.68, fbm2(p * 0.11 + Vec2::splat(5.0), 2)) * 0.22;
    if dune_d > grass {
        let w = ((dune_d - grass) / dune_d.max(1e-4)).clamp(0.0, 1.0);
        dry = dry + (1.0 - dry) * w;
        tall = tall + (0.55 - tall) * w;
        grass = dune_d;
    }
    // ferns along the forest edge and thinly under the canopy
    let fern = base * (ss(0.15, 0.4, forest) * (1.0 - ss(0.7, 0.95, forest)) * 0.85 + ss(0.6, 0.9, forest) * 0.25) * (1.0 - ss(0.02, 0.3, sand));
    // pebbles: path edges and stony slopes
    let path_edge = ss(0.08, 0.3, dirt) * (1.0 - ss(0.55, 0.85, dirt));
    let stony = ss(0.22, 0.34, slope) * (1.0 - ss(0.5, 0.62, slope));
    let pebble = (path_edge * 0.8 + stony * 0.35) * water * (1.0 - ss(0.0, 0.25, built)) * (1.0 - ss(0.1, 0.4, road)) * (1.0 - ss(0.1, 0.4, paved)) * (1.0 - ss(0.4, 0.9, sand));
    // and washed out of the banks of river, pool and lake
    let washed = (1.0 - ss(0.5, 1.0, over_water)) * ss(-0.5, -0.2, over_water) * ss(0.35, 0.65, fbm2(p * 0.11 + Vec2::splat(31.0), 2)) * (1.0 - ss(0.0, 0.25, road + paved + built));
    Cover { grass, tall, dry, fern, pebble: pebble.max(washed) }
}

// ------------------------------------------------------------ distance thinning

/// Fraction of instances kept at camera distance `d` (m); must match
/// `grass_keep` in shaders/grass.wgsl. Past [`GRASS_FAR`] the painted lawn
/// and the far groundcover cards carry the field.
pub fn grass_keep(d: f32) -> f32 {
    let k = (1.0 + (0.42 - 1.0) * ss(8.0, 26.0, d)) * (1.0 + (0.4 - 1.0) * ss(26.0, 58.0, d)) * (1.0 - ss(56.0, GRASS_FAR, d));
    k.clamp(0.0, 1.0)
}

/// Blade draw distance (m).
pub const GRASS_FAR: f32 = 68.0;
/// LOD tier distances (per-blade tufts, coarse tufts, far tufts).
pub const GRASS_LODS: [f32; 3] = [9.0, 24.0, GRASS_FAR];
/// Thinning fade band (rank units), shared with the shader.
pub const KEEP_BAND: f32 = 0.06;
/// Resident instance capacity per species.
pub const CAPACITY: [u32; GROUND_FOLIAGE_SPECIES_COUNT] = [200_000, 24_000, 24_000, 12_000];

#[inline]
fn rank_of(inst: &GpuFoliageInstance) -> f32 {
    (inst.species_flags[3] & 0xffff) as f32 / 65535.0
}

// ------------------------------------------------------------ tile stream

const TILE: f32 = 16.0;
/// Full stratified density (sites per m^2 at density 1).
const FULL_DENSITY: f32 = 22.0;

struct Tile {
    per_species: [Vec<GpuFoliageInstance>; GROUND_FOLIAGE_SPECIES_COUNT],
    last_used: u64,
}

/// Camera-local tile cache and instance gather (see the module docs).
pub struct GrassStream {
    tiles: HashMap<(i32, i32), Tile>,
    frame: u64,
    /// Per-species instances of the last gather.
    pub gathered: [Vec<GpuFoliageInstance>; GROUND_FOLIAGE_SPECIES_COUNT],
    /// Camera position of the last gather.
    pub center: Option<Vec3>,
}

impl Default for GrassStream {
    fn default() -> Self {
        Self::new()
    }
}

impl GrassStream {
    pub fn new() -> Self {
        Self { tiles: HashMap::new(), frame: 0, gathered: Default::default(), center: None }
    }

    fn make_tile(field: &GrassField, key: (i32, i32)) -> [Vec<GpuFoliageInstance>; GROUND_FOLIAGE_SPECIES_COUNT] {
        let lo = Vec2::new(key.0 as f32 * TILE, key.1 as f32 * TILE);
        let hi = lo + Vec2::splat(TILE);
        let ci = |x: f32| (((x + EXT_X) / CELL).floor().max(0.0)) as usize;
        let cj = |z: f32| (((z + EXT_Z) / CELL).floor().max(0.0)) as usize;
        if hi.x < -EXT_X || hi.y < -EXT_Z || lo.x > EXT_X || lo.y > EXT_Z || !field.any_in(ci(lo.x), ci(hi.x) + 1, cj(lo.y), cj(hi.y) + 1) {
            return Default::default();
        }
        let seed = (key.0 as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (key.1 as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ 0x6A55_F1E1_D0C0;
        let cfg = GroundScatterConfig {
            bounds_min_xz: lo.to_array(),
            bounds_max_xz: hi.to_array(),
            target_count: (TILE * TILE * FULL_DENSITY) as usize,
            seed,
            ..GroundScatterConfig::default()
        };
        let mut set = generate_ground_scatter_masked(&cfg, |x, z| field.site(x, z));
        for list in &mut set.per_species {
            list.sort_by(|a, b| rank_of(a).total_cmp(&rank_of(b)));
        }
        set.per_species
    }

    /// Bring the tiles around `eye` into the cache (at most `budget` new
    /// tiles, nearest first; `usize::MAX` for captures) and gather the
    /// distance-thinned per-species instance lists into `self.gathered`.
    /// Returns the number of tiles generated.
    pub fn update(&mut self, field: &GrassField, eye: Vec3, budget: usize) -> usize {
        self.frame += 1;
        let frame = self.frame;
        let reach = GRASS_FAR + TILE;
        let (k0, k1) = (((eye.x - reach) / TILE).floor() as i32, ((eye.x + reach) / TILE).floor() as i32);
        let (l0, l1) = (((eye.z - reach) / TILE).floor() as i32, ((eye.z + reach) / TILE).floor() as i32);
        let tile_dist = |k: i32, l: i32| -> f32 {
            let lo = Vec2::new(k as f32 * TILE, l as f32 * TILE);
            let q = Vec2::new(eye.x, eye.z).clamp(lo, lo + Vec2::splat(TILE));
            Vec3::new(q.x, field.height(q.x, q.y), q.y).distance(eye).max(Vec2::new(q.x, q.y).distance(Vec2::new(eye.x, eye.z)))
        };
        let mut want: Vec<((i32, i32), f32)> = Vec::new();
        for l in l0..=l1 {
            for k in k0..=k1 {
                let d = tile_dist(k, l);
                if d < GRASS_FAR {
                    want.push(((k, l), d));
                }
            }
        }
        want.sort_by(|a, b| a.1.total_cmp(&b.1));
        let missing: Vec<(i32, i32)> = want.iter().filter(|(key, _)| !self.tiles.contains_key(key)).map(|(key, _)| *key).take(budget).collect();
        let made = missing.len();
        if !missing.is_empty() {
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 3);
            let per = missing.len().div_ceil(threads);
            let built: Vec<((i32, i32), [Vec<GpuFoliageInstance>; GROUND_FOLIAGE_SPECIES_COUNT])> = std::thread::scope(|s| {
                let hs: Vec<_> = missing.chunks(per).map(|ch| s.spawn(move || ch.iter().map(|&key| (key, Self::make_tile(field, key))).collect::<Vec<_>>())).collect();
                hs.into_iter().flat_map(|h| h.join().expect("grass tile thread")).collect()
            });
            for (key, per_species) in built {
                self.tiles.insert(key, Tile { per_species, last_used: frame });
            }
        }
        for list in &mut self.gathered {
            list.clear();
        }
        for (key, d) in &want {
            let Some(tile) = self.tiles.get_mut(key) else { continue };
            tile.last_used = frame;
            // conservative: the camera may move a little before the next gather
            let keep = grass_keep((d - 3.0).max(0.0)) + KEEP_BAND;
            for (s, list) in tile.per_species.iter().enumerate() {
                let n = list.partition_point(|inst| rank_of(inst) < keep);
                let room = CAPACITY[s] as usize - self.gathered[s].len().min(CAPACITY[s] as usize);
                self.gathered[s].extend_from_slice(&list[..n.min(room)]);
            }
        }
        // drop tiles unused for a while (keeps the cache to a few hundred)
        if self.tiles.len() > 400 {
            self.tiles.retain(|_, t| t.last_used + 240 > frame);
        }
        self.center = Some(eye);
        made
    }

    /// Cached tile count.
    pub fn cached_tiles(&self) -> usize {
        self.tiles.len()
    }
}

// ------------------------------------------------------------ meshes

/// Mesh of one species with its LOD index ranges `(first, count)`.
pub struct SpeciesMesh {
    pub vertices: Vec<GroundFoliageVertex>,
    pub indices: Vec<u32>,
    pub lods: [(u32, u32); 3],
}

/// Small deterministic RNG for mesh building.
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

/// Vertex encoding of the host grass shader (`vs_grass`): `pos` = blade
/// centre line point (unit height: the tallest point of the mesh is 1),
/// `normal` = half-width side vector at that point (m, scaled with the
/// instance footprint and widened with distance), `uv.x` = element index +
/// side (0 / 1, 0.5 on the centre line), `uv.y` = position along the blade
/// (0 root, 1 tip). Elements >= 64 are flower heads, see [`wildflower`].
fn push(v: &mut Vec<GroundFoliageVertex>, c: Vec3, side: Vec3, u: f32, t: f32) -> u32 {
    v.push(GroundFoliageVertex { pos: c.to_array(), normal: side.to_array(), uv: [u, t] });
    (v.len() - 1) as u32
}

/// One curved tapered blade (or frond) of `segs` quads plus a tip triangle.
/// `w(t)` is the half width.
#[allow(clippy::too_many_arguments)]
fn blade(v: &mut Vec<GroundFoliageVertex>, ix: &mut Vec<u32>, root: Vec3, dir: Vec2, lean: f32, curl: f32, len: f32, half_w: f32, segs: usize, id: f32, taper_pow: f32) {
    let d3 = Vec3::new(dir.x, 0.0, dir.y);
    let side_dir = Vec3::new(-dir.y, 0.0, dir.x);
    let mut prev: Option<(u32, u32)> = None;
    for s in 0..=segs {
        let t = s as f32 / (segs + 1) as f32 * 1.0;
        let t = t.powf(0.9);
        let ang = lean + curl * t;
        // integrate the bending centre line (cheap closed form: arc of growing angle)
        let c = root + d3 * (len * (ang * 0.5).sin() * t * 1.6).min(len * t) + Vec3::Y * len * t * ang.cos().max(0.25);
        let w = half_w * (1.0 - t.powf(taper_pow) * 0.82);
        let a = push(v, c, -side_dir * w, id, t);
        let b = push(v, c, side_dir * w, id + 1.0, t);
        if let Some((pa, pb)) = prev {
            ix.extend_from_slice(&[pa, pb, b, pa, b, a]);
        }
        prev = Some((a, b));
    }
    let ang = lean + curl;
    let tip = root + d3 * (len * (ang * 0.5).sin() * 1.6).min(len) + Vec3::Y * len * ang.cos().max(0.25);
    let tp = push(v, tip, Vec3::ZERO, id + 0.5, 1.0);
    let (pa, pb) = prev.expect("blade rows");
    ix.extend_from_slice(&[pa, pb, tp]);
}

/// Normalise centre-line heights so the tallest point is 1.
fn normalise(v: &mut [GroundFoliageVertex]) {
    let top = v.iter().map(|q| q.pos[1]).fold(1e-4f32, f32::max);
    for q in v.iter_mut() {
        q.pos[1] /= top;
    }
}

/// Grass tuft: 18 per-blade curved blades (LOD0), 8 coarse blades (LOD1), 3 far blades (LOD2).
pub fn grass_tuft() -> SpeciesMesh {
    let mut v = Vec::new();
    let mut ix = Vec::new();
    let mut lods = [(0u32, 0u32); 3];
    for (lod, (n, segs, wmul, seed)) in [(18usize, 4usize, 1.0f32, 11u64), (8, 1, 1.7, 12), (3, 0, 2.6, 13)].into_iter().enumerate() {
        let first = ix.len() as u32;
        let mut r = Rng(seed);
        for b in 0..n {
            // golden-angle spread so any prefix covers the disc
            let a = b as f32 * 2.399_963 + r.range(-0.3, 0.3);
            let rad = 0.075 * ((b as f32 + 0.5) / n as f32).sqrt();
            let root = Vec3::new(a.cos() * rad, 0.0, a.sin() * rad);
            let out = Vec2::new(a.cos(), a.sin());
            let turn = r.range(-0.9, 0.9);
            let dir = Vec2::new(out.x * turn.cos() - out.y * turn.sin(), out.x * turn.sin() + out.y * turn.cos());
            let len = r.range(0.62, 1.0);
            let lean = r.range(0.08, 0.45);
            let curl = r.range(0.25, 0.9) * len;
            let hw = r.range(0.0025, 0.0042) * wmul;
            blade(&mut v, &mut ix, root, dir, lean, curl, len, hw, segs.max(1), (b * 2) as f32, 1.6);
            let _ = segs;
        }
        lods[lod] = (first, ix.len() as u32 - first);
    }
    normalise(&mut v);
    SpeciesMesh { vertices: v, indices: ix, lods }
}

/// Fern: arching fronds, twice cut: a thin rachis with pairs of pinnae, longest a third of the way
/// up, and each pinna cut into pinnules (LOD0); plain pinnae further out.
pub fn fern() -> SpeciesMesh {
    let mut v = Vec::new();
    let mut ix = Vec::new();
    let mut lods = [(0u32, 0u32); 3];
    for (lod, (n, segs, seed)) in [(7usize, 17usize, 21u64), (6, 11, 22), (4, 6, 23)].into_iter().enumerate() {
        let first = ix.len() as u32;
        let mut r = Rng(seed);
        for f in 0..n {
            let a = f as f32 * std::f32::consts::TAU / n as f32 + r.range(-0.25, 0.25);
            let dir = Vec2::new(a.cos(), a.sin());
            let d3 = Vec3::new(dir.x, 0.0, dir.y);
            let side_dir = Vec3::new(-dir.y, 0.0, dir.x);
            let len = r.range(0.75, 1.0);
            let rise = r.range(0.7, 1.05);
            let id = (f * 2) as f32;
            // arch: up then over
            let at = |t: f32| d3 * len * t * 0.95 + Vec3::Y * (rise * len * (t * 2.2).min(1.0).sin() * (1.0 - t * t * 0.6));
            let mut prev: Option<(u32, u32)> = None;
            for s in 0..=segs {
                let t = s as f32 / segs as f32;
                let c = at(t);
                let w = 0.0032 * (1.0 - t * 0.7);
                let a2 = push(&mut v, c, -side_dir * w, id, t);
                let b2 = push(&mut v, c, side_dir * w, id + 1.0, t);
                if let Some((pa, pb)) = prev {
                    ix.extend_from_slice(&[pa, pb, b2, pa, b2, a2]);
                }
                prev = Some((a2, b2));
                // a pair of pinnae along this segment (none on the bare stipe)
                if s + 1 <= segs && t > 0.14 {
                    let t1 = (s as f32 + 1.0) / segs as f32;
                    let c1 = at(t1);
                    // longest a third of the way up, down to nothing at the tip
                    let shape = ((t - 0.02) / 0.30).min(1.0).powf(0.6) * (1.0 - (t - 0.30).max(0.0) / 0.70).powf(0.85);
                    let leaf = len * (0.23 * shape + 0.012) * r.range(0.92, 1.08);
                    let fwd = (c1 - c).normalize_or_zero();
                    for sg in [-1.0f32, 1.0] {
                        // the two of a pair stand a little apart
                        let base = c.lerp(c1, if sg < 0.0 { 0.35 } else { 0.6 });
                        let dir_l = (side_dir * sg * 0.92 + fwd * 0.30).normalize();
                        let lat = (fwd - dir_l * fwd.dot(dir_l)).normalize_or_zero();
                        let droop = r.range(0.10, 0.26);
                        let on = |u: f32| base + dir_l * (leaf * u) - Vec3::Y * (leaf * (0.04 * u + droop * u * u));
                        let half_w = (c1 - c).length() * [0.62, 0.55, 0.5][lod];
                        if lod > 0 {
                            let tt = |u: f32| t + (t1 - t) * 0.5 + 0.08 * u;
                            let q = [(0.0, 0.0), (0.38, half_w), (0.38, -half_w), (1.0, 0.0)].map(|(u, w)| push(&mut v, on(u) + lat * w, Vec3::ZERO, id + 0.5, tt(u)));
                            ix.extend_from_slice(&[q[0], q[2], q[1], q[1], q[2], q[3]]);
                            continue;
                        }
                        // each cut to its rib into round-ended pinnules that lean to its tip
                        let n = if leaf > 0.15 * len { 9 } else if leaf > 0.07 * len { 6 } else { 3 };
                        for k in 0..n {
                            let (u0, u1) = (k as f32 / n as f32, (k as f32 + 0.97) / n as f32);
                            let w = half_w * (1.0 - u0.powf(1.6) * 0.86) * if k == 0 { 0.8 } else { 1.0 };
                            let tt = t + (t1 - t) * 0.5 + 0.08 * u0;
                            let (a, b) = (on(u0), on(u1));
                            let lean = (b - a) * 0.45;
                            for e in [-1.0f32, 1.0] {
                                let out = lat * (w * e) - Vec3::Y * (w * 0.16);
                                let q = [a, b, a.lerp(b, 0.80) + lean + out * 0.86, a.lerp(b, 0.30) + lean + out].map(|p| push(&mut v, p, Vec3::ZERO, id + 0.5, tt));
                                ix.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
                            }
                        }
                    }
                }
            }
        }
        lods[lod] = (first, ix.len() as u32 - first);
    }
    normalise(&mut v);
    SpeciesMesh { vertices: v, indices: ix, lods }
}

/// Wildflowers: thin stems with leaves, and on each a head of single petals round a domed middle.
/// A corner of a head (elements >= 64) keeps the head's place in `pos` and how far off that it
/// lies (m) in `normal`: the shader opens it flat like a daisy, or closes it to a cup or a tuft.
pub fn wildflower() -> SpeciesMesh {
    let mut v = Vec::new();
    let mut ix = Vec::new();
    let mut lods = [(0u32, 0u32); 3];
    for (lod, (stems, petals, seed)) in [(5usize, 11usize, 31u64), (4, 6, 32), (2, 5, 33)].into_iter().enumerate() {
        let first = ix.len() as u32;
        let mut r = Rng(seed);
        for s in 0..stems {
            let a = s as f32 * 2.399 + r.range(-0.4, 0.4);
            let dir = Vec2::new(a.cos(), a.sin());
            let off = 0.02 + 0.11 * (s as f32 / stems as f32).sqrt();
            let root = Vec3::new(dir.x * off, 0.0, dir.y * off);
            let len = r.range(0.55, 1.0);
            let lean = r.range(0.05, 0.3);
            blade(&mut v, &mut ix, root, dir, lean, 0.12, len, 0.0016, if lod == 0 { 4 } else { 1 }, (s * 2) as f32, 0.3);
            let tip = Vec3::from(v[v.len() - 1].pos);
            if lod == 0 {
                // a leaf at its foot and one half way up
                blade(&mut v, &mut ix, root, Vec2::new(-dir.y, dir.x), 0.9, 0.5, len * 0.32, 0.007, 2, (s * 2 + 20) as f32, 1.0);
                blade(&mut v, &mut ix, root.lerp(tip, 0.45), Vec2::new(dir.y, -dir.x), 0.7, 0.7, len * 0.16, 0.0035, 1, (s * 2 + 30) as f32, 1.0);
            }
            // it looks up and a little to the side its stem leans to
            let up = Vec3::new(dir.x * r.range(0.1, 0.5), 1.0, dir.y * r.range(0.1, 0.5)).normalize();
            let x = up.cross(Vec3::Z).normalize_or(Vec3::X);
            let z = x.cross(up);
            let size = r.range(0.015, 0.021) * [1.0, 1.15, 1.5][lod];
            let core = size * 0.32;
            let mut put = |o: Vec3, u: f32, t: f32| push(&mut v, tip, o, u, t);
            for k in 0..petals {
                let pa = (k as f32 + r.range(-0.18, 0.18)) * std::f32::consts::TAU / petals as f32;
                let (out, side) = (x * pa.cos() + z * pa.sin(), z * pa.cos() - x * pa.sin());
                let long = size * r.range(0.86, 1.08);
                let wide = size * 2.3 / petals as f32;
                // every other one lies a little lower, all droop at their ends
                let low = up * size * if k % 2 == 0 { 0.02 } else { -0.05 };
                if lod == 0 {
                    let q = [
                        put(out * core * 0.6 + low, 66.0, 0.0),
                        put(out * long * 0.62 - side * wide + low + up * size * 0.09, 66.0, 0.62),
                        put(out * long * 0.62 + side * wide + low + up * size * 0.09, 66.0, 0.62),
                        put(out * long - side * wide * 0.52 + low, 66.0, 1.0),
                        put(out * long + side * wide * 0.52 + low, 66.0, 1.0),
                    ];
                    ix.extend_from_slice(&[q[0], q[1], q[2], q[1], q[3], q[4], q[1], q[4], q[2]]);
                } else {
                    let q = [put(out * core * 0.4 + low, 66.0, 0.2), put(out * long - side * wide * 0.9 + low, 66.0, 0.9), put(out * long + side * wide * 0.9 + low, 66.0, 0.9)];
                    ix.extend_from_slice(&q);
                }
            }
            // the middle: a low dome
            let n = [7usize, 4, 3][lod];
            let top = put(up * core * 0.62, 64.0, 1.0);
            let ring: Vec<u32> = (0..n)
                .map(|k| {
                    let pa = k as f32 * std::f32::consts::TAU / n as f32;
                    put((x * pa.cos() + z * pa.sin()) * core + up * core * 0.10, 64.0, 0.0)
                })
                .collect();
            for k in 0..n {
                ix.extend_from_slice(&[top, ring[k], ring[(k + 1) % n]]);
            }
        }
        lods[lod] = (first, ix.len() as u32 - first);
    }
    normalise(&mut v);
    SpeciesMesh { vertices: v, indices: ix, lods }
}

/// Pebbles: four stones that water has rolled, each of its own shape, sunk a little in the ground.
/// `normal` is the stone's own, for the light.
pub fn pebbles() -> SpeciesMesh {
    let mut v = Vec::new();
    let mut ix = Vec::new();
    let mut lods = [(0u32, 0u32); 3];
    // where, how long, wide and high, how it is turned
    let stones: [([f32; 2], [f32; 3], f32, u64); 4] = [([0.0, 0.0], [0.125, 0.092, 0.060], 0.4, 41), ([0.17, 0.08], [0.078, 0.060, 0.044], 1.9, 42), ([-0.11, 0.14], [0.092, 0.075, 0.040], 2.8, 43), ([0.05, -0.15], [0.050, 0.042, 0.030], 0.9, 44)];
    for (lod, (round, rows, n)) in [(14usize, 6usize, 4usize), (9, 4, 4), (6, 2, 3)].into_iter().enumerate() {
        let first = ix.len() as u32;
        for &(c, [a, b, h], turn, seed) in &stones[..n] {
            let mut r = Rng(seed);
            // a few broad dents and flats make it no egg
            let dents: Vec<(Vec3, f32)> = (0..7).map(|_| (Vec3::new(r.range(-1.0, 1.0), r.range(-0.2, 1.0), r.range(-1.0, 1.0)).normalize_or(Vec3::Y), r.range(0.76, 0.93))).collect();
            let at = |d: Vec3| {
                let far = dents.iter().fold(1.0f32, |f, (n, cut)| {
                    let k = d.dot(*n);
                    // smoothly the nearer of the ball and the flat
                    if k > 0.05 { let g = cut / k; let s = (0.5 + 0.5 * (f - g) / 0.16).clamp(0.0, 1.0); f + (g - f) * s - 0.16 * s * (1.0 - s) } else { f }
                });
                let q = d * far * Vec3::new(a, h, b);
                let (s, co) = turn.sin_cos();
                Vec3::new(c[0] + q.x * co - q.z * s, q.y + h * 0.35, c[1] + q.x * s + q.z * co)
            };
            let dir = |i: f32, k: f32| {
                let (low, w) = (-0.42 + (std::f32::consts::FRAC_PI_2 + 0.42) * k, i / round as f32 * std::f32::consts::TAU);
                Vec3::new(low.cos() * w.cos(), low.sin(), low.cos() * w.sin())
            };
            let base = v.len() as u32;
            for k in 0..=rows {
                for i in 0..round {
                    let (i, k) = (i as f32 + 0.5 * (k % 2) as f32, k as f32 / rows as f32);
                    let d = dir(i, k);
                    let side = d.cross(Vec3::Y).normalize_or(Vec3::X) * 0.12;
                    let over = side.cross(d);
                    let n = (at((d + over).normalize()) - at((d - over).normalize())).cross(at((d + side).normalize()) - at((d - side).normalize())).normalize_or(Vec3::Y);
                    let p = at(d);
                    let n = if n.dot(d) < 0.0 { -n } else { n };
                    push(&mut v, p, n, 128.5, k);
                }
            }
            let round = round as u32;
            for k in 0..rows as u32 {
                for i in 0..round {
                    let e = (i + 1) % round;
                    let (p, q) = (base + k * round, base + (k + 1) * round);
                    // rows are turned by half a step against each other
                    if k % 2 == 0 {
                        ix.extend_from_slice(&[p + i, q + i, p + e, p + e, q + i, q + e]);
                    } else {
                        ix.extend_from_slice(&[p + i, q + i, q + e, p + i, q + e, p + e]);
                    }
                }
            }
        }
        lods[lod] = (first, ix.len() as u32 - first);
    }
    let top = v.iter().map(|q| q.pos[1]).fold(1e-4f32, f32::max);
    for q in v.iter_mut() {
        q.pos = q.pos.map(|x| x / top);
    }
    SpeciesMesh { vertices: v, indices: ix, lods }
}

/// Trample spheres for the renderer from the hero's feet and the wheels in
/// contact with the ground: `(centre, radius)`. Hero first, then wheels.
pub fn trample_spheres(hero_feet: Option<Vec3>, wheels: impl IntoIterator<Item = Vec3>) -> Vec<(Vec3, f32)> {
    let mut out = Vec::new();
    if let Some(f) = hero_feet {
        out.push((f + Vec3::Y * 0.1, 0.55));
    }
    out.extend(wheels.into_iter().map(|w| (w + Vec3::Y * 0.15, 0.62)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    #[test]
    fn parallel_occupancy_matches_serial_and_tracks_water() {
        let (lay, _) = field();
        let mut m = Mesh::new();
        for (x, z) in [(0., 0.), (0.1, 0.2), (20., 15.), (-11., 7.)] {
            let first = m.vertices.len() as u32;
            for (dx, dz) in [(0., 0.), (6., 2.), (3., 4.)] {
                let pos = [x + dx, lay.h(x + dx, z + dz), z + dz];
                m.vertices.push(crate::mesh::Vertex { pos, ..Default::default() });
            }
            m.indices.extend([first, first + 1, first + 2]);
        }
        let serial = Occupancy::raster(lay, &m, &m.indices);
        assert!(serial.data.iter().any(|&w| w != 0));
        assert!(serial.data == Occupancy::parallel(lay, &m, 1).data);
        let mut over = lay.over_water();
        let key = cover_key(lay, &over, 1);
        assert_ne!(key, cover_key(lay, &over, 2));
        over[0] = 2.0;
        assert_ne!(key, cover_key(lay, &over, 1));
    }

    fn field() -> &'static (Layout, GrassField) {
        static F: OnceLock<(Layout, GrassField)> = OnceLock::new();
        F.get_or_init(|| {
            let lay = Layout::new();
            let f = GrassField::build(&lay, &Mesh::new(), &lay.over_water());
            (lay, f)
        })
    }

    #[test]
    fn cover_packs_losslessly_enough() {
        let c = Cover { grass: 0.8, tall: 0.3, dry: 0.55, fern: 0.4, pebble: 0.2 };
        let u = Cover::unpack(c.pack());
        assert!((u.grass - c.grass).abs() < 0.01 && (u.tall - c.tall).abs() < 0.01 && (u.dry - c.dry).abs() < 0.01);
        assert!((u.fern - c.fern).abs() < 0.04 && (u.pebble - c.pebble).abs() < 0.04);
    }

    #[test]
    fn noise_twins_match_shader_ranges() {
        for k in 0..200 {
            let p = Vec2::new(k as f32 * 1.37 - 50.0, k as f32 * -0.71 + 9.0);
            let h = hash12(p);
            assert!((0.0..1.0).contains(&h));
            let f = fbm2(p * 0.05, 3);
            assert!((0.0..=0.875).contains(&f));
        }
    }

    #[test]
    fn no_grass_on_roads_paving_paths_beach_or_water() {
        let (lay, f) = field();
        let mut road_hits = 0;
        let mut checked = 0;
        for road in &lay.roads {
            for p in &road.pts {
                checked += 1;
                if f.sample(p.x, p.z).grass > 0.02 {
                    road_hits += 1;
                }
            }
        }
        assert!(checked > 100);
        assert_eq!(road_hits, 0, "grass on {road_hits} of {checked} road centre points");
        // town plaza is paved
        let pl = lay.town.plaza;
        assert!(f.sample(pl.x, pl.z).grass < 0.02);
        // the sea and the lake
        assert!(f.sample(lay.lake_center.x, lay.lake_center.z).grass < 0.02);
        let sb = lay.surf_beach;
        assert!(f.sample(sb.x, sb.z).grass < 0.05, "surf beach sand must stay bare");
        for p in lay.river.iter().step_by(3) {
            assert!(f.sample(p.x, p.z).grass < 0.02, "grass in the river at {p}");
        }
    }

    #[test]
    fn plenty_of_open_meadow_and_lawn() {
        let (_lay, f) = field();
        let n = f.cover.len();
        let grassy = f.cover.iter().filter(|&&c| Cover::unpack(c).grass > 0.5).count();
        let tall = f.cover.iter().filter(|&&c| { let c = Cover::unpack(c); c.grass > 0.3 && c.tall > 0.5 }).count();
        let fern = f.cover.iter().filter(|&&c| Cover::unpack(c).fern > 0.3).count();
        assert!(grassy > n / 20, "grassy cells {grassy} of {n}");
        assert!(tall > n / 100, "meadow cells {tall}");
        assert!(fern > n / 400, "fern cells {fern}");
    }

    #[test]
    fn stream_thins_with_distance_and_is_deterministic() {
        let (lay, f) = field();
        // a grassy spot
        let mut spot = None;
        'outer: for j in (100..f.nz - 100).step_by(37) {
            for i in (100..f.nx - 100).step_by(41) {
                let c = f.at(i, j);
                if c.grass > 0.8 && c.tall < 0.2 {
                    spot = Some(Vec2::new(-EXT_X + i as f32, -EXT_Z + j as f32));
                    break 'outer;
                }
            }
        }
        let s = spot.expect("a lawn spot");
        let eye = Vec3::new(s.x, lay.h(s.x, s.y) + 1.7, s.y);
        let mut a = GrassStream::new();
        a.update(f, eye, usize::MAX);
        let mut b = GrassStream::new();
        b.update(f, eye, usize::MAX);
        assert_eq!(a.gathered, b.gathered);
        let g = &a.gathered[0];
        assert!(g.len() > 2000, "lawn instances {}", g.len());
        let near = g.iter().filter(|i| Vec2::new(i.pos_scale[0] - eye.x, i.pos_scale[2] - eye.z).length() < 5.0).count();
        let far = g.iter().filter(|i| { let d = Vec2::new(i.pos_scale[0] - eye.x, i.pos_scale[2] - eye.z).length(); (45.0..50.0).contains(&d) }).count();
        // per m^2: the near ring keeps everything, the far ring a fraction
        let near_d = near as f32 / (std::f32::consts::PI * 25.0);
        let far_d = far as f32 / (std::f32::consts::PI * (2500.0 - 2025.0));
        assert!(near_d > far_d * 1.8, "near {near_d}/m2 far {far_d}/m2");
        assert!(g.iter().all(|i| i.pos_scale[0].is_finite() && i.pos_scale[3] > 0.0));
    }

    #[test]
    fn meshes_have_lod_ranges_and_unit_height() {
        for m in [grass_tuft(), fern(), wildflower(), pebbles()] {
            assert!(!m.vertices.is_empty());
            let top = m.vertices.iter().map(|v| v.pos[1]).fold(0.0f32, f32::max);
            assert!((top - 1.0).abs() < 1e-4);
            for (first, count) in m.lods {
                assert!(count > 0 && count % 3 == 0);
                assert!((first + count) as usize <= m.indices.len());
            }
            assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        }
        let g = grass_tuft();
        assert!(g.lods[0].1 > g.lods[1].1 * 3 && g.lods[1].1 > g.lods[2].1);
    }

    #[test]
    fn keep_curve_matches_lods() {
        assert_eq!(grass_keep(0.0), 1.0);
        assert!(grass_keep(30.0) < 0.45);
        assert_eq!(grass_keep(GRASS_FAR + 1.0), 0.0);
        let mut prev = 1.0;
        for k in 0..80 {
            let v = grass_keep(k as f32);
            assert!(v <= prev + 1e-6);
            prev = v;
        }
    }
}

impl std::fmt::Debug for GrassField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrassField").field("nx", &self.nx).field("nz", &self.nz).finish()
    }
}

impl std::fmt::Debug for GrassStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrassStream")
            .field("tiles", &self.tiles.len())
            .field("gathered", &self.gathered.iter().map(Vec::len).collect::<Vec<_>>())
            .field("center", &self.center)
            .finish()
    }
}

impl std::fmt::Debug for SpeciesMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeciesMesh")
            .field("vertices", &self.vertices.len())
            .field("indices", &self.indices.len())
            .field("lods", &self.lods)
            .finish()
    }
}
