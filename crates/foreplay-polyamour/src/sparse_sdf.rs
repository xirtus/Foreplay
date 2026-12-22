// SPDX-License-Identifier: MPL-2.0
//! Pointerless GPU Sparse VDB / Narrow-Band SDF Engine (`foreplay-polyamour::sparse_sdf`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Features:
//! - Pointerless 2-level hierarchy: [`GpuSdfRootTile`] (`4x4x4` brick directory) ->
//!   `8x8x8` [`GpuSdfLeafBrick8`] (`[u64; 8]` occupancy bitmask + `[u32; 128]` `i8` quantized
//!   narrow-band SDF = `576` bytes/brick with compile-time size assertion).
//! - `vdb_from_polygons` (`GeoDetail -> GpuSparseSdfTree`), `vdb_combine` (`Union`/`Intersect`/`Subtract`),
//!   single-brick in-place CSG carve (`carve_sphere_in_brick`), divergence-free curl-noise
//!   `vdb_advect`, and Surface Nets `convert_vdb` back to [`GeoDetail`] with attribute transfer.
//! - Hierarchical DDA (HDDA) raymarcher on CPU + `naga`-validated WGSL compute shader [`HDDA_RAYMARCH_WGSL`].

use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, GeoPrimKind};
use crate::mesh::TriangulatedMesh;
use crate::pathtracer::SahBvh;
use crate::winding::{WindingTree, orient_consistently};
use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};

/// Brick side length in voxels (`8x8x8 = 512` voxels per leaf brick).
pub const BRICK_DIM: usize = 8;
/// Total voxels in a leaf brick (`512`).
pub const BRICK_VOXEL_COUNT: usize = BRICK_DIM * BRICK_DIM * BRICK_DIM;
/// Root tile side length in bricks (`4x4x4 = 64` bricks = `32x32x32` voxels per root tile).
pub const TILE_BRICK_DIM: usize = 4;
/// Total bricks in a root tile (`64`).
pub const TILE_BRICK_COUNT: usize = TILE_BRICK_DIM * TILE_BRICK_DIM * TILE_BRICK_DIM;

/// Sentinel brick index indicating empty exterior space.
pub const BRICK_EMPTY_OUTSIDE: u32 = u32::MAX;
/// Sentinel brick index indicating constant interior space.
pub const BRICK_CONST_INSIDE: u32 = u32::MAX - 1;

mod serde_u32_128 {
    use super::*;
    pub fn serialize<S: Serializer>(arr: &[u32; 128], s: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u32; 128], D::Error> {
        let v: Vec<u32> = Vec::deserialize(d)?;
        v.try_into()
            .map_err(|_| serde::de::Error::custom("expected 128 u32 elements"))
    }
}

mod serde_u32_64 {
    use super::*;
    pub fn serialize<S: Serializer>(arr: &[u32; 64], s: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u32; 64], D::Error> {
        let v: Vec<u32> = Vec::deserialize(d)?;
        v.try_into()
            .map_err(|_| serde::de::Error::custom("expected 64 u32 elements"))
    }
}

/// 8x8x8 quantized narrow-band SDF leaf brick (`64 + 512 = 576` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GpuSdfLeafBrick8 {
    /// 512-bit occupancy mask (`occupancy[z]` holds 64 bits for slice `z`, bit `x + y * 8`).
    pub occupancy: [u64; 8],
    /// 512 `i8` quantized SDF values packed 4 per `u32` (little-endian).
    #[serde(with = "serde_u32_128")]
    pub quantized_sdf: [u32; 128],
}

const _: () = assert!(std::mem::size_of::<GpuSdfLeafBrick8>() == 576);

impl Default for GpuSdfLeafBrick8 {
    fn default() -> Self {
        Self::new_uniform(127)
    }
}

impl GpuSdfLeafBrick8 {
    /// Creates a leaf brick initialized uniformly to `q_val` (with empty occupancy).
    pub fn new_uniform(q_val: i8) -> Self {
        let byte = q_val as u8;
        let word = u32::from_le_bytes([byte, byte, byte, byte]);
        Self {
            occupancy: [0u64; 8],
            quantized_sdf: [word; 128],
        }
    }

    #[inline]
    pub fn is_occupied(&self, x: usize, y: usize, z: usize) -> bool {
        let bit = x + y * BRICK_DIM;
        (self.occupancy[z] & (1u64 << bit)) != 0
    }

    #[inline]
    pub fn set_occupied(&mut self, x: usize, y: usize, z: usize, active: bool) {
        let bit = x + y * BRICK_DIM;
        if active {
            self.occupancy[z] |= 1u64 << bit;
        } else {
            self.occupancy[z] &= !(1u64 << bit);
        }
    }

    #[inline]
    pub fn get_quantized(&self, x: usize, y: usize, z: usize) -> i8 {
        let idx = x + y * BRICK_DIM + z * BRICK_DIM * BRICK_DIM;
        let word = self.quantized_sdf[idx >> 2];
        let shift = (idx & 3) * 8;
        ((word >> shift) & 0xFF) as u8 as i8
    }

    #[inline]
    pub fn set_quantized(&mut self, x: usize, y: usize, z: usize, val: i8) {
        let idx = x + y * BRICK_DIM + z * BRICK_DIM * BRICK_DIM;
        let word_idx = idx >> 2;
        let shift = (idx & 3) * 8;
        let mask = !(0xFFu32 << shift);
        self.quantized_sdf[word_idx] =
            (self.quantized_sdf[word_idx] & mask) | (((val as u8) as u32) << shift);
    }

    pub fn active_voxel_count(&self) -> u32 {
        self.occupancy.iter().map(|w| w.count_ones()).sum()
    }
}

/// Pointerless 4x4x4-brick root tile directory entry (`288` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GpuSdfRootTile {
    pub tile_coord: [i32; 3],
    pub active_count: u32,
    pub active_mask_lo: u32,
    pub active_mask_hi: u32,
    pub reserved: [u32; 2],
    #[serde(with = "serde_u32_64")]
    pub brick_indices: [u32; 64],
}

const _: () = assert!(std::mem::size_of::<GpuSdfRootTile>() == 288);

impl Default for GpuSdfRootTile {
    fn default() -> Self {
        Self::new([0, 0, 0])
    }
}

impl GpuSdfRootTile {
    pub fn new(tile_coord: [i32; 3]) -> Self {
        Self {
            tile_coord,
            active_count: 0,
            active_mask_lo: 0,
            active_mask_hi: 0,
            reserved: [0; 2],
            brick_indices: [BRICK_EMPTY_OUTSIDE; 64],
        }
    }

    #[inline]
    pub fn local_brick_slot(bx: usize, by: usize, bz: usize) -> usize {
        bx + by * TILE_BRICK_DIM + bz * TILE_BRICK_DIM * TILE_BRICK_DIM
    }

    pub fn set_brick_index(&mut self, slot: usize, brick_idx: u32) {
        let was_active = self.brick_indices[slot] < BRICK_CONST_INSIDE;
        let is_active = brick_idx < BRICK_CONST_INSIDE;
        self.brick_indices[slot] = brick_idx;
        if is_active {
            if slot < 32 {
                self.active_mask_lo |= 1u32 << slot;
            } else {
                self.active_mask_hi |= 1u32 << (slot - 32);
            }
            if !was_active {
                self.active_count += 1;
            }
        } else {
            if slot < 32 {
                self.active_mask_lo &= !(1u32 << slot);
            } else {
                self.active_mask_hi &= !(1u32 << (slot - 32));
            }
            if was_active {
                self.active_count = self.active_count.saturating_sub(1);
            }
        }
    }
}

/// VDB boolean combine modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VdbCombineOp {
    Union,
    Intersect,
    Subtract,
}

/// Result of an HDDA raymarch query against [`GpuSparseSdfTree`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfRayHit {
    pub distance: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub steps: u32,
}

/// Pointerless 2-level sparse narrow-band SDF tree ready for CPU & GPU compute evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuSparseSdfTree {
    pub voxel_size: f32,
    pub narrow_band_half_width: f32,
    pub root_tiles: Vec<GpuSdfRootTile>,
    pub leaf_bricks: Vec<GpuSdfLeafBrick8>,
    pub tile_lookup: BTreeMap<[i32; 3], u32>,
    pub brick_lookup: BTreeMap<[i32; 3], u32>,
    pub brick_coords: Vec<[i32; 3]>,
}

impl GpuSparseSdfTree {
    pub fn new(voxel_size: f32, half_band_voxels: f32) -> Self {
        let vs = voxel_size.max(1e-4);
        let hw = (half_band_voxels.max(1.5) * vs).max(vs * 1.5);
        Self {
            voxel_size: vs,
            narrow_band_half_width: hw,
            root_tiles: Vec::new(),
            leaf_bricks: Vec::new(),
            tile_lookup: BTreeMap::new(),
            brick_lookup: BTreeMap::new(),
            brick_coords: Vec::new(),
        }
    }

    #[inline]
    pub fn quantize(&self, sdf: f32) -> i8 {
        let norm = (sdf / self.narrow_band_half_width).clamp(-1.0, 1.0);
        (norm * 127.0).round() as i8
    }

    #[inline]
    pub fn dequantize(&self, q: i8) -> f32 {
        (q as f32 / 127.0) * self.narrow_band_half_width
    }

    #[inline]
    pub fn world_to_voxel(&self, p: Vec3) -> Vec3 {
        p / self.voxel_size
    }

    #[inline]
    pub fn voxel_to_world(&self, v: [i32; 3]) -> Vec3 {
        Vec3::new(
            (v[0] as f32 + 0.5) * self.voxel_size,
            (v[1] as f32 + 0.5) * self.voxel_size,
            (v[2] as f32 + 0.5) * self.voxel_size,
        )
    }

    #[inline]
    pub fn split_voxel_coord(v: [i32; 3]) -> ([i32; 3], [usize; 3]) {
        let b = [
            v[0].div_euclid(BRICK_DIM as i32),
            v[1].div_euclid(BRICK_DIM as i32),
            v[2].div_euclid(BRICK_DIM as i32),
        ];
        let l = [
            v[0].rem_euclid(BRICK_DIM as i32) as usize,
            v[1].rem_euclid(BRICK_DIM as i32) as usize,
            v[2].rem_euclid(BRICK_DIM as i32) as usize,
        ];
        (b, l)
    }

    #[inline]
    pub fn split_brick_coord(b: [i32; 3]) -> ([i32; 3], usize) {
        let tile = [
            b[0].div_euclid(TILE_BRICK_DIM as i32),
            b[1].div_euclid(TILE_BRICK_DIM as i32),
            b[2].div_euclid(TILE_BRICK_DIM as i32),
        ];
        let lx = b[0].rem_euclid(TILE_BRICK_DIM as i32) as usize;
        let ly = b[1].rem_euclid(TILE_BRICK_DIM as i32) as usize;
        let lz = b[2].rem_euclid(TILE_BRICK_DIM as i32) as usize;
        (tile, GpuSdfRootTile::local_brick_slot(lx, ly, lz))
    }

    /// Allocates (or returns existing) `8x8x8` leaf brick at `brick_coord` and registers it
    /// in its [`GpuSdfRootTile`].
    pub fn get_or_insert_brick(&mut self, brick_coord: [i32; 3]) -> u32 {
        if let Some(&idx) = self.brick_lookup.get(&brick_coord) {
            return idx;
        }
        let brick_idx = self.leaf_bricks.len() as u32;
        self.leaf_bricks.push(GpuSdfLeafBrick8::default());
        self.brick_lookup.insert(brick_coord, brick_idx);
        self.brick_coords.push(brick_coord);

        let (tile_coord, slot) = Self::split_brick_coord(brick_coord);
        let tile_idx = if let Some(&ti) = self.tile_lookup.get(&tile_coord) {
            ti
        } else {
            let ti = self.root_tiles.len() as u32;
            self.root_tiles.push(GpuSdfRootTile::new(tile_coord));
            self.tile_lookup.insert(tile_coord, ti);
            ti
        };
        self.root_tiles[tile_idx as usize].set_brick_index(slot, brick_idx);
        brick_idx
    }

    /// Reads the quantized SDF value at integer voxel coordinate `v`.
    #[inline]
    pub fn sample_voxel(&self, v: [i32; 3]) -> f32 {
        let (brick_coord, local) = Self::split_voxel_coord(v);
        if let Some(&b_idx) = self.brick_lookup.get(&brick_coord) {
            let q = self.leaf_bricks[b_idx as usize].get_quantized(local[0], local[1], local[2]);
            self.dequantize(q)
        } else {
            self.narrow_band_half_width
        }
    }

    /// Writes `sdf` into integer voxel coordinate `v`, allocating its brick if needed.
    pub fn set_voxel(&mut self, v: [i32; 3], sdf: f32) {
        let (brick_coord, local) = Self::split_voxel_coord(v);
        let b_idx = self.get_or_insert_brick(brick_coord);
        let q = self.quantize(sdf);
        let active = sdf.abs() <= self.narrow_band_half_width || sdf < 0.0;
        let brick = &mut self.leaf_bricks[b_idx as usize];
        brick.set_quantized(local[0], local[1], local[2], q);
        brick.set_occupied(local[0], local[1], local[2], active);
    }

    /// Trilinearly samples the narrow-band SDF at continuous world-space position `p`.
    pub fn sample_trilinear(&self, p: Vec3) -> f32 {
        let vc = self.world_to_voxel(p) - Vec3::splat(0.5);
        let base = vc.floor();
        let f = vc - base;
        let ix = base.x as i32;
        let iy = base.y as i32;
        let iz = base.z as i32;

        let s000 = self.sample_voxel([ix, iy, iz]);
        let s100 = self.sample_voxel([ix + 1, iy, iz]);
        let s010 = self.sample_voxel([ix, iy + 1, iz]);
        let s110 = self.sample_voxel([ix + 1, iy + 1, iz]);
        let s001 = self.sample_voxel([ix, iy, iz + 1]);
        let s101 = self.sample_voxel([ix + 1, iy, iz + 1]);
        let s011 = self.sample_voxel([ix, iy + 1, iz + 1]);
        let s111 = self.sample_voxel([ix + 1, iy + 1, iz + 1]);

        let c00 = s000 + (s100 - s000) * f.x;
        let c10 = s010 + (s110 - s010) * f.x;
        let c01 = s001 + (s101 - s001) * f.x;
        let c11 = s011 + (s111 - s011) * f.x;

        let c0 = c00 + (c10 - c00) * f.y;
        let c1 = c01 + (c11 - c01) * f.y;
        c0 + (c1 - c0) * f.z
    }

    /// Central-difference gradient normal at world-space position `p`.
    pub fn sample_normal(&self, p: Vec3) -> Vec3 {
        let e = self.voxel_size * 0.75;
        let gx = self.sample_trilinear(p + Vec3::X * e) - self.sample_trilinear(p - Vec3::X * e);
        let gy = self.sample_trilinear(p + Vec3::Y * e) - self.sample_trilinear(p - Vec3::Y * e);
        let gz = self.sample_trilinear(p + Vec3::Z * e) - self.sample_trilinear(p - Vec3::Z * e);
        Vec3::new(gx, gy, gz).normalize_or(Vec3::Y)
    }

    /// Performs an ultra-fast in-place spherical CSG subtraction within a single `8x8x8` leaf brick.
    pub fn carve_sphere_in_brick(
        &mut self,
        brick_coord: [i32; 3],
        center: Vec3,
        radius: f32,
    ) -> bool {
        let Some(&b_idx) = self.brick_lookup.get(&brick_coord) else {
            return false;
        };
        let hw = self.narrow_band_half_width;
        let vs = self.voxel_size;
        let origin_v = [
            brick_coord[0] * BRICK_DIM as i32,
            brick_coord[1] * BRICK_DIM as i32,
            brick_coord[2] * BRICK_DIM as i32,
        ];
        let brick = &mut self.leaf_bricks[b_idx as usize];
        for z in 0..BRICK_DIM {
            let wz = (origin_v[2] + z as i32) as f32 * vs + 0.5 * vs;
            let dz = wz - center.z;
            for y in 0..BRICK_DIM {
                let wy = (origin_v[1] + y as i32) as f32 * vs + 0.5 * vs;
                let dy = wy - center.y;
                for x in 0..BRICK_DIM {
                    let wx = (origin_v[0] + x as i32) as f32 * vs + 0.5 * vs;
                    let dx = wx - center.x;
                    let d_sphere = (dx * dx + dy * dy + dz * dz).sqrt() - radius;
                    let cur = (brick.get_quantized(x, y, z) as f32 / 127.0) * hw;
                    let carved = cur.max(-d_sphere);
                    let q = ((carved / hw).clamp(-1.0, 1.0) * 127.0).round() as i8;
                    brick.set_quantized(x, y, z, q);
                    brick.set_occupied(x, y, z, carved.abs() <= hw || carved < 0.0);
                }
            }
        }
        true
    }

    /// CPU Hierarchical DDA (HDDA) raymarcher stepping root tiles -> leaf bricks -> trilinear zero crossing.
    pub fn hdda_raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<SdfRayHit> {
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        if self.leaf_bricks.is_empty() {
            return None;
        }
        let step_fine = (self.voxel_size * 0.45).max(1e-3);
        let brick_world = BRICK_DIM as f32 * self.voxel_size;

        let mut t = 0.0f32;
        let mut steps = 0u32;
        let mut prev_t = 0.0f32;
        let mut prev_d = self.sample_trilinear(origin);

        while t <= max_dist && steps < 4096 {
            steps += 1;
            let p = origin + dir * t;
            let vc = [
                (p.x / self.voxel_size).floor() as i32,
                (p.y / self.voxel_size).floor() as i32,
                (p.z / self.voxel_size).floor() as i32,
            ];
            let (brick_coord, _) = Self::split_voxel_coord(vc);
            let (tile_coord, _) = Self::split_brick_coord(brick_coord);

            if !self.tile_lookup.contains_key(&tile_coord) {
                let tile_world = TILE_BRICK_DIM as f32 * brick_world;
                let step = ray_box_exit_step(p, dir, tile_coord, tile_world).max(brick_world);
                prev_t = t;
                prev_d = self.narrow_band_half_width;
                t += step + 1e-3;
                continue;
            }
            if !self.brick_lookup.contains_key(&brick_coord) {
                let step = ray_box_exit_step(p, dir, brick_coord, brick_world).max(step_fine);
                prev_t = t;
                prev_d = self.narrow_band_half_width;
                t += step + 1e-3;
                continue;
            }

            let d = self.sample_trilinear(p);
            if d <= 0.0 {
                // Secant / bisection refinement between prev_t and t
                let mut a = prev_t;
                let mut b = t;
                let mut da = prev_d;
                for _ in 0..6 {
                    let mid = 0.5 * (a + b);
                    let dm = self.sample_trilinear(origin + dir * mid);
                    if (dm <= 0.0) == (da <= 0.0) {
                        a = mid;
                        da = dm;
                    } else {
                        b = mid;
                    }
                }
                let hit_t = 0.5 * (a + b);
                let hit_p = origin + dir * hit_t;
                return Some(SdfRayHit {
                    distance: hit_t,
                    position: hit_p,
                    normal: self.sample_normal(hit_p),
                    steps,
                });
            }
            prev_t = t;
            prev_d = d;
            t += d.max(step_fine);
        }
        None
    }
}

#[inline]
fn ray_box_exit_step(p: Vec3, dir: Vec3, cell: [i32; 3], cell_size: f32) -> f32 {
    let bmin = Vec3::new(
        cell[0] as f32 * cell_size,
        cell[1] as f32 * cell_size,
        cell[2] as f32 * cell_size,
    );
    let bmax = bmin + Vec3::splat(cell_size);
    let mut t_exit = f32::INFINITY;
    for axis in 0..3 {
        let d = dir[axis];
        if d > 1e-6 {
            t_exit = t_exit.min((bmax[axis] - p[axis]) / d);
        } else if d < -1e-6 {
            t_exit = t_exit.min((bmin[axis] - p[axis]) / d);
        }
    }
    if t_exit.is_finite() {
        t_exit.max(0.0)
    } else {
        cell_size
    }
}

/// Converts polygon geometry in `geo` into a narrow-band [`GpuSparseSdfTree`].
///
/// Distances are exact within the band (closest point through a [`SahBvh`]); the sign comes from
/// the generalised winding number `|w| > 0.5` ([`WindingTree`]), so open, self-intersecting and
/// inside-out meshes work; faces that disagree with their neighbours are turned first. Overlapping solids of equal orientation are united. A sheet without
/// an interior stays positive on both sides.
///
/// Bricks beyond the band are stored only where they are inside (constant, negative); outside
/// ones are left out, which reads as the positive background. Bricks are filled in parallel and
/// assembled in coordinate order: the result is bit-identical for any thread count.
pub fn vdb_from_polygons(
    geo: &GeoDetail,
    voxel_size: f32,
    half_band_voxels: f32,
) -> GpuSparseSdfTree {
    let mut tree = GpuSparseSdfTree::new(voxel_size, half_band_voxels);
    let mut tris = extract_triangles(geo);
    tris.retain(|t| t.iter().all(|p| p.is_finite()));
    if tris.is_empty() {
        return tree;
    }
    orient_consistently(&mut tris);

    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    for p in tris.iter().flatten() {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    // One voxel beyond the band, so that every sampled neighbourhood of the band is stored.
    let reach = tree.narrow_band_half_width + tree.voxel_size;
    let brick_size = BRICK_DIM as f32 * tree.voxel_size;
    let min = ((lo - Vec3::splat(reach)) / brick_size).floor().as_ivec3();
    let max = ((hi + Vec3::splat(reach)) / brick_size).floor().as_ivec3();
    let dim = [0, 1, 2].map(|k| (i64::from(max[k]) - i64::from(min[k]) + 1) as usize);

    let sampler = MeshSdfSampler::new(&tris);
    let template = &tree;
    let filled: Vec<([i32; 3], GpuSdfLeafBrick8)> = (0..dim[0] * dim[1] * dim[2])
        .into_par_iter()
        .filter_map(|i| {
            let bc = [
                min.x + (i / (dim[1] * dim[2])) as i32,
                min.y + (i / dim[2] % dim[1]) as i32,
                min.z + (i % dim[2]) as i32,
            ];
            sampler.brick(template, bc, reach).map(|leaf| (bc, leaf))
        })
        .collect();
    for (bc, leaf) in filled {
        let i = tree.get_or_insert_brick(bc);
        tree.leaf_bricks[i as usize] = leaf;
    }
    tree
}

/// Signed distance to a triangle soup, evaluated a brick at a time.
struct MeshSdfSampler {
    bvh: SahBvh,
    winding: WindingTree,
}

impl MeshSdfSampler {
    fn new(tris: &[[Vec3; 3]]) -> Self {
        let bvh = SahBvh::build(&TriangulatedMesh {
            positions: tris.iter().flatten().copied().collect(),
            indices: (0..3 * tris.len() as u32).collect(),
            ..Default::default()
        });
        let winding = WindingTree::new(&bvh);
        Self { bvh, winding }
    }

    fn inside(&self, p: Vec3) -> bool {
        self.winding.winding(p).abs() > 0.5
    }

    /// Fills one brick, or returns `None` when it is outside and further than `reach` away.
    fn brick(&self, tree: &GpuSparseSdfTree, bc: [i32; 3], reach: f32) -> Option<GpuSdfLeafBrick8> {
        const N: usize = BRICK_DIM;
        let hw = tree.narrow_band_half_width;
        let vs = tree.voxel_size;
        let point = |li: usize| {
            tree.voxel_to_world([
                bc[0] * N as i32 + (li % N) as i32,
                bc[1] * N as i32 + (li / N % N) as i32,
                bc[2] * N as i32 + (li / (N * N)) as i32,
            ])
        };
        let uniform = |inside: bool| {
            let mut leaf = GpuSdfLeafBrick8::new_uniform(if inside { -127 } else { 127 });
            leaf.occupancy = [u64::MAX; 8];
            leaf
        };

        let half = 0.5 * (N as f32) * vs;
        let centre =
            Vec3::new(bc[0] as f32, bc[1] as f32, bc[2] as f32) * (2.0 * half) + Vec3::splat(half);
        let half_diag = half * 3f32.sqrt();
        let gap = self
            .bvh
            .closest_point(centre, f32::INFINITY)
            .map_or(f32::INFINITY, |h| h.distance)
            - half_diag;
        let far = gap > reach;
        if far {
            // No surface near: the winding number varies only through holes, and slowly.
            let w = self.winding.winding(centre).abs();
            let change = self.winding.gradient_bound(f64::from(gap)) * f64::from(half_diag);
            if self.winding.is_closed() || (w - 0.5).abs() > change + 0.02 {
                return (w > 0.5).then(|| uniform(true));
            }
        }

        // When one of two neighbouring voxels is more than a voxel away from a closed surface,
        // the surface cannot pass between them: they share a sign.
        let clear = if self.winding.is_closed() {
            1.1 * vs
        } else {
            f32::INFINITY
        };
        let mut dist = [hw; BRICK_VOXEL_COUNT];
        let mut neg = [false; BRICK_VOXEL_COUNT];
        for li in 0..BRICK_VOXEL_COUNT {
            let p = point(li);
            let prev = [
                (li % N > 0).then(|| li - 1),
                (li / N % N > 0).then(|| li - N),
                (li >= N * N).then(|| li - N * N),
            ];
            if !far {
                // The distance grows by at most one voxel per step, which bounds the search.
                let bound = prev
                    .iter()
                    .flatten()
                    .fold(hw, |b, &q| b.min(dist[q] + 1.05 * vs));
                let hit = self.bvh.closest_point(p, bound).or_else(|| {
                    (bound < hw)
                        .then(|| self.bvh.closest_point(p, hw))
                        .flatten()
                });
                dist[li] = hit.map_or(hw, |h| h.distance.min(hw));
            }
            neg[li] = prev
                .iter()
                .flatten()
                .find(|&&q| dist[li].max(dist[q]) >= clear)
                .map_or_else(|| self.inside(p), |&q| neg[q]);
        }
        if far && !neg.contains(&true) {
            return None;
        }
        let mut leaf = uniform(false);
        for li in 0..BRICK_VOXEL_COUNT {
            let d = if neg[li] { -dist[li] } else { dist[li] };
            leaf.set_quantized(li % N, li / N % N, li / (N * N), tree.quantize(d));
        }
        Some(leaf)
    }
}

/// Combines two sparse SDF trees (`Union`, `Intersect`, `Subtract`).
pub fn vdb_combine(
    a: &GpuSparseSdfTree,
    b: &GpuSparseSdfTree,
    op: VdbCombineOp,
) -> GpuSparseSdfTree {
    let mut out = GpuSparseSdfTree::new(
        a.voxel_size,
        a.narrow_band_half_width / a.voxel_size.max(1e-4),
    );
    let mut coords: BTreeSet<[i32; 3]> = BTreeSet::new();
    match op {
        VdbCombineOp::Union => {
            coords.extend(a.brick_coords.iter().copied());
            coords.extend(b.brick_coords.iter().copied());
        }
        VdbCombineOp::Intersect => {
            for &bc in &a.brick_coords {
                if b.brick_lookup.contains_key(&bc) {
                    coords.insert(bc);
                }
            }
        }
        VdbCombineOp::Subtract => {
            coords.extend(a.brick_coords.iter().copied());
        }
    }

    let same_grid = (a.voxel_size - b.voxel_size).abs() < 1e-5;
    for bc in coords {
        let out_b_idx = out.get_or_insert_brick(bc);
        let a_brick = a.brick_lookup.get(&bc).map(|&i| a.leaf_bricks[i as usize]);
        let b_brick = if same_grid {
            b.brick_lookup.get(&bc).map(|&i| b.leaf_bricks[i as usize])
        } else {
            None
        };
        let origin_v = [
            bc[0] * BRICK_DIM as i32,
            bc[1] * BRICK_DIM as i32,
            bc[2] * BRICK_DIM as i32,
        ];

        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let da = match a_brick {
                        Some(ref br) => a.dequantize(br.get_quantized(lx, ly, lz)),
                        None => a.narrow_band_half_width,
                    };
                    let db = match b_brick {
                        Some(ref br) => b.dequantize(br.get_quantized(lx, ly, lz)),
                        None if same_grid => b.narrow_band_half_width,
                        None => {
                            let wp = out.voxel_to_world([
                                origin_v[0] + lx as i32,
                                origin_v[1] + ly as i32,
                                origin_v[2] + lz as i32,
                            ]);
                            b.sample_trilinear(wp)
                        }
                    };
                    let res = match op {
                        VdbCombineOp::Union => da.min(db),
                        VdbCombineOp::Intersect => da.max(db),
                        VdbCombineOp::Subtract => da.max(-db),
                    };
                    let q = out.quantize(res);
                    let occ = res.abs() <= out.narrow_band_half_width || res < 0.0;
                    let dst = &mut out.leaf_bricks[out_b_idx as usize];
                    dst.set_quantized(lx, ly, lz, q);
                    dst.set_occupied(lx, ly, lz, occ);
                }
            }
        }
    }

    out
}

/// Advects a sparse SDF field along a divergence-free 3D curl-noise velocity field while
/// preserving sharp strata/fracture creases using a local gradient-sharpness limiter.
pub fn vdb_advect(
    tree: &mut GpuSparseSdfTree,
    curl_scale: f32,
    freq: f32,
    dt: f32,
    sharp_preserve: f32,
) {
    let snapshot = tree.clone();
    let vs = tree.voxel_size;
    let hw = tree.narrow_band_half_width;

    for (b_slot, &bc) in snapshot.brick_coords.iter().enumerate() {
        let origin_v = [
            bc[0] * BRICK_DIM as i32,
            bc[1] * BRICK_DIM as i32,
            bc[2] * BRICK_DIM as i32,
        ];
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let vx = origin_v[0] + lx as i32;
                    let vy = origin_v[1] + ly as i32;
                    let vz = origin_v[2] + lz as i32;
                    let wp = snapshot.voxel_to_world([vx, vy, vz]);

                    // Sharpness limiter: high Laplacian curvature near ridges/fracture corners
                    // attenuates advection step to preserve crisp strata edges.
                    let d_center = snapshot.sample_voxel([vx, vy, vz]);
                    let lap = (snapshot.sample_voxel([vx + 1, vy, vz])
                        + snapshot.sample_voxel([vx - 1, vy, vz])
                        + snapshot.sample_voxel([vx, vy + 1, vz])
                        + snapshot.sample_voxel([vx, vy - 1, vz])
                        + snapshot.sample_voxel([vx, vy, vz + 1])
                        + snapshot.sample_voxel([vx, vy, vz - 1])
                        - 6.0 * d_center)
                        .abs()
                        / vs;
                    let limiter = 1.0 / (1.0 + sharp_preserve.max(0.0) * lap * 4.0);

                    let vel = curl_noise_3d(wp * freq) * curl_scale;
                    let advected = snapshot.sample_trilinear(wp - vel * (dt * limiter));
                    let q = ((advected / hw).clamp(-1.0, 1.0) * 127.0).round() as i8;
                    let occ = advected.abs() <= hw || advected < 0.0;

                    let brick = &mut tree.leaf_bricks[b_slot];
                    brick.set_quantized(lx, ly, lz, q);
                    brick.set_occupied(lx, ly, lz, occ);
                }
            }
        }
    }
}

/// Read-only accelerated view of a [`GpuSparseSdfTree`] for hot loops.
///
/// The tree's `brick_lookup` is a `BTreeMap` (stable serialisation order); this view replaces
/// it with a dense index over the brick bounding box (or a hash map for very sparse trees).
/// Every sample returns exactly the same `f32` as the corresponding tree method, so callers can
/// switch to it without changing results. `Sync`, so worker threads share one view.
#[derive(Debug)]
pub struct SdfReader<'a> {
    pub tree: &'a GpuSparseSdfTree,
    min: [i32; 3],
    dim: [i32; 3],
    dense: Vec<u32>,
    hash: Option<crate::remesh::FxMap<[i32; 3], u32>>,
}

impl<'a> SdfReader<'a> {
    pub fn new(tree: &'a GpuSparseSdfTree) -> Self {
        let mut mn = [i32::MAX; 3];
        let mut mx = [i32::MIN; 3];
        for bc in &tree.brick_coords {
            for k in 0..3 {
                mn[k] = mn[k].min(bc[k]);
                mx[k] = mx[k].max(bc[k]);
            }
        }
        if tree.brick_coords.is_empty() {
            return Self {
                tree,
                min: [0; 3],
                dim: [0; 3],
                dense: Vec::new(),
                hash: None,
            };
        }
        let dim = [mx[0] - mn[0] + 1, mx[1] - mn[1] + 1, mx[2] - mn[2] + 1];
        let vol = dim[0] as i64 * dim[1] as i64 * dim[2] as i64;
        if vol <= (64 * tree.brick_coords.len() as i64).max(4096) {
            let mut dense = vec![u32::MAX; vol as usize];
            for (&bc, &i) in &tree.brick_lookup {
                let o = (bc[0] - mn[0]) + dim[0] * ((bc[1] - mn[1]) + dim[1] * (bc[2] - mn[2]));
                dense[o as usize] = i;
            }
            Self {
                tree,
                min: mn,
                dim,
                dense,
                hash: None,
            }
        } else {
            let hash = tree.brick_lookup.iter().map(|(k, v)| (*k, *v)).collect();
            Self {
                tree,
                min: mn,
                dim,
                dense: Vec::new(),
                hash: Some(hash),
            }
        }
    }

    /// Leaf index of brick `bc`, if allocated.
    #[inline(always)]
    pub fn brick(&self, bc: [i32; 3]) -> Option<u32> {
        if let Some(h) = &self.hash {
            return h.get(&bc).copied();
        }
        let x = bc[0] - self.min[0];
        let y = bc[1] - self.min[1];
        let z = bc[2] - self.min[2];
        if x < 0 || y < 0 || z < 0 || x >= self.dim[0] || y >= self.dim[1] || z >= self.dim[2] {
            return None;
        }
        let i = self.dense[(x + self.dim[0] * (y + self.dim[1] * z)) as usize];
        (i != u32::MAX).then_some(i)
    }

    /// Same value as [`GpuSparseSdfTree::sample_voxel`].
    #[inline(always)]
    pub fn sample_voxel(&self, v: [i32; 3]) -> f32 {
        const _: () = assert!(BRICK_DIM == 8);
        // BRICK_DIM = 8: arithmetic shift / mask are floor-div / euclidean remainder
        let bc = [v[0] >> 3, v[1] >> 3, v[2] >> 3];
        match self.brick(bc) {
            Some(b) => {
                let q = self.tree.leaf_bricks[b as usize].get_quantized(
                    (v[0] & 7) as usize,
                    (v[1] & 7) as usize,
                    (v[2] & 7) as usize,
                );
                self.tree.dequantize(q)
            }
            None => self.tree.narrow_band_half_width,
        }
    }

    /// Same value as [`GpuSparseSdfTree::sample_trilinear`].
    pub fn sample_trilinear(&self, p: Vec3) -> f32 {
        let vc = self.tree.world_to_voxel(p) - Vec3::splat(0.5);
        let base = vc.floor();
        let f = vc - base;
        let ix = base.x as i32;
        let iy = base.y as i32;
        let iz = base.z as i32;
        let s000 = self.sample_voxel([ix, iy, iz]);
        let s100 = self.sample_voxel([ix + 1, iy, iz]);
        let s010 = self.sample_voxel([ix, iy + 1, iz]);
        let s110 = self.sample_voxel([ix + 1, iy + 1, iz]);
        let s001 = self.sample_voxel([ix, iy, iz + 1]);
        let s101 = self.sample_voxel([ix + 1, iy, iz + 1]);
        let s011 = self.sample_voxel([ix, iy + 1, iz + 1]);
        let s111 = self.sample_voxel([ix + 1, iy + 1, iz + 1]);
        let c00 = s000 + (s100 - s000) * f.x;
        let c10 = s010 + (s110 - s010) * f.x;
        let c01 = s001 + (s101 - s001) * f.x;
        let c11 = s011 + (s111 - s011) * f.x;
        let c0 = c00 + (c10 - c00) * f.y;
        let c1 = c01 + (c11 - c01) * f.y;
        c0 + (c1 - c0) * f.z
    }

    /// Same value as [`GpuSparseSdfTree::sample_normal`].
    pub fn sample_normal(&self, p: Vec3) -> Vec3 {
        let e = self.tree.voxel_size * 0.75;
        let gx = self.sample_trilinear(p + Vec3::X * e) - self.sample_trilinear(p - Vec3::X * e);
        let gy = self.sample_trilinear(p + Vec3::Y * e) - self.sample_trilinear(p - Vec3::Y * e);
        let gz = self.sample_trilinear(p + Vec3::Z * e) - self.sample_trilinear(p - Vec3::Z * e);
        Vec3::new(gx, gy, gz).normalize_or(Vec3::Y)
    }
}

/// Inclusive brick-coordinate box restricting cell extraction.
pub type BrickBox = ([i32; 3], [i32; 3]);

#[inline]
fn in_brick_box(b: [i32; 3], r: &Option<BrickBox>) -> bool {
    match r {
        None => true,
        Some((a, c)) => (0..3).all(|k| b[k] >= a[k] && b[k] <= c[k]),
    }
}

/// Sign-changing cells of the `iso` level, in lexicographic `[x, y, z]` order.
///
/// The candidate cell set is the same as Surface Nets has always used (every allocated brick
/// plus its one-voxel low-side halo); `vals[i] = sample(corner i) − iso` with the
/// [`CELL_CORNERS`] ordering. With `region`, only bricks inside the box are considered (a
/// masked recook extracts the zero set near the edit only). Bricks are processed in parallel
/// and merged in a fixed order, so the result is independent of the thread count.
pub fn sign_change_cells(
    reader: &SdfReader,
    iso: f32,
    region: Option<BrickBox>,
) -> Vec<([i32; 3], [f32; 8])> {
    use rayon::prelude::*;
    let tree = reader.tree;
    let set: Vec<[i32; 3]> = tree
        .brick_coords
        .iter()
        .copied()
        .filter(|b| in_brick_box(*b, &region))
        .collect();
    if set.is_empty() {
        return Vec::new();
    }
    let present = |b: [i32; 3]| -> bool { in_brick_box(b, &region) && reader.brick(b).is_some() };
    // cell c belongs to the candidate set iff some allocated brick b has c ∈ [8b − 1, 8b + 7];
    // group cells by owner brick floor(c / 8)
    let mut owners: Vec<[i32; 3]> = Vec::with_capacity(set.len() * 2);
    for b in &set {
        for d in 0..8 {
            owners.push([b[0] - (d & 1), b[1] - ((d >> 1) & 1), b[2] - ((d >> 2) & 1)]);
        }
    }
    owners.sort_unstable();
    owners.dedup();
    const N: usize = BRICK_DIM;
    const P: usize = N + 1;
    let ni = N as i32;
    let per_owner: Vec<Vec<([i32; 3], [f32; 8])>> = owners
        .par_iter()
        .map(|&ob| {
            let mut has = [false; 8];
            let mut any = false;
            for (d, h) in has.iter_mut().enumerate() {
                *h = present([
                    ob[0] + (d as i32 & 1),
                    ob[1] + ((d as i32 >> 1) & 1),
                    ob[2] + ((d as i32 >> 2) & 1),
                ]);
                any |= *h;
            }
            let mut out = Vec::new();
            if !any {
                return out;
            }
            // padded 9³ value block
            let mut blk = vec![0.0f32; P * P * P];
            for z in 0..P {
                for y in 0..P {
                    for x in 0..P {
                        blk[x + P * (y + P * z)] = reader.sample_voxel([
                            ob[0] * ni + x as i32,
                            ob[1] * ni + y as i32,
                            ob[2] * ni + z as i32,
                        ]) - iso;
                    }
                }
            }
            for x in 0..N {
                for y in 0..N {
                    for z in 0..N {
                        // candidate test
                        let l = [x, y, z];
                        let mut cand = false;
                        for (d, &h) in has.iter().enumerate() {
                            if !h {
                                continue;
                            }
                            if (0..3).all(|k| (d >> k) & 1 == 0 || l[k] == N - 1) {
                                cand = true;
                                break;
                            }
                        }
                        if !cand {
                            continue;
                        }
                        let mut vals = [0.0f32; 8];
                        let mut mask = 0u8;
                        for (i, off) in CELL_CORNERS.iter().enumerate() {
                            let v = blk[(x + off[0] as usize)
                                + P * ((y + off[1] as usize) + P * (z + off[2] as usize))];
                            vals[i] = v;
                            if v < 0.0 {
                                mask |= 1 << i;
                            }
                        }
                        if mask == 0 || mask == 255 {
                            continue;
                        }
                        out.push((
                            [
                                ob[0] * ni + x as i32,
                                ob[1] * ni + y as i32,
                                ob[2] * ni + z as i32,
                            ],
                            vals,
                        ));
                    }
                }
            }
            out
        })
        .collect();
    let mut cells: Vec<([i32; 3], [f32; 8])> = per_owner.into_iter().flatten().collect();
    cells.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    cells
}

/// Corner offsets of a dual cell (bit `i` of the inside mask).
pub const CELL_CORNERS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];
const CELL_EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

/// Surface Nets vertices (one per sign-changing cell, in cell order) and oriented quads.
///
/// Identical points and quads to the ones [`convert_vdb`] has always produced (same order,
/// same arithmetic), restricted to `region` when given.
pub fn surface_nets_raw(
    reader: &SdfReader,
    region: Option<BrickBox>,
) -> (Vec<Vec3>, Vec<[u32; 4]>) {
    let vs = reader.tree.voxel_size;
    let cells = sign_change_cells(reader, 0.0, region);
    let mut pos = Vec::with_capacity(cells.len());
    let mut index: crate::remesh::FxMap<[i32; 3], u32> = crate::remesh::FxMap::default();
    index.reserve(cells.len());
    for (c, vals) in &cells {
        let mut sum = Vec3::ZERO;
        let mut crossings = 0u32;
        for &[e0, e1] in &CELL_EDGES {
            let d0 = vals[e0];
            let d1 = vals[e1];
            if (d0 < 0.0) != (d1 < 0.0) {
                let denom = d0 - d1;
                let t = if denom.abs() > 1e-6 {
                    (d0 / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let p0 = Vec3::new(
                    CELL_CORNERS[e0][0] as f32,
                    CELL_CORNERS[e0][1] as f32,
                    CELL_CORNERS[e0][2] as f32,
                );
                let p1 = Vec3::new(
                    CELL_CORNERS[e1][0] as f32,
                    CELL_CORNERS[e1][1] as f32,
                    CELL_CORNERS[e1][2] as f32,
                );
                sum += p0.lerp(p1, t);
                crossings += 1;
            }
        }
        // a sign-changing cell always has a crossing edge
        let local = sum / (crossings.max(1) as f32);
        index.insert(*c, pos.len() as u32);
        pos.push(Vec3::new(
            (c[0] as f32 + 0.5 + local.x) * vs,
            (c[1] as f32 + 0.5 + local.y) * vs,
            (c[2] as f32 + 0.5 + local.z) * vs,
        ));
    }
    let mut quads = Vec::with_capacity(cells.len());
    for (c, vals) in &cells {
        let s000 = vals[0] < 0.0;
        let rings: [(usize, [[i32; 3]; 3]); 3] = [
            (
                1,
                [
                    [c[0], c[1] - 1, c[2]],
                    [c[0], c[1] - 1, c[2] - 1],
                    [c[0], c[1], c[2] - 1],
                ],
            ),
            (
                2,
                [
                    [c[0], c[1], c[2] - 1],
                    [c[0] - 1, c[1], c[2] - 1],
                    [c[0] - 1, c[1], c[2]],
                ],
            ),
            (
                4,
                [
                    [c[0] - 1, c[1], c[2]],
                    [c[0] - 1, c[1] - 1, c[2]],
                    [c[0], c[1] - 1, c[2]],
                ],
            ),
        ];
        for (corner, ring) in rings {
            if s000 == (vals[corner] < 0.0) {
                continue;
            }
            let v0 = index[c];
            if let (Some(&v1), Some(&v2), Some(&v3)) = (
                index.get(&ring[0]),
                index.get(&ring[1]),
                index.get(&ring[2]),
            ) {
                quads.push(if s000 {
                    [v0, v3, v2, v1]
                } else {
                    [v0, v1, v2, v3]
                });
            }
        }
    }
    (pos, quads)
}

/// Converts a [`GpuSparseSdfTree`] back into a polygon [`GeoDetail`] via Surface Nets,
/// optionally transferring attributes from `source_geo_for_attrs`.
pub fn convert_vdb(tree: &GpuSparseSdfTree, source_geo_for_attrs: Option<&GeoDetail>) -> GeoDetail {
    let mut geo = GeoDetail::new();
    if tree.brick_coords.is_empty() {
        return geo;
    }
    let reader = SdfReader::new(tree);
    let (pos, quads) = surface_nets_raw(&reader, None);
    for p in &pos {
        geo.add_point(*p);
    }
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let normals: Vec<Vec3> = {
        use rayon::prelude::*;
        pos.par_iter().map(|&p| reader.sample_normal(p)).collect()
    };
    for quad in &quads {
        let n = quad.map(|v| normals[v as usize]);
        geo.add_polygon(quad, &uvs, Some(&n), 0, true);
    }

    if let Some(src) = source_geo_for_attrs {
        transfer_closest_point_attributes(&mut geo, src);
    }

    geo.rebuild_edge_table();
    geo
}

fn transfer_closest_point_attributes(dst: &mut GeoDetail, src: &GeoDetail) {
    if src.point_count == 0 || dst.point_count == 0 {
        return;
    }
    // Copy custom scalar point attribute schemas
    for (name, col) in &src.point_attrs {
        if name == "P" {
            continue;
        }
        let rule = src.get_attr_interp_rule(AttrDomain::Point, name);
        dst.ensure_attr(AttrDomain::Point, name, col.kind(), rule);
    }
    for pt in 0..dst.point_count {
        let p = dst.point_position(pt);
        let mut best_src = 0usize;
        let mut best_d2 = f32::INFINITY;
        for sp in 0..src.point_count {
            let d2 = p.distance_squared(src.point_position(sp));
            if d2 < best_d2 {
                best_d2 = d2;
                best_src = sp;
            }
        }
        for (name, src_col) in &src.point_attrs {
            if name == "P" {
                continue;
            }
            if let Some(dst_col) = dst.point_attrs.get_mut(name) {
                dst_col.copy_from(pt, src_col, best_src);
            }
        }
    }
    // Also transfer fracture_piece_id / material_id if source has primitives
    if src.prim_count > 0 && dst.prim_count > 0 {
        let src_mat = src.prim_attrs.get("material_id");
        let src_frac = src.prim_attrs.get("fracture_piece_id");
        let src_centers: Vec<Vec3> = src
            .primitives
            .iter()
            .map(|prim| match *prim {
                GeoPrimKind::Polygon {
                    vert_start,
                    vert_count,
                }
                | GeoPrimKind::Polyline {
                    vert_start,
                    vert_count,
                } if vert_count > 0 => {
                    let mut sum = Vec3::ZERO;
                    for i in 0..vert_count as usize {
                        let pt = src.vertex_point_ref(vert_start as usize + i);
                        sum += src.point_position(pt as usize);
                    }
                    sum / (vert_count as f32)
                }
                _ => Vec3::ZERO,
            })
            .collect();

        for dst_prim_idx in 0..dst.prim_count {
            let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = dst.primitives[dst_prim_idx]
            else {
                continue;
            };
            if vert_count == 0 {
                continue;
            }
            let mut center = Vec3::ZERO;
            for i in 0..vert_count as usize {
                let pt = dst.vertex_point_ref(vert_start as usize + i);
                center += dst.point_position(pt as usize);
            }
            center /= vert_count as f32;

            let mut best_p = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (sp, &sc) in src_centers.iter().enumerate() {
                let d2 = center.distance_squared(sc);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_p = sp;
                }
            }
            if let (Some(AttrColumn::U32(s)), Some(AttrColumn::U32(d))) =
                (src_mat, dst.prim_attrs.get_mut("material_id"))
                && let Some(val) = s.get(best_p)
            {
                d.set(dst_prim_idx, val);
            }
            if let (Some(AttrColumn::I32(s)), Some(AttrColumn::I32(d))) =
                (src_frac, dst.prim_attrs.get_mut("fracture_piece_id"))
                && let Some(val) = s.get(best_p)
            {
                d.set(dst_prim_idx, val);
            }
        }
    }
    let _ = AttrType::F32;
    let _ = AttrInterpRule::Lerp;
}

fn extract_triangles(geo: &GeoDetail) -> Vec<[Vec3; 3]> {
    let mut tris = Vec::new();
    for prim in &geo.primitives {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        {
            let n = vert_count as usize;
            if n < 3 {
                continue;
            }
            let p0 = geo.point_position(geo.vertex_point_ref(vert_start as usize) as usize);
            for k in 1..(n - 1) {
                let p1 = geo.point_position(geo.vertex_point_ref(vert_start as usize + k) as usize);
                let p2 =
                    geo.point_position(geo.vertex_point_ref(vert_start as usize + k + 1) as usize);
                tris.push([p0, p1, p2]);
            }
        }
    }
    tris
}

/// Deterministic 3D value noise and curl-noise field for `vdb_advect`.
#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ (iz as u32).wrapping_mul(2_147_483_647);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn smooth_noise_3d(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;
    let n000 = hash3(ix, iy, iz);
    let n100 = hash3(ix + 1, iy, iz);
    let n010 = hash3(ix, iy + 1, iz);
    let n110 = hash3(ix + 1, iy + 1, iz);
    let n001 = hash3(ix, iy, iz + 1);
    let n101 = hash3(ix + 1, iy, iz + 1);
    let n011 = hash3(ix, iy + 1, iz + 1);
    let n111 = hash3(ix + 1, iy + 1, iz + 1);
    let x00 = n000 + (n100 - n000) * u.x;
    let x10 = n010 + (n110 - n010) * u.x;
    let x01 = n001 + (n101 - n001) * u.x;
    let x11 = n011 + (n111 - n011) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    (y0 + (y1 - y0) * u.z) * 2.0 - 1.0
}

#[inline]
fn potential_vec3(p: Vec3) -> Vec3 {
    Vec3::new(
        smooth_noise_3d(p),
        smooth_noise_3d(p + Vec3::new(31.7, 17.3, 47.9)),
        smooth_noise_3d(p + Vec3::new(73.1, 59.3, 13.7)),
    )
}

#[inline]
pub fn curl_noise_3d(p: Vec3) -> Vec3 {
    let eps = 0.01f32;
    let inv = 1.0 / (2.0 * eps);
    let dx = (potential_vec3(p + Vec3::X * eps) - potential_vec3(p - Vec3::X * eps)) * inv;
    let dy = (potential_vec3(p + Vec3::Y * eps) - potential_vec3(p - Vec3::Y * eps)) * inv;
    let dz = (potential_vec3(p + Vec3::Z * eps) - potential_vec3(p - Vec3::Z * eps)) * inv;
    Vec3::new(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x)
}

/// Core WGSL compute shader for pointerless HDDA raymarching over [`GpuSdfRootTile`] +
/// [`GpuSdfLeafBrick8`] buffers (`naga`-validated without requiring `int64` capabilities).
pub const HDDA_RAYMARCH_WGSL: &str = r#"// SPDX-License-Identifier: MPL-2.0
// Foreplay Polyamour Pointerless Sparse SDF HDDA Raymarcher

struct HddaUniforms {
    dims: vec4<u32>,
    camera_origin: vec4<f32>,
    camera_forward: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    sdf_params: vec4<f32>,
};

struct GpuSdfRootTile {
    tile_coord: vec3<i32>,
    active_count: u32,
    active_mask_lo: u32,
    active_mask_hi: u32,
    reserved0: u32,
    reserved1: u32,
    brick_indices: array<u32, 64>,
};

struct GpuSdfLeafBrick8 {
    occupancy: array<vec2<u32>, 8>,
    quantized_sdf: array<u32, 128>,
};

@group(0) @binding(0) var<uniform> u_hdda: HddaUniforms;
@group(0) @binding(1) var<storage, read> root_tiles: array<GpuSdfRootTile>;
@group(0) @binding(2) var<storage, read> leaf_bricks: array<GpuSdfLeafBrick8>;
@group(0) @binding(3) var<storage, read_write> out_hits: array<vec4<f32>>;

fn floor_div_i32(a: i32, b: i32) -> i32 {
    let q = a / b;
    let r = a % b;
    if (r < 0) {
        return q - 1;
    }
    return q;
}

fn rem_euclid_u32(a: i32, b: i32) -> u32 {
    let r = a % b;
    if (r < 0) {
        return u32(r + b);
    }
    return u32(r);
}

fn find_brick_index(brick_coord: vec3<i32>) -> u32 {
    let tile_coord = vec3<i32>(
        floor_div_i32(brick_coord.x, 4),
        floor_div_i32(brick_coord.y, 4),
        floor_div_i32(brick_coord.z, 4)
    );
    let lx = rem_euclid_u32(brick_coord.x, 4);
    let ly = rem_euclid_u32(brick_coord.y, 4);
    let lz = rem_euclid_u32(brick_coord.z, 4);
    let slot = lx + ly * 4u + lz * 16u;
    let tile_count = u_hdda.dims.z;
    for (var i: u32 = 0u; i < tile_count; i = i + 1u) {
        let tc = root_tiles[i].tile_coord;
        if (tc.x == tile_coord.x && tc.y == tile_coord.y && tc.z == tile_coord.z) {
            return root_tiles[i].brick_indices[slot];
        }
    }
    return 0xFFFFFFFFu;
}

fn sample_brick_voxel(brick_idx: u32, lx: u32, ly: u32, lz: u32, half_width: f32) -> f32 {
    let idx = lx + ly * 8u + lz * 64u;
    let word = leaf_bricks[brick_idx].quantized_sdf[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    let raw_byte = (word >> shift) & 0xFFu;
    var signed_val = i32(raw_byte);
    if (signed_val >= 128) {
        signed_val = signed_val - 256;
    }
    return (f32(signed_val) / 127.0) * half_width;
}

fn sample_sdf_nearest(wp: vec3<f32>, voxel_size: f32, half_width: f32) -> f32 {
    let vc = vec3<i32>(floor(wp / voxel_size));
    let bc = vec3<i32>(
        floor_div_i32(vc.x, 8),
        floor_div_i32(vc.y, 8),
        floor_div_i32(vc.z, 8)
    );
    let b_idx = find_brick_index(bc);
    if (b_idx >= 0xFFFFFFFEu) {
        if (b_idx == 0xFFFFFFFEu) {
            return -half_width;
        }
        return half_width;
    }
    let lx = rem_euclid_u32(vc.x, 8);
    let ly = rem_euclid_u32(vc.y, 8);
    let lz = rem_euclid_u32(vc.z, 8);
    return sample_brick_voxel(b_idx, lx, ly, lz, half_width);
}

@compute @workgroup_size(8, 8, 1)
fn cs_hdda_raymarch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_hdda.dims.x;
    let h = u_hdda.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let u = (f32(gid.x) + 0.5) / f32(w) * 2.0 - 1.0;
    let v = 1.0 - (f32(gid.y) + 0.5) / f32(h) * 2.0;
    let ro = u_hdda.camera_origin.xyz;
    let rd = normalize(
        u_hdda.camera_forward.xyz + u_hdda.camera_right.xyz * u + u_hdda.camera_up.xyz * v
    );
    let voxel_size = u_hdda.sdf_params.x;
    let half_width = u_hdda.sdf_params.y;
    let max_dist = u_hdda.sdf_params.z;

    var t: f32 = 0.0;
    var hit: f32 = 0.0;
    for (var step: u32 = 0u; step < 256u; step = step + 1u) {
        if (t > max_dist) {
            break;
        }
        let p = ro + rd * t;
        let d = sample_sdf_nearest(p, voxel_size, half_width);
        if (d <= 0.0) {
            hit = 1.0;
            break;
        }
        t = t + max(d, voxel_size * 0.5);
    }
    out_hits[gid.y * w + gid.x] = vec4<f32>(t, hit, 0.0, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_cube;

    #[test]
    fn sparse_sdf_brick_size_and_vdb_roundtrip() {
        assert_eq!(std::mem::size_of::<GpuSdfLeafBrick8>(), 576);
        assert_eq!(std::mem::size_of::<GpuSdfRootTile>(), 288);

        let cube = GeoDetail::from_polymesh(&primitive_cube(2.0));
        let mut tree = vdb_from_polygons(&cube, 0.25, 3.0);
        assert!(!tree.leaf_bricks.is_empty());
        assert!(!tree.root_tiles.is_empty());

        // Center of cube (0,0,0) must be negative (interior)
        assert!(tree.sample_trilinear(Vec3::ZERO) < 0.0);
        // Outside (3,3,3) must be positive
        assert!(tree.sample_trilinear(Vec3::splat(3.0)) > 0.0);

        // HDDA raymarch hit
        let hit = tree
            .hdda_raycast(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, 10.0)
            .expect("HDDA raycast must hit cube");
        assert!((hit.position.z - 1.0).abs() < 0.35);

        // Curl-noise advection preserves valid sparse bricks
        vdb_advect(&mut tree, 0.25, 1.5, 0.05, 0.5);

        // Surface Nets conversion back to GeoDetail
        let converted = convert_vdb(&tree, Some(&cube));
        assert!(converted.point_count > 12);
        assert!(converted.prim_count > 6);
    }

    #[test]
    fn sparse_sdf_single_brick_csg_carve_under_100us() {
        let mut tree = GpuSparseSdfTree::new(0.25, 3.0);
        let bc = [0, 0, 0];
        let b_idx = tree.get_or_insert_brick(bc) as usize;
        tree.leaf_bricks[b_idx] = GpuSdfLeafBrick8::new_uniform(-40);

        let start = std::time::Instant::now();
        let carved = tree.carve_sphere_in_brick(bc, Vec3::splat(1.0), 0.75);
        let elapsed = start.elapsed();

        assert!(carved);
        assert!(
            elapsed < std::time::Duration::from_micros(100),
            "single-brick CSG carve took {elapsed:?} (expected < 100 us)"
        );
        // Center of carved sphere at (1.0, 1.0, 1.0) should now be positive (carved out)
        assert!(tree.sample_trilinear(Vec3::splat(1.0)) > 0.0);
    }

    #[test]
    fn sparse_sdf_hdda_wgsl_validates_with_naga() {
        use wgpu::naga::{
            front::wgsl as naga_wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = naga_wgsl::parse_str(HDDA_RAYMARCH_WGSL).unwrap_or_else(|e| {
            panic!(
                "HDDA WGSL parse failed:\n{}",
                e.emit_to_string(HDDA_RAYMARCH_WGSL)
            );
        });
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| {
                panic!(
                    "HDDA WGSL validation failed:\n{}",
                    e.emit_to_string(HDDA_RAYMARCH_WGSL)
                );
            });
    }

    /// Unit UV sphere, `2 * segments * (rings - 1)` triangles, optionally with every face beyond
    /// `x = cut` removed (one open end, facing +X).
    fn sphere(segments: u32, rings: u32, cut: Option<f32>) -> GeoDetail {
        let mut mesh = crate::primitives::primitive_uv_sphere(1.0, segments, rings);
        for p in &mut mesh.positions {
            *p = Vec3::new(p.y, -p.x, p.z);
        }
        if let Some(cut) = cut {
            let pos = mesh.positions.clone();
            mesh.faces
                .retain(|f| f.verts.iter().all(|&v| pos[v as usize].x <= cut));
        }
        GeoDetail::from_polymesh(&mesh)
    }

    /// Fraction of voxels near the unit sphere whose sign disagrees with the analytic solid.
    /// For the open sphere that solid ends at the flat disc spanning the hole (half of the view
    /// is covered there, so it is where the generalised winding number crosses 0.5).
    fn wrong_sign_fraction(tree: &GpuSparseSdfTree, end: f32, skip: f32) -> (usize, usize) {
        let n = (1.4 / tree.voxel_size) as i32;
        let (mut wrong, mut total) = (0, 0);
        for z in -n..n {
            for y in -n..n {
                for x in -n..n {
                    let p = tree.voxel_to_world([x, y, z]);
                    // skip the chord error of the tessellation
                    if (p.length() - 1.0).abs() < skip {
                        continue;
                    }
                    let inside = p.length() < 1.0 && p.x < end;
                    total += 1;
                    wrong += usize::from((tree.sample_voxel([x, y, z]) < 0.0) != inside);
                }
            }
        }
        (wrong, total)
    }

    fn brute_force(tris: &[[Vec3; 3]], p: Vec3) -> f32 {
        tris.iter()
            .map(|&[a, b, c]| {
                crate::pathtracer::closest_point_on_triangle(p, a, b, c)
                    .0
                    .distance(p)
            })
            .fold(f32::INFINITY, f32::min)
    }

    #[test]
    fn mesh_to_sdf_matches_brute_force_and_is_thread_independent() {
        let mut torus = crate::primitives::primitive_torus(0.7, 0.25, 24, 12);
        for p in &mut torus.positions {
            *p += Vec3::new(5.03, -3.01, 0.4);
        }
        for geo in [
            GeoDetail::from_polymesh(&torus),
            sphere(24, 12, Some(0.8)),
            GeoDetail::from_polymesh(&primitive_cube(1.9)),
        ] {
            let on = |n| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
                    .install(|| vdb_from_polygons(&geo, 0.06, 3.0))
            };
            let tree = on(1);
            assert_eq!(tree, on(4));
            let mut tris = extract_triangles(&geo);
            orient_consistently(&mut tris);
            let winding = MeshSdfSampler::new(&tris).winding;
            let hw = tree.narrow_band_half_width;
            for &bc in &tree.brick_coords {
                for li in (0..BRICK_VOXEL_COUNT).step_by(7) {
                    let v = [
                        bc[0] * 8 + (li % 8) as i32,
                        bc[1] * 8 + (li / 8 % 8) as i32,
                        bc[2] * 8 + (li / 64) as i32,
                    ];
                    let p = tree.voxel_to_world(v);
                    let got = tree.sample_voxel(v);
                    let exact = brute_force(&tris, p);
                    assert!((got.abs() - exact.min(hw)).abs() <= hw / 254.0 + 1e-6);
                    let w = winding.winding_exact(p).abs();
                    if exact > hw / 127.0 && (w - 0.5).abs() > 5e-3 {
                        assert_eq!(got < 0.0, w > 0.5, "{p}: {got}, w = {w}");
                    }
                }
            }
        }
    }

    #[test]
    fn mesh_to_sdf_signs_open_overlapping_and_inverted_meshes() {
        let cut = (std::f32::consts::PI * 4.0 / 32.0).cos();
        let open = vdb_from_polygons(&sphere(64, 32, Some(cut + 1e-4)), 0.05, 3.0);
        let (wrong, total) = wrong_sign_fraction(&open, cut, 2.5e-3);
        assert!(wrong * 1000 < total, "open sphere: {wrong}/{total}");

        // Two overlapping cubes in one mesh, then the same with every face reversed.
        let mut two = primitive_cube(1.0);
        let n = two.positions.len() as u32;
        two.positions
            .extend(primitive_cube(1.0).positions.iter().map(|p| *p + 0.4));
        for mut f in primitive_cube(1.0).faces {
            f.verts.iter_mut().for_each(|v| *v += n);
            two.faces.push(f);
        }
        let mut reversed = two.clone();
        reversed.faces.iter_mut().for_each(|f| f.verts.reverse());
        for mesh in [two, reversed] {
            let tree = vdb_from_polygons(&GeoDetail::from_polymesh(&mesh), 0.05, 2.0);
            for (p, inside) in [
                (Vec3::splat(0.21), true), // overlap: a parity test calls this outside
                (Vec3::splat(-0.33), true),
                (Vec3::splat(0.73), true),
                (Vec3::new(-0.3, -0.3, 0.7), false),
                (Vec3::splat(1.2), false),
            ] {
                assert_eq!(tree.sample_trilinear(p) < 0.0, inside, "{p}");
            }
        }
    }

    #[test]
    fn mesh_to_sdf_fills_the_interior_and_leaves_the_outside_empty() {
        let geo = sphere(32, 16, None);
        let tree = vdb_from_polygons(&geo, 0.02, 2.0);
        let centre = tree.brick_lookup[&[0, 0, 0]] as usize;
        assert_eq!(tree.leaf_bricks[centre].quantized_sdf, [0x8181_8181; 128]);
        assert_eq!(wrong_sign_fraction(&tree, 2.0, 0.02).0, 0);

        // Two small spheres far apart: nothing is stored in between.
        let mut far = crate::primitives::primitive_uv_sphere(0.1, 16, 8);
        let n = far.positions.len() as u32;
        let other = far.clone();
        far.positions
            .extend(other.positions.iter().map(|p| *p + Vec3::splat(3.0)));
        for mut f in other.faces {
            f.verts.iter_mut().for_each(|v| *v += n);
            far.faces.push(f);
        }
        let tree = vdb_from_polygons(&GeoDetail::from_polymesh(&far), 0.02, 2.0);
        assert!(tree.leaf_bricks.len() < 200, "{}", tree.leaf_bricks.len());
        assert!(tree.sample_trilinear(Vec3::splat(3.0)) < 0.0);
        assert!(tree.sample_trilinear(Vec3::splat(1.5)) > 0.0);
    }

    /// `cargo test -p foreplay-polyamour --release --lib sdf_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sdf_bench_vdb_from_polygons() {
        for (s, r) in [(32, 16), (64, 32), (128, 64)] {
            let geo = sphere(s, r, None);
            let t = std::time::Instant::now();
            let tree = vdb_from_polygons(&geo, 0.05, 3.0);
            println!(
                "vdb_from_polygons {} tris: {:.1} ms, {} bricks, wrong sign {:?}",
                2 * s * (r - 1),
                t.elapsed().as_secs_f64() * 1e3,
                tree.leaf_bricks.len(),
                wrong_sign_fraction(&tree, 2.0, 10.0 / (s * s) as f32),
            );
        }
        let cut = (std::f32::consts::PI * 4.0 / 32.0).cos();
        let tree = vdb_from_polygons(&sphere(64, 32, Some(cut + 1e-4)), 0.05, 3.0);
        let (w, n) = wrong_sign_fraction(&tree, cut, 2.5e-3);
        println!(
            "open sphere: wrong sign {w}/{n} = {:.3} %",
            100.0 * w as f64 / n as f64
        );
    }
}
