// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Concentric Geometry Clipmaps, Sparse `32x32` Region Page Tables, and
//! 32-bit Packed Terrain Control Detiling (`MPL-2.0`).
//!
//! # Attribution
//! The packed 32-bit terrain control layout ([`PackedTerrainControl32`]), sparse
//! region page table ([`SparseRegionGrid`]), and concentric `1 px = 1 vert`
//! geometry clipmap mesh ([`TerrainClipmapMesh`]) are inspired by and upgraded from
//! **`TokisanGames/Terrain3D`** (MIT License, Copyright (c) 2023-2026 Tokisan Games),
//! cleanly re-architected in pure Rust for `wgpu 30` with:
//! - Deterministic `32`-bit packed control encoding (`base_id`, `overlay_id`,
//!   `blend`, `uv_rot`, `uv_scale`, `slope_or_wet`, `hole`, `nav`, `auto_shader`),
//! - Sparse `32x32` GPU-uploadable region indirection table with zero flat world allocation,
//! - T-junction stitching + seam-hiding skirts snapped to camera grid intervals,
//! - Dual-scale rotated-cell detiling + auto-shader slope/height PBR WGSL shader
//!   ([`TERRAIN_CLIPMAP_PBR_WGSL`]) synchronized with CPU [`SparseRegionGrid::sample_height_with_holes`]
//!   and `GpuSparseSdfTree` cave portals.

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_render::nanite_vsm_sparse_sdf::GpuSparseSdfTree;
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, checked_grid_len};
use crate::{Result, TerrainError};

/// Sparse page table dimension (`32x32 = 1,024` region slots, matching `Terrain3D`).
pub const REGION_PAGE_TABLE_DIM: usize = 32;
/// Total number of slots in the fixed `32x32` GPU region indirection table.
pub const REGION_PAGE_TABLE_SLOTS: usize = REGION_PAGE_TABLE_DIM * REGION_PAGE_TABLE_DIM;
/// Sentinel indicating an unallocated / empty region slot in [`SparseRegionGrid`].
pub const EMPTY_REGION_SLOT: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// 1. PackedTerrainControl32 (Bit-exact 32-bit Terrain Control Word)
// ---------------------------------------------------------------------------

/// Unpacked representation of [`PackedTerrainControl32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UnpackedTerrainControl {
    /// Base texture/material ID (`0..=31`, 5 bits).
    pub base_id: u8,
    /// Overlay texture/material ID (`0..=31`, 5 bits).
    pub overlay_id: u8,
    /// Blend factor between base and overlay (`0..=255`, 8 bits).
    pub blend: u8,
    /// Quantized UV rotation step (`0..=15`, 4 bits -> `0..2pi` in `22.5 deg` steps).
    pub uv_rot: u8,
    /// Quantized UV scale index (`0..=7`, 3 bits).
    pub uv_scale: u8,
    /// Slope bias or surface wetness (`0..=7`, 3 bits).
    pub slope_or_wet: u8,
    /// Hole cutout flag (`true` = CPU physics hole + GPU `discard`, 1 bit).
    pub hole: bool,
    /// Navigation mesh walkability flag (`true` = navigable, 1 bit).
    pub nav: bool,
    /// Enable procedural slope/height auto-shader blending (`true` = enabled, 1 bit).
    pub auto_shader: bool,
    /// Reserved bit (1 bit).
    pub reserved: bool,
}

/// Bit-packed 32-bit terrain control texel (`TokisanGames/Terrain3D`-inspired, MIT attribution).
///
/// Exact bit layout (LSB -> MSB = 32 bits):
/// - `0..=4`   (5b): `base_id`
/// - `5..=9`   (5b): `overlay_id`
/// - `10..=17` (8b): `blend`
/// - `18..=21` (4b): `uv_rot`
/// - `22..=24` (3b): `uv_scale`
/// - `25..=27` (3b): `slope_or_wet`
/// - `28`      (1b): `hole`
/// - `29`      (1b): `nav`
/// - `30`      (1b): `auto_shader`
/// - `31`      (1b): `reserved`
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct PackedTerrainControl32(pub u32);

impl PackedTerrainControl32 {
    const BASE_SHIFT: u32 = 0;
    const OVERLAY_SHIFT: u32 = 5;
    const BLEND_SHIFT: u32 = 10;
    const UV_ROT_SHIFT: u32 = 18;
    const UV_SCALE_SHIFT: u32 = 22;
    const SLOPE_WET_SHIFT: u32 = 25;
    const HOLE_BIT: u32 = 1 << 28;
    const NAV_BIT: u32 = 1 << 29;
    const AUTO_SHADER_BIT: u32 = 1 << 30;
    const RESERVED_BIT: u32 = 1 << 31;

    /// Pack all 10 control fields into a single `u32` (clamping bit widths cleanly via masks).
    #[inline]
    #[must_use]
    pub const fn pack(ctrl: UnpackedTerrainControl) -> Self {
        let mut bits = 0_u32;
        bits |= ((ctrl.base_id as u32) & 0x1F) << Self::BASE_SHIFT;
        bits |= ((ctrl.overlay_id as u32) & 0x1F) << Self::OVERLAY_SHIFT;
        bits |= ((ctrl.blend as u32) & 0xFF) << Self::BLEND_SHIFT;
        bits |= ((ctrl.uv_rot as u32) & 0x0F) << Self::UV_ROT_SHIFT;
        bits |= ((ctrl.uv_scale as u32) & 0x07) << Self::UV_SCALE_SHIFT;
        bits |= ((ctrl.slope_or_wet as u32) & 0x07) << Self::SLOPE_WET_SHIFT;
        if ctrl.hole {
            bits |= Self::HOLE_BIT;
        }
        if ctrl.nav {
            bits |= Self::NAV_BIT;
        }
        if ctrl.auto_shader {
            bits |= Self::AUTO_SHADER_BIT;
        }
        if ctrl.reserved {
            bits |= Self::RESERVED_BIT;
        }
        Self(bits)
    }

    /// Unpack all 10 fields from this 32-bit control word.
    #[inline]
    #[must_use]
    pub const fn unpack(self) -> UnpackedTerrainControl {
        UnpackedTerrainControl {
            base_id: ((self.0 >> Self::BASE_SHIFT) & 0x1F) as u8,
            overlay_id: ((self.0 >> Self::OVERLAY_SHIFT) & 0x1F) as u8,
            blend: ((self.0 >> Self::BLEND_SHIFT) & 0xFF) as u8,
            uv_rot: ((self.0 >> Self::UV_ROT_SHIFT) & 0x0F) as u8,
            uv_scale: ((self.0 >> Self::UV_SCALE_SHIFT) & 0x07) as u8,
            slope_or_wet: ((self.0 >> Self::SLOPE_WET_SHIFT) & 0x07) as u8,
            hole: (self.0 & Self::HOLE_BIT) != 0,
            nav: (self.0 & Self::NAV_BIT) != 0,
            auto_shader: (self.0 & Self::AUTO_SHADER_BIT) != 0,
            reserved: (self.0 & Self::RESERVED_BIT) != 0,
        }
    }

    /// Default walkable auto-shader terrain control (`nav = true`, `auto_shader = true`).
    #[inline]
    #[must_use]
    pub const fn default_terrain() -> Self {
        Self::pack(UnpackedTerrainControl {
            base_id: 0,
            overlay_id: 1,
            blend: 0,
            uv_rot: 0,
            uv_scale: 3,
            slope_or_wet: 0,
            hole: false,
            nav: true,
            auto_shader: true,
            reserved: false,
        })
    }

    #[inline]
    #[must_use]
    pub const fn base_id(self) -> u8 {
        ((self.0 >> Self::BASE_SHIFT) & 0x1F) as u8
    }

    #[inline]
    #[must_use]
    pub const fn overlay_id(self) -> u8 {
        ((self.0 >> Self::OVERLAY_SHIFT) & 0x1F) as u8
    }

    #[inline]
    #[must_use]
    pub const fn blend_u8(self) -> u8 {
        ((self.0 >> Self::BLEND_SHIFT) & 0xFF) as u8
    }

    #[inline]
    #[must_use]
    pub fn blend_f32(self) -> f32 {
        f32::from(self.blend_u8()) / 255.0
    }

    #[inline]
    #[must_use]
    pub const fn uv_rot(self) -> u8 {
        ((self.0 >> Self::UV_ROT_SHIFT) & 0x0F) as u8
    }

    #[inline]
    #[must_use]
    pub fn uv_rot_radians(self) -> f32 {
        f32::from(self.uv_rot()) * (std::f32::consts::TAU / 16.0)
    }

    #[inline]
    #[must_use]
    pub const fn uv_scale(self) -> u8 {
        ((self.0 >> Self::UV_SCALE_SHIFT) & 0x07) as u8
    }

    /// World UV scale multiplier (`0.353..=4.0`, with index `3 -> 1.0`).
    #[inline]
    #[must_use]
    pub fn uv_scale_factor(self) -> f32 {
        libm::powf(2.0, (f32::from(self.uv_scale()) - 3.0) * 0.5)
    }

    #[inline]
    #[must_use]
    pub const fn slope_or_wet(self) -> u8 {
        ((self.0 >> Self::SLOPE_WET_SHIFT) & 0x07) as u8
    }

    #[inline]
    #[must_use]
    pub fn slope_or_wet_f32(self) -> f32 {
        f32::from(self.slope_or_wet()) / 7.0
    }

    #[inline]
    #[must_use]
    pub const fn is_hole(self) -> bool {
        (self.0 & Self::HOLE_BIT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_nav(self) -> bool {
        (self.0 & Self::NAV_BIT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_auto_shader(self) -> bool {
        (self.0 & Self::AUTO_SHADER_BIT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_reserved(self) -> bool {
        (self.0 & Self::RESERVED_BIT) != 0
    }

    /// Return a copy of this control word with `hole` updated.
    #[inline]
    #[must_use]
    pub const fn with_hole(self, hole: bool) -> Self {
        if hole {
            Self(self.0 | Self::HOLE_BIT)
        } else {
            Self(self.0 & !Self::HOLE_BIT)
        }
    }

    /// Return a copy of this control word with `nav` updated.
    #[inline]
    #[must_use]
    pub const fn with_nav(self, nav: bool) -> Self {
        if nav {
            Self(self.0 | Self::NAV_BIT)
        } else {
            Self(self.0 & !Self::NAV_BIT)
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Sparse 32x32 Region Page Table (SparseRegionGrid)
// ---------------------------------------------------------------------------

/// Single active terrain region page allocated on demand inside [`SparseRegionGrid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainRegionPage {
    pub coord: [i32; 2],
    pub resolution: u32,
    pub heights: Vec<f32>,
    pub controls: Vec<PackedTerrainControl32>,
    pub dirty: bool,
}

impl TerrainRegionPage {
    /// Allocate a zero-height region page of `resolution x resolution` texels.
    pub fn new(coord: [i32; 2], resolution: u32) -> Result<Self> {
        let len = checked_grid_len(resolution, resolution)?;
        Ok(Self {
            coord,
            resolution,
            heights: vec![0.0; len],
            controls: vec![PackedTerrainControl32::default_terrain(); len],
            dirty: true,
        })
    }

    /// Construct a region page populated from an existing [`HeightField`] and optional controls.
    pub fn from_heightfield(
        coord: [i32; 2],
        hf: &HeightField,
        controls: Option<Vec<PackedTerrainControl32>>,
    ) -> Result<Self> {
        if hf.width != hf.height {
            return Err(TerrainError::InvalidDimensions {
                width: hf.width,
                height: hf.height,
            });
        }
        let len = checked_grid_len(hf.width, hf.height)?;
        let ctrl = match controls {
            Some(c) => {
                if c.len() != len {
                    return Err(TerrainError::LengthMismatch {
                        context: "TerrainRegionPage::from_heightfield",
                        expected: len,
                        got: c.len(),
                    });
                }
                c
            }
            None => vec![PackedTerrainControl32::default_terrain(); len],
        };
        Ok(Self {
            coord,
            resolution: hf.width,
            heights: hf.data.clone(),
            controls: ctrl,
            dirty: true,
        })
    }
}

/// Sparse `32x32` region page table (`TokisanGames/Terrain3D`-inspired) allocating
/// memory only for active terrain regions, supporting massive worlds with zero flat
/// world allocation and synchronized CPU/GPU hole queries + `GpuSparseSdfTree` cave portals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseRegionGrid {
    /// Texels per region side (e.g. `256` or `512`).
    pub region_resolution: u32,
    /// World-space XZ spacing per texel in meters.
    pub texel_size_m: f32,
    /// Fixed `32x32` GPU-uploadable indirection page table (`EMPTY_REGION_SLOT` = unallocated).
    /// Covers signed region coords `[-16..16) x [-16..16)`.
    pub page_table: Vec<u32>,
    /// Active allocated regions.
    pub regions: Vec<TerrainRegionPage>,
    /// Sparse map for any coordinates outside the central `32x32` page table window.
    overflow_regions: BTreeMap<[i32; 2], usize>,
}

impl SparseRegionGrid {
    /// Create an empty [`SparseRegionGrid`] with zero region payload memory allocated.
    pub fn new(region_resolution: u32, texel_size_m: f32) -> Result<Self> {
        let _ = checked_grid_len(region_resolution, region_resolution)?;
        if !texel_size_m.is_finite() || texel_size_m <= 0.0 {
            return Err(TerrainError::InvalidParameter(format!(
                "texel_size_m must be finite and > 0, got {texel_size_m}"
            )));
        }
        Ok(Self {
            region_resolution,
            texel_size_m,
            page_table: vec![EMPTY_REGION_SLOT; REGION_PAGE_TABLE_SLOTS],
            regions: Vec::new(),
            overflow_regions: BTreeMap::new(),
        })
    }

    /// World-space extent of one region side in meters.
    #[inline]
    #[must_use]
    pub fn region_world_size_m(&self) -> f32 {
        self.region_resolution as f32 * self.texel_size_m
    }

    /// Number of currently allocated active regions.
    #[inline]
    #[must_use]
    pub fn active_region_count(&self) -> usize {
        self.regions.len()
    }

    /// Heap bytes used by active region height + control buffers.
    #[must_use]
    pub fn allocated_region_bytes(&self) -> usize {
        self.regions
            .iter()
            .map(|r| {
                r.heights.len() * std::mem::size_of::<f32>()
                    + r.controls.len() * std::mem::size_of::<PackedTerrainControl32>()
            })
            .sum()
    }

    /// Compute the region coordinate `[rx, rz]` containing `world_xz`.
    #[inline]
    #[must_use]
    pub fn world_to_region_coord(&self, world_xz: Vec2) -> [i32; 2] {
        let rs = self.region_world_size_m();
        [
            libm::floorf(world_xz.x / rs) as i32,
            libm::floorf(world_xz.y / rs) as i32,
        ]
    }

    /// World-space minimum corner of region `coord`.
    #[inline]
    #[must_use]
    pub fn region_world_origin(&self, coord: [i32; 2]) -> Vec2 {
        let rs = self.region_world_size_m();
        Vec2::new(coord[0] as f32 * rs, coord[1] as f32 * rs)
    }

    #[inline]
    fn page_table_slot(coord: [i32; 2]) -> Option<usize> {
        let half = (REGION_PAGE_TABLE_DIM / 2) as i32;
        let lx = coord[0] + half;
        let lz = coord[1] + half;
        if (0..REGION_PAGE_TABLE_DIM as i32).contains(&lx)
            && (0..REGION_PAGE_TABLE_DIM as i32).contains(&lz)
        {
            Some(lz as usize * REGION_PAGE_TABLE_DIM + lx as usize)
        } else {
            None
        }
    }

    /// Look up active region slot index for `coord`, if allocated.
    #[must_use]
    pub fn region_index(&self, coord: [i32; 2]) -> Option<usize> {
        if let Some(slot) = Self::page_table_slot(coord) {
            let idx = self.page_table[slot];
            if idx != EMPTY_REGION_SLOT {
                return Some(idx as usize);
            }
            None
        } else {
            self.overflow_regions.get(&coord).copied()
        }
    }

    /// Borrow an active region page by `coord`.
    #[must_use]
    pub fn get_region(&self, coord: [i32; 2]) -> Option<&TerrainRegionPage> {
        let idx = self.region_index(coord)?;
        self.regions.get(idx)
    }

    /// Mutably borrow an active region page by `coord`.
    pub fn get_region_mut(&mut self, coord: [i32; 2]) -> Option<&mut TerrainRegionPage> {
        let idx = self.region_index(coord)?;
        self.regions.get_mut(idx)
    }

    /// Allocate (or return existing) region page at `coord`.
    pub fn get_or_allocate_region(&mut self, coord: [i32; 2]) -> Result<&mut TerrainRegionPage> {
        if let Some(idx) = self.region_index(coord) {
            return Ok(&mut self.regions[idx]);
        }
        let idx = self.regions.len();
        let page = TerrainRegionPage::new(coord, self.region_resolution)?;
        self.regions.push(page);
        if let Some(slot) = Self::page_table_slot(coord) {
            self.page_table[slot] = idx as u32;
        } else {
            self.overflow_regions.insert(coord, idx);
        }
        Ok(&mut self.regions[idx])
    }

    /// Insert or replace a region page from a [`HeightField`].
    pub fn insert_region_from_heightfield(
        &mut self,
        coord: [i32; 2],
        hf: &HeightField,
        controls: Option<Vec<PackedTerrainControl32>>,
    ) -> Result<()> {
        if hf.width != self.region_resolution || hf.height != self.region_resolution {
            return Err(TerrainError::DimensionMismatch {
                expected_w: self.region_resolution,
                expected_h: self.region_resolution,
                got_w: hf.width,
                got_h: hf.height,
            });
        }
        let page = TerrainRegionPage::from_heightfield(coord, hf, controls)?;
        if let Some(idx) = self.region_index(coord) {
            self.regions[idx] = page;
        } else {
            let idx = self.regions.len();
            self.regions.push(page);
            if let Some(slot) = Self::page_table_slot(coord) {
                self.page_table[slot] = idx as u32;
            } else {
                self.overflow_regions.insert(coord, idx);
            }
        }
        Ok(())
    }

    /// Sample terrain height at `world_xz` synchronized with `PackedTerrainControl32::hole`.
    ///
    /// Returns `None` if `world_xz` lies in an unallocated region OR if the terrain
    /// control texel has `hole == 1` (e.g. cave portal carved for [`GpuSparseSdfTree`]),
    /// allowing physics raycasts/colliders to pass cleanly into underground caves.
    #[must_use]
    pub fn sample_height_with_holes(&self, world_xz: Vec2) -> Option<f32> {
        let coord = self.world_to_region_coord(world_xz);
        let region = self.get_region(coord)?;
        let origin = self.region_world_origin(coord);
        let gx = ((world_xz.x - origin.x) / self.texel_size_m)
            .clamp(0.0, (self.region_resolution - 1) as f32);
        let gz = ((world_xz.y - origin.y) / self.texel_size_m)
            .clamp(0.0, (self.region_resolution - 1) as f32);

        let rx = (libm::roundf(gx) as u32).min(self.region_resolution - 1);
        let rz = (libm::roundf(gz) as u32).min(self.region_resolution - 1);
        let w = self.region_resolution as usize;
        if region.controls[rz as usize * w + rx as usize].is_hole() {
            return None;
        }

        let x0 = libm::floorf(gx) as usize;
        let z0 = libm::floorf(gz) as usize;
        let x1 = (x0 + 1).min(w - 1);
        let z1 = (z0 + 1).min(w - 1);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;

        let h00 = region.heights[z0 * w + x0];
        let h10 = region.heights[z0 * w + x1];
        let h01 = region.heights[z1 * w + x0];
        let h11 = region.heights[z1 * w + x1];
        let a = h00 + (h10 - h00) * tx;
        let b = h01 + (h11 - h01) * tx;
        Some(a + (b - a) * tz)
    }

    /// Set the `hole` flag (and disable `nav` when `is_hole == true`) at the texel nearest `world_xz`.
    pub fn set_hole(&mut self, world_xz: Vec2, is_hole: bool) -> bool {
        let coord = self.world_to_region_coord(world_xz);
        let origin = self.region_world_origin(coord);
        let res = self.region_resolution;
        let texel = self.texel_size_m;
        let Some(region) = self.get_region_mut(coord) else {
            return false;
        };
        let gx = ((world_xz.x - origin.x) / texel).clamp(0.0, (res - 1) as f32);
        let gz = ((world_xz.y - origin.y) / texel).clamp(0.0, (res - 1) as f32);
        let rx = (libm::roundf(gx) as usize).min(res as usize - 1);
        let rz = (libm::roundf(gz) as usize).min(res as usize - 1);
        let idx = rz * res as usize + rx;
        let mut c = region.controls[idx].with_hole(is_hole);
        if is_hole {
            c = c.with_nav(false);
        }
        region.controls[idx] = c;
        region.dirty = true;
        true
    }

    /// Synchronize terrain hole cutouts with a [`GpuSparseSdfTree`] cave/tunnel volume.
    ///
    /// Any active terrain texel where `sdf_tree.sample_sdf_world((wx, h, wz)) > portal_threshold_m`
    /// (empty air carved through the terrain surface) is marked `hole = 1, nav = 0`, matching
    /// both CPU [`Self::sample_height_with_holes`] and GPU `TERRAIN_CLIPMAP_PBR_WGSL` discard.
    pub fn carve_cave_portal_from_sdf_tree(
        &mut self,
        sdf_tree: &GpuSparseSdfTree,
        portal_threshold_m: f32,
    ) -> usize {
        let bs = sdf_tree.brick_world_size();
        let tree_min = Vec2::new(sdf_tree.root_origin_world[0], sdf_tree.root_origin_world[2]);
        let tree_max = tree_min
            + Vec2::new(
                sdf_tree.root_dims[0] as f32 * bs,
                sdf_tree.root_dims[2] as f32 * bs,
            );
        let rs = self.region_world_size_m();
        let texel = self.texel_size_m;
        let res = self.region_resolution;
        let mut carved = 0_usize;

        for region in &mut self.regions {
            let r_min = Vec2::new(region.coord[0] as f32 * rs, region.coord[1] as f32 * rs);
            let r_max = r_min + Vec2::splat(rs);
            if r_max.x < tree_min.x
                || r_min.x > tree_max.x
                || r_max.y < tree_min.y
                || r_min.y > tree_max.y
            {
                continue;
            }
            for z in 0..res {
                let wz = r_min.y + z as f32 * texel;
                if wz < tree_min.y || wz > tree_max.y {
                    continue;
                }
                for x in 0..res {
                    let wx = r_min.x + x as f32 * texel;
                    if wx < tree_min.x || wx > tree_max.x {
                        continue;
                    }
                    let idx = z as usize * res as usize + x as usize;
                    let hy = region.heights[idx];
                    let sdf = sdf_tree.sample_sdf_world(Vec3::new(wx, hy, wz));
                    if sdf > portal_threshold_m && !region.controls[idx].is_hole() {
                        region.controls[idx] = region.controls[idx].with_hole(true).with_nav(false);
                        region.dirty = true;
                        carved += 1;
                    }
                }
            }
        }
        carved
    }
}

// ---------------------------------------------------------------------------
// 3. Concentric Geometry Clipmap Mesh (TerrainClipmapMesh)
// ---------------------------------------------------------------------------

/// GPU vertex format for [`TerrainClipmapMesh`] (`1 px = 1 vert`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ClipmapVertex {
    /// Integer local grid coordinates `[gx, gz]` within this clipmap LOD level.
    pub grid_xz: [i32; 2],
    /// Clipmap LOD ring level (`0` = finest central `1 px = 1 vert` grid).
    pub lod: u32,
    /// Bitflags:
    /// - `bit 0`: outer boundary edge (`|gx| == half` or `|gz| == half`)
    /// - `bit 1`: T-junction odd boundary vertex (morphs/snaps to neighbor midpoint)
    /// - `bit 2`: downward seam-hiding skirt vertex
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<ClipmapVertex>() == 16);

/// Draw range inside [`TerrainClipmapMesh::indices`] for one concentric LOD level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipmapLodRange {
    pub lod: u32,
    pub index_offset: u32,
    pub index_count: u32,
    pub cell_size_m: f32_bits_hash::F32Wrap,
}

mod f32_bits_hash {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct F32Wrap(pub u32);
    impl F32Wrap {
        #[must_use]
        pub fn new(v: f32) -> Self {
            Self(v.to_bits())
        }
        #[must_use]
        pub fn get(self) -> f32 {
            f32::from_bits(self.0)
        }
    }
}

/// Concentric Geometry Clipmap Mesh (`TokisanGames/Terrain3D`-inspired, MIT attribution):
/// `1 px = 1 vert` concentric ring levels + cross/T-junction boundary stitching + seam skirts,
/// deterministically snapped to camera grid intervals.
#[derive(Clone, Debug)]
pub struct TerrainClipmapMesh {
    pub levels: u32,
    /// Grid side count in cells per level (normalized to a multiple of 4, `>= 8`).
    pub ring_cells: u32,
    pub base_cell_size_m: f32,
    pub skirt_depth_m: f32,
    pub vertices: Vec<ClipmapVertex>,
    pub indices: Vec<u32>,
    pub lod_ranges: Vec<ClipmapLodRange>,
}

impl TerrainClipmapMesh {
    /// Build a concentric geometry clipmap mesh with `levels` LOD rings (`ring_cells` per side).
    pub fn build(
        levels: u32,
        ring_cells: u32,
        base_cell_size_m: f32,
        skirt_depth_m: f32,
    ) -> Result<Self> {
        if levels == 0 {
            return Err(TerrainError::InvalidParameter(
                "clipmap levels must be >= 1".into(),
            ));
        }
        if !base_cell_size_m.is_finite() || base_cell_size_m <= 0.0 {
            return Err(TerrainError::InvalidParameter(format!(
                "base_cell_size_m must be finite and > 0, got {base_cell_size_m}"
            )));
        }
        // Round ring_cells up to multiple of 4 (>= 8) so inner half-box aligns cleanly with next LOD
        let n = ring_cells.max(8).div_ceil(4) * 4;
        let half = (n / 2) as i32;
        let inner_half = half / 2;

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut lod_ranges = Vec::with_capacity(levels as usize);

        for lod in 0..levels {
            let start_idx = indices.len() as u32;
            let stride = (n + 1) as i32;
            let base_v = vertices.len() as u32;

            // Emit regular (N+1) x (N+1) grid vertices for this LOD ring (or filled center for LOD 0)
            for gz in -half..=half {
                for gx in -half..=half {
                    let on_outer = gx.abs() == half || gz.abs() == half;
                    let odd_x = (gx.rem_euclid(2)) != 0;
                    let odd_z = (gz.rem_euclid(2)) != 0;
                    let tjunc_odd = on_outer && (odd_x || odd_z);
                    let flags = u32::from(on_outer) | (u32::from(tjunc_odd) << 1);
                    vertices.push(ClipmapVertex {
                        grid_xz: [gx, gz],
                        lod,
                        flags,
                    });
                }
            }

            let v_at = |gx: i32, gz: i32| -> u32 {
                let lx = (gx + half) as u32;
                let lz = (gz + half) as u32;
                base_v + (lz * stride as u32 + lx)
            };

            // Emit quads excluding inner cutout when lod > 0
            for gz in -half..half {
                for gx in -half..half {
                    if lod > 0
                        && gx >= -inner_half
                        && gx < inner_half
                        && gz >= -inner_half
                        && gz < inner_half
                    {
                        continue;
                    }
                    let v00 = v_at(gx, gz);
                    let v10 = v_at(gx + 1, gz);
                    let v01 = v_at(gx, gz + 1);
                    let v11 = v_at(gx + 1, gz + 1);

                    // Checkerboard diagonal flip for symmetric silhouette triangulation
                    if ((gx + gz) & 1) == 0 {
                        indices.extend_from_slice(&[v00, v01, v11, v00, v11, v10]);
                    } else {
                        indices.extend_from_slice(&[v00, v01, v10, v10, v01, v11]);
                    }
                }
            }

            // Emit downward seam-hiding outer perimeter skirt quads for every level
            if skirt_depth_m > 0.0 {
                let mut add_skirt_edge = |edge_pts: Vec<[i32; 2]>| {
                    if edge_pts.len() < 2 {
                        return;
                    }
                    let skirt_base = vertices.len() as u32;
                    for &[gx, gz] in &edge_pts {
                        vertices.push(ClipmapVertex {
                            grid_xz: [gx, gz],
                            lod,
                            flags: 1 | 4, // outer boundary + skirt drop
                        });
                    }
                    for i in 0..(edge_pts.len() - 1) {
                        let [x0, z0] = edge_pts[i];
                        let [x1, z1] = edge_pts[i + 1];
                        let t0 = v_at(x0, z0);
                        let t1 = v_at(x1, z1);
                        let b0 = skirt_base + i as u32;
                        let b1 = skirt_base + (i as u32 + 1);
                        indices.extend_from_slice(&[t0, b0, b1, t0, b1, t1]);
                    }
                };

                add_skirt_edge((-half..=half).map(|gx| [gx, -half]).collect());
                add_skirt_edge((-half..=half).rev().map(|gx| [gx, half]).collect());
                add_skirt_edge((-half..=half).rev().map(|gz| [-half, gz]).collect());
                add_skirt_edge((-half..=half).map(|gz| [half, gz]).collect());
            }

            let cell_m = base_cell_size_m * (1_u32 << lod) as f32;
            lod_ranges.push(ClipmapLodRange {
                lod,
                index_offset: start_idx,
                index_count: indices.len() as u32 - start_idx,
                cell_size_m: f32_bits_hash::F32Wrap::new(cell_m),
            });
        }

        Ok(Self {
            levels,
            ring_cells: n,
            base_cell_size_m,
            skirt_depth_m: skirt_depth_m.max(0.0),
            vertices,
            indices,
            lod_ranges,
        })
    }

    /// World-space vertex spacing (`base_cell_size_m * 2^lod`) for `lod`.
    #[inline]
    #[must_use]
    pub fn cell_size_for_lod(&self, lod: u32) -> f32 {
        self.base_cell_size_m * (1_u32 << lod.min(20)) as f32
    }

    /// Deterministic camera grid snapping interval (`2 * cell_size_for_lod(lod)`) so
    /// concentric clipmap vertices never swim when moving across coarse LOD boundaries.
    #[inline]
    #[must_use]
    pub fn snap_origin_for_camera(&self, camera_xz: Vec2, lod: u32) -> Vec2 {
        let snap_step = self.cell_size_for_lod(lod) * 2.0;
        Vec2::new(
            libm::floorf(camera_xz.x / snap_step) * snap_step,
            libm::floorf(camera_xz.y / snap_step) * snap_step,
        )
    }

    /// Evaluate snapped world-space XZ position of a [`ClipmapVertex`], applying T-junction
    /// midpoint snapping on outer odd boundary vertices so LOD `L` seals to `L + 1`.
    #[must_use]
    pub fn world_xz_for_vertex(&self, v: ClipmapVertex, camera_xz: Vec2) -> Vec2 {
        let origin = self.snap_origin_for_camera(camera_xz, v.lod);
        let step = self.cell_size_for_lod(v.lod);
        let half = (self.ring_cells / 2) as i32;
        let mut gx = v.grid_xz[0];
        let mut gz = v.grid_xz[1];
        if (v.flags & 2) != 0 {
            if gx.abs() == half && (gz.rem_euclid(2)) != 0 {
                gz -= 1;
            }
            if gz.abs() == half && (gx.rem_euclid(2)) != 0 {
                gx -= 1;
            }
        }
        origin + Vec2::new(gx as f32 * step, gz as f32 * step)
    }
}

// ---------------------------------------------------------------------------
// 4. TERRAIN_CLIPMAP_PBR_WGSL (Detiled, Dual-Scale, Auto-Shader, Hole Discard)
// ---------------------------------------------------------------------------

/// GPU uniform layout matching [`TERRAIN_CLIPMAP_PBR_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuClipmapPbrUniforms {
    pub view_proj: [[f32; 4]; 4],
    /// `[camera_x, camera_y, camera_z, base_cell_size_m]`
    pub camera_cell: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, skirt_depth_m]`
    pub sun_skirt: [f32; 4],
    /// `[region_res, active_region_count, ring_cells, 0]`
    pub grid_dims: [u32; 4],
    /// `[region_world_size_m, snow_altitude_m, rock_slope_deg, macro_variation_gain]`
    pub shader_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuClipmapPbrUniforms>() == 128);

/// Vertex + fragment WGSL shader (`vs_terrain_clipmap` / `fs_terrain_clipmap`) decoding
/// [`PackedTerrainControl32`], executing dual-scale rotated-cell detiling, macro variation,
/// slope/height auto-shader blending, and `hole == 1` fragment discard.
pub const TERRAIN_CLIPMAP_PBR_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Clipmap PBR Shader (TokisanGames/Terrain3D MIT-inspired)
struct ClipmapUniforms {
    view_proj: mat4x4<f32>,
    camera_cell: vec4<f32>,   // [cam_x, cam_y, cam_z, base_cell_size_m]
    sun_skirt: vec4<f32>,     // [sun_x, sun_y, sun_z, skirt_depth_m]
    grid_dims: vec4<u32>,     // [region_res, active_regions, ring_cells, 0]
    shader_params: vec4<f32>, // [region_world_size_m, snow_alt_m, rock_slope_deg, macro_gain]
};

struct DecodedControl {
    base_id: u32,
    overlay_id: u32,
    blend: f32,
    uv_rot_rad: f32,
    uv_scale: f32,
    slope_or_wet: f32,
    hole: bool,
    nav: bool,
    auto_shader: bool,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) control_bits: u32,
    @location(3) cam_dist: f32,
};

@group(0) @binding(0) var<uniform> u_clip: ClipmapUniforms;
@group(0) @binding(1) var<storage, read> page_table: array<u32>;
@group(0) @binding(2) var<storage, read> region_heights: array<f32>;
@group(0) @binding(3) var<storage, read> region_controls: array<u32>;

fn decode_control_32(bits: u32) -> DecodedControl {
    let base_id = bits & 31u;
    let overlay_id = (bits >> 5u) & 31u;
    let blend = f32((bits >> 10u) & 255u) / 255.0;
    let uv_rot_step = (bits >> 18u) & 15u;
    let uv_rot_rad = f32(uv_rot_step) * (6.28318530718 / 16.0);
    let uv_scale_idx = (bits >> 22u) & 7u;
    let uv_scale = pow(2.0, (f32(uv_scale_idx) - 3.0) * 0.5);
    let slope_or_wet = f32((bits >> 25u) & 7u) / 7.0;
    let hole = ((bits >> 28u) & 1u) != 0u;
    let nav = ((bits >> 29u) & 1u) != 0u;
    let auto_shader = ((bits >> 30u) & 1u) != 0u;
    return DecodedControl(base_id, overlay_id, blend, uv_rot_rad, uv_scale, slope_or_wet, hole, nav, auto_shader);
}

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn hash2_unit(ix: i32, iy: i32, seed: u32) -> f32 {
    return f32(hash2_u32(ix, iy, seed) >> 8u) * (1.0 / 16777216.0);
}

fn value_noise_2d(p: vec2<f32>, seed: u32) -> f32 {
    let f = floor(p);
    let i = vec2<i32>(i32(f.x), i32(f.y));
    let u = p - f;
    let s = u * u * (3.0 - 2.0 * u);
    let a = mix(hash2_unit(i.x, i.y, seed), hash2_unit(i.x + 1, i.y, seed), s.x);
    let b = mix(hash2_unit(i.x, i.y + 1, seed), hash2_unit(i.x + 1, i.y + 1, seed), s.x);
    return mix(a, b, s.y);
}

fn sample_sparse_region_height_ctrl(wx: f32, wz: f32) -> vec2<f32> {
    let region_size = max(u_clip.shader_params.x, 1.0);
    let res = max(u_clip.grid_dims.x, 1u);
    let rx = i32(floor(wx / region_size)) + 16;
    let rz = i32(floor(wz / region_size)) + 16;
    if (rx < 0 || rx >= 32 || rz < 0 || rz >= 32) {
        return vec2<f32>(0.0, bitcast<f32>(0u));
    }
    let page_idx = page_table[u32(rz) * 32u + u32(rx)];
    if (page_idx == 4294967295u) {
        return vec2<f32>(0.0, bitcast<f32>(0u));
    }
    let texel_size = region_size / f32(res);
    let origin_x = f32(rx - 16) * region_size;
    let origin_z = f32(rz - 16) * region_size;
    let gx = clamp((wx - origin_x) / texel_size, 0.0, f32(res - 1u));
    let gz = clamp((wz - origin_z) / texel_size, 0.0, f32(res - 1u));
    let ix = u32(round(gx));
    let iz = u32(round(gz));
    let base_off = page_idx * (res * res);
    let idx = base_off + iz * res + ix;
    return vec2<f32>(region_heights[idx], bitcast<f32>(region_controls[idx]));
}

fn sample_region_height_only(wx: f32, wz: f32) -> f32 {
    return sample_sparse_region_height_ctrl(wx, wz).x;
}

@vertex
fn vs_terrain_clipmap(
    @location(0) grid_xz: vec2<i32>,
    @location(1) lod: u32,
    @location(2) flags: u32,
) -> VsOut {
    let base_cell = max(u_clip.camera_cell.w, 1e-4);
    let step = base_cell * f32(1u << min(lod, 20u));
    let snap = step * 2.0;
    let cam_xz = u_clip.camera_cell.xz;
    let origin = floor(cam_xz / snap) * snap;
    let half_n = i32(u_clip.grid_dims.z / 2u);

    var gx = grid_xz.x;
    var gz = grid_xz.y;
    if ((flags & 2u) != 0u) {
        if (abs(gx) == half_n && (gz & 1) != 0) {
            gz = gz - 1;
        }
        if (abs(gz) == half_n && (gx & 1) != 0) {
            gx = gx - 1;
        }
    }

    let wx = origin.x + f32(gx) * step;
    let wz = origin.y + f32(gz) * step;
    let hc = sample_sparse_region_height_ctrl(wx, wz);
    var wy = hc.x;
    if ((flags & 4u) != 0u) {
        wy = wy - max(u_clip.sun_skirt.w, 0.0) * f32(1u << min(lod, 8u));
    }

    let eps = step;
    let hl = sample_region_height_only(wx - eps, wz);
    let hr = sample_region_height_only(wx + eps, wz);
    let hd = sample_region_height_only(wx, wz - eps);
    let hu = sample_region_height_only(wx, wz + eps);
    let n = normalize(vec3<f32>((hl - hr) / (2.0 * eps), 1.0, (hd - hu) / (2.0 * eps)));

    let world_pos = vec3<f32>(wx, wy, wz);
    var out: VsOut;
    out.clip_pos = u_clip.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = n;
    out.control_bits = bitcast<u32>(hc.y);
    out.cam_dist = distance(world_pos, u_clip.camera_cell.xyz);
    return out;
}

fn rotate_uv(uv: vec2<f32>, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(uv.x * c - uv.y * s, uv.x * s + uv.y * c);
}

fn material_palette(mat_id: u32) -> vec4<f32> {
    switch (mat_id % 6u) {
        case 0u: { return vec4<f32>(0.24, 0.36, 0.18, 0.84); } // Forest grass
        case 1u: { return vec4<f32>(0.34, 0.27, 0.20, 0.88); } // Loam soil
        case 2u: { return vec4<f32>(0.42, 0.41, 0.39, 0.78); } // Granite cliff
        case 3u: { return vec4<f32>(0.52, 0.47, 0.38, 0.90); } // Scree talus
        case 4u: { return vec4<f32>(0.88, 0.91, 0.95, 0.42); } // Alpine snow
        default: { return vec4<f32>(0.18, 0.18, 0.20, 0.65); } // Road/slate
    }
}

fn sample_rotated_cell_detiled(uv: vec2<f32>, base_rot: f32, mat_id: u32) -> vec4<f32> {
    let cell = floor(uv);
    let f = uv - cell;
    var acc = vec4<f32>(0.0);
    var w_sum = 0.0;
    for (var dz: i32 = 0; dz <= 1; dz = dz + 1) {
        for (var dx: i32 = 0; dx <= 1; dx = dx + 1) {
            let ic = vec2<i32>(i32(cell.x) + dx, i32(cell.y) + dz);
            let h_ang = hash2_unit(ic.x, ic.y, mat_id * 977u + 131u) * 6.2831853 + base_rot;
            let h_off = vec2<f32>(
                hash2_unit(ic.x, ic.y, mat_id * 313u + 7u),
                hash2_unit(ic.x, ic.y, mat_id * 619u + 29u)
            );
            let r_uv = rotate_uv(uv - vec2<f32>(f32(ic.x), f32(ic.y)), h_ang) + h_off;
            let grain = 0.86 + 0.28 * value_noise_2d(r_uv * 4.0, mat_id + 17u);
            let wx = select(f.x, 1.0 - f.x, dx == 0);
            let wz = select(f.y, 1.0 - f.y, dz == 0);
            let w = wx * wz;
            let pal = material_palette(mat_id);
            acc = acc + vec4<f32>(pal.xyz * grain, pal.w) * w;
            w_sum = w_sum + w;
        }
    }
    return acc / max(w_sum, 1e-5);
}

@fragment
fn fs_terrain_clipmap(in: VsOut) -> @location(0) vec4<f32> {
    let ctrl = decode_control_32(in.control_bits);
    if (ctrl.hole) {
        discard;
    }

    let uv_base = in.world_pos.xz * (0.25 * ctrl.uv_scale);
    let micro_base = sample_rotated_cell_detiled(uv_base, ctrl.uv_rot_rad, ctrl.base_id);
    let macro_base = sample_rotated_cell_detiled(uv_base * 0.22, ctrl.uv_rot_rad * 0.5, ctrl.base_id);
    let dual_t = clamp((in.cam_dist - 18.0) / 96.0, 0.0, 1.0);
    let base_mat = mix(micro_base, macro_base, dual_t);

    let micro_ov = sample_rotated_cell_detiled(uv_base * 1.15, ctrl.uv_rot_rad, ctrl.overlay_id);
    let macro_ov = sample_rotated_cell_detiled(uv_base * 0.25, ctrl.uv_rot_rad * 0.5, ctrl.overlay_id);
    let ov_mat = mix(micro_ov, macro_ov, dual_t);

    var mat = mix(base_mat, ov_mat, ctrl.blend);

    // Macro variation across broad landscape scale
    let macro_n = value_noise_2d(in.world_pos.xz * 0.018, 9011u);
    let macro_gain = u_clip.shader_params.w;
    let macro_tint = 1.0 + (macro_n - 0.5) * macro_gain;
    mat = vec4<f32>(mat.xyz * macro_tint, clamp(mat.w + (macro_n - 0.5) * 0.12, 0.06, 1.0));

    // Auto-shader slope/height transitions
    if (ctrl.auto_shader) {
        let n = normalize(in.world_normal);
        let slope_deg = degrees(acos(clamp(n.y, -1.0, 1.0)));
        let rock_t = clamp((slope_deg - u_clip.shader_params.z) / 16.0, 0.0, 1.0);
        let snow_t = clamp((in.world_pos.y - u_clip.shader_params.y) / 28.0, 0.0, 1.0) * (1.0 - rock_t * 0.75);
        let rock_mat = sample_rotated_cell_detiled(uv_base * 0.85, ctrl.uv_rot_rad, 2u);
        let snow_mat = material_palette(4u);
        mat = mix(mat, rock_mat, rock_t);
        mat = mix(mat, snow_mat, snow_t);
    }

    // Wetness / porosity darkening from slope_or_wet
    let wet = ctrl.slope_or_wet;
    let albedo = mat.xyz * (1.0 - 0.35 * wet);
    let roughness = clamp(mat.w * (1.0 - 0.55 * wet), 0.06, 1.0);

    let sun_dir = normalize(u_clip.sun_skirt.xyz);
    let ndotl = max(dot(normalize(in.world_normal), sun_dir), 0.08);
    let spec_hint = (1.0 - roughness) * 0.15 * ndotl;
    let lit = albedo * (0.28 + 0.85 * ndotl) + vec3<f32>(spec_hint);
    return vec4<f32>(lit, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::{
        try_create_default_wgpu_device, validate_wgsl_naga, validate_wgsl_on_device,
    };

    #[test]
    fn packed_terrain_control32_bit_exact_roundtrip() {
        let cases = [
            UnpackedTerrainControl {
                base_id: 0,
                overlay_id: 0,
                blend: 0,
                uv_rot: 0,
                uv_scale: 0,
                slope_or_wet: 0,
                hole: false,
                nav: false,
                auto_shader: false,
                reserved: false,
            },
            UnpackedTerrainControl {
                base_id: 31,
                overlay_id: 31,
                blend: 255,
                uv_rot: 15,
                uv_scale: 7,
                slope_or_wet: 7,
                hole: true,
                nav: true,
                auto_shader: true,
                reserved: true,
            },
            UnpackedTerrainControl {
                base_id: 19,
                overlay_id: 7,
                blend: 173,
                uv_rot: 11,
                uv_scale: 5,
                slope_or_wet: 3,
                hole: true,
                nav: false,
                auto_shader: true,
                reserved: false,
            },
        ];

        for c in cases {
            let packed = PackedTerrainControl32::pack(c);
            assert_eq!(packed.unpack(), c);
            assert_eq!(packed.base_id(), c.base_id);
            assert_eq!(packed.overlay_id(), c.overlay_id);
            assert_eq!(packed.blend_u8(), c.blend);
            assert_eq!(packed.uv_rot(), c.uv_rot);
            assert_eq!(packed.uv_scale(), c.uv_scale);
            assert_eq!(packed.slope_or_wet(), c.slope_or_wet);
            assert_eq!(packed.is_hole(), c.hole);
            assert_eq!(packed.is_nav(), c.nav);
            assert_eq!(packed.is_auto_shader(), c.auto_shader);
            assert_eq!(packed.is_reserved(), c.reserved);
        }
        assert_eq!(std::mem::size_of::<PackedTerrainControl32>(), 4);
    }

    #[test]
    fn sparse_region_grid_allocates_only_active_regions_and_syncs_sdf_cave_holes() {
        let mut grid = SparseRegionGrid::new(32, 1.0).unwrap();
        assert_eq!(grid.page_table.len(), 1024);
        assert_eq!(grid.active_region_count(), 0);
        assert_eq!(grid.allocated_region_bytes(), 0);

        // Allocate two sparse regions far apart ([-15, -15] and [14, 14]) -> only 2 regions in RAM!
        {
            let r0 = grid.get_or_allocate_region([-15, -15]).unwrap();
            r0.heights.fill(25.0);
        }
        {
            let r1 = grid.get_or_allocate_region([14, 14]).unwrap();
            r1.heights.fill(10.0);
        }
        assert_eq!(grid.active_region_count(), 2);
        // 2 * 32 * 32 * (4 + 4) = 16,384 bytes instead of 1,024 * 8,192 = 8 MiB!
        assert_eq!(grid.allocated_region_bytes(), 16_384);

        assert!(grid.sample_height_with_holes(Vec2::new(5.0, 5.0)).is_none());
        let h_pos =
            grid.sample_height_with_holes(Vec2::new(14.0 * 32.0 + 10.0, 14.0 * 32.0 + 10.0));
        assert!((h_pos.unwrap() - 10.0).abs() < 1e-5);

        // Carve a cave portal using GpuSparseSdfTree at region [14, 14]
        let origin_x = 14.0 * 32.0;
        let origin_z = 14.0 * 32.0;
        let mut sdf = GpuSparseSdfTree::new([origin_x, 0.0, origin_z], [4, 2, 4], 1.0, 4.0);
        let portal_center = Vec3::new(origin_x + 16.0, 10.0, origin_z + 16.0);
        sdf.populate_from_analytical_sdf(|p| {
            // Positive inside sphere (empty cave air opening), negative outside solid rock
            4.5 - (p - portal_center).length()
        });
        let carved = grid.carve_cave_portal_from_sdf_tree(&sdf, 0.25);
        assert!(
            carved > 10,
            "expected cave portal holes carved, got {carved}"
        );

        // Physics query inside cave portal returns None while outside returns Some(10.0)
        assert!(
            grid.sample_height_with_holes(Vec2::new(portal_center.x, portal_center.z))
                .is_none()
        );
        assert!(
            grid.sample_height_with_holes(Vec2::new(origin_x + 2.0, origin_z + 2.0))
                .is_some()
        );
    }

    #[test]
    fn terrain_clipmap_mesh_snapping_and_t_junction_invariants() {
        let mesh = TerrainClipmapMesh::build(4, 16, 1.0, 2.0).unwrap();
        assert_eq!(mesh.lod_ranges.len(), 4);
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        assert!(
            mesh.indices
                .iter()
                .all(|&i| (i as usize) < mesh.vertices.len())
        );

        // Deterministic camera grid snapping: small jitter within snap cell keeps identical origin
        let o0 = mesh.snap_origin_for_camera(Vec2::new(10.1, -5.2), 1);
        let o1 = mesh.snap_origin_for_camera(Vec2::new(11.8, -4.1), 1);
        assert_eq!(o0, o1);
        let o2 = mesh.snap_origin_for_camera(Vec2::new(12.5, -4.1), 1);
        assert_ne!(o0, o2);

        // 1 px = 1 vert at LOD 0
        assert!((mesh.cell_size_for_lod(0) - 1.0).abs() < 1e-6);
        assert!((mesh.cell_size_for_lod(1) - 2.0).abs() < 1e-6);
        assert!((mesh.cell_size_for_lod(2) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn terrain_clipmap_pbr_wgsl_validates_naga_and_live_device() {
        let summary = validate_wgsl_naga("terrain_clipmap_pbr", TERRAIN_CLIPMAP_PBR_WGSL).unwrap();
        assert_eq!(
            summary.entry_points,
            vec!["vs_terrain_clipmap", "fs_terrain_clipmap"]
        );

        if let Some((device, _queue)) = try_create_default_wgpu_device() {
            let _module =
                validate_wgsl_on_device(&device, "terrain_clipmap_pbr", TERRAIN_CLIPMAP_PBR_WGSL)
                    .unwrap();
        }
    }
}
