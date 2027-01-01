//! Clean-Room Recast-Style Pure-Rust Voxel NavMesh Baker (`foreplay-core::nav_baker`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Implements a full deterministic voxel navigation baking pipeline outputting
//! [`crate::navigation::NavMesh3D`] directly:
//! 1. Arbitrary triangle mesh + heightfield ingestion ([`NavGeometryInput`]).
//! 2. Solid voxel heightfield rasterization & walkable span filtering ([`VoxelHeightfield`]).
//! 3. Data-oriented compact heightfield with direct `u32` neighbor links, Chamfer erosion,
//!    and smoothed distance field ([`CompactHeightfield`]).
//! 4. Deterministic watershed region flooding & small-island merging.
//! 5. Contour tracing with Eberly hole bridging & Douglas-Peucker portal simplification ([`ContourSet`]).
//! 6. Coplanar convex polygon merging ([`PolyMesh`]) and multi-tile chunk baking
//!    with T-junction seam stitching ([`TiledNavMeshBake`]).

use crate::navigation::NavMesh3D;
use bevy_math::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

/// Walkable area id matching Recast's `RC_WALKABLE_AREA`.
pub const WALKABLE_AREA: u8 = 63;
/// Unwalkable / solid obstacle area id matching Recast's `RC_NULL_AREA`.
pub const NULL_AREA: u8 = 0;
/// Sentinel indicating no neighbor connection in [`CompactSpan`].
pub const NOT_CONNECTED: u32 = u32::MAX;

/// Errors returned by voxel NavMesh baking.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum NavBakeError {
    #[error("invalid bake configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("geometry input has no valid triangles")]
    EmptyGeometry,
    #[error("voxel grid exceeds maximum dimensions ({width}x{depth})")]
    GridTooLarge { width: usize, depth: usize },
}

/// Configuration for Recast-style voxel NavMesh generation.
///
/// Mirrors `rcConfig` (`Recast.h`), adding explicit `filter_ledge_spans`,
/// `coplanar_merge_tolerance`, and deterministic `tile_size` chunk controls.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct NavBakeConfig {
    /// Horizontal voxel size in world meters (`cs`).
    pub cell_size: f32,
    /// Vertical voxel height in world meters (`ch`).
    pub cell_height: f32,
    /// Agent capsule radius in world meters.
    pub agent_radius: f32,
    /// Minimum ceiling clearance required for walkable spans in world meters.
    pub agent_height: f32,
    /// Maximum vertical step height an agent can climb in world meters.
    pub agent_max_climb: f32,
    /// Maximum walkable surface slope angle in degrees (`0.0..90.0`).
    pub agent_max_slope_deg: f32,
    /// Minimum span count required to retain an isolated region.
    pub region_min_area: usize,
    /// Regions smaller than this are merged into adjacent neighbors when possible.
    pub region_merge_area: usize,
    /// Maximum contour edge length in world meters (`0.0` disables splitting).
    pub edge_max_len: f32,
    /// Maximum contour simplification deviation in world meters.
    pub edge_max_error: f32,
    /// Maximum vertices per convex polygon (`3..=12`, typically `6`).
    pub verts_per_poly: usize,
    /// Whether to filter steep drop-off ledge spans around cliffs and outer edges.
    pub filter_ledge_spans: bool,
    /// Maximum vertical deviation allowed when merging triangles into one planar convex polygon.
    pub coplanar_merge_tolerance: f32,
    /// Tile width/depth in cells (`0` = single-chunk global bake; `> 0` = multi-tile chunks).
    pub tile_size: usize,
    /// Overlap border padding in cells around each tile (`>= 1` recommended for tiled bakes).
    pub border_size: usize,
}

impl Default for NavBakeConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.25,
            cell_height: 0.1,
            agent_radius: 0.4,
            agent_height: 1.8,
            agent_max_climb: 0.45,
            agent_max_slope_deg: 48.0,
            region_min_area: 4,
            region_merge_area: 16,
            edge_max_len: 12.0,
            edge_max_error: 0.4,
            verts_per_poly: 6,
            filter_ledge_spans: true,
            coplanar_merge_tolerance: 0.15,
            tile_size: 0,
            border_size: 3,
        }
    }
}

impl NavBakeConfig {
    /// Validates parameters before voxel allocation.
    pub fn validate(&self) -> Result<(), NavBakeError> {
        if !self.cell_size.is_finite() || self.cell_size <= 1e-4 {
            return Err(NavBakeError::InvalidConfig("cell_size must be > 1e-4"));
        }
        if !self.cell_height.is_finite() || self.cell_height <= 1e-4 {
            return Err(NavBakeError::InvalidConfig("cell_height must be > 1e-4"));
        }
        if !self.agent_height.is_finite() || self.agent_height <= 0.0 {
            return Err(NavBakeError::InvalidConfig("agent_height must be > 0"));
        }
        if !self.agent_max_slope_deg.is_finite() || !(0.0..90.0).contains(&self.agent_max_slope_deg)
        {
            return Err(NavBakeError::InvalidConfig(
                "agent_max_slope_deg must be in [0, 90)",
            ));
        }
        if self.verts_per_poly < 3 {
            return Err(NavBakeError::InvalidConfig("verts_per_poly must be >= 3"));
        }
        Ok(())
    }

    fn walkable_height_voxels(&self) -> u16 {
        (self.agent_height / self.cell_height).ceil().max(1.0) as u16
    }

    fn walkable_climb_voxels(&self) -> u16 {
        (self.agent_max_climb.max(0.0) / self.cell_height).floor() as u16
    }

    fn erode_radius_voxels(&self) -> usize {
        (self.agent_radius.max(0.0) / self.cell_size).floor() as usize
    }

    fn max_edge_len_voxels(&self) -> f32 {
        if self.edge_max_len <= 0.0 {
            f32::INFINITY
        } else {
            self.edge_max_len / self.cell_size
        }
    }

    fn max_error_voxels(&self) -> f32 {
        (self.edge_max_error / self.cell_size).max(0.1)
    }
}

/// Source geometry fed into the voxel NavMesh baker.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct NavGeometryInput {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
    /// Optional per-triangle area overrides (`None` = auto classify by slope).
    pub area_overrides: Vec<Option<u8>>,
}

impl NavGeometryInput {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an indexed triangle mesh chunk.
    pub fn add_mesh(&mut self, vertices: &[[f32; 3]], triangles: &[[usize; 3]]) {
        self.add_mesh_with_area(vertices, triangles, None);
    }

    /// Appends an indexed triangle mesh chunk with an explicit area tag override.
    pub fn add_mesh_with_area(
        &mut self,
        vertices: &[[f32; 3]],
        triangles: &[[usize; 3]],
        area_override: Option<u8>,
    ) {
        let base = self.vertices.len();
        self.vertices.extend_from_slice(vertices);
        for &[i0, i1, i2] in triangles {
            if i0 < vertices.len() && i1 < vertices.len() && i2 < vertices.len() {
                self.triangles.push([base + i0, base + i1, base + i2]);
                self.area_overrides.push(area_override);
            }
        }
    }

    /// Appends an axis-aligned solid box (`min..max`) with outward CCW faces.
    pub fn add_box(&mut self, min: [f32; 3], max: [f32; 3]) {
        let verts = [
            [min[0], min[1], min[2]], // 0
            [max[0], min[1], min[2]], // 1
            [max[0], max[1], min[2]], // 2
            [min[0], max[1], min[2]], // 3
            [min[0], min[1], max[2]], // 4
            [max[0], min[1], max[2]], // 5
            [max[0], max[1], max[2]], // 6
            [min[0], max[1], max[2]], // 7
        ];
        // +Y top (3, 7, 6, 2) has CCW upward normal +Y.
        let tris = [
            [3, 7, 6],
            [3, 6, 2], // +Y top
            [0, 1, 5],
            [0, 5, 4], // -Y bottom
            [4, 5, 6],
            [4, 6, 7], // +Z front
            [1, 0, 3],
            [1, 3, 2], // -Z back
            [5, 1, 2],
            [5, 2, 6], // +X right
            [0, 4, 7],
            [0, 7, 3], // -X left
        ];
        self.add_mesh(&verts, &tris);
    }

    /// Appends a 2D heightfield grid (`width` along X, `depth` along Z) as upward-facing triangles.
    pub fn add_heightfield(
        &mut self,
        origin: [f32; 3],
        width: usize,
        depth: usize,
        cell_size_x: f32,
        cell_size_z: f32,
        heights: &[f32],
    ) {
        if width < 2 || depth < 2 || heights.len() < width * depth {
            return;
        }
        let base = self.vertices.len();
        for z in 0..depth {
            for x in 0..width {
                let h = heights[z * width + x];
                self.vertices.push([
                    origin[0] + x as f32 * cell_size_x,
                    origin[1] + h,
                    origin[2] + z as f32 * cell_size_z,
                ]);
            }
        }
        for z in 0..(depth - 1) {
            for x in 0..(width - 1) {
                let v00 = base + z * width + x;
                let v10 = base + z * width + (x + 1);
                let v01 = base + (z + 1) * width + x;
                let v11 = base + (z + 1) * width + (x + 1);
                // Upward +Y normal in right-handed (X, Y, Z)
                self.triangles.push([v00, v01, v11]);
                self.area_overrides.push(None);
                self.triangles.push([v00, v11, v10]);
                self.area_overrides.push(None);
            }
        }
    }

    /// Computes world-space axis-aligned bounding box `(min, max)`.
    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for &[i0, i1, i2] in &self.triangles {
            for idx in [i0, i1, i2] {
                if let Some(&v) = self.vertices.get(idx)
                    && v.iter().all(|c| c.is_finite())
                {
                    any = true;
                    for k in 0..3 {
                        min[k] = min[k].min(v[k]);
                        max[k] = max[k].max(v[k]);
                    }
                }
            }
        }
        any.then_some((min, max))
    }
}

// ============================================================================
// Stage 1: Voxel Solid Heightfield
// ============================================================================

/// A solid vertical voxel interval `[smin, smax]` inside a heightfield column.
///
/// Mirrors `rcSpan` (`Recast.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct VoxelSpan {
    pub smin: u16,
    pub smax: u16,
    pub area: u8,
}

/// 2D grid of vertical solid voxel span columns.
///
/// Mirrors `rcHeightfield` (`Recast.h`).
#[derive(Clone, PartialEq, Debug)]
pub struct VoxelHeightfield {
    pub width: usize,
    pub depth: usize,
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub cell_size: f32,
    pub cell_height: f32,
    pub columns: Vec<Vec<VoxelSpan>>,
}

impl VoxelHeightfield {
    /// Creates an empty heightfield covering `bmin..bmax`.
    ///
    /// Mirrors `rcCreateHeightfield` (`Recast.cpp`).
    pub fn new(
        width: usize,
        depth: usize,
        bmin: [f32; 3],
        bmax: [f32; 3],
        cell_size: f32,
        cell_height: f32,
    ) -> Result<Self, NavBakeError> {
        if width == 0 || depth == 0 || width.saturating_mul(depth) > 2_000_000 {
            return Err(NavBakeError::GridTooLarge { width, depth });
        }
        Ok(Self {
            width,
            depth,
            bmin,
            bmax,
            cell_size,
            cell_height,
            columns: vec![Vec::new(); width * depth],
        })
    }

    /// Inserts and merges a solid span `[smin, smax]` into column `(x, z)`.
    ///
    /// Mirrors `rcAddSpan` (`RecastRasterization.cpp`).
    pub fn add_span(
        &mut self,
        x: usize,
        z: usize,
        mut smin: u16,
        mut smax: u16,
        mut area: u8,
        merge_thr: u16,
    ) {
        if x >= self.width || z >= self.depth {
            return;
        }
        if smax < smin {
            std::mem::swap(&mut smin, &mut smax);
        }
        let col = &mut self.columns[z * self.width + x];
        let mut idx = 0;
        while idx < col.len() && col[idx].smax < smin {
            idx += 1;
        }
        let mut end = idx;
        while end < col.len() && col[end].smin <= smax {
            let cur = col[end];
            if cur.smin < smin {
                smin = cur.smin;
            }
            if cur.smax > smax {
                smax = cur.smax;
                area = cur.area;
            } else if cur.smax == smax || smax - cur.smax <= merge_thr {
                area = area.max(cur.area);
            }
            end += 1;
        }
        let merged = VoxelSpan { smin, smax, area };
        if end == idx {
            col.insert(idx, merged);
        } else {
            col[idx] = merged;
            if end > idx + 1 {
                col.drain((idx + 1)..end);
            }
        }
    }

    /// Rasterizes a single triangle into overlapping voxel columns via Sutherland-Hodgman XZ clipping.
    ///
    /// Mirrors `rcRasterizeTriangle` (`RecastRasterization.cpp`).
    pub fn rasterize_triangle(&mut self, v0: Vec3, v1: Vec3, v2: Vec3, area: u8, merge_thr: u16) {
        let min_x = v0.x.min(v1.x).min(v2.x);
        let max_x = v0.x.max(v1.x).max(v2.x);
        let min_y = v0.y.min(v1.y).min(v2.y);
        let max_y = v0.y.max(v1.y).max(v2.y);
        let min_z = v0.z.min(v1.z).min(v2.z);
        let max_z = v0.z.max(v1.z).max(v2.z);

        if max_x < self.bmin[0]
            || min_x > self.bmax[0]
            || max_y < self.bmin[1]
            || min_y > self.bmax[1]
            || max_z < self.bmin[2]
            || min_z > self.bmax[2]
        {
            return;
        }

        let inv_cs = 1.0 / self.cell_size;
        let inv_ch = 1.0 / self.cell_height;
        let by = self.bmax[1] - self.bmin[1];
        let bmin_x = self.bmin[0];
        let bmin_y = self.bmin[1];
        let bmin_z = self.bmin[2];
        let bmax_x = self.bmax[0];
        let bmax_z = self.bmax[2];
        let cs = self.cell_size;

        let mut rem_z = PolyBuf::new();
        rem_z.pts[0] = v0;
        rem_z.pts[1] = v1;
        rem_z.pts[2] = v2;
        rem_z.len = 3;
        let mut row_poly = PolyBuf::new();
        let mut next_z = PolyBuf::new();

        let (mut min_x, mut max_x, mut min_y, mut max_y, mut min_z, mut max_z) =
            (min_x, max_x, min_y, max_y, min_z, max_z);
        if min_x < bmin_x || max_x > bmax_x || min_z < bmin_z || max_z > bmax_z {
            if min_z < bmin_z {
                split_poly_z(rem_z.as_slice(), bmin_z, &mut row_poly, &mut next_z);
                if next_z.len < 3 {
                    return;
                }
                std::mem::swap(&mut rem_z, &mut next_z);
            }
            if max_z > bmax_z {
                split_poly_z(rem_z.as_slice(), bmax_z, &mut next_z, &mut row_poly);
                if next_z.len < 3 {
                    return;
                }
                std::mem::swap(&mut rem_z, &mut next_z);
            }
            if min_x < bmin_x {
                split_poly_x(rem_z.as_slice(), bmin_x, &mut row_poly, &mut next_z);
                if next_z.len < 3 {
                    return;
                }
                std::mem::swap(&mut rem_z, &mut next_z);
            }
            if max_x > bmax_x {
                split_poly_x(rem_z.as_slice(), bmax_x, &mut next_z, &mut row_poly);
                if next_z.len < 3 {
                    return;
                }
                std::mem::swap(&mut rem_z, &mut next_z);
            }
            let clipped = rem_z.as_slice();
            min_x = clipped[0].x;
            max_x = min_x;
            min_y = clipped[0].y;
            max_y = min_y;
            min_z = clipped[0].z;
            max_z = min_z;
            for &p in &clipped[1..] {
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
                min_y = min_y.min(p.y);
                max_y = max_y.max(p.y);
                min_z = min_z.min(p.z);
                max_z = max_z.max(p.z);
            }
            if max_y < bmin_y || min_y > self.bmax[1] {
                return;
            }
        }

        let ix0 = (((min_x - bmin_x) * inv_cs).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let ix1 = (((max_x - bmin_x) * inv_cs).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let iz0 = (((min_z - bmin_z) * inv_cs).floor() as isize)
            .clamp(0, self.depth as isize - 1) as usize;
        let iz1 = (((max_z - bmin_z) * inv_cs).floor() as isize)
            .clamp(0, self.depth as isize - 1) as usize;

        if ix0 == ix1 && iz0 == iz1 {
            if area == NULL_AREA && ((max_x - min_x) < 1e-4 || (max_z - min_z) < 1e-4) {
                return;
            }
            let rel_min = (min_y - bmin_y).clamp(0.0, by);
            let rel_max = (max_y - bmin_y).clamp(0.0, by);
            let ismin = (rel_min * inv_ch).floor().max(0.0) as u16;
            let mut ismax = (rel_max * inv_ch).ceil().max(1.0) as u16;
            if ismax <= ismin {
                ismax = ismin.saturating_add(1);
            }
            self.add_span(ix0, iz0, ismin, ismax, area, merge_thr);
            return;
        }

        let mut rem_x = PolyBuf::new();
        let mut cell_poly = PolyBuf::new();
        let mut next_x = PolyBuf::new();

        // Incremental Recast `dividePoly` splitting: one plane per step (half the clips!).
        for z in iz0..=iz1 {
            let z_slice = if z == iz1 {
                rem_z.as_slice()
            } else {
                let split_z = bmin_z + (z + 1) as f32 * cs;
                split_poly_z(rem_z.as_slice(), split_z, &mut row_poly, &mut next_z);
                std::mem::swap(&mut rem_z, &mut next_z);
                if row_poly.len < 3 {
                    if rem_z.len < 3 {
                        break;
                    }
                    continue;
                }
                row_poly.as_slice()
            };

            let mut z_min_x = f32::INFINITY;
            let mut z_max_x = f32::NEG_INFINITY;
            for &p in z_slice {
                z_min_x = z_min_x.min(p.x);
                z_max_x = z_max_x.max(p.x);
            }
            let row_ix0 = (((z_min_x - bmin_x) * inv_cs).floor() as isize)
                .clamp(ix0 as isize, ix1 as isize) as usize;
            let row_ix1 = (((z_max_x - bmin_x) * inv_cs).floor() as isize)
                .clamp(ix0 as isize, ix1 as isize) as usize;

            rem_x.pts[..z_slice.len()].copy_from_slice(z_slice);
            rem_x.len = z_slice.len();
            for x in row_ix0..=row_ix1 {
                let xz_slice = if x == row_ix1 {
                    rem_x.as_slice()
                } else {
                    let split_x = bmin_x + (x + 1) as f32 * cs;
                    split_poly_x(rem_x.as_slice(), split_x, &mut cell_poly, &mut next_x);
                    std::mem::swap(&mut rem_x, &mut next_x);
                    if cell_poly.len < 3 {
                        if rem_x.len < 3 {
                            break;
                        }
                        continue;
                    }
                    cell_poly.as_slice()
                };

                let mut s_min_y = xz_slice[0].y;
                let mut s_max_y = s_min_y;
                if area == NULL_AREA {
                    let mut col_min_x = xz_slice[0].x;
                    let mut col_max_x = col_min_x;
                    let mut col_min_z = xz_slice[0].z;
                    let mut col_max_z = col_min_z;
                    for &p in &xz_slice[1..] {
                        col_min_x = col_min_x.min(p.x);
                        col_max_x = col_max_x.max(p.x);
                        col_min_z = col_min_z.min(p.z);
                        col_max_z = col_max_z.max(p.z);
                        s_min_y = s_min_y.min(p.y);
                        s_max_y = s_max_y.max(p.y);
                    }
                    if (col_max_x - col_min_x) < 1e-4 || (col_max_z - col_min_z) < 1e-4 {
                        if x != row_ix1 && rem_x.len < 3 {
                            break;
                        }
                        continue;
                    }
                } else {
                    for &p in &xz_slice[1..] {
                        s_min_y = s_min_y.min(p.y);
                        s_max_y = s_max_y.max(p.y);
                    }
                }

                let rel_min = (s_min_y - bmin_y).clamp(0.0, by);
                let rel_max = (s_max_y - bmin_y).clamp(0.0, by);
                let ismin = (rel_min * inv_ch).floor().max(0.0) as u16;
                let mut ismax = (rel_max * inv_ch).ceil().max(1.0) as u16;
                if ismax <= ismin {
                    ismax = ismin.saturating_add(1);
                }
                self.add_span(x, z, ismin, ismax, area, merge_thr);
                if x != row_ix1 && rem_x.len < 3 {
                    break;
                }
            }
            if z != iz1 && rem_z.len < 3 {
                break;
            }
        }
    }

    /// Promotes non-walkable spans directly above walkable spans within `walkable_climb`.
    ///
    /// Mirrors `rcFilterLowHangingWalkableObstacles` (`RecastFilter.cpp`).
    pub fn filter_low_hanging_walkable_obstacles(&mut self, walkable_climb: u16) {
        for col in &mut self.columns {
            let mut prev_walkable = false;
            let mut prev_area = NULL_AREA;
            let mut prev_smax = 0u16;
            for span in col.iter_mut() {
                let walkable = span.area != NULL_AREA;
                if !walkable
                    && prev_walkable
                    && span.smax.saturating_sub(prev_smax) <= walkable_climb
                {
                    span.area = prev_area;
                }
                prev_walkable = walkable;
                prev_area = span.area;
                prev_smax = span.smax;
            }
        }
    }

    /// Removes walkable spans adjacent to steep drop-offs or narrow ridges exceeding `walkable_climb`.
    ///
    /// Mirrors `rcFilterLedgeSpans` (`RecastFilter.cpp`).
    pub fn filter_ledge_spans(&mut self, walkable_height: u16, walkable_climb: u16) {
        let mut to_clear: Vec<(usize, usize)> = Vec::new();
        let climb_i = walkable_climb as i32;
        let height_i = walkable_height as i32;

        for z in 0..self.depth {
            for x in 0..self.width {
                let cidx = z * self.width + x;
                let col = &self.columns[cidx];
                for (si, span) in col.iter().enumerate() {
                    if span.area == NULL_AREA {
                        continue;
                    }
                    let bot = span.smax as i32;
                    let top = col
                        .get(si + 1)
                        .map_or(i32::MAX / 2, |next| next.smin as i32);

                    let mut min_drop = i32::MAX;
                    let mut ascent = i32::MIN;
                    let mut descent = i32::MAX;
                    let mut is_ledge = false;

                    for &(dx, dz) in &DIR_OFFSETS {
                        let nx = x as isize + dx;
                        let nz = z as isize + dz;
                        if nx < 0
                            || nz < 0
                            || nx >= self.width as isize
                            || nz >= self.depth as isize
                        {
                            is_ledge = true;
                            break;
                        }
                        let ncol = &self.columns[nz as usize * self.width + nx as usize];
                        let mut nb_bot = -climb_i - 10;
                        let nb_top = ncol.first().map_or(i32::MAX / 2, |s| s.smin as i32);
                        if top.min(nb_top) - bot.max(nb_bot) > height_i {
                            min_drop = min_drop.min(nb_bot - bot);
                        }
                        for nsi in 0..ncol.len() {
                            nb_bot = ncol[nsi].smax as i32;
                            let ntop = ncol
                                .get(nsi + 1)
                                .map_or(i32::MAX / 2, |next| next.smin as i32);
                            if top.min(ntop) - bot.max(nb_bot) >= height_i {
                                let diff = nb_bot - bot;
                                min_drop = min_drop.min(diff);
                                if diff.abs() <= climb_i {
                                    ascent = ascent.max(nb_bot);
                                    descent = descent.min(nb_bot);
                                }
                            }
                        }
                    }

                    if is_ledge
                        || min_drop < -climb_i
                        || (ascent >= descent && (ascent - descent) > climb_i)
                    {
                        to_clear.push((cidx, si));
                    }
                }
            }
        }

        for (cidx, si) in to_clear {
            self.columns[cidx][si].area = NULL_AREA;
        }
    }

    /// Removes walkable spans whose headroom below the next solid ceiling is less than `walkable_height`.
    ///
    /// Mirrors `rcFilterWalkableLowHeightSpans` (`RecastFilter.cpp`).
    pub fn filter_walkable_low_height_spans(&mut self, walkable_height: u16) {
        for col in &mut self.columns {
            for i in 0..col.len() {
                if col[i].area == NULL_AREA {
                    continue;
                }
                let bot = col[i].smax;
                let top = col.get(i + 1).map_or(u16::MAX, |n| n.smin);
                if top.saturating_sub(bot) < walkable_height {
                    col[i].area = NULL_AREA;
                }
            }
        }
    }
}

/// Fixed-capacity stack polygon buffer for zero-alloc voxel cell clipping.
/// Incrementally splitting a convex triangle against axis-aligned planes yields at most 7 <= 8 verts.
struct PolyBuf {
    pts: [Vec3; 8],
    len: usize,
}

impl PolyBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            pts: [Vec3::ZERO; 8],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Vec3] {
        &self.pts[..self.len]
    }
}

/// Splits convex `src` by plane `z = split_z` into `lo` (`z <= split_z`) and `hi` (`z >= split_z`).
#[inline]
fn split_poly_z(src: &[Vec3], split_z: f32, lo: &mut PolyBuf, hi: &mut PolyBuf) {
    lo.len = 0;
    hi.len = 0;
    let Some(&last) = src.last() else {
        return;
    };
    let mut prev = last;
    let mut prev_d = prev.z - split_z;
    for &curr in src {
        let curr_d = curr.z - split_z;
        if (prev_d < 0.0 && curr_d > 0.0) || (prev_d > 0.0 && curr_d < 0.0) {
            let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
            let p = prev.lerp(curr, t);
            if lo.len < 8 {
                lo.pts[lo.len] = p;
                lo.len += 1;
            }
            if hi.len < 8 {
                hi.pts[hi.len] = p;
                hi.len += 1;
            }
        }
        if curr_d <= 0.0 && lo.len < 8 {
            lo.pts[lo.len] = curr;
            lo.len += 1;
        }
        if curr_d >= 0.0 && hi.len < 8 {
            hi.pts[hi.len] = curr;
            hi.len += 1;
        }
        prev = curr;
        prev_d = curr_d;
    }
}

/// Splits convex `src` by plane `x = split_x` into `lo` (`x <= split_x`) and `hi` (`x >= split_x`).
#[inline]
fn split_poly_x(src: &[Vec3], split_x: f32, lo: &mut PolyBuf, hi: &mut PolyBuf) {
    lo.len = 0;
    hi.len = 0;
    let Some(&last) = src.last() else {
        return;
    };
    let mut prev = last;
    let mut prev_d = prev.x - split_x;
    for &curr in src {
        let curr_d = curr.x - split_x;
        if (prev_d < 0.0 && curr_d > 0.0) || (prev_d > 0.0 && curr_d < 0.0) {
            let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
            let p = prev.lerp(curr, t);
            if lo.len < 8 {
                lo.pts[lo.len] = p;
                lo.len += 1;
            }
            if hi.len < 8 {
                hi.pts[hi.len] = p;
                hi.len += 1;
            }
        }
        if curr_d <= 0.0 && lo.len < 8 {
            lo.pts[lo.len] = curr;
            lo.len += 1;
        }
        if curr_d >= 0.0 && hi.len < 8 {
            hi.pts[hi.len] = curr;
            hi.len += 1;
        }
        prev = curr;
        prev_d = curr_d;
    }
}

// ============================================================================
// Stage 2 & 3 & 4: Compact Heightfield, Erosion, Distance Field, Watershed Regions
// ============================================================================

/// Column header pointing into [`CompactHeightfield::spans`].
///
/// Mirrors `rcCompactCell` (`Recast.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct CompactCell {
    pub index: u32,
    pub count: u8,
}

/// Walkable open-air span above a solid surface with direct `u32` neighbor links.
///
/// Mirrors `rcCompactSpan` (`Recast.h`), upgrading 6-bit layer packing to direct `u32`
/// span indices so multi-story overlaps have zero layer count limits.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CompactSpan {
    pub y: u16,
    pub h: u16,
    pub reg: u16,
    pub area: u8,
    pub dist: u16,
    pub con: [u32; 4],
}

impl Default for CompactSpan {
    fn default() -> Self {
        Self {
            y: 0,
            h: 0,
            reg: 0,
            area: NULL_AREA,
            dist: 0,
            con: [NOT_CONNECTED; 4],
        }
    }
}

/// Compact walkable-space representation supporting erosion, distance field, and watershed regions.
///
/// Mirrors `rcCompactHeightfield` (`Recast.h`).
#[derive(Clone, PartialEq, Debug)]
pub struct CompactHeightfield {
    pub width: usize,
    pub depth: usize,
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub cell_size: f32,
    pub cell_height: f32,
    pub walkable_height: u16,
    pub walkable_climb: u16,
    pub border_size: usize,
    pub max_distance: u16,
    pub max_regions: u16,
    pub cells: Vec<CompactCell>,
    pub spans: Vec<CompactSpan>,
}

const DIR_OFFSETS: [(isize, isize); 4] = [(-1, 0), (0, 1), (1, 0), (0, -1)];

impl CompactHeightfield {
    /// Builds a connected walkable compact heightfield from a solid [`VoxelHeightfield`].
    ///
    /// Mirrors `rcBuildCompactHeightfield` (`Recast.cpp`).
    pub fn from_heightfield(
        hf: &VoxelHeightfield,
        walkable_height: u16,
        walkable_climb: u16,
        border_size: usize,
    ) -> Self {
        let mut cells = vec![CompactCell::default(); hf.width * hf.depth];
        let mut spans = Vec::new();

        for z in 0..hf.depth {
            for x in 0..hf.width {
                let cidx = z * hf.width + x;
                let col = &hf.columns[cidx];
                let start_idx = spans.len() as u32;
                let mut count = 0u8;
                for (si, span) in col.iter().enumerate() {
                    if span.area == NULL_AREA {
                        continue;
                    }
                    let bot = span.smax;
                    let top = col.get(si + 1).map_or(u16::MAX, |n| n.smin);
                    let h = top.saturating_sub(bot);
                    spans.push(CompactSpan {
                        y: bot,
                        h,
                        reg: 0,
                        area: span.area,
                        dist: 0,
                        con: [NOT_CONNECTED; 4],
                    });
                    count = count.saturating_add(1);
                }
                cells[cidx] = CompactCell {
                    index: start_idx,
                    count,
                };
            }
        }

        // Link 4-connected neighbor spans
        for z in 0..hf.depth {
            for x in 0..hf.width {
                let cell = cells[z * hf.width + x];
                for offset in 0..cell.count as usize {
                    let sidx = cell.index as usize + offset;
                    let s = spans[sidx];
                    let s_top = s.y.saturating_add(s.h);
                    for (dir, &(dx, dz)) in DIR_OFFSETS.iter().enumerate() {
                        let nx = x as isize + dx;
                        let nz = z as isize + dz;
                        if nx < 0 || nz < 0 || nx >= hf.width as isize || nz >= hf.depth as isize {
                            continue;
                        }
                        let ncell = cells[nz as usize * hf.width + nx as usize];
                        for noff in 0..ncell.count as usize {
                            let nidx = ncell.index as usize + noff;
                            let ns = spans[nidx];
                            let ns_top = ns.y.saturating_add(ns.h);
                            let bot = s.y.max(ns.y);
                            let top = s_top.min(ns_top);
                            if top.saturating_sub(bot) >= walkable_height
                                && s.y.abs_diff(ns.y) <= walkable_climb
                            {
                                spans[sidx].con[dir] = nidx as u32;
                                break;
                            }
                        }
                    }
                }
            }
        }

        Self {
            width: hf.width,
            depth: hf.depth,
            bmin: hf.bmin,
            bmax: hf.bmax,
            cell_size: hf.cell_size,
            cell_height: hf.cell_height,
            walkable_height,
            walkable_climb,
            border_size,
            max_distance: 0,
            max_regions: 0,
            cells,
            spans,
        }
    }

    /// Erodes walkable areas inward from unwalkable boundaries by `radius` cells using a 2-pass Chamfer distance.
    ///
    /// Mirrors `rcErodeWalkableArea` (`RecastArea.cpp`).
    pub fn erode_walkable_area(&mut self, radius: usize) {
        if radius == 0 || self.spans.is_empty() {
            return;
        }
        let dist = self.compute_chamfer_distances();
        let thr = (radius as u16).saturating_mul(2);
        for (i, span) in self.spans.iter_mut().enumerate() {
            if dist[i] < thr {
                span.area = NULL_AREA;
            }
        }
    }

    /// Computes smoothed distance-to-border field used by watershed region growing.
    ///
    /// Mirrors `rcBuildDistanceField` + `boxBlur` (`RecastRegion.cpp`).
    pub fn build_distance_field(&mut self) {
        if self.spans.is_empty() {
            return;
        }
        let src = self.compute_chamfer_distances();
        // 3x3 box blur smooth
        let mut blurred = vec![0u16; self.spans.len()];
        for z in 0..self.depth {
            for x in 0..self.width {
                let cell = self.cells[z * self.width + x];
                for off in 0..cell.count as usize {
                    let i = cell.index as usize + off;
                    if self.spans[i].area == NULL_AREA {
                        continue;
                    }
                    let d = src[i];
                    if d <= 2 {
                        blurred[i] = d;
                        continue;
                    }
                    let mut sum = d as u32;
                    for dir in 0..4 {
                        let nb = self.spans[i].con[dir];
                        if nb != NOT_CONNECTED {
                            let ni = nb as usize;
                            sum += src[ni] as u32;
                            let next_dir = (dir + 1) & 3;
                            let diag = self.spans[ni].con[next_dir];
                            if diag != NOT_CONNECTED {
                                sum += src[diag as usize] as u32;
                            } else {
                                sum += d as u32;
                            }
                        } else {
                            sum += (d as u32) * 2;
                        }
                    }
                    blurred[i] = ((sum + 5) / 9) as u16;
                }
            }
        }
        let mut max_d = 0u16;
        for (i, &d) in blurred.iter().enumerate() {
            self.spans[i].dist = d;
            max_d = max_d.max(d);
        }
        self.max_distance = max_d;
    }

    fn compute_chamfer_distances(&self) -> Vec<u16> {
        let mut dist = vec![u16::MAX / 2; self.spans.len()];
        for (i, span) in self.spans.iter().enumerate() {
            if span.area == NULL_AREA
                || span.con.contains(&NOT_CONNECTED)
                || span
                    .con
                    .iter()
                    .any(|&nb| self.spans[nb as usize].area == NULL_AREA)
            {
                dist[i] = 0;
            }
        }

        let relax_pair = |dist: &mut [u16], i: usize, d_card: usize, d_diag: usize| {
            let s = self.spans[i];
            if s.con[d_card] != NOT_CONNECTED {
                let ax = s.con[d_card] as usize;
                dist[i] = dist[i].min(dist[ax].saturating_add(2));
                if self.spans[ax].con[d_diag] != NOT_CONNECTED {
                    let diag = self.spans[ax].con[d_diag] as usize;
                    dist[i] = dist[i].min(dist[diag].saturating_add(3));
                }
            }
        };

        // Pass 1: forward
        for z in 0..self.depth {
            for x in 0..self.width {
                let cell = self.cells[z * self.width + x];
                for off in 0..cell.count as usize {
                    let i = cell.index as usize + off;
                    relax_pair(&mut dist, i, 0, 3);
                    relax_pair(&mut dist, i, 3, 2);
                }
            }
        }

        // Pass 2: backward
        for z in (0..self.depth).rev() {
            for x in (0..self.width).rev() {
                let cell = self.cells[z * self.width + x];
                for off in 0..cell.count as usize {
                    let i = cell.index as usize + off;
                    relax_pair(&mut dist, i, 2, 1);
                    relax_pair(&mut dist, i, 1, 0);
                }
            }
        }

        dist
    }

    /// Segments walkable spans into watershed regions and merges undersized islands.
    ///
    /// Uses an exact-distance radix-bucketed watershed sweep over a compact 2-byte
    /// per-span region state table (keeping neighbor lookups in L1/L2 cache), single-pass
    /// flat FIFO plateau propagation, and an `O(R log R)` min-heap union-find merge that
    /// maintains adjacency lists strictly for regions below `region_merge_area`.
    ///
    /// Mirrors `rcBuildRegions` (`RecastRegion.cpp`).
    pub fn build_regions(&mut self, region_min_area: usize, region_merge_area: usize) {
        const NON_CORE: u16 = u16::MAX;
        let n_spans = self.spans.len();
        if n_spans == 0 {
            self.max_regions = 0;
            return;
        }
        let border = self.border_size;
        let max_x = self.width.saturating_sub(border);
        let max_z = self.depth.saturating_sub(border);
        let num_buckets = self.max_distance as usize + 1;

        let mut reg_state = vec![NON_CORE; n_spans];
        let mut bucket_counts = vec![0u32; num_buckets];
        let mut total_core = 0usize;
        let mut first_area = NULL_AREA;
        let mut single_area = true;

        if border == 0 {
            for (i, s) in self.spans.iter().enumerate() {
                if s.area != NULL_AREA {
                    reg_state[i] = 0;
                    if first_area == NULL_AREA {
                        first_area = s.area;
                    } else if s.area != first_area {
                        single_area = false;
                    }
                    let b = (s.dist as usize).min(num_buckets - 1);
                    bucket_counts[b] += 1;
                    total_core += 1;
                }
            }
        } else {
            for z in border..max_z {
                let row = z * self.width;
                for x in border..max_x {
                    let cell = self.cells[row + x];
                    let base = cell.index as usize;
                    let end = base + cell.count as usize;
                    for (i, reg_slot) in reg_state.iter_mut().enumerate().take(end).skip(base) {
                        let s = &self.spans[i];
                        if s.area != NULL_AREA {
                            *reg_slot = 0;
                            if first_area == NULL_AREA {
                                first_area = s.area;
                            } else if s.area != first_area {
                                single_area = false;
                            }
                            let b = (s.dist as usize).min(num_buckets - 1);
                            bucket_counts[b] += 1;
                            total_core += 1;
                        }
                    }
                }
            }
        }

        if total_core == 0 {
            for s in &mut self.spans {
                s.reg = 0;
            }
            self.max_regions = 0;
            return;
        }

        let mut offsets = vec![0u32; num_buckets + 1];
        for b in 0..num_buckets {
            offsets[b + 1] = offsets[b] + bucket_counts[b];
        }
        let mut cursor = offsets[..num_buckets].to_vec();
        let mut bucket_spans = vec![0u32; total_core];
        for (i, &st) in reg_state.iter().enumerate() {
            if st == 0 {
                let b = (self.spans[i].dist as usize).min(num_buckets - 1);
                let pos = cursor[b] as usize;
                bucket_spans[pos] = i as u32;
                cursor[b] = (pos + 1) as u32;
            }
        }

        let spans = &self.spans;
        let mut region_id = 1u16;
        let mut max_assigned_reg = 0u16;
        let mut reg_counts: Vec<u32> = vec![0; 64];
        let mut queue: Vec<u32> = Vec::new();
        let mut updates: Vec<(u32, u16)> = Vec::new();

        for d in (0..num_buckets).rev() {
            let start = offsets[d] as usize;
            let end = offsets[d + 1] as usize;
            if start == end {
                continue;
            }
            let d_u16 = d as u16;
            let bucket = &bucket_spans[start..end];

            // Wave 0: assign spans in exact-distance bucket touching any higher-distance assigned span.
            updates.clear();
            for &i_u32 in bucket {
                let i = i_u32 as usize;
                if reg_state[i] != 0 {
                    continue;
                }
                let s = &spans[i];
                let area_type = s.area;
                let mut best_reg = 0u16;
                let mut best_dist = 0u16;
                for &nb in &s.con {
                    if nb == NOT_CONNECTED {
                        continue;
                    }
                    let ni = nb as usize;
                    let nr = reg_state[ni];
                    if nr != 0 && nr != NON_CORE {
                        let ns = &spans[ni];
                        if (single_area || ns.area == area_type)
                            && (best_reg == 0 || ns.dist > best_dist)
                        {
                            best_reg = nr;
                            best_dist = ns.dist;
                        }
                    }
                }
                if best_reg != 0 {
                    updates.push((i_u32, best_reg));
                }
            }

            // Single-pass flat FIFO propagation across equal-distance plateaus.
            if !updates.is_empty() {
                queue.clear();
                for &(i_u32, r) in &updates {
                    reg_state[i_u32 as usize] = r;
                    reg_counts[r as usize] += 1;
                    queue.push(i_u32);
                }
                let mut head = 0usize;
                while head < queue.len() {
                    let curr = queue[head] as usize;
                    head += 1;
                    let rid = reg_state[curr];
                    let s = &spans[curr];
                    let area_type = s.area;
                    for &nb in &s.con {
                        if nb == NOT_CONNECTED {
                            continue;
                        }
                        let ni = nb as usize;
                        if reg_state[ni] == 0
                            && spans[ni].dist >= d_u16
                            && (single_area || spans[ni].area == area_type)
                        {
                            reg_state[ni] = rid;
                            reg_counts[rid as usize] += 1;
                            queue.push(nb);
                        }
                    }
                }
            }

            // Flood any remaining local watershed peaks at distance `d`.
            for &i_u32 in bucket {
                let i = i_u32 as usize;
                if reg_state[i] == 0 {
                    let rid = region_id;
                    if region_id < NON_CORE - 1 {
                        region_id += 1;
                    }
                    max_assigned_reg = max_assigned_reg.max(rid);
                    if (rid as usize) >= reg_counts.len() {
                        reg_counts.resize((rid as usize + 1).next_power_of_two(), 0);
                    }
                    let area_type = spans[i].area;
                    reg_state[i] = rid;
                    let mut cnt = 1u32;
                    queue.clear();
                    queue.push(i_u32);
                    let mut head = 0usize;
                    while head < queue.len() {
                        let curr = queue[head] as usize;
                        head += 1;
                        for &nb in &spans[curr].con {
                            if nb == NOT_CONNECTED {
                                continue;
                            }
                            let ni = nb as usize;
                            if reg_state[ni] == 0
                                && spans[ni].dist >= d_u16
                                && (single_area || spans[ni].area == area_type)
                            {
                                reg_state[ni] = rid;
                                cnt += 1;
                                queue.push(nb);
                            }
                        }
                    }
                    reg_counts[rid as usize] += cnt;
                }
            }
        }

        self.merge_from_reg_state(
            &reg_state,
            &mut reg_counts,
            max_assigned_reg,
            region_min_area,
            region_merge_area,
            single_area,
        );
    }

    fn merge_from_reg_state(
        &mut self,
        reg_state: &[u16],
        counts: &mut Vec<u32>,
        max_assigned_reg: u16,
        min_area: usize,
        merge_area: usize,
        single_area: bool,
    ) {
        const NON_CORE: u16 = u16::MAX;
        let num_regs = max_assigned_reg as usize + 1;
        if num_regs <= 1 {
            for s in &mut self.spans {
                s.reg = 0;
            }
            self.max_regions = 0;
            return;
        }
        counts.resize(num_regs, 0);
        let merge_area_u32 = merge_area.min(u32::MAX as usize) as u32;
        let any_small = merge_area_u32 > 0
            && (1..num_regs).any(|r| counts[r] > 0 && counts[r] < merge_area_u32);

        let mut parent: Vec<u16> = (0..num_regs).map(|r| r as u16).collect();
        if any_small {
            let mut neighbors: Vec<RegionAdj> =
                (0..num_regs).map(|_| RegionAdj::default()).collect();
            let spans = &self.spans;
            // Only regions below `merge_area` can ever be merged out, so large regions never
            // need adjacency lists built or updated.
            for (i, &r) in reg_state.iter().enumerate() {
                if r == 0 || r == NON_CORE {
                    continue;
                }
                let ru = r as usize;
                if counts[ru] >= merge_area_u32 {
                    continue;
                }
                let s = &spans[i];
                for &nb in &s.con {
                    if nb == NOT_CONNECTED {
                        continue;
                    }
                    let ni = nb as usize;
                    let nr = reg_state[ni];
                    if nr != r
                        && nr != 0
                        && nr != NON_CORE
                        && (single_area || spans[ni].area == s.area)
                    {
                        neighbors[ru].add(nr, 1);
                    }
                }
            }
            run_region_merge_heap(counts, &mut parent, &mut neighbors, merge_area_u32);
        }

        let min_area_u32 = min_area.min(u32::MAX as usize) as u32;
        let mut remap = vec![0u16; num_regs];
        let mut next_id = 1u16;
        for (i, s) in self.spans.iter_mut().enumerate() {
            let r = reg_state[i];
            if r == 0 || r == NON_CORE {
                s.reg = 0;
            } else {
                let root = parent[r as usize] as usize;
                if counts[root] < min_area_u32 {
                    s.reg = 0;
                } else {
                    let mut mapped = remap[root];
                    if mapped == 0 {
                        mapped = next_id;
                        next_id = next_id.saturating_add(1);
                        remap[root] = mapped;
                    }
                    s.reg = mapped;
                }
            }
        }
        self.max_regions = next_id.saturating_sub(1);
    }

    #[cfg(test)]
    fn merge_small_regions(
        &mut self,
        min_area: usize,
        merge_area: usize,
        in_core: &[bool],
        max_assigned_reg: u16,
    ) {
        let num_regs = max_assigned_reg as usize + 1;
        if num_regs <= 1 {
            self.max_regions = 0;
            return;
        }
        let mut counts = vec![0u32; num_regs];
        let spans = &self.spans;
        for (i, s) in spans.iter().enumerate() {
            if in_core[i] && s.reg != 0 {
                counts[s.reg as usize] += 1;
            }
        }
        let merge_area_u32 = merge_area.min(u32::MAX as usize) as u32;
        let any_small = merge_area_u32 > 0
            && (1..num_regs).any(|r| counts[r] > 0 && counts[r] < merge_area_u32);
        let mut parent: Vec<u16> = (0..num_regs).map(|r| r as u16).collect();
        if any_small {
            let mut neighbors: Vec<RegionAdj> =
                (0..num_regs).map(|_| RegionAdj::default()).collect();
            for (i, s) in spans.iter().enumerate() {
                if !in_core[i] || s.reg == 0 {
                    continue;
                }
                let ru = s.reg as usize;
                if counts[ru] >= merge_area_u32 {
                    continue;
                }
                for &nb in &s.con {
                    if nb == NOT_CONNECTED {
                        continue;
                    }
                    let ns = spans[nb as usize];
                    if ns.reg != 0 && ns.reg != s.reg && ns.area == s.area {
                        neighbors[ru].add(ns.reg, 1);
                    }
                }
            }
            run_region_merge_heap(&mut counts, &mut parent, &mut neighbors, merge_area_u32);
        }

        let min_area_u32 = min_area.min(u32::MAX as usize) as u32;
        let mut remap = vec![0u16; num_regs];
        let mut next_id = 1u16;
        for s in &mut self.spans {
            if s.reg != 0 {
                let root = parent[s.reg as usize] as usize;
                if counts[root] < min_area_u32 {
                    s.reg = 0;
                } else {
                    let mut mapped = remap[root];
                    if mapped == 0 {
                        mapped = next_id;
                        next_id = next_id.saturating_add(1);
                        remap[root] = mapped;
                    }
                    s.reg = mapped;
                }
            }
        }
        self.max_regions = next_id.saturating_sub(1);
    }
}

/// Inline small-degree adjacency list avoiding per-region heap allocations for degree <= 4.
enum RegionAdj {
    Inline {
        regs: [u16; 4],
        weights: [u32; 4],
        len: u8,
    },
    Spill(Vec<(u16, u32)>),
}

impl Default for RegionAdj {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            regs: [0; 4],
            weights: [0; 4],
            len: 0,
        }
    }
}

impl RegionAdj {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Inline { len, .. } => *len == 0,
            Self::Spill(v) => v.is_empty(),
        }
    }

    #[inline]
    fn add(&mut self, nb: u16, delta: u32) {
        match self {
            Self::Inline { regs, weights, len } => {
                let n = *len as usize;
                for k in 0..n {
                    if regs[k] == nb {
                        weights[k] += delta;
                        return;
                    }
                }
                if n < 4 {
                    regs[n] = nb;
                    weights[n] = delta;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(8);
                    for k in 0..4 {
                        v.push((regs[k], weights[k]));
                    }
                    v.push((nb, delta));
                    *self = Self::Spill(v);
                }
            }
            Self::Spill(v) => {
                if let Some(e) = v.iter_mut().find(|(r, _)| *r == nb) {
                    e.1 += delta;
                } else {
                    v.push((nb, delta));
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, nb: u16) {
        match self {
            Self::Inline { regs, weights, len } => {
                let n = *len as usize;
                for k in 0..n {
                    if regs[k] == nb {
                        let last = n - 1;
                        regs[k] = regs[last];
                        weights[k] = weights[last];
                        *len = last as u8;
                        return;
                    }
                }
            }
            Self::Spill(v) => {
                if let Some(pos) = v.iter().position(|&(r, _)| r == nb) {
                    v.swap_remove(pos);
                }
            }
        }
    }

    #[inline]
    fn best_neighbor(&self, counts: &[u32]) -> Option<u16> {
        match self {
            Self::Inline { regs, weights, len } => {
                let n = *len as usize;
                if n == 0 {
                    return None;
                }
                let mut best_r = regs[0];
                let mut best_key = (weights[0], counts[best_r as usize], best_r);
                for k in 1..n {
                    let r = regs[k];
                    let key = (weights[k], counts[r as usize], r);
                    if key > best_key {
                        best_key = key;
                        best_r = r;
                    }
                }
                Some(best_r)
            }
            Self::Spill(v) => v
                .iter()
                .max_by_key(|&&(r, w)| (w, counts[r as usize], r))
                .map(|&(r, _)| r),
        }
    }

    #[inline]
    fn drain_into(&mut self, out: &mut Vec<(u16, u32)>) {
        out.clear();
        match self {
            Self::Inline { regs, weights, len } => {
                let n = *len as usize;
                for k in 0..n {
                    out.push((regs[k], weights[k]));
                }
                *len = 0;
            }
            Self::Spill(v) => {
                out.extend_from_slice(v);
                v.clear();
            }
        }
    }
}

/// Runs deterministic `O(R log R)` small-region union-find merges preserving exact
/// `(smallest_size, smallest_region_id)` selection and `(shared, neighbor_size, neighbor_id)`
/// tie-breaking, updating adjacency lists only for regions remaining below `merge_area`.
fn run_region_merge_heap(
    counts: &mut [u32],
    parent: &mut [u16],
    neighbors: &mut [RegionAdj],
    merge_area: u32,
) {
    let num_regs = counts.len();
    let mut alive: Vec<bool> = counts.iter().map(|&c| c > 0).collect();
    let mut heap: BinaryHeap<Reverse<(u32, u16)>> = BinaryHeap::new();
    for r in 1..num_regs {
        if alive[r] && counts[r] < merge_area && !neighbors[r].is_empty() {
            heap.push(Reverse((counts[r], r as u16)));
        }
    }

    let mut tmp_adj: Vec<(u16, u32)> = Vec::with_capacity(16);
    while let Some(Reverse((sz, from_reg))) = heap.pop() {
        let from_u = from_reg as usize;
        if !alive[from_u] || counts[from_u] != sz {
            continue;
        }
        let Some(to_reg) = neighbors[from_u].best_neighbor(counts) else {
            continue;
        };
        let to_u = to_reg as usize;
        counts[to_u] += counts[from_u];
        counts[from_u] = 0;
        alive[from_u] = false;
        parent[from_u] = to_reg;

        let to_still_small = counts[to_u] < merge_area;
        neighbors[from_u].drain_into(&mut tmp_adj);
        if to_still_small {
            neighbors[to_u].remove(from_reg);
        } else {
            neighbors[to_u] = RegionAdj::default();
        }
        for &(nb, w) in &tmp_adj {
            if nb == to_reg || nb == from_reg {
                continue;
            }
            let nb_u = nb as usize;
            if to_still_small {
                neighbors[to_u].add(nb, w);
            }
            if alive[nb_u] && counts[nb_u] < merge_area {
                let was_empty = neighbors[nb_u].is_empty();
                neighbors[nb_u].remove(from_reg);
                neighbors[nb_u].add(to_reg, w);
                if was_empty && !neighbors[nb_u].is_empty() {
                    heap.push(Reverse((counts[nb_u], nb)));
                }
            }
        }
        if to_still_small && !neighbors[to_u].is_empty() {
            heap.push(Reverse((counts[to_u], to_reg)));
        }
    }

    for r in 1..num_regs {
        if parent[r] != r as u16 {
            let mut root = parent[r] as usize;
            while parent[root] != root as u16 {
                root = parent[root] as usize;
            }
            parent[r] = root as u16;
        }
    }
}

// ============================================================================
// Stage 5: Contour Tracing, Hole Bridging & Simplification
// ============================================================================

/// Quantized contour vertex in compact heightfield voxel space.
///
/// Mirrors `rcContour` vertex tuple `(x, y, z, r)` (`Recast.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ContourVertex {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    /// Neighbor region id along the edge leaving this vertex (`0` = solid/border wall).
    pub reg: u16,
}

/// Simplified closed contour belonging to one watershed region.
///
/// Mirrors `rcContour` (`Recast.h`).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Contour {
    pub reg: u16,
    pub area: u8,
    pub vertices: Vec<ContourVertex>,
}

/// Collection of simplified contours extracted from a [`CompactHeightfield`].
///
/// Mirrors `rcContourSet` (`Recast.h`).
#[derive(Clone, PartialEq, Debug)]
pub struct ContourSet {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub cell_size: f32,
    pub cell_height: f32,
    pub width: usize,
    pub depth: usize,
    pub border_size: usize,
    pub contours: Vec<Contour>,
}

impl ContourSet {
    /// Extracts, bridges holes, and simplifies contours from a region-tagged [`CompactHeightfield`].
    ///
    /// Mirrors `rcBuildContours` (`RecastContour.cpp`).
    pub fn from_compact(chf: &CompactHeightfield, max_error: f32, max_edge_len: f32) -> Self {
        let mut flags = vec![0u8; chf.spans.len()];
        for (i, s) in chf.spans.iter().enumerate() {
            if s.reg == 0 {
                continue;
            }
            let mut mask = 0u8;
            for dir in 0..4 {
                if neighbor_region(chf, i, dir) != s.reg {
                    mask |= 1 << dir;
                }
            }
            flags[i] = mask;
        }

        // Group loops by region id so holes can be merged into their outer boundary.
        let mut region_loops: BTreeMap<u16, (u8, Vec<Vec<ContourVertex>>)> = BTreeMap::new();
        for z in 0..chf.depth {
            for x in 0..chf.width {
                let cell = chf.cells[z * chf.width + x];
                for off in 0..cell.count as usize {
                    let i = cell.index as usize + off;
                    if flags[i] == 0 {
                        continue;
                    }
                    let reg = chf.spans[i].reg;
                    let area = chf.spans[i].area;
                    for start_dir in 0..4 {
                        if (flags[i] & (1 << start_dir)) == 0 {
                            continue;
                        }
                        let raw = walk_contour(chf, x, z, i, start_dir, &mut flags);
                        if raw.len() >= 3 {
                            let simp = simplify_contour(&raw, max_error, max_edge_len);
                            if simp.len() >= 3 {
                                let entry = region_loops.entry(reg).or_insert((area, Vec::new()));
                                entry.1.push(simp);
                            }
                        }
                    }
                }
            }
        }

        let mut contours = Vec::new();
        for (reg, (area, loops)) in region_loops {
            let merged = merge_region_holes(loops);
            for poly in merged {
                if poly.len() >= 3 {
                    contours.push(Contour {
                        reg,
                        area,
                        vertices: poly,
                    });
                }
            }
        }

        Self {
            bmin: chf.bmin,
            bmax: chf.bmax,
            cell_size: chf.cell_size,
            cell_height: chf.cell_height,
            width: chf.width,
            depth: chf.depth,
            border_size: chf.border_size,
            contours,
        }
    }
}

fn corner_offset(dir: usize) -> (i32, i32) {
    match dir & 3 {
        0 => (0, 0), // -X edge ends at (x, z)
        1 => (0, 1), // +Z edge ends at (x, z+1)
        2 => (1, 1), // +X edge ends at (x+1, z+1)
        _ => (1, 0), // -Z edge ends at (x+1, z)
    }
}

#[inline]
fn neighbor_region(chf: &CompactHeightfield, idx: usize, dir: usize) -> u16 {
    let nb = chf.spans[idx].con[dir];
    if nb == NOT_CONNECTED {
        0
    } else {
        chf.spans[nb as usize].reg
    }
}

fn corner_height(chf: &CompactHeightfield, _x: usize, _z: usize, sidx: usize, dir: usize) -> i32 {
    let s = chf.spans[sidx];
    let mut max_y = s.y;
    let dirp = (dir + 3) & 3;
    for (d0, d1) in [(dir, dirp), (dirp, dir)] {
        let nb = s.con[d0];
        if nb != NOT_CONNECTED {
            let ns = chf.spans[nb as usize];
            max_y = max_y.max(ns.y);
            if ns.con[d1] != NOT_CONNECTED {
                max_y = max_y.max(chf.spans[ns.con[d1] as usize].y);
            }
        }
    }
    max_y as i32
}

fn walk_contour(
    chf: &CompactHeightfield,
    start_x: usize,
    start_z: usize,
    start_idx: usize,
    start_dir: usize,
    flags: &mut [u8],
) -> Vec<ContourVertex> {
    let mut verts = Vec::new();
    let mut x = start_x;
    let mut z = start_z;
    let mut idx = start_idx;
    let mut dir = start_dir;
    let reg = chf.spans[idx].reg;
    let max_steps = chf.spans.len() * 4 + 16;

    for _ in 0..max_steps {
        if (flags[idx] & (1 << dir)) != 0 {
            let (ox, oz) = corner_offset(dir);
            verts.push(ContourVertex {
                x: x as i32 + ox,
                y: corner_height(chf, x, z, idx, dir),
                z: z as i32 + oz,
                reg: neighbor_region(chf, idx, dir),
            });
            flags[idx] &= !(1 << dir);
            dir = (dir + 3) & 3;
        } else {
            let nb = chf.spans[idx].con[dir];
            if nb == NOT_CONNECTED {
                break;
            }
            let (dx, dz) = DIR_OFFSETS[dir];
            x = (x as isize + dx) as usize;
            z = (z as isize + dz) as usize;
            idx = nb as usize;
            if chf.spans[idx].reg != reg {
                break;
            }
            dir = (dir + 1) & 3;
        }

        if idx == start_idx && dir == start_dir {
            break;
        }
    }
    verts
}

fn simplify_contour(
    raw: &[ContourVertex],
    max_error: f32,
    max_edge_len: f32,
) -> Vec<ContourVertex> {
    let n = raw.len();
    if n < 3 {
        return raw.to_vec();
    }

    // `raw[i]` sits at the end of edge `i` (between raw[i-1] and raw[i]).
    // Mark mandatory vertices where edge neighbor region changes, or seed 4 extremes.
    let mut keep = vec![false; n];
    let mut mandatory_count = 0usize;
    for i in 0..n {
        let next_reg = raw[(i + 1) % n].reg;
        if raw[i].reg != next_reg {
            keep[i] = true;
            mandatory_count += 1;
        }
    }

    if mandatory_count < 2 {
        // Closed single-region boundary: seed 2..4 extreme corners
        let (mut min_i, mut max_i) = (0, 0);
        for (i, v) in raw.iter().enumerate() {
            if (v.x, v.z) < (raw[min_i].x, raw[min_i].z) {
                min_i = i;
            }
            if (v.x, v.z) > (raw[max_i].x, raw[max_i].z) {
                max_i = i;
            }
        }
        keep[min_i] = true;
        keep[max_i] = true;
    }

    // Iterative Douglas-Peucker refinement along circular segments
    let max_err_sq = max_error * max_error;
    let max_len_sq = if max_edge_len.is_finite() {
        max_edge_len * max_edge_len
    } else {
        f32::INFINITY
    };

    let mut kept = Vec::with_capacity(n);
    loop {
        kept.clear();
        for (i, &k) in keep.iter().enumerate() {
            if k {
                kept.push(i);
            }
        }
        if kept.len() < 2 {
            break;
        }
        let mut added = false;
        for w in 0..kept.len() {
            let a = kept[w];
            let b = kept[(w + 1) % kept.len()];
            let mut best_idx = None;
            let mut best_dist_sq = 0.0f32;

            let mut cur = (a + 1) % n;
            while cur != b {
                let d2 = point_seg_dist_sq_xz(raw[cur], raw[a], raw[b]);
                if d2 > best_dist_sq {
                    best_dist_sq = d2;
                    best_idx = Some(cur);
                }
                cur = (cur + 1) % n;
            }

            if let Some(split) = best_idx
                && best_dist_sq > max_err_sq
            {
                keep[split] = true;
                added = true;
            } else if max_len_sq.is_finite() {
                let dx = (raw[b].x - raw[a].x) as f32;
                let dz = (raw[b].z - raw[a].z) as f32;
                if dx * dx + dz * dz > max_len_sq && raw[b].reg == 0 {
                    // Split long outer boundary at midpoint along contour
                    let span = if b > a { b - a } else { n - a + b };
                    if span > 1 {
                        keep[(a + span / 2) % n] = true;
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    // Collect kept vertices and prune strictly collinear non-portal vertices
    let mut simplified: Vec<ContourVertex> = raw
        .iter()
        .enumerate()
        .filter_map(|(i, v)| keep[i].then_some(*v))
        .collect();

    // Ensure non-degenerate >= 3 vertices
    if simplified.len() < 3 {
        return raw.to_vec();
    }
    // Remove consecutive duplicate XZ vertices unless portal changes
    let mut deduped: Vec<ContourVertex> = Vec::with_capacity(simplified.len());
    for v in simplified.drain(..) {
        if let Some(last) = deduped.last()
            && last.x == v.x
            && last.z == v.z
        {
            continue;
        }
        deduped.push(v);
    }
    if deduped.len() >= 2
        && deduped.first().map(|v| (v.x, v.z)) == deduped.last().map(|v| (v.x, v.z))
    {
        deduped.pop();
    }
    deduped
}

fn point_seg_dist_sq_xz(p: ContourVertex, a: ContourVertex, b: ContourVertex) -> f32 {
    let abx = (b.x - a.x) as f32;
    let abz = (b.z - a.z) as f32;
    let apx = (p.x - a.x) as f32;
    let apz = (p.z - a.z) as f32;
    let len_sq = abx * abx + abz * abz;
    if len_sq <= 1e-6 {
        return apx * apx + apz * apz;
    }
    let t = ((apx * abx + apz * abz) / len_sq).clamp(0.0, 1.0);
    let qx = a.x as f32 + abx * t;
    let qz = a.z as f32 + abz * t;
    let dx = p.x as f32 - qx;
    let dz = p.z as f32 - qz;
    dx * dx + dz * dz
}

fn contour_signed_area_xz(poly: &[ContourVertex]) -> i64 {
    let mut sum = 0i64;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += (a.x as i64) * (b.z as i64) - (b.x as i64) * (a.z as i64);
    }
    sum
}

/// Bridges inner hole contours (`area < 0` in XZ? Wait: in our walker, outer loop goes `(1,0)->(2,0)->(2,1)->(1,1)->(0,1)->(0,0)`,
/// whose signed area `sum(x_a*z_b - x_b*z_a)` is `+12 > 0`, and holes walk opposite with `< 0`!).
fn merge_region_holes(loops: Vec<Vec<ContourVertex>>) -> Vec<Vec<ContourVertex>> {
    let mut outers = Vec::new();
    let mut holes = Vec::new();
    for mut lp in loops {
        let area = contour_signed_area_xz(&lp);
        if area > 0 {
            outers.push(lp);
        } else if area < 0 {
            holes.push(lp);
        } else {
            lp.clear();
        }
    }
    if outers.is_empty() {
        return Vec::new();
    }
    if holes.is_empty() {
        return outers;
    }

    // Sort holes from rightmost max_x to leftmost so bridges never intersect unmerged holes
    holes.sort_by_key(|h| {
        let mx = h.iter().map(|v| v.x).max().unwrap_or(i32::MIN);
        std::cmp::Reverse(mx)
    });

    for hole in holes {
        let Some((h_idx, _)) = hole.iter().enumerate().max_by_key(|&(_, v)| (v.x, v.z)) else {
            continue;
        };
        let hv = hole[h_idx];

        // Pick enclosing outer contour (falling back to first outer)
        let mut target_outer = 0usize;
        for (oi, outer) in outers.iter().enumerate() {
            if point_in_contour_xz(hv, outer) {
                target_outer = oi;
                break;
            }
        }

        let outer = &mut outers[target_outer];
        if let Some(o_idx) = find_visible_bridge_vertex(hv, outer) {
            let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
            merged.extend_from_slice(&outer[..=o_idx]);
            for k in 0..hole.len() {
                merged.push(hole[(h_idx + k) % hole.len()]);
            }
            merged.push(hv);
            merged.push(outer[o_idx]);
            merged.extend_from_slice(&outer[o_idx + 1..]);
            *outer = merged;
        }
    }

    outers
}

fn point_in_contour_xz(p: ContourVertex, poly: &[ContourVertex]) -> bool {
    let px = p.x as f64;
    let pz = p.z as f64;
    let mut inside = false;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let az = a.z as f64;
        let bz = b.z as f64;
        if (az > pz) != (bz > pz) {
            let ix = a.x as f64 + (pz - az) * (b.x as f64 - a.x as f64) / (bz - az);
            if px < ix {
                inside = !inside;
            }
        }
    }
    inside
}

fn find_visible_bridge_vertex(hv: ContourVertex, outer: &[ContourVertex]) -> Option<usize> {
    let hx = hv.x as f64;
    let hz = hv.z as f64;
    let mut best_x = f64::INFINITY;
    let mut best_edge_cand = None;

    for i in 0..outer.len() {
        let a = outer[i];
        let b = outer[(i + 1) % outer.len()];
        let az = a.z as f64;
        let bz = b.z as f64;
        // Ray +X from (hx, hz)
        if (az <= hz && bz >= hz) || (bz <= hz && az >= hz) {
            let dz = bz - az;
            let ix = if dz.abs() < 1e-9 {
                (a.x.max(b.x)) as f64
            } else {
                a.x as f64 + ((hz - az) / dz) * (b.x as f64 - a.x as f64)
            };
            if ix >= hx && ix < best_x {
                best_x = ix;
                best_edge_cand = Some(if a.x >= b.x { i } else { (i + 1) % outer.len() });
            }
        }
    }

    let mut p_idx = best_edge_cand?;
    let pv = outer[p_idx];
    let mut min_dist_sq = ((pv.x - hv.x) as f64).powi(2) + ((pv.z - hv.z) as f64).powi(2);

    // Check if any outer vertex lies inside triangle (hv, (best_x, hz), pv)
    for (vi, &v) in outer.iter().enumerate() {
        if vi == p_idx {
            continue;
        }
        if (v.x as f64) >= hx
            && point_in_tri_xz_f64(
                [v.x as f64, v.z as f64],
                [hx, hz],
                [best_x, hz],
                [pv.x as f64, pv.z as f64],
            )
        {
            let d2 = ((v.x - hv.x) as f64).powi(2) + ((v.z - hv.z) as f64).powi(2);
            if d2 < min_dist_sq {
                min_dist_sq = d2;
                p_idx = vi;
            }
        }
    }
    Some(p_idx)
}

#[inline]
fn cross2_f64(o: [f64; 2], u: [f64; 2], v: [f64; 2]) -> f64 {
    (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
}

fn point_in_tri_xz_f64(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross2_f64(a, b, p);
    let c2 = cross2_f64(b, c, p);
    let c3 = cross2_f64(c, a, p);
    let has_neg = c1 < -1e-9 || c2 < -1e-9 || c3 < -1e-9;
    let has_pos = c1 > 1e-9 || c2 > 1e-9 || c3 > 1e-9;
    !(has_neg && has_pos)
}

// ============================================================================
// Stage 6: Convex Polygon Mesh & Multi-Tile Stitcher -> NavMesh3D
// ============================================================================

/// Quantized convex polygon navigation mesh generated from contours.
///
/// Mirrors `rcPolyMesh` (`Recast.h`).
#[derive(Clone, PartialEq, Debug)]
pub struct PolyMesh {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub cell_size: f32,
    pub cell_height: f32,
    pub border_size: usize,
    pub max_verts_per_poly: usize,
    pub vertices: Vec<[f32; 3]>,
    pub polygons: Vec<Vec<usize>>,
    pub areas: Vec<u8>,
    pub regions: Vec<u16>,
}

impl PolyMesh {
    /// Triangulates contours and merges coplanar triangles into convex polygons up to `verts_per_poly`.
    ///
    /// Mirrors `rcBuildPolyMesh` (`RecastMesh.cpp`).
    pub fn from_contours(
        cset: &ContourSet,
        max_verts_per_poly: usize,
        coplanar_tolerance: f32,
    ) -> Self {
        let mut vertices: Vec<[f32; 3]> = Vec::new();
        let mut vert_lookup: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
        let mut polygons = Vec::new();
        let mut areas = Vec::new();
        let mut regions = Vec::new();

        for contour in &cset.contours {
            if contour.vertices.len() < 3 {
                continue;
            }
            let local_indices: Vec<usize> = contour
                .vertices
                .iter()
                .map(|&cv| intern_contour_vertex(cv, cset, &mut vertices, &mut vert_lookup))
                .collect();

            let mut tris = ear_clip_triangulate(&local_indices, &vertices);
            let merged = merge_triangles_to_convex(
                &mut tris,
                &vertices,
                max_verts_per_poly,
                coplanar_tolerance,
            );
            for poly in merged {
                if poly.len() >= 3 {
                    polygons.push(poly);
                    areas.push(contour.area);
                    regions.push(contour.reg);
                }
            }
        }

        Self {
            bmin: cset.bmin,
            bmax: cset.bmax,
            cell_size: cset.cell_size,
            cell_height: cset.cell_height,
            border_size: cset.border_size,
            max_verts_per_poly,
            vertices,
            polygons,
            areas,
            regions,
        }
    }

    /// Converts directly into a [`NavMesh3D`] ready for [`crate::navigation::NavMeshQuery`].
    pub fn to_nav_mesh(&self) -> NavMesh3D {
        let mut nav = NavMesh3D::new();
        for poly in &self.polygons {
            let pts: Vec<[f32; 3]> = poly.iter().map(|&idx| self.vertices[idx]).collect();
            nav.add_polygon(pts);
        }
        nav
    }
}

fn intern_contour_vertex(
    v: ContourVertex,
    cset: &ContourSet,
    vertices: &mut Vec<[f32; 3]>,
    vert_lookup: &mut BTreeMap<(i32, i32, i32), usize>,
) -> usize {
    let key = (v.x, v.y, v.z);
    if let Some(&id) = vert_lookup.get(&key) {
        id
    } else {
        let id = vertices.len();
        vertices.push([
            cset.bmin[0] + v.x as f32 * cset.cell_size,
            cset.bmin[1] + v.y as f32 * cset.cell_height,
            cset.bmin[2] + v.z as f32 * cset.cell_size,
        ]);
        vert_lookup.insert(key, id);
        id
    }
}

fn turn_xz_f64(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    cross2_f64(
        [a[0] as f64, a[2] as f64],
        [b[0] as f64, b[2] as f64],
        [c[0] as f64, c[2] as f64],
    )
}

fn ear_clip_triangulate(indices: &[usize], verts: &[[f32; 3]]) -> Vec<Vec<usize>> {
    let mut ring = indices.to_vec();
    if ring.len() < 3 {
        return Vec::new();
    }
    // Ensure positive XZ winding (`turn > 0` for convex corners)
    let mut area = 0.0f64;
    for i in 0..ring.len() {
        let a = verts[ring[i]];
        let b = verts[ring[(i + 1) % ring.len()]];
        area += (a[0] as f64) * (b[2] as f64) - (b[0] as f64) * (a[2] as f64);
    }
    if area < 0.0 {
        ring.reverse();
    }

    let mut tris = Vec::with_capacity(ring.len().saturating_sub(2));
    let mut guard = ring.len() * ring.len() + 8;
    let tri_at = |ring: &[usize], i: usize| -> [usize; 3] {
        let m = ring.len();
        [ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]]
    };
    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let [prev, curr, next] = tri_at(&ring, i);
            if prev == curr || curr == next || prev == next {
                ring.remove(i);
                clipped = true;
                break;
            }
            let (a, b, c) = (verts[prev], verts[curr], verts[next]);
            if turn_xz_f64(a, b, c) <= 1e-7 {
                continue;
            }
            let contains_other = ring.iter().enumerate().any(|(k, &other)| {
                k != (i + m - 1) % m
                    && k != i
                    && k != (i + 1) % m
                    && other != prev
                    && other != curr
                    && other != next
                    && point_in_tri_xz_f64(
                        [verts[other][0] as f64, verts[other][2] as f64],
                        [a[0] as f64, a[2] as f64],
                        [b[0] as f64, b[2] as f64],
                        [c[0] as f64, c[2] as f64],
                    )
            });
            if !contains_other {
                tris.push(vec![prev, curr, next]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback ear with largest positive area so collinear bridges never stall
            let best = (0..m)
                .map(|i| {
                    let [p, c, n] = tri_at(&ring, i);
                    (i, turn_xz_f64(verts[p], verts[c], verts[n]))
                })
                .filter(|&(_, det)| det > 0.0)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, _)) = best {
                tris.push(tri_at(&ring, i).to_vec());
                ring.remove(i);
            } else {
                break;
            }
        }
    }
    if ring.len() == 3 {
        let det = turn_xz_f64(verts[ring[0]], verts[ring[1]], verts[ring[2]]);
        if det.abs() > 1e-7 {
            tris.push(ring);
        }
    }
    tris
}

fn merge_triangles_to_convex(
    polys: &mut Vec<Vec<usize>>,
    verts: &[[f32; 3]],
    max_verts: usize,
    coplanar_tol: f32,
) -> Vec<Vec<usize>> {
    if max_verts <= 3 || polys.len() <= 1 {
        return std::mem::take(polys);
    }

    let n = polys.len();
    let mut active = vec![true; n];
    let mut edge_owner: HashMap<(usize, usize), usize> = HashMap::with_capacity(n * 3);
    for (pi, poly) in polys.iter().enumerate() {
        for e in 0..poly.len() {
            let edge = (poly[e], poly[(e + 1) % poly.len()]);
            edge_owner.entry(edge).or_insert(pi);
        }
    }

    loop {
        let mut best_pair: Option<(usize, usize, usize, usize, f32)> = None;
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let pa = &polys[i];
            for ea in 0..pa.len() {
                let a0 = pa[ea];
                let a1 = pa[(ea + 1) % pa.len()];
                let Some(&j) = edge_owner.get(&(a1, a0)) else {
                    continue;
                };
                if j <= i || !active[j] {
                    continue;
                }
                let pb = &polys[j];
                if pa.len() + pb.len() - 2 > max_verts {
                    continue;
                }
                let Some(eb) = (0..pb.len()).find(|&k| pb[k] == a1 && pb[(k + 1) % pb.len()] == a0)
                else {
                    continue;
                };
                let va = Vec3::from(verts[a0]);
                let vb = Vec3::from(verts[a1]);
                let edge_len_sq = va.distance_squared(vb);
                let better = best_pair
                    .as_ref()
                    .is_none_or(|&(_, _, _, _, best_len)| edge_len_sq > best_len);
                if better && can_merge_at_edges(pa, ea, pb, eb, verts, coplanar_tol) {
                    best_pair = Some((i, j, ea, eb, edge_len_sq));
                }
            }
        }

        let Some((i, j, ea, eb, _)) = best_pair else {
            break;
        };
        for e in 0..polys[i].len() {
            let edge = (polys[i][e], polys[i][(e + 1) % polys[i].len()]);
            if edge_owner.get(&edge) == Some(&i) {
                edge_owner.remove(&edge);
            }
        }
        for e in 0..polys[j].len() {
            let edge = (polys[j][e], polys[j][(e + 1) % polys[j].len()]);
            if edge_owner.get(&edge) == Some(&j) {
                edge_owner.remove(&edge);
            }
        }
        let merged = build_merged_poly(&polys[i], ea, &polys[j], eb);
        polys[i] = merged;
        active[j] = false;
        for e in 0..polys[i].len() {
            let edge = (polys[i][e], polys[i][(e + 1) % polys[i].len()]);
            edge_owner.entry(edge).or_insert(i);
        }
    }

    let mut out = Vec::with_capacity(n);
    for (pi, poly) in polys.drain(..).enumerate() {
        if active[pi] {
            out.push(poly);
        }
    }
    out
}

#[inline]
fn build_merged_poly(pa: &[usize], ea: usize, pb: &[usize], eb: usize) -> Vec<usize> {
    let mut merged = Vec::with_capacity(pa.len() + pb.len() - 2);
    for k in 0..pa.len() - 1 {
        merged.push(pa[(ea + 1 + k) % pa.len()]);
    }
    for k in 0..pb.len() - 1 {
        merged.push(pb[(eb + 1 + k) % pb.len()]);
    }
    merged
}

#[inline]
fn can_merge_at_edges(
    pa: &[usize],
    ea: usize,
    pb: &[usize],
    eb: usize,
    verts: &[[f32; 3]],
    coplanar_tol: f32,
) -> bool {
    let len_a = pa.len() - 1;
    let len_b = pb.len() - 1;
    let total = len_a + len_b;
    let mut buf = [0usize; 24];
    if total > buf.len() {
        let merged = build_merged_poly(pa, ea, pb, eb);
        return is_convex_xz(&merged, verts) && is_coplanar_y(&merged, verts, coplanar_tol);
    }
    for k in 0..len_a {
        buf[k] = pa[(ea + 1 + k) % pa.len()];
    }
    for k in 0..len_b {
        buf[len_a + k] = pb[(eb + 1 + k) % pb.len()];
    }
    let slice = &buf[..total];
    is_convex_xz(slice, verts) && is_coplanar_y(slice, verts, coplanar_tol)
}

fn is_convex_xz(poly: &[usize], verts: &[[f32; 3]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut sign = 0.0f64;
    for i in 0..n {
        let a = verts[poly[i]];
        let b = verts[poly[(i + 1) % n]];
        let c = verts[poly[(i + 2) % n]];
        let t = turn_xz_f64(a, b, c);
        if t.abs() <= 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = t;
        } else if sign * t < 0.0 {
            return false;
        }
    }
    sign != 0.0
}

fn is_coplanar_y(poly: &[usize], verts: &[[f32; 3]], tol: f32) -> bool {
    if poly.len() <= 3 {
        return true;
    }
    let p0 = Vec3::from(verts[poly[0]]);
    let p1 = Vec3::from(verts[poly[1]]);
    let p2 = Vec3::from(verts[poly[2]]);
    let mut normal = (p1 - p0).cross(p2 - p0);
    let len = normal.length();
    if len <= 1e-6 {
        return false;
    }
    normal /= len;
    poly[3..]
        .iter()
        .all(|&idx| (Vec3::from(verts[idx]) - p0).dot(normal).abs() <= tol)
}

// ============================================================================
// Public Baking APIs (Single + Deterministic Multi-Tile Chunks)
// ============================================================================

/// Complete intermediate and final result from a single voxel NavMesh bake.
#[derive(Clone, Debug)]
pub struct NavBakeResult {
    pub heightfield: VoxelHeightfield,
    pub compact: CompactHeightfield,
    pub contours: ContourSet,
    pub poly_mesh: PolyMesh,
    pub nav_mesh: NavMesh3D,
}

/// Deterministic single tile chunk produced by [`bake_tiled_navmesh`].
#[derive(Clone, PartialEq, Debug)]
pub struct NavMeshTile {
    pub tx: i32,
    pub tz: i32,
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub poly_mesh: PolyMesh,
}

/// Deterministic multi-tile baked NavMesh collection with seamless cross-tile seam stitching.
#[derive(Clone, PartialEq, Debug)]
pub struct TiledNavMeshBake {
    pub config: NavBakeConfig,
    pub world_bmin: [f32; 3],
    pub world_bmax: [f32; 3],
    pub tiles_x: usize,
    pub tiles_z: usize,
    pub tiles: BTreeMap<(i32, i32), NavMeshTile>,
}

impl TiledNavMeshBake {
    /// Stitches all tile chunks into a unified [`NavMesh3D`], resolving boundary T-junctions
    /// so [`crate::navigation::NavMeshQuery::find_path`] routes smoothly across tile boundaries.
    pub fn to_nav_mesh(&self) -> NavMesh3D {
        let mut raw_polys: Vec<Vec<[f32; 3]>> = Vec::new();
        for tile in self.tiles.values() {
            for poly in &tile.poly_mesh.polygons {
                if poly.len() >= 3 {
                    raw_polys.push(poly.iter().map(|&i| tile.poly_mesh.vertices[i]).collect());
                }
            }
        }
        if self.tiles.len() > 1 {
            stitch_tile_seam_t_junctions(&mut raw_polys, self.config.cell_height * 1.5);
        }
        let mut nav = NavMesh3D::new();
        for poly in raw_polys {
            nav.add_polygon(poly);
        }
        nav
    }
}

/// Inserts collinear seam vertices from adjacent tiles into shared boundary edges so `NavMesh3D`
/// forms valid manifold portals across tiles without T-junctions.
fn stitch_tile_seam_t_junctions(polys: &mut [Vec<[f32; 3]>], max_y_snap: f32) {
    let total_verts: usize = polys.iter().map(Vec::len).sum();
    if total_verts == 0 {
        return;
    }

    // Zero-hash O(V log V) sort-by-X deduplication with exact d^2 < 1e-6 parity.
    let mut raw_points: Vec<[f32; 3]> = Vec::with_capacity(total_verts);
    for poly in polys.iter() {
        raw_points.extend_from_slice(poly);
    }
    raw_points.sort_unstable_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then_with(|| a[2].total_cmp(&b[2]))
            .then_with(|| a[1].total_cmp(&b[1]))
    });

    let mut seam_points: Vec<[f32; 3]> = Vec::with_capacity(raw_points.len() / 2 + 1);
    for p in raw_points {
        let mut dup = false;
        for &q in seam_points.iter().rev() {
            if p[0] - q[0] >= 1e-3 {
                break;
            }
            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
            if d2 < 1e-6 {
                dup = true;
                break;
            }
        }
        if !dup {
            seam_points.push(p);
        }
    }

    // O(E log V) sorted-X window scan per edge with zero spatial-hash allocation.
    let mut updated = Vec::with_capacity(16);
    let mut splits: Vec<(f64, [f32; 3])> = Vec::new();
    for poly in polys.iter_mut() {
        updated.clear();
        let m = poly.len();
        for i in 0..m {
            let a = poly[i];
            let b = poly[(i + 1) % m];
            updated.push(a);

            let dx = (b[0] - a[0]) as f64;
            let dz = (b[2] - a[2]) as f64;
            let len_sq = dx * dx + dz * dz;
            if len_sq <= 1e-8 {
                continue;
            }
            let min_x = a[0].min(b[0]) - 1e-2;
            let max_x = a[0].max(b[0]) + 1e-2;
            let min_z = a[2].min(b[2]) - 1e-2;
            let max_z = a[2].max(b[2]) + 1e-2;
            let len = len_sq.sqrt();
            let lo = seam_points.partition_point(|p| p[0] < min_x);
            splits.clear();
            for &p in &seam_points[lo..] {
                if p[0] > max_x {
                    break;
                }
                if p[2] < min_z || p[2] > max_z {
                    continue;
                }
                let apx = (p[0] - a[0]) as f64;
                let apz = (p[2] - a[2]) as f64;
                let t = (apx * dx + apz * dz) / len_sq;
                if t <= 1e-4 || t >= 1.0 - 1e-4 {
                    continue;
                }
                let perp = ((apx * dz - apz * dx) / len).abs();
                if perp < 1e-3 {
                    let expected_y = a[1] + (b[1] - a[1]) * (t as f32);
                    if (p[1] - expected_y).abs() <= max_y_snap {
                        splits.push((t, p));
                    }
                }
            }
            splits.sort_unstable_by(|u, v| u.0.total_cmp(&v.0));
            for &(_, p) in &splits {
                updated.push(p);
            }
        }
        poly.clear();
        poly.extend_from_slice(&updated);
    }
}

/// Bakes a single-region or single-mesh [`NavMesh3D`] from arbitrary input geometry.
pub fn bake_navmesh(
    input: &NavGeometryInput,
    config: &NavBakeConfig,
) -> Result<NavBakeResult, NavBakeError> {
    config.validate()?;
    let (bmin, bmax) = input.bounds().ok_or(NavBakeError::EmptyGeometry)?;
    // Pad Y slightly so flat floors at bmin[1] and ceilings at bmax[1] rasterize cleanly.
    let padded_min = [bmin[0], bmin[1] - config.cell_height, bmin[2]];
    let padded_max = [
        bmax[0] + config.cell_size * 0.5,
        bmax[1] + config.cell_height * 2.0,
        bmax[2] + config.cell_size * 0.5,
    ];
    let width = ((padded_max[0] - padded_min[0]) / config.cell_size)
        .ceil()
        .max(1.0) as usize;
    let depth = ((padded_max[2] - padded_min[2]) / config.cell_size)
        .ceil()
        .max(1.0) as usize;
    bake_tile_internal(input, config, padded_min, padded_max, width, depth, 0)
}

/// Deterministically bakes a multi-tile chunk grid covering `input` (`tile_size` cells per tile).
///
/// Each tile `(tx, tz)` bakes independently using a `border_size` overlap apron so
/// erosion, distance fields, and contours match seamlessly across chunk borders.
pub fn bake_tiled_navmesh(
    input: &NavGeometryInput,
    config: &NavBakeConfig,
) -> Result<TiledNavMeshBake, NavBakeError> {
    config.validate()?;
    let (bmin, bmax) = input.bounds().ok_or(NavBakeError::EmptyGeometry)?;
    let tile_cells = config.tile_size.max(8);
    let border = config.border_size.max(1);
    let tile_world = tile_cells as f32 * config.cell_size;

    let world_bmin = [bmin[0], bmin[1] - config.cell_height, bmin[2]];
    let world_bmax = [bmax[0], bmax[1] + config.cell_height * 2.0, bmax[2]];

    let tiles_x = (((world_bmax[0] - world_bmin[0]) - 1e-4) / tile_world)
        .ceil()
        .max(1.0) as usize;
    let tiles_z = (((world_bmax[2] - world_bmin[2]) - 1e-4) / tile_world)
        .ceil()
        .max(1.0) as usize;

    let grid_dim = tile_cells + border * 2;
    let border_world = border as f32 * config.cell_size;
    let walkable_ny = config.agent_max_slope_deg.to_radians().cos();

    // Precompute valid triangles + areas once and bin them into overlapping tiles.
    let num_tiles = tiles_x * tiles_z;
    let mut tile_tris: Vec<Vec<(Vec3, Vec3, Vec3, u8)>> = vec![Vec::new(); num_tiles];
    let inv_tile_world = 1.0 / tile_world;
    for (ti, &[i0, i1, i2]) in input.triangles.iter().enumerate() {
        let v0 = Vec3::from(input.vertices[i0]);
        let v1 = Vec3::from(input.vertices[i1]);
        let v2 = Vec3::from(input.vertices[i2]);
        let cross = (v1 - v0).cross(v2 - v0);
        let len = cross.length();
        if len <= 1e-8 {
            continue;
        }
        let area = match input.area_overrides.get(ti).copied().flatten() {
            Some(a) => a,
            None => {
                if cross.y / len >= walkable_ny {
                    WALKABLE_AREA
                } else {
                    NULL_AREA
                }
            }
        };
        let min_y = v0.y.min(v1.y).min(v2.y);
        let max_y = v0.y.max(v1.y).max(v2.y);
        if max_y < world_bmin[1] || min_y > world_bmax[1] {
            continue;
        }
        let min_x = v0.x.min(v1.x).min(v2.x);
        let max_x = v0.x.max(v1.x).max(v2.x);
        let min_z = v0.z.min(v1.z).min(v2.z);
        let max_z = v0.z.max(v1.z).max(v2.z);
        let tx0 = (((min_x - border_world - world_bmin[0]) * inv_tile_world).floor() as isize)
            .clamp(0, tiles_x as isize - 1) as usize;
        let tx1 = (((max_x + border_world - world_bmin[0]) * inv_tile_world).floor() as isize)
            .clamp(0, tiles_x as isize - 1) as usize;
        let tz0 = (((min_z - border_world - world_bmin[2]) * inv_tile_world).floor() as isize)
            .clamp(0, tiles_z as isize - 1) as usize;
        let tz1 = (((max_z + border_world - world_bmin[2]) * inv_tile_world).floor() as isize)
            .clamp(0, tiles_z as isize - 1) as usize;
        for tz in tz0..=tz1 {
            let row = tz * tiles_x;
            for tx in tx0..=tx1 {
                tile_tris[row + tx].push((v0, v1, v2, area));
            }
        }
    }

    // Bake all tiles in parallel, then insert deterministically into BTreeMap<(tx, tz), _>.
    let baked_tiles = tile_tris
        .into_par_iter()
        .enumerate()
        .map(|(flat_idx, tris)| {
            let tx = (flat_idx % tiles_x) as i32;
            let tz = (flat_idx / tiles_x) as i32;
            let core_min_x = world_bmin[0] + tx as f32 * tile_world;
            let core_min_z = world_bmin[2] + tz as f32 * tile_world;
            let tile_min = [
                core_min_x - border_world,
                world_bmin[1],
                core_min_z - border_world,
            ];
            let tile_max = [
                core_min_x + tile_world + border_world,
                world_bmax[1],
                core_min_z + tile_world + border_world,
            ];
            let baked = bake_tile_from_tris(
                &tris, config, tile_min, tile_max, grid_dim, grid_dim, border,
            )?;
            Ok::<_, NavBakeError>((
                (tx, tz),
                NavMeshTile {
                    tx,
                    tz,
                    bmin: [core_min_x, world_bmin[1], core_min_z],
                    bmax: [
                        core_min_x + tile_world,
                        world_bmax[1],
                        core_min_z + tile_world,
                    ],
                    poly_mesh: baked.poly_mesh,
                },
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let tiles: BTreeMap<(i32, i32), NavMeshTile> = baked_tiles.into_iter().collect();

    Ok(TiledNavMeshBake {
        config: *config,
        world_bmin,
        world_bmax,
        tiles_x,
        tiles_z,
        tiles,
    })
}

fn bake_tile_internal(
    input: &NavGeometryInput,
    config: &NavBakeConfig,
    bmin: [f32; 3],
    bmax: [f32; 3],
    width: usize,
    depth: usize,
    border_size: usize,
) -> Result<NavBakeResult, NavBakeError> {
    let walkable_ny = config.agent_max_slope_deg.to_radians().cos();
    let mut tris = Vec::with_capacity(input.triangles.len());
    for (ti, &[i0, i1, i2]) in input.triangles.iter().enumerate() {
        let v0 = Vec3::from(input.vertices[i0]);
        let v1 = Vec3::from(input.vertices[i1]);
        let v2 = Vec3::from(input.vertices[i2]);
        let cross = (v1 - v0).cross(v2 - v0);
        let len = cross.length();
        if len <= 1e-8 {
            continue;
        }
        let area = match input.area_overrides.get(ti).copied().flatten() {
            Some(a) => a,
            None => {
                if cross.y / len >= walkable_ny {
                    WALKABLE_AREA
                } else {
                    NULL_AREA
                }
            }
        };
        tris.push((v0, v1, v2, area));
    }
    bake_tile_from_tris(&tris, config, bmin, bmax, width, depth, border_size)
}

fn bake_tile_from_tris(
    tris: &[(Vec3, Vec3, Vec3, u8)],
    config: &NavBakeConfig,
    bmin: [f32; 3],
    bmax: [f32; 3],
    width: usize,
    depth: usize,
    border_size: usize,
) -> Result<NavBakeResult, NavBakeError> {
    let mut hf = VoxelHeightfield::new(
        width,
        depth,
        bmin,
        bmax,
        config.cell_size,
        config.cell_height,
    )?;

    let walkable_climb = config.walkable_climb_voxels();
    let walkable_height = config.walkable_height_voxels();

    for &(v0, v1, v2, area) in tris {
        hf.rasterize_triangle(v0, v1, v2, area, walkable_climb);
    }

    hf.filter_low_hanging_walkable_obstacles(walkable_climb);
    if config.filter_ledge_spans {
        hf.filter_ledge_spans(walkable_height, walkable_climb);
    }
    hf.filter_walkable_low_height_spans(walkable_height);

    let mut compact =
        CompactHeightfield::from_heightfield(&hf, walkable_height, walkable_climb, border_size);
    compact.erode_walkable_area(config.erode_radius_voxels());
    compact.build_distance_field();
    compact.build_regions(config.region_min_area, config.region_merge_area);

    let contours = ContourSet::from_compact(
        &compact,
        config.max_error_voxels(),
        config.max_edge_len_voxels(),
    );
    let poly_mesh = PolyMesh::from_contours(
        &contours,
        config.verts_per_poly,
        config.coplanar_merge_tolerance,
    );
    let nav_mesh = poly_mesh.to_nav_mesh();

    Ok(NavBakeResult {
        heightfield: hf,
        compact,
        contours,
        poly_mesh,
        nav_mesh,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_flat_room_and_pillar_hole() {
        let mut geom = NavGeometryInput::new();
        // 10m x 10m walkable floor
        geom.add_box([0.0, -0.5, 0.0], [10.0, 0.0, 10.0]);
        // 2m x 2m solid pillar obstacle in the center
        geom.add_box([4.0, 0.0, 4.0], [6.0, 3.0, 6.0]);

        let cfg = NavBakeConfig {
            cell_size: 0.25,
            cell_height: 0.1,
            agent_radius: 0.3,
            ..Default::default()
        };
        let res = bake_navmesh(&geom, &cfg).expect("bake room with pillar");
        assert!(!res.nav_mesh.polygons.is_empty());

        // Path around the center pillar must exist from (1.5, 0, 1.5) to (8.5, 0, 8.5)
        let path = res
            .nav_mesh
            .find_path([1.5, 0.0, 1.5], [8.5, 0.0, 8.5])
            .expect("path around pillar");
        assert!(path.len() >= 2);
        // Path must not pass through center of pillar (5.0, 5.0)
        for p in &path {
            let inside_pillar = p[0] > 4.2 && p[0] < 5.8 && p[2] > 4.2 && p[2] < 5.8;
            assert!(!inside_pillar, "path must route around pillar, got {p:?}");
        }
    }

    #[test]
    fn bake_stairs_and_slopes_walkable_path() {
        let mut geom = NavGeometryInput::new();
        // Bottom landing: x in [0..3], z in [0..4], y = 0.0
        geom.add_box([0.0, -0.5, 0.0], [3.0, 0.0, 4.0]);
        // 4 stairs climbing +0.25m per step, each 0.75m deep
        for s in 1..=4 {
            let x0 = 3.0 + (s - 1) as f32 * 0.75;
            let x1 = x0 + 0.75;
            let top = s as f32 * 0.25;
            geom.add_box([x0, -0.5, 0.0], [x1, top, 4.0]);
        }
        // Sloped ramp continuing from x=6.0, y=1.0 up to x=10.0, y=2.0
        let v = [
            [6.0, 1.0, 0.0],
            [10.0, 2.0, 0.0],
            [10.0, 2.0, 4.0],
            [6.0, 1.0, 4.0],
        ];
        geom.add_mesh(&v, &[[0, 3, 2], [0, 2, 1]]);
        // Upper landing: x in [10..13], y = 2.0
        geom.add_box([10.0, 1.5, 0.0], [13.0, 2.0, 4.0]);

        let cfg = NavBakeConfig {
            cell_size: 0.25,
            cell_height: 0.1,
            agent_radius: 0.25,
            agent_max_climb: 0.35,
            agent_max_slope_deg: 45.0,
            ..Default::default()
        };
        let res = bake_navmesh(&geom, &cfg).expect("bake stairs and slope");
        let path = res
            .nav_mesh
            .find_path([1.0, 0.0, 2.0], [11.5, 2.0, 2.0])
            .expect("path up stairs and slope");
        assert!(path.first().unwrap()[1] < 0.2);
        assert!((path.last().unwrap()[1] - 2.0).abs() < 0.3);
        assert!(path.len() >= 2);
    }

    #[test]
    fn bake_heightfield_and_deterministic_tiled_chunks() {
        let mut geom = NavGeometryInput::new();
        // 16m x 16m gently rolling heightfield
        let w = 33usize;
        let d = 33usize;
        let mut heights = Vec::with_capacity(w * d);
        for z in 0..d {
            for x in 0..w {
                let h = 0.4 * ((x as f32 * 0.25).sin() + (z as f32 * 0.25).cos());
                heights.push(h);
            }
        }
        geom.add_heightfield([0.0, 0.0, 0.0], w, d, 0.5, 0.5, &heights);

        let cfg = NavBakeConfig {
            cell_size: 0.25,
            cell_height: 0.1,
            agent_radius: 0.25,
            tile_size: 32,
            border_size: 3,
            ..Default::default()
        };
        let tiled_a = bake_tiled_navmesh(&geom, &cfg).expect("tiled bake A");
        let tiled_b = bake_tiled_navmesh(&geom, &cfg).expect("tiled bake B");
        assert_eq!(
            tiled_a.tiles, tiled_b.tiles,
            "tiled bake must be deterministic"
        );
        assert_eq!(tiled_a.tiles.len(), 4, "16m / 8m tile -> 2x2 tiles");

        let nav = tiled_a.to_nav_mesh();
        let path = nav
            .find_path([2.0, 0.0, 2.0], [14.0, 0.0, 14.0])
            .expect("cross-tile path across 4 tiles");
        assert!(path.len() >= 2);
    }

    #[test]
    fn incremental_raster_regions_merge_and_sorted_stitch_are_deterministic_and_exact() {
        // Sloped triangle on exact cell-aligned bounds must produce zero fake rim slivers.
        let mut hf = VoxelHeightfield::new(5, 5, [0.0, -1.0, 0.0], [2.0, 2.0, 2.0], 0.4, 0.25)
            .expect("hf");
        hf.rasterize_triangle(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.6),
            Vec3::new(1.6, 0.2, 1.6),
            WALKABLE_AREA,
            2,
        );
        hf.rasterize_triangle(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.6, 0.2, 1.6),
            Vec3::new(1.6, 0.2, 0.0),
            WALKABLE_AREA,
            2,
        );
        for z in 0..4 {
            for x in 0..4 {
                assert!(
                    !hf.columns[z * 5 + x].is_empty(),
                    "interior cell ({x},{z}) must be populated"
                );
            }
        }
        // Cell index 4 starts at x=1.6 / z=1.6: zero-width border edges must not synthesize spans.
        for k in 0..5 {
            assert!(
                hf.columns[k * 5 + 4].is_empty(),
                "zero-width +X rim ({},4) must stay empty",
                k
            );
            assert!(
                hf.columns[4 * 5 + k].is_empty(),
                "zero-width +Z rim (4,{}) must stay empty",
                k
            );
        }

        // Multi-region undulating arena with pillars exercises bucketed frontier expansion,
        // incremental DSU region merging, directed-edge convex merge, and sorted-X stitch.
        let mut geom = NavGeometryInput::new();
        let n = 33usize;
        let mut heights = vec![0.0f32; n * n];
        for z in 0..n {
            for x in 0..n {
                let fx = x as f32 * 0.24;
                let fz = z as f32 * 0.24;
                heights[z * n + x] = (fx.sin() * fz.cos()) * 0.6;
            }
        }
        geom.add_heightfield([-16.0, 0.0, -16.0], n, n, 1.0, 1.0, &heights);
        for z in [-8.0f32, 0.0, 8.0] {
            for x in [-8.0f32, 0.0, 8.0] {
                geom.add_box([x - 0.7, -1.0, z - 0.7], [x + 0.7, 2.4, z + 0.7]);
            }
        }
        let cfg = NavBakeConfig {
            cell_size: 0.4,
            cell_height: 0.25,
            agent_radius: 0.35,
            region_min_area: 4,
            region_merge_area: 28,
            edge_max_error: 0.8,
            tile_size: 32,
            border_size: 2,
            ..Default::default()
        };
        let a = bake_navmesh(&geom, &cfg).expect("single A");
        let b = bake_navmesh(&geom, &cfg).expect("single B");
        assert_eq!(a.compact.max_regions, b.compact.max_regions);
        assert_eq!(a.poly_mesh.polygons, b.poly_mesh.polygons);
        assert_eq!(a.poly_mesh.vertices, b.poly_mesh.vertices);
        assert!(!a.poly_mesh.polygons.is_empty());

        let ta = bake_tiled_navmesh(&geom, &cfg).expect("tiled A");
        let tb = bake_tiled_navmesh(&geom, &cfg).expect("tiled B");
        assert_eq!(ta.tiles, tb.tiles);
        let nav = ta.to_nav_mesh();
        assert!(
            nav.find_path([-13.0, 0.0, -13.0], [13.0, 0.0, 13.0])
                .is_some()
        );
    }

    #[test]
    fn rasterize_clips_to_bounds_and_merge_handles_65535_regions() {
        // Exact repro: triangle AABB overlaps [0, 2] x [0, 2], but triangle lies outside XZ bounds.
        let mut hf = VoxelHeightfield::new(2, 2, [0.0, -1.0, 0.0], [2.0, 25.0, 2.0], 1.0, 1.0)
            .expect("heightfield");
        hf.rasterize_triangle(
            Vec3::new(-10.0, 0.0, 0.0),
            Vec3::new(-10.0, 0.0, 10.0),
            Vec3::new(10.0, 20.0, 10.0),
            WALKABLE_AREA,
            1,
        );
        assert!(
            hf.columns.iter().all(Vec::is_empty),
            "out-of-bounds triangle must not populate any column"
        );

        // 65,535 disconnected walkable spans (max_assigned_reg == 65535 -> num_regs == 65536).
        let n = 65_535usize;
        let spans: Vec<CompactSpan> = (1..=n)
            .map(|r| CompactSpan {
                y: 0,
                h: 4,
                reg: r as u16,
                area: WALKABLE_AREA,
                dist: 0,
                con: [NOT_CONNECTED; 4],
            })
            .collect();
        let mut chf = CompactHeightfield {
            width: n,
            depth: 1,
            walkable_height: 2,
            walkable_climb: 1,
            border_size: 0,
            bmin: [0.0, 0.0, 0.0],
            bmax: [n as f32, 4.0, 1.0],
            cell_size: 1.0,
            cell_height: 1.0,
            cells: (0..n).map(|i| CompactCell { index: i as u32, count: 1 }).collect(),
            spans,
            max_distance: 0,
            max_regions: 0,
        };
        let in_core = vec![true; n];
        chf.merge_small_regions(0, 0, &in_core, u16::MAX);
        // `next_id` saturates at `u16::MAX`, so `max_regions == next_id.saturating_sub(1) == u16::MAX - 1` without panicking.
        assert_eq!(chf.max_regions, u16::MAX - 1);
    }

    fn build_synthetic_room_chf(
        dim: usize,
        pocket_grid: usize,
        border_size: usize,
    ) -> CompactHeightfield {
        let mut cells = Vec::with_capacity(dim * dim);
        let mut spans = Vec::with_capacity(dim * dim);
        let wall_period = (dim / 4).max(8);
        for z in 0..dim {
            for x in 0..dim {
                let mut walkable = x > 0 && z > 0 && x + 1 < dim && z + 1 < dim;
                if (x % wall_period == 0) && (z % wall_period < wall_period - 4) {
                    walkable = false;
                }
                if (z % wall_period == 0) && (x % wall_period < wall_period - 4) {
                    walkable = false;
                }
                if pocket_grid > 0 {
                    let px = x % pocket_grid;
                    let pz = z % pocket_grid;
                    if px == 0 && pz != pocket_grid / 2 {
                        walkable = false;
                    }
                    if pz == 0 && px != pocket_grid / 2 {
                        walkable = false;
                    }
                } else if (x % 11 == 5 || x % 11 == 6) && (z % 13 == 6 || z % 13 == 7) {
                    walkable = false;
                }
                let start = spans.len() as u32;
                if walkable {
                    spans.push(CompactSpan {
                        y: 10,
                        h: 20,
                        reg: 0,
                        area: WALKABLE_AREA,
                        dist: 0,
                        con: [NOT_CONNECTED; 4],
                    });
                    cells.push(CompactCell {
                        index: start,
                        count: 1,
                    });
                } else {
                    cells.push(CompactCell {
                        index: start,
                        count: 0,
                    });
                }
            }
        }
        for z in 0..dim {
            for x in 0..dim {
                let cell = cells[z * dim + x];
                if cell.count == 0 {
                    continue;
                }
                let sidx = cell.index as usize;
                for (dir, &(dx, dz)) in DIR_OFFSETS.iter().enumerate() {
                    let nx = x as isize + dx;
                    let nz = z as isize + dz;
                    if nx >= 0 && nz >= 0 && nx < dim as isize && nz < dim as isize {
                        let ncell = cells[nz as usize * dim + nx as usize];
                        if ncell.count > 0 {
                            spans[sidx].con[dir] = ncell.index;
                        }
                    }
                }
            }
        }
        let mut chf = CompactHeightfield {
            width: dim,
            depth: dim,
            bmin: [0.0, 0.0, 0.0],
            bmax: [dim as f32 * 0.25, 4.0, dim as f32 * 0.25],
            cell_size: 0.25,
            cell_height: 0.1,
            walkable_height: 18,
            walkable_climb: 4,
            border_size,
            max_distance: 0,
            max_regions: 0,
            cells,
            spans,
        };
        chf.build_distance_field();
        chf
    }

    fn merge_small_regions_oracle(
        chf: &mut CompactHeightfield,
        min_area: usize,
        merge_area: usize,
        in_core: &[bool],
    ) {
        let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
        let mut neighbors: BTreeMap<u16, BTreeMap<u16, usize>> = BTreeMap::new();
        loop {
            counts.clear();
            neighbors.clear();
            for (i, s) in chf.spans.iter().enumerate() {
                if !in_core[i] || s.reg == 0 {
                    continue;
                }
                *counts.entry(s.reg).or_insert(0) += 1;
                for &nb in &s.con {
                    if nb == NOT_CONNECTED {
                        continue;
                    }
                    let ns = chf.spans[nb as usize];
                    if ns.reg != 0 && ns.reg != s.reg && ns.area == s.area {
                        *neighbors.entry(s.reg).or_default().entry(ns.reg).or_insert(0) += 1;
                    }
                }
            }
            let mut candidate: Option<(u16, u16)> = None;
            let mut smallest_sz = usize::MAX;
            for (&rid, &sz) in &counts {
                if sz < merge_area
                    && sz < smallest_sz
                    && let Some(adj) = neighbors.get(&rid)
                    && let Some((&target_rid, _)) = adj.iter().max_by_key(|&(&nb_rid, &shared)| {
                        (shared, counts.get(&nb_rid).copied().unwrap_or(0), nb_rid)
                    })
                {
                    smallest_sz = sz;
                    candidate = Some((rid, target_rid));
                }
            }
            if let Some((from_reg, to_reg)) = candidate {
                for s in &mut chf.spans {
                    if s.reg == from_reg {
                        s.reg = to_reg;
                    }
                }
            } else {
                for s in &mut chf.spans {
                    if s.reg != 0 && counts.get(&s.reg).copied().unwrap_or(0) < min_area {
                        s.reg = 0;
                    }
                }
                break;
            }
        }
        let mut remap: BTreeMap<u16, u16> = BTreeMap::new();
        let mut next_id = 1u16;
        for s in &mut chf.spans {
            if s.reg != 0 {
                let mapped = *remap.entry(s.reg).or_insert_with(|| {
                    let id = next_id;
                    next_id = next_id.saturating_add(1);
                    id
                });
                s.reg = mapped;
            }
        }
        chf.max_regions = next_id.saturating_sub(1);
    }

    #[test]
    fn build_regions_large_tile_determinism_parity_and_multi_area() {
        for (dim, pockets) in [(64usize, 0usize), (128, 6), (256, 0)] {
            let base = build_synthetic_room_chf(dim, pockets, 2);
            let mut a = base.clone();
            a.build_regions(4, 24);
            let mut b = base.clone();
            b.build_regions(4, 24);
            assert_eq!(a.max_regions, b.max_regions, "determinism dim={dim}");
            assert_eq!(a.spans, b.spans, "span determinism dim={dim}");
            assert!(a.max_regions > 0, "expected regions for dim={dim}");

            // Calling build_regions a second time must be idempotent.
            let mut c = a.clone();
            c.build_regions(4, 24);
            assert_eq!(a.max_regions, c.max_regions, "idempotency dim={dim}");
            assert_eq!(a.spans, c.spans, "idempotency spans dim={dim}");

            // Border spans must stay reg == 0 and all surviving reg ids <= max_regions.
            for z in 0..dim {
                for x in 0..dim {
                    let cell = a.cells[z * dim + x];
                    let in_border = x < 2 || z < 2 || x >= dim - 2 || z >= dim - 2;
                    for off in 0..cell.count as usize {
                        let r = a.spans[cell.index as usize + off].reg;
                        if in_border {
                            assert_eq!(r, 0, "border span must stay 0");
                        } else {
                            assert!(r <= a.max_regions);
                        }
                    }
                }
            }
        }

        // Exact tie-break parity of merge_small_regions against BTreeMap oracle.
        let mut chf_fast = build_synthetic_room_chf(48, 4, 1);
        for (idx, s) in chf_fast.spans.iter_mut().enumerate() {
            s.reg = (idx % 120 + 1) as u16;
        }
        let in_core = vec![true; chf_fast.spans.len()];
        let mut chf_oracle = chf_fast.clone();
        chf_fast.merge_small_regions(4, 24, &in_core, 120);
        merge_small_regions_oracle(&mut chf_oracle, 4, 24, &in_core);
        assert_eq!(chf_fast.max_regions, chf_oracle.max_regions);
        assert_eq!(chf_fast.spans, chf_oracle.spans);

        // Multi-area isolation: adjacent spans with different walkable areas never share a region.
        let mut multi = build_synthetic_room_chf(32, 0, 1);
        for z in 0..32 {
            for x in 0..32 {
                let cell = multi.cells[z * 32 + x];
                if cell.count > 0 && x >= 16 {
                    multi.spans[cell.index as usize].area = 7;
                }
            }
        }
        multi.build_regions(2, 16);
        let mut reg_areas: BTreeMap<u16, u8> = BTreeMap::new();
        for s in &multi.spans {
            if s.reg != 0 {
                if let Some(&prev) = reg_areas.get(&s.reg) {
                    assert_eq!(prev, s.area, "region {} crossed area boundary", s.reg);
                } else {
                    reg_areas.insert(s.reg, s.area);
                }
            }
        }
        assert!(reg_areas.values().any(|&a| a == WALKABLE_AREA));
        assert!(reg_areas.values().any(|&a| a == 7));
    }

    #[test]
    fn build_regions_degenerate_inputs() {
        // 1. Zero spans
        let mut empty = CompactHeightfield {
            width: 4,
            depth: 4,
            bmin: [0.0; 3],
            bmax: [1.0; 3],
            cell_size: 0.25,
            cell_height: 0.1,
            walkable_height: 4,
            walkable_climb: 1,
            border_size: 0,
            max_distance: 0,
            max_regions: 99,
            cells: vec![CompactCell::default(); 16],
            spans: Vec::new(),
        };
        empty.build_regions(1, 4);
        assert_eq!(empty.max_regions, 0);

        // 2. Single walkable span
        let mut single = CompactHeightfield {
            width: 1,
            depth: 1,
            bmin: [0.0; 3],
            bmax: [0.25, 1.0, 0.25],
            cell_size: 0.25,
            cell_height: 0.1,
            walkable_height: 4,
            walkable_climb: 1,
            border_size: 0,
            max_distance: 0,
            max_regions: 0,
            cells: vec![CompactCell { index: 0, count: 1 }],
            spans: vec![CompactSpan {
                y: 0,
                h: 10,
                reg: 0,
                area: WALKABLE_AREA,
                dist: 0,
                con: [NOT_CONNECTED; 4],
            }],
        };
        single.build_regions(1, 4);
        assert_eq!(single.max_regions, 1);
        assert_eq!(single.spans[0].reg, 1);
        single.build_regions(2, 4);
        assert_eq!(single.max_regions, 0);
        assert_eq!(single.spans[0].reg, 0);

        // 3. All unwalkable spans
        let mut unwalkable = build_synthetic_room_chf(16, 0, 0);
        for s in &mut unwalkable.spans {
            s.area = NULL_AREA;
            s.reg = 42;
        }
        unwalkable.build_regions(1, 8);
        assert_eq!(unwalkable.max_regions, 0);
        assert!(unwalkable.spans.iter().all(|s| s.reg == 0));

        // 4. Checkerboard (isolated 1-span walkable islands)
        let dim = 64usize;
        let mut cells = Vec::with_capacity(dim * dim);
        let mut spans = Vec::new();
        for z in 0..dim {
            for x in 0..dim {
                let start = spans.len() as u32;
                if (x + z) % 2 == 0 {
                    spans.push(CompactSpan {
                        y: 0,
                        h: 10,
                        reg: 0,
                        area: WALKABLE_AREA,
                        dist: 0,
                        con: [NOT_CONNECTED; 4],
                    });
                    cells.push(CompactCell {
                        index: start,
                        count: 1,
                    });
                } else {
                    cells.push(CompactCell {
                        index: start,
                        count: 0,
                    });
                }
            }
        }
        let mut checker = CompactHeightfield {
            width: dim,
            depth: dim,
            bmin: [0.0; 3],
            bmax: [16.0, 2.0, 16.0],
            cell_size: 0.25,
            cell_height: 0.1,
            walkable_height: 4,
            walkable_climb: 1,
            border_size: 0,
            max_distance: 0,
            max_regions: 0,
            cells,
            spans,
        };
        checker.build_regions(1, 8);
        assert_eq!(checker.max_regions, (dim * dim / 2) as u16);
        checker.build_regions(2, 8);
        assert_eq!(checker.max_regions, 0);

        // 5. Border >= half grid dimension
        let mut all_border = build_synthetic_room_chf(8, 0, 5);
        all_border.build_regions(1, 4);
        assert_eq!(all_border.max_regions, 0);
        assert!(all_border.spans.iter().all(|s| s.reg == 0));
    }

    #[test]
    fn build_regions_enqueues_small_region_gaining_first_neighbor() {
        // 3x1 multi-layer heightfield producing non-reciprocal span connections:
        // col 0: floor [3]
        // col 1: floors [3, 6, 9]
        // col 2: floor [6]
        // One-voxel-thick solids, walkable_height = 2, walkable_climb = 6.
        let mut hf = VoxelHeightfield::new(3, 1, [0.0; 3], [3.0, 16.0, 1.0], 1.0, 1.0).unwrap();
        hf.add_span(0, 0, 2, 3, WALKABLE_AREA, 0);
        hf.add_span(1, 0, 2, 3, WALKABLE_AREA, 0);
        hf.add_span(1, 0, 5, 6, WALKABLE_AREA, 0);
        hf.add_span(1, 0, 8, 9, WALKABLE_AREA, 0);
        hf.add_span(2, 0, 5, 6, WALKABLE_AREA, 0);

        let mut chf = CompactHeightfield::from_heightfield(&hf, 2, 6, 0);
        assert_eq!(chf.spans.len(), 5);
        chf.build_regions(3, 3);
        assert!(
            chf.spans.iter().all(|s| s.reg != 0),
            "expected all 5 spans retained after merging, got regs: {:?}",
            chf.spans.iter().map(|s| s.reg).collect::<Vec<_>>()
        );
        assert_eq!(chf.max_regions, 1);
    }

    #[test]
    #[ignore]
    fn bench_nav_baker_build_regions_w11b() {
        use std::hint::black_box;
        use std::time::Instant;

        let cases = [
            ("64x64_rooms", 64usize, 0usize, 24usize, 50usize),
            ("128x128_rooms", 128, 0, 24, 25),
            ("256x256_rooms", 256, 0, 24, 12),
            ("128x128_pockets_6", 128, 6, 24, 20),
            ("256x256_pockets_6", 256, 6, 24, 8),
            ("256x256_pockets_4", 256, 4, 24, 8),
        ];

        println!("\n=== Wave 11B Final: nav_baker::CompactHeightfield::build_regions ===");
        for (name, dim, pockets, merge_area, iters) in cases {
            let base = build_synthetic_room_chf(dim, pockets, 2);
            let mut w = base.clone();
            w.build_regions(4, merge_area);
            black_box(w.max_regions);
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let mut c = base.clone();
                let t0 = Instant::now();
                black_box(&mut c).build_regions(4, merge_area);
                times.push(t0.elapsed().as_secs_f64() * 1e6);
                black_box(c.max_regions);
            }
            times.sort_by(f64::total_cmp);
            let min = times[0];
            let p50 = times[times.len() / 2];
            let p99 = times[(times.len() * 99) / 100];
            println!(
                "{name:<18} spans={:<6} max_d={:<3} regs={:<4} | min={:8.1}us  p50={:8.1}us  p99={:8.1}us",
                base.spans.len(),
                base.max_distance,
                w.max_regions,
                min,
                p50,
                p99,
            );
        }
    }
}
