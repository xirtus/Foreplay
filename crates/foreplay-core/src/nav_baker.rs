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
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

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
        while idx < col.len() {
            let cur = col[idx];
            if cur.smin > smax {
                break;
            }
            if cur.smax < smin {
                idx += 1;
                continue;
            }
            // Overlapping or touching spans: merge
            if cur.smin < smin {
                smin = cur.smin;
            }
            if cur.smax > smax {
                smax = cur.smax;
                area = cur.area;
            } else if cur.smax == smax || smax - cur.smax <= merge_thr {
                area = area.max(cur.area);
            }
            col.remove(idx);
        }
        col.insert(idx, VoxelSpan { smin, smax, area });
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

        let ix0 = (((min_x - self.bmin[0]) * inv_cs).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let ix1 = (((max_x - self.bmin[0]) * inv_cs).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let iz0 = (((min_z - self.bmin[2]) * inv_cs).floor() as isize)
            .clamp(0, self.depth as isize - 1) as usize;
        let iz1 = (((max_z - self.bmin[2]) * inv_cs).floor() as isize)
            .clamp(0, self.depth as isize - 1) as usize;

        let tri = PolyBuf::from_slice(&[v0, v1, v2]);
        for z in iz0..=iz1 {
            let cz0 = self.bmin[2] + z as f32 * self.cell_size;
            let z_clipped = tri.clip_range(|p| p.z, cz0, cz0 + self.cell_size);
            if z_clipped.len < 3 {
                continue;
            }
            for x in ix0..=ix1 {
                let cx0 = self.bmin[0] + x as f32 * self.cell_size;
                let xz_clipped = z_clipped.clip_range(|p| p.x, cx0, cx0 + self.cell_size);
                if xz_clipped.len < 3 {
                    continue;
                }
                let mut col_min_x = f32::INFINITY;
                let mut col_max_x = f32::NEG_INFINITY;
                let mut col_min_z = f32::INFINITY;
                let mut col_max_z = f32::NEG_INFINITY;
                let mut s_min_y = f32::INFINITY;
                let mut s_max_y = f32::NEG_INFINITY;
                for &p in xz_clipped.as_slice() {
                    col_min_x = col_min_x.min(p.x);
                    col_max_x = col_max_x.max(p.x);
                    col_min_z = col_min_z.min(p.z);
                    col_max_z = col_max_z.max(p.z);
                    s_min_y = s_min_y.min(p.y);
                    s_max_y = s_max_y.max(p.y);
                }
                if area == NULL_AREA
                    && ((col_max_x - col_min_x) < 1e-4 || (col_max_z - col_min_z) < 1e-4)
                {
                    continue;
                }

                let rel_min = (s_min_y - self.bmin[1]).clamp(0.0, by);
                let rel_max = (s_max_y - self.bmin[1]).clamp(0.0, by);
                let ismin = (rel_min * inv_ch).floor().max(0.0) as u16;
                let mut ismax = (rel_max * inv_ch).ceil().max(1.0) as u16;
                if ismax <= ismin {
                    ismax = ismin.saturating_add(1);
                }
                self.add_span(x, z, ismin, ismax, area, merge_thr);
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

/// Fixed-capacity stack polygon buffer for zero-alloc voxel cell clipping (`<= 16` vertices).
#[derive(Clone, Copy)]
struct PolyBuf {
    pts: [Vec3; 16],
    len: usize,
}

impl PolyBuf {
    #[inline]
    fn from_slice(src: &[Vec3]) -> Self {
        let mut pts = [Vec3::ZERO; 16];
        let len = src.len().min(16);
        pts[..len].copy_from_slice(&src[..len]);
        Self { pts, len }
    }

    #[inline]
    fn as_slice(&self) -> &[Vec3] {
        &self.pts[..self.len]
    }

    fn clip_half_plane(&self, dist: impl Fn(Vec3) -> f32) -> Self {
        let mut out = Self {
            pts: [Vec3::ZERO; 16],
            len: 0,
        };
        if self.len == 0 {
            return out;
        }
        let mut prev = self.pts[self.len - 1];
        let mut prev_d = dist(prev);
        for &curr in self.as_slice() {
            let curr_d = dist(curr);
            if curr_d >= 0.0 {
                if prev_d < 0.0 && out.len < 16 {
                    let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
                    out.pts[out.len] = prev.lerp(curr, t);
                    out.len += 1;
                }
                if out.len < 16 {
                    out.pts[out.len] = curr;
                    out.len += 1;
                }
            } else if prev_d >= 0.0 && out.len < 16 {
                let t = (prev_d / (prev_d - curr_d)).clamp(0.0, 1.0);
                out.pts[out.len] = prev.lerp(curr, t);
                out.len += 1;
            }
            prev = curr;
            prev_d = curr_d;
        }
        out
    }

    #[inline]
    fn clip_range(self, axis: impl Fn(Vec3) -> f32 + Copy, min_v: f32, max_v: f32) -> Self {
        self.clip_half_plane(|p| axis(p) - min_v)
            .clip_half_plane(|p| max_v - axis(p))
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

    fn flood_region(
        &mut self,
        start: usize,
        rid: u16,
        min_dist: u16,
        in_core: &[bool],
        queue: &mut VecDeque<usize>,
    ) {
        let area_type = self.spans[start].area;
        self.spans[start].reg = rid;
        queue.clear();
        queue.push_back(start);
        while let Some(curr) = queue.pop_front() {
            for nb in self.spans[curr].con {
                if nb == NOT_CONNECTED {
                    continue;
                }
                let ni = nb as usize;
                if in_core[ni]
                    && self.spans[ni].reg == 0
                    && self.spans[ni].area == area_type
                    && self.spans[ni].dist >= min_dist
                {
                    self.spans[ni].reg = rid;
                    queue.push_back(ni);
                }
            }
        }
    }

    /// Segments walkable spans into watershed regions and merges undersized islands.
    ///
    /// Mirrors `rcBuildRegions` (`RecastRegion.cpp`).
    pub fn build_regions(&mut self, region_min_area: usize, region_merge_area: usize) {
        if self.spans.is_empty() {
            return;
        }
        let border = self.border_size;
        let max_x = self.width.saturating_sub(border);
        let max_z = self.depth.saturating_sub(border);

        // Clear all region ids and mark outside-border spans ineligible
        let mut in_core = vec![false; self.spans.len()];
        for z in border..max_z {
            for x in border..max_x {
                let cell = self.cells[z * self.width + x];
                for off in 0..cell.count as usize {
                    let i = cell.index as usize + off;
                    if self.spans[i].area != NULL_AREA {
                        in_core[i] = true;
                    }
                }
            }
        }

        let mut region_id = 1u16;
        let mut level = (self.max_distance & !1) as i32;
        let mut queue = VecDeque::new();
        let mut updates = Vec::new();

        while level >= 0 {
            let lvl = level as u16;
            self.expand_regions(lvl, &in_core, &mut updates);

            for i in 0..self.spans.len() {
                if in_core[i] && self.spans[i].reg == 0 && self.spans[i].dist >= lvl {
                    let rid = region_id;
                    region_id = region_id.saturating_add(1);
                    self.flood_region(i, rid, lvl, &in_core, &mut queue);
                }
            }
            level -= 2;
        }

        // Catch any remaining unassigned walkable spans in core
        self.expand_regions(0, &in_core, &mut updates);
        for i in 0..self.spans.len() {
            if in_core[i] && self.spans[i].reg == 0 {
                let rid = region_id;
                region_id = region_id.saturating_add(1);
                self.flood_region(i, rid, 0, &in_core, &mut queue);
            }
        }

        self.merge_small_regions(region_min_area, region_merge_area, &in_core);
    }

    fn expand_regions(&mut self, min_dist: u16, in_core: &[bool], updates: &mut Vec<(usize, u16)>) {
        // Multi-pass wavefront expansion keeping distance priority balanced
        for _ in 0..64 {
            updates.clear();
            for i in 0..self.spans.len() {
                if !in_core[i] || self.spans[i].reg != 0 || self.spans[i].dist < min_dist {
                    continue;
                }
                let area_type = self.spans[i].area;
                let mut best_reg = 0u16;
                let mut best_dist = 0u16;
                for &nb in &self.spans[i].con {
                    if nb == NOT_CONNECTED {
                        continue;
                    }
                    let ni = nb as usize;
                    if in_core[ni]
                        && self.spans[ni].reg != 0
                        && self.spans[ni].area == area_type
                        && (best_reg == 0 || self.spans[ni].dist > best_dist)
                    {
                        best_reg = self.spans[ni].reg;
                        best_dist = self.spans[ni].dist;
                    }
                }
                if best_reg != 0 {
                    updates.push((i, best_reg));
                }
            }
            if updates.is_empty() {
                break;
            }
            for &(i, r) in updates.iter() {
                self.spans[i].reg = r;
            }
        }
    }

    fn merge_small_regions(&mut self, min_area: usize, merge_area: usize, in_core: &[bool]) {
        let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
        let mut neighbors: BTreeMap<u16, BTreeMap<u16, usize>> = BTreeMap::new();
        loop {
            counts.clear();
            neighbors.clear();
            for (i, s) in self.spans.iter().enumerate() {
                if !in_core[i] || s.reg == 0 {
                    continue;
                }
                *counts.entry(s.reg).or_insert(0) += 1;
                for &nb in &s.con {
                    if nb == NOT_CONNECTED {
                        continue;
                    }
                    let nreg = self.spans[nb as usize].reg;
                    if nreg != 0 && nreg != s.reg && self.spans[nb as usize].area == s.area {
                        *neighbors.entry(s.reg).or_default().entry(nreg).or_insert(0) += 1;
                    }
                }
            }

            // Pick smallest region under merge_area that has a neighbor
            let mut merged_one = false;
            let mut candidate: Option<(u16, u16)> = None;
            let mut smallest_sz = usize::MAX;
            for (&rid, &sz) in &counts {
                if sz < merge_area
                    && sz < smallest_sz
                    && let Some(adj) = neighbors.get(&rid)
                    && let Some((&target_rid, _)) = adj.iter().max_by_key(|&(nb_rid, &shared)| {
                        (shared, counts.get(nb_rid).copied().unwrap_or(0))
                    })
                {
                    smallest_sz = sz;
                    candidate = Some((rid, target_rid));
                }
            }

            if let Some((from_reg, to_reg)) = candidate {
                for s in &mut self.spans {
                    if s.reg == from_reg {
                        s.reg = to_reg;
                    }
                }
                merged_one = true;
            }
            if !merged_one {
                // Remove completely isolated tiny islands below min_area
                for s in &mut self.spans {
                    if s.reg != 0 && counts.get(&s.reg).copied().unwrap_or(0) < min_area {
                        s.reg = 0;
                    }
                }
                break;
            }
        }

        // Compact region ids to 1..=K deterministically
        let mut remap: BTreeMap<u16, u16> = BTreeMap::new();
        let mut next_id = 1u16;
        for s in &mut self.spans {
            if s.reg != 0 {
                let mapped = *remap.entry(s.reg).or_insert_with(|| {
                    let id = next_id;
                    next_id = next_id.saturating_add(1);
                    id
                });
                s.reg = mapped;
            }
        }
        self.max_regions = next_id.saturating_sub(1);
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

    loop {
        let mut best_pair: Option<(usize, usize, Vec<usize>, f32)> = None;
        for i in 0..polys.len() {
            for j in (i + 1)..polys.len() {
                if let Some((merged, edge_len_sq)) =
                    try_merge_polys(&polys[i], &polys[j], verts, max_verts, coplanar_tol)
                {
                    let better = best_pair
                        .as_ref()
                        .is_none_or(|(_, _, _, best_len)| edge_len_sq > *best_len);
                    if better {
                        best_pair = Some((i, j, merged, edge_len_sq));
                    }
                }
            }
        }
        if let Some((i, j, merged, _)) = best_pair {
            polys[i] = merged;
            polys.remove(j);
        } else {
            break;
        }
    }

    std::mem::take(polys)
}

fn try_merge_polys(
    pa: &[usize],
    pb: &[usize],
    verts: &[[f32; 3]],
    max_verts: usize,
    coplanar_tol: f32,
) -> Option<(Vec<usize>, f32)> {
    if pa.len() + pb.len() - 2 > max_verts {
        return None;
    }
    for ea in 0..pa.len() {
        let a0 = pa[ea];
        let a1 = pa[(ea + 1) % pa.len()];
        for eb in 0..pb.len() {
            let b0 = pb[eb];
            let b1 = pb[(eb + 1) % pb.len()];
            if a0 == b1 && a1 == b0 {
                let mut merged = Vec::with_capacity(pa.len() + pb.len() - 2);
                for k in 0..pa.len() - 1 {
                    merged.push(pa[(ea + 1 + k) % pa.len()]);
                }
                for k in 0..pb.len() - 1 {
                    merged.push(pb[(eb + 1 + k) % pb.len()]);
                }
                if is_convex_xz(&merged, verts) && is_coplanar_y(&merged, verts, coplanar_tol) {
                    let va = Vec3::from(verts[a0]);
                    let vb = Vec3::from(verts[a1]);
                    return Some((merged, va.distance_squared(vb)));
                }
            }
        }
    }
    None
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
    let mut seam_points: Vec<[f32; 3]> = Vec::new();
    for poly in polys.iter() {
        for &p in poly {
            if !seam_points.iter().any(|&q| {
                (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2) < 1e-6
            }) {
                seam_points.push(p);
            }
        }
    }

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
            splits.clear();
            for &p in &seam_points {
                if p[0] < min_x || p[0] > max_x || p[2] < min_z || p[2] > max_z {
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

    let mut tiles = BTreeMap::new();
    let grid_dim = tile_cells + border * 2;
    let border_world = border as f32 * config.cell_size;

    for tz in 0..tiles_z as i32 {
        for tx in 0..tiles_x as i32 {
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

            let baked = bake_tile_internal(
                input, config, tile_min, tile_max, grid_dim, grid_dim, border,
            )?;

            tiles.insert(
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
            );
        }
    }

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
    let mut hf = VoxelHeightfield::new(
        width,
        depth,
        bmin,
        bmax,
        config.cell_size,
        config.cell_height,
    )?;

    let walkable_ny = config.agent_max_slope_deg.to_radians().cos();
    let walkable_climb = config.walkable_climb_voxels();
    let walkable_height = config.walkable_height_voxels();

    for (ti, &[i0, i1, i2]) in input.triangles.iter().enumerate() {
        let v0 = Vec3::from(input.vertices[i0]);
        let v1 = Vec3::from(input.vertices[i1]);
        let v2 = Vec3::from(input.vertices[i2]);
        let cross = (v1 - v0).cross(v2 - v0);
        let len = cross.length();
        if len <= 1e-8 {
            continue;
        }
        let ny = cross.y / len;
        let area = match input.area_overrides.get(ti).copied().flatten() {
            Some(a) => a,
            None => {
                if ny >= walkable_ny {
                    WALKABLE_AREA
                } else {
                    NULL_AREA
                }
            }
        };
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
}
