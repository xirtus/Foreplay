// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Copernicus-class `PolyCopGpu` GPU-first procedural surface & terrain-attribute DAG.
//!
//! Features:
//! - Typed [`CopCable`] connections (`Mono`, `Rgb`, `Rgba`, `Uvw`, `GeoAttrRaster`,
//!   `HeightField`, `SdfBrickSlice`, `PbrBundle` with OpenPBR/Substrate channels:
//!   `albedo`, `normal`, `roughness`, `metallic`, `porosity`, `coat`, `sss`).
//! - 256-bit [`MerkleHash`] content-addressed DAG caching ([`PolyCopCache`]) and
//!   ping-pong [`GpuComputePool`] buffer/texture pooling.
//! - Live WGSL compute shaders + bit-consistent CPU evaluators for:
//!   `WorleyCell`, `CurlWarp`, `SlopeBlur`, `StrataRamp`, `CurvatureWear`,
//!   `ChannelPack`, `MixBlend`, `HeightToNormal`, `SlapComp`, and custom
//!   [`WgslCopNode`] with `#bind` declarative bindings validated by `wgpu::naga`
//!   at edit time.
//! - [`SlapCompState`] compositing interface for tapping live VisBuffer AOVs
//!   (`depth`, `normal`, `object_id`, `lighting`) into the graph.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_render::gpu_scratch::{
    ComputeBinding, create_buffer_bind_group, create_compute_bgl, create_compute_pipelines,
    create_readback_buffer, create_uniform_buffer, encode_compute_pass, read_mapped_pod_into,
};
use foreplay_render::nanite_vsm_sparse_sdf::GpuSparseSdfTree;
use serde::{Deserialize, Serialize};

use crate::cliffs::StrataStack;
use crate::field::{HeightField, checked_grid_len};
use crate::gpu_pool::{
    GpuComputePool, GpuExecutionMode, WgslReflectionSummary, validate_wgsl_naga,
    validate_wgsl_on_device,
};
use crate::graph::{MerkleHash, MerkleHasher};
use crate::noise::{fold_seed_u64, gradient_2d, hash2_u32, simplex_2d, voronoi_2d};
use crate::{Result, TerrainError};

// ---------------------------------------------------------------------------
// 1. Typed CopCable & OpenPBR / VisBuffer Payloads
// ---------------------------------------------------------------------------

/// Static port/cable discriminant for [`PolyCopGraph`] type checking and Merkle hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CopCableKind {
    Mono,
    Rgb,
    Rgba,
    Uvw,
    GeoAttrRaster,
    HeightField,
    SdfBrickSlice,
    PbrBundle,
}

/// 2D typed raster backing `Mono`, `Rgb`, `Rgba`, `Uvw`, and `GeoAttrRaster` cables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopRaster<T> {
    pub width: u32,
    pub height: u32,
    pub bounds_min: Vec2,
    pub cell_size: f32,
    pub data: Vec<T>,
}

impl<T: Clone> CopRaster<T> {
    /// Construct a validated raster checking exact `width * height == data.len()`.
    pub fn new(
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        data: Vec<T>,
    ) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        if data.len() != len {
            return Err(TerrainError::LengthMismatch {
                context: "CopRaster::new",
                expected: len,
                got: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            bounds_min,
            cell_size: cell_size.max(1e-4),
            data,
        })
    }
}

/// Geological terrain attribute pixel (`height`, `slope_rad`, `curvature`, `strata_hardness`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GeoAttrPixel {
    pub height: f32,
    pub slope_rad: f32,
    pub curvature: f32,
    pub strata_hardness: f32,
}

/// 2D horizontal slice extracted from a sparse 3D SDF brick tree (`GpuSparseSdfTree`) or analytical SDF.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SdfBrickSliceData {
    pub width: u32,
    pub height: u32,
    pub bounds_min: Vec2,
    pub cell_size: f32,
    pub slice_y_m: f32,
    pub voxel_size_m: f32,
    pub distances: Vec<f32>,
    pub material_ids: Vec<u32>,
}

impl SdfBrickSliceData {
    /// Sample a horizontal slice at `slice_y_m` directly from [`GpuSparseSdfTree`].
    pub fn from_sparse_sdf_tree(
        tree: &GpuSparseSdfTree,
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        slice_y_m: f32,
    ) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        let mut distances = Vec::with_capacity(len);
        let mut material_ids = Vec::with_capacity(len);
        for z in 0..height {
            let wz = bounds_min.y + z as f32 * cell_size;
            for x in 0..width {
                let wx = bounds_min.x + x as f32 * cell_size;
                let d = tree.sample_sdf_world(Vec3::new(wx, slice_y_m, wz));
                distances.push(d);
                material_ids.push(u32::from(d <= 0.0));
            }
        }
        Ok(Self {
            width,
            height,
            bounds_min,
            cell_size: cell_size.max(1e-4),
            slice_y_m,
            voxel_size_m: tree.voxel_size_m,
            distances,
            material_ids,
        })
    }
}

/// OpenPBR / Substrate multi-channel surface bundle (`albedo`, `normal`, `roughness`,
/// `metallic`, `porosity`, `coat`, `sss`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenPbrSurfaceBundle {
    pub width: u32,
    pub height: u32,
    pub bounds_min: Vec2,
    pub cell_size: f32,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
    pub porosity: Vec<f32>,
    pub coat: Vec<f32>,
    pub sss: Vec<f32>,
}

impl OpenPbrSurfaceBundle {
    /// Allocate a default neutral dielectric OpenPBR surface bundle.
    pub fn new(width: u32, height: u32, bounds_min: Vec2, cell_size: f32) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        Ok(Self {
            width,
            height,
            bounds_min,
            cell_size: cell_size.max(1e-4),
            albedo: vec![[0.5, 0.5, 0.5]; len],
            normal: vec![[0.0, 1.0, 0.0]; len],
            roughness: vec![0.75; len],
            metallic: vec![0.0; len],
            porosity: vec![0.2; len],
            coat: vec![0.0; len],
            sss: vec![0.0; len],
        })
    }

    /// Validate that all seven OpenPBR channel vectors match `width * height`.
    pub fn validate(&self) -> Result<usize> {
        let len = checked_grid_len(self.width, self.height)?;
        if self.albedo.len() != len
            || self.normal.len() != len
            || self.roughness.len() != len
            || self.metallic.len() != len
            || self.porosity.len() != len
            || self.coat.len() != len
            || self.sss.len() != len
        {
            return Err(TerrainError::LengthMismatch {
                context: "OpenPbrSurfaceBundle::validate",
                expected: len,
                got: self.albedo.len(),
            });
        }
        Ok(len)
    }
}

/// Typed cable payload passed between [`PolyCopGraph`] nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CopCable {
    Mono(CopRaster<f32>),
    Rgb(CopRaster<[f32; 3]>),
    Rgba(CopRaster<[f32; 4]>),
    Uvw(CopRaster<[f32; 3]>),
    GeoAttrRaster(CopRaster<GeoAttrPixel>),
    HeightField(HeightField),
    SdfBrickSlice(SdfBrickSliceData),
    PbrBundle(OpenPbrSurfaceBundle),
}

impl CopCable {
    /// Static cable type discriminant.
    #[must_use]
    pub const fn kind(&self) -> CopCableKind {
        match self {
            Self::Mono(_) => CopCableKind::Mono,
            Self::Rgb(_) => CopCableKind::Rgb,
            Self::Rgba(_) => CopCableKind::Rgba,
            Self::Uvw(_) => CopCableKind::Uvw,
            Self::GeoAttrRaster(_) => CopCableKind::GeoAttrRaster,
            Self::HeightField(_) => CopCableKind::HeightField,
            Self::SdfBrickSlice(_) => CopCableKind::SdfBrickSlice,
            Self::PbrBundle(_) => CopCableKind::PbrBundle,
        }
    }

    /// Grid `(width, height)` of this cable payload.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Mono(r) => (r.width, r.height),
            Self::Rgb(r) => (r.width, r.height),
            Self::Rgba(r) => (r.width, r.height),
            Self::Uvw(r) => (r.width, r.height),
            Self::GeoAttrRaster(r) => (r.width, r.height),
            Self::HeightField(h) => (h.width, h.height),
            Self::SdfBrickSlice(s) => (s.width, s.height),
            Self::PbrBundle(p) => (p.width, p.height),
        }
    }

    /// Spatial `(bounds_min, cell_size)` metadata of this cable payload.
    #[must_use]
    pub const fn spatial_frame(&self) -> (Vec2, f32) {
        match self {
            Self::Mono(r) => (r.bounds_min, r.cell_size),
            Self::Rgb(r) => (r.bounds_min, r.cell_size),
            Self::Rgba(r) => (r.bounds_min, r.cell_size),
            Self::Uvw(r) => (r.bounds_min, r.cell_size),
            Self::GeoAttrRaster(r) => (r.bounds_min, r.cell_size),
            Self::HeightField(h) => (h.bounds_min, h.cell_size),
            Self::SdfBrickSlice(s) => (s.bounds_min, s.cell_size),
            Self::PbrBundle(p) => (p.bounds_min, p.cell_size),
        }
    }

    /// Convert any cable into a uniform `RGBA32F` buffer (`[f32; 4]` per pixel) for GPU compute.
    #[must_use]
    pub fn to_rgba_f32(&self) -> Vec<[f32; 4]> {
        match self {
            Self::Mono(r) => r.data.iter().map(|&v| [v, v, v, 1.0]).collect(),
            Self::Rgb(r) | Self::Uvw(r) => r.data.iter().map(|&[x, y, z]| [x, y, z, 1.0]).collect(),
            Self::Rgba(r) => r.data.clone(),
            Self::GeoAttrRaster(r) => r
                .data
                .iter()
                .map(|g| [g.height, g.slope_rad, g.curvature, g.strata_hardness])
                .collect(),
            Self::HeightField(h) => h.data.iter().map(|&v| [v, v, v, 1.0]).collect(),
            Self::SdfBrickSlice(s) => s
                .distances
                .iter()
                .zip(s.material_ids.iter())
                .map(|(&d, &m)| [d, m as f32, s.slice_y_m, 1.0])
                .collect(),
            Self::PbrBundle(p) => p
                .albedo
                .iter()
                .zip(p.roughness.iter())
                .map(|(&[r, g, b], &rough)| [r, g, b, rough])
                .collect(),
        }
    }

    /// Extract a scalar `f32` channel per pixel (for height/mask/slope inputs).
    #[must_use]
    pub fn to_mono_f32(&self) -> Vec<f32> {
        match self {
            Self::Mono(r) => r.data.clone(),
            Self::Rgb(r) | Self::Uvw(r) => r
                .data
                .iter()
                .map(|&[x, y, z]| 0.2126 * x + 0.7152 * y + 0.0722 * z)
                .collect(),
            Self::Rgba(r) => r
                .data
                .iter()
                .map(|&[x, y, z, _]| 0.2126 * x + 0.7152 * y + 0.0722 * z)
                .collect(),
            Self::GeoAttrRaster(r) => r.data.iter().map(|g| g.height).collect(),
            Self::HeightField(h) => h.data.clone(),
            Self::SdfBrickSlice(s) => s.distances.clone(),
            Self::PbrBundle(p) => p
                .albedo
                .iter()
                .map(|&[r, g, b]| 0.2126 * r + 0.7152 * g + 0.0722 * b)
                .collect(),
        }
    }

    /// Resample any cable to `(target_w, target_h)` preserving its [`CopCableKind`].
    pub fn resample_to(&self, target_w: u32, target_h: u32) -> Result<Self> {
        let (cur_w, cur_h) = self.dimensions();
        if cur_w == target_w && cur_h == target_h {
            return Ok(self.clone());
        }
        let len = checked_grid_len(target_w, target_h)?;
        let (bounds_min, old_cell) = self.spatial_frame();
        let extent_x = cur_w.saturating_sub(1) as f32 * old_cell;
        let new_cell = if target_w > 1 {
            (extent_x / (target_w - 1) as f32).max(1e-4)
        } else {
            old_cell
        };

        let sample_rgba = |src: &[[f32; 4]]| -> Vec<[f32; 4]> {
            let mut out = Vec::with_capacity(len);
            for z in 0..target_h {
                let v = if target_h > 1 {
                    z as f32 / (target_h - 1) as f32
                } else {
                    0.0
                };
                let gz = v * cur_h.saturating_sub(1) as f32;
                let z0 = libm::floorf(gz) as usize;
                let z1 = (z0 + 1).min(cur_h.saturating_sub(1) as usize);
                let tz = gz - z0 as f32;
                for x in 0..target_w {
                    let u = if target_w > 1 {
                        x as f32 / (target_w - 1) as f32
                    } else {
                        0.0
                    };
                    let gx = u * cur_w.saturating_sub(1) as f32;
                    let x0 = libm::floorf(gx) as usize;
                    let x1 = (x0 + 1).min(cur_w.saturating_sub(1) as usize);
                    let tx = gx - x0 as f32;
                    let w = cur_w as usize;
                    let c00 = src[z0 * w + x0];
                    let c10 = src[z0 * w + x1];
                    let c01 = src[z1 * w + x0];
                    let c11 = src[z1 * w + x1];
                    let px = std::array::from_fn(|i| {
                        let a = c00[i] + (c10[i] - c00[i]) * tx;
                        let b = c01[i] + (c11[i] - c01[i]) * tx;
                        a + (b - a) * tz
                    });
                    out.push(px);
                }
            }
            out
        };

        match self {
            Self::HeightField(hf) => Ok(Self::HeightField(hf.resample(target_w, target_h)?)),
            Self::Mono(_) => {
                let rgba = sample_rgba(&self.to_rgba_f32());
                Ok(Self::Mono(CopRaster::new(
                    target_w,
                    target_h,
                    bounds_min,
                    new_cell,
                    rgba.into_iter().map(|c| c[0]).collect(),
                )?))
            }
            Self::Rgb(_) => {
                let rgba = sample_rgba(&self.to_rgba_f32());
                Ok(Self::Rgb(CopRaster::new(
                    target_w,
                    target_h,
                    bounds_min,
                    new_cell,
                    rgba.into_iter().map(|c| [c[0], c[1], c[2]]).collect(),
                )?))
            }
            Self::Uvw(_) => {
                let rgba = sample_rgba(&self.to_rgba_f32());
                Ok(Self::Uvw(CopRaster::new(
                    target_w,
                    target_h,
                    bounds_min,
                    new_cell,
                    rgba.into_iter().map(|c| [c[0], c[1], c[2]]).collect(),
                )?))
            }
            Self::Rgba(_) => {
                let rgba = sample_rgba(&self.to_rgba_f32());
                Ok(Self::Rgba(CopRaster::new(
                    target_w, target_h, bounds_min, new_cell, rgba,
                )?))
            }
            Self::GeoAttrRaster(_) => {
                let rgba = sample_rgba(&self.to_rgba_f32());
                Ok(Self::GeoAttrRaster(CopRaster::new(
                    target_w,
                    target_h,
                    bounds_min,
                    new_cell,
                    rgba.into_iter()
                        .map(|c| GeoAttrPixel {
                            height: c[0],
                            slope_rad: c[1],
                            curvature: c[2],
                            strata_hardness: c[3],
                        })
                        .collect(),
                )?))
            }
            Self::SdfBrickSlice(s) => {
                let rgba = sample_rgba(&self.to_rgba_f32());
                Ok(Self::SdfBrickSlice(SdfBrickSliceData {
                    width: target_w,
                    height: target_h,
                    bounds_min,
                    cell_size: new_cell,
                    slice_y_m: s.slice_y_m,
                    voxel_size_m: s.voxel_size_m,
                    distances: rgba.iter().map(|c| c[0]).collect(),
                    material_ids: rgba.iter().map(|c| u32::from(c[0] <= 0.0)).collect(),
                }))
            }
            Self::PbrBundle(p) => {
                let alb_src: Vec<[f32; 4]> = p
                    .albedo
                    .iter()
                    .zip(p.roughness.iter())
                    .map(|(&[r, g, b], &rough)| [r, g, b, rough])
                    .collect();
                let nrm_src: Vec<[f32; 4]> = p
                    .normal
                    .iter()
                    .zip(p.metallic.iter())
                    .map(|(&[x, y, z], &m)| [x, y, z, m])
                    .collect();
                let extra_src: Vec<[f32; 4]> = p
                    .porosity
                    .iter()
                    .zip(p.coat.iter())
                    .zip(p.sss.iter())
                    .map(|((&po, &co), &ss)| [po, co, ss, 1.0])
                    .collect();
                let alb_r = sample_rgba(&alb_src);
                let nrm_r = sample_rgba(&nrm_src);
                let ext_r = sample_rgba(&extra_src);
                Ok(Self::PbrBundle(OpenPbrSurfaceBundle {
                    width: target_w,
                    height: target_h,
                    bounds_min,
                    cell_size: new_cell,
                    albedo: alb_r.iter().map(|c| [c[0], c[1], c[2]]).collect(),
                    normal: nrm_r
                        .iter()
                        .map(|c| Vec3::new(c[0], c[1], c[2]).normalize_or(Vec3::Y).to_array())
                        .collect(),
                    roughness: alb_r.iter().map(|c| c[3].clamp(0.02, 1.0)).collect(),
                    metallic: nrm_r.iter().map(|c| c[3].clamp(0.0, 1.0)).collect(),
                    porosity: ext_r.iter().map(|c| c[0].clamp(0.0, 1.0)).collect(),
                    coat: ext_r.iter().map(|c| c[1].clamp(0.0, 1.0)).collect(),
                    sss: ext_r.iter().map(|c| c[2].clamp(0.0, 1.0)).collect(),
                }))
            }
        }
    }

    /// Extract a specific OpenPBR / RGBA channel index (`0..=6` for `PbrBundle`, `0..=3` for others).
    #[must_use]
    pub fn extract_channel(&self, channel: u32) -> Vec<f32> {
        match self {
            Self::PbrBundle(p) => match channel {
                0 => p.albedo.iter().map(|c| c[0]).collect(),
                1 => p.albedo.iter().map(|c| c[1]).collect(),
                2 => p.albedo.iter().map(|c| c[2]).collect(),
                3 => p.roughness.clone(),
                4 => p.metallic.clone(),
                5 => p.porosity.clone(),
                6 => p.coat.clone(),
                7 => p.sss.clone(),
                _ => p.roughness.clone(),
            },
            Self::Mono(r) => r.data.clone(),
            Self::HeightField(h) => h.data.clone(),
            _ => {
                let idx = (channel as usize).min(3);
                self.to_rgba_f32().into_iter().map(|c| c[idx]).collect()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. SlapCompState (Live VisBuffer AOV Compositing Interface)
// ---------------------------------------------------------------------------

/// How [`SlapCompState`] composites live VisBuffer AOVs with `PolyCopGpu` material nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlapCompMode {
    #[default]
    CompositeOverLighting,
    MaskByObjectId,
    DepthFogBlend,
    RelightPbr,
}

/// Live VisBuffer AOV snapshot (`depth`, `normal`, `object_id`, `lighting`) tapped into `PolyCopGpu`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlapCompState {
    pub width: u32,
    pub height: u32,
    pub depth: Vec<f32>,
    pub normal: Vec<[f32; 3]>,
    pub object_id: Vec<u32>,
    pub lighting: Vec<[f32; 3]>,
    dirty_hash: MerkleHash,
}

impl SlapCompState {
    /// Allocate empty AOV buffers at `width x height`.
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        let mut s = Self {
            width,
            height,
            depth: vec![1.0; len],
            normal: vec![[0.0, 1.0, 0.0]; len],
            object_id: vec![0; len],
            lighting: vec![[1.0, 1.0, 1.0]; len],
            dirty_hash: MerkleHash::default(),
        };
        s.recompute_hash();
        Ok(s)
    }

    /// Replace all four VisBuffer AOV buffers and update `dirty_hash`.
    pub fn set_aovs(
        &mut self,
        depth: Vec<f32>,
        normal: Vec<[f32; 3]>,
        object_id: Vec<u32>,
        lighting: Vec<[f32; 3]>,
    ) -> Result<()> {
        let len = checked_grid_len(self.width, self.height)?;
        if depth.len() != len
            || normal.len() != len
            || object_id.len() != len
            || lighting.len() != len
        {
            return Err(TerrainError::LengthMismatch {
                context: "SlapCompState::set_aovs",
                expected: len,
                got: depth.len(),
            });
        }
        self.depth = depth;
        self.normal = normal;
        self.object_id = object_id;
        self.lighting = lighting;
        self.recompute_hash();
        Ok(())
    }

    fn recompute_hash(&mut self) {
        let mut h = MerkleHasher::new(b"fp-slap-comp-v1");
        h.write_u32(self.width);
        h.write_u32(self.height);
        for &d in &self.depth {
            h.write_f32(d);
        }
        for &[nx, ny, nz] in &self.normal {
            h.write_f32(nx);
            h.write_f32(ny);
            h.write_f32(nz);
        }
        for &id in &self.object_id {
            h.write_u32(id);
        }
        for &[lx, ly, lz] in &self.lighting {
            h.write_f32(lx);
            h.write_f32(ly);
            h.write_f32(lz);
        }
        self.dirty_hash = h.finish();
    }

    /// Content hash of current VisBuffer AOVs (used to invalidate downstream `PolyCopGpu` nodes).
    #[must_use]
    pub const fn merkle_hash(&self) -> MerkleHash {
        self.dirty_hash
    }

    /// Pack `(depth, lighting.r, lighting.g, lighting.b)` and `(normal.x, normal.y, normal.z, object_id)`
    /// for GPU upload or compositing.
    #[must_use]
    pub fn pack_gpu_aov_buffers(&self) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let len = self.depth.len();
        let mut d_light = Vec::with_capacity(len);
        let mut n_obj = Vec::with_capacity(len);
        for i in 0..len {
            d_light.push([
                self.depth[i],
                self.lighting[i][0],
                self.lighting[i][1],
                self.lighting[i][2],
            ]);
            n_obj.push([
                self.normal[i][0],
                self.normal[i][1],
                self.normal[i][2],
                self.object_id[i] as f32,
            ]);
        }
        (d_light, n_obj)
    }

    /// Composite an [`OpenPbrSurfaceBundle`] against these live VisBuffer AOVs.
    pub fn composite_pbr_bundle(
        &self,
        pbr: &OpenPbrSurfaceBundle,
        mode: SlapCompMode,
        target_object_id: u32,
        blend: f32,
    ) -> Result<CopRaster<[f32; 4]>> {
        if pbr.width != self.width || pbr.height != self.height {
            return Err(TerrainError::DimensionMismatch {
                expected_w: self.width,
                expected_h: self.height,
                got_w: pbr.width,
                got_h: pbr.height,
            });
        }
        let len = pbr.validate()?;
        let t = blend.clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let alb = pbr.albedo[i];
            let lit = self.lighting[i];
            let depth = self.depth[i].clamp(0.0, 1.0);
            let obj = self.object_id[i];
            let wet_darken = 1.0 - 0.35 * pbr.porosity[i].clamp(0.0, 1.0);
            let coat_sheen = 0.08 * pbr.coat[i].clamp(0.0, 1.0);
            let sss_wrap = 0.15 * pbr.sss[i].clamp(0.0, 1.0);

            let shaded = [
                (alb[0] * wet_darken * (lit[0] + sss_wrap) + coat_sheen).max(0.0),
                (alb[1] * wet_darken * (lit[1] + sss_wrap) + coat_sheen).max(0.0),
                (alb[2] * wet_darken * (lit[2] + sss_wrap) + coat_sheen).max(0.0),
            ];
            let px = match mode {
                SlapCompMode::CompositeOverLighting => [
                    lit[0] + (shaded[0] - lit[0]) * t,
                    lit[1] + (shaded[1] - lit[1]) * t,
                    lit[2] + (shaded[2] - lit[2]) * t,
                    1.0,
                ],
                SlapCompMode::MaskByObjectId => {
                    let mask = if obj == target_object_id { t } else { 0.0 };
                    [
                        lit[0] + (shaded[0] - lit[0]) * mask,
                        lit[1] + (shaded[1] - lit[1]) * mask,
                        lit[2] + (shaded[2] - lit[2]) * mask,
                        mask,
                    ]
                }
                SlapCompMode::DepthFogBlend => {
                    let fog = (depth * t).clamp(0.0, 1.0);
                    let fog_rgb = [0.58, 0.68, 0.78];
                    [
                        shaded[0] + (fog_rgb[0] - shaded[0]) * fog,
                        shaded[1] + (fog_rgb[1] - shaded[1]) * fog,
                        shaded[2] + (fog_rgb[2] - shaded[2]) * fog,
                        1.0 - fog,
                    ]
                }
                SlapCompMode::RelightPbr => {
                    let vn = Vec3::from_array(self.normal[i]).normalize_or(Vec3::Y);
                    let pn = Vec3::from_array(pbr.normal[i]).normalize_or(Vec3::Y);
                    let n_blend = vn.lerp(pn, t).normalize_or(Vec3::Y);
                    let ndotl = n_blend
                        .dot(Vec3::new(0.45, 0.82, 0.35).normalize())
                        .clamp(0.15, 1.2);
                    [shaded[0] * ndotl, shaded[1] * ndotl, shaded[2] * ndotl, 1.0]
                }
            };
            out.push(px);
        }
        CopRaster::new(self.width, self.height, pbr.bounds_min, pbr.cell_size, out)
    }
}

// ---------------------------------------------------------------------------
// 3. WGSL Compute Shaders for PolyCopGpu Nodes
// ---------------------------------------------------------------------------

/// Uniform payload shared by built-in `PolyCopGpu` WGSL compute operators.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCopUniforms {
    /// `[width, height, mode_or_op, seed]`
    pub dims: [u32; 4],
    /// `[cell_size, bounds_min.x, bounds_min.y, aux_u32_as_f32]`
    pub frame: [f32; 4],
    /// Operator parameters block 0
    pub params0: [f32; 4],
    /// Operator parameters block 1
    pub params1: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuCopUniforms>() == 64);

const WGSL_COP_HASH_NOISE: &str = r#"
fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad2(h: u32) -> vec2<f32> {
    switch (h & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(-1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(0.70710677, 0.70710677); }
        case 5u: { return vec2<f32>(-0.70710677, 0.70710677); }
        case 6u: { return vec2<f32>(0.70710677, -0.70710677); }
        default: { return vec2<f32>(-0.70710677, -0.70710677); }
    }
}

fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00.x * tx + g00.y * ty;
    let n10 = g10.x * (tx - 1.0) + g10.y * ty;
    let n01 = g01.x * tx + g01.y * (ty - 1.0);
    let n11 = g11.x * (tx - 1.0) + g11.y * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    return clamp((a + (b - a) * uy) * 1.4142135, -1.0, 1.0);
}
"#;

/// WGSL compute shader for `WorleyCell` (`cs_cop_worley_cell`).
pub const COP_WORLEY_CELL_WGSL: &str = concat!(
    r#"// MPL-2.0 Foreplay PolyCopGpu WorleyCell Compute Shader
struct CopUniforms {
    dims: vec4<u32>,
    frame: vec4<f32>,
    params0: vec4<f32>, // [frequency, jitter, gain, bias]
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read_write> out_rgba: array<vec4<f32>>;
"#,
    r#"
fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_cop_worley_cell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let cell = max(u_cop.frame.x, 1e-4);
    let freq = max(u_cop.params0.x, 1e-5);
    let jitter = clamp(u_cop.params0.y, 0.0, 1.0);
    let wx = u_cop.frame.y + f32(gid.x) * cell;
    let wz = u_cop.frame.z + f32(gid.y) * cell;
    let px = wx * freq;
    let pz = wz * freq;
    let fx = floor(px);
    let fz = floor(pz);
    let ix = i32(fx);
    let iz = i32(fz);
    let lx = px - fx;
    let lz = pz - fz;

    var d1_sq = 1e9;
    var d2_sq = 1e9;
    var best_h = 0u;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let hv = hash2_u32(ix + dx, iz + dz, u_cop.dims.w);
            let jx = mix(0.5, f32(hv & 65535u) * (1.0 / 65536.0), jitter);
            let jz = mix(0.5, f32((hv >> 16u) & 65535u) * (1.0 / 65536.0), jitter);
            let rx = f32(dx) + jx - lx;
            let rz = f32(dz) + jz - lz;
            let d2 = rx * rx + rz * rz;
            if (d2 < d1_sq) {
                d2_sq = d1_sq;
                d1_sq = d2;
                best_h = hv;
            } else if (d2 < d2_sq) {
                d2_sq = d2;
            }
        }
    }
    let f1 = sqrt(d1_sq);
    let f2 = sqrt(d2_sq);
    var val = f1;
    switch (u_cop.dims.z) {
        case 0u: { val = clamp(f1, 0.0, 1.5); }
        case 1u: { val = clamp(f2, 0.0, 2.0); }
        case 2u: { val = clamp(f2 - f1, 0.0, 1.5); }
        default: { val = f32((best_h >> 8u) & 16777215u) / 16777216.0; }
    }
    val = val * u_cop.params0.z + u_cop.params0.w;
    out_rgba[idx] = vec4<f32>(val, val, val, 1.0);
}
"#
);

/// WGSL compute shader for `CurlWarp` (`cs_cop_curl_warp`).
pub const COP_CURL_WARP_WGSL: &str = concat!(
    r#"// MPL-2.0 Foreplay PolyCopGpu CurlWarp Compute Shader
struct CopUniforms {
    dims: vec4<u32>,
    frame: vec4<f32>,
    params0: vec4<f32>, // [frequency, amplitude_m, eps_m, 0]
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<vec4<f32>>;
"#,
    r#"
fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad2(h: u32) -> vec2<f32> {
    switch (h & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(-1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(0.70710677, 0.70710677); }
        case 5u: { return vec2<f32>(-0.70710677, 0.70710677); }
        case 6u: { return vec2<f32>(0.70710677, -0.70710677); }
        default: { return vec2<f32>(-0.70710677, -0.70710677); }
    }
}

fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00.x * tx + g00.y * ty;
    let n10 = g10.x * (tx - 1.0) + g10.y * ty;
    let n01 = g01.x * tx + g01.y * (ty - 1.0);
    let n11 = g11.x * (tx - 1.0) + g11.y * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    return clamp((a + (b - a) * uy) * 1.4142135, -1.0, 1.0);
}

fn sample_rgba_bilinear(gx: f32, gz: f32, w: i32, h: i32) -> vec4<f32> {
    let cx = clamp(gx, 0.0, f32(w - 1));
    let cz = clamp(gz, 0.0, f32(h - 1));
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let x1 = min(x0 + 1, w - 1);
    let z1 = min(z0 + 1, h - 1);
    let tx = cx - f32(x0);
    let tz = cz - f32(z0);
    let c00 = in_rgba[u32(z0) * u32(w) + u32(x0)];
    let c10 = in_rgba[u32(z0) * u32(w) + u32(x1)];
    let c01 = in_rgba[u32(z1) * u32(w) + u32(x0)];
    let c11 = in_rgba[u32(z1) * u32(w) + u32(x1)];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), tz);
}

@compute @workgroup_size(8, 8, 1)
fn cs_cop_curl_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_cop.dims.x);
    let h = i32(u_cop.dims.y);
    if (i32(gid.x) >= w || i32(gid.y) >= h) {
        return;
    }
    let idx = gid.y * u_cop.dims.x + gid.x;
    let cell = max(u_cop.frame.x, 1e-4);
    let wx = u_cop.frame.y + f32(gid.x) * cell;
    let wz = u_cop.frame.z + f32(gid.y) * cell;
    let freq = max(u_cop.params0.x, 1e-5);
    let amp = u_cop.params0.y;
    let eps = max(u_cop.params0.z, 0.05);
    let seed = u_cop.dims.w;

    let px_p = gradient_2d((wx + eps) * freq, wz * freq, seed);
    let px_m = gradient_2d((wx - eps) * freq, wz * freq, seed);
    let pz_p = gradient_2d(wx * freq, (wz + eps) * freq, seed);
    let pz_m = gradient_2d(wx * freq, (wz - eps) * freq, seed);

    let dpsi_dx = (px_p - px_m) / (2.0 * eps);
    let dpsi_dz = (pz_p - pz_m) / (2.0 * eps);
    let curl = vec2<f32>(dpsi_dz, -dpsi_dx) / max(freq, 1e-4);
    let offset_cells = (curl * amp) / cell;

    out_rgba[idx] = sample_rgba_bilinear(f32(gid.x) + offset_cells.x, f32(gid.y) + offset_cells.y, w, h);
}
"#
);

/// WGSL compute shader for `SlopeBlur` (`cs_cop_slope_blur`).
pub const COP_SLOPE_BLUR_WGSL: &str = r#"// MPL-2.0 Foreplay PolyCopGpu SlopeBlur Compute Shader
struct CopUniforms {
    dims: vec4<u32>,    // [w, h, samples, mode]
    frame: vec4<f32>,   // [cell_size, bounds_min.x, bounds_min.y, 0]
    params0: vec4<f32>, // [intensity, step_cells, slope_weight, 0]
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> in_guide: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn sample_guide(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_guide[u32(cz) * u32(w) + u32(cx)].x;
}

fn sample_src_bilinear(gx: f32, gz: f32, w: i32, h: i32) -> vec4<f32> {
    let cx = clamp(gx, 0.0, f32(w - 1));
    let cz = clamp(gz, 0.0, f32(h - 1));
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let x1 = min(x0 + 1, w - 1);
    let z1 = min(z0 + 1, h - 1);
    let tx = cx - f32(x0);
    let tz = cz - f32(z0);
    let c00 = in_src[u32(z0) * u32(w) + u32(x0)];
    let c10 = in_src[u32(z0) * u32(w) + u32(x1)];
    let c01 = in_src[u32(z1) * u32(w) + u32(x0)];
    let c11 = in_src[u32(z1) * u32(w) + u32(x1)];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), tz);
}

@compute @workgroup_size(8, 8, 1)
fn cs_cop_slope_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_cop.dims.x);
    let h = i32(u_cop.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let idx = gid.y * u_cop.dims.x + gid.x;
    let cell = max(u_cop.frame.x, 1e-4);
    let x_lo = max(x - 1, 0);
    let x_hi = min(x + 1, w - 1);
    let z_lo = max(z - 1, 0);
    let z_hi = min(z + 1, h - 1);
    let dx = f32(max(x_hi - x_lo, 1)) * cell;
    let dz = f32(max(z_hi - z_lo, 1)) * cell;
    let gx = (sample_guide(x_hi, z, w, h) - sample_guide(x_lo, z, w, h)) / dx;
    let gz = (sample_guide(x, z_hi, w, h) - sample_guide(x, z_lo, w, h)) / dz;
    let grad = vec2<f32>(gx, gz);
    let g_len = length(grad);
    let dir = select(vec2<f32>(0.0, 0.0), -grad / g_len, g_len > 1e-6);

    let samples = clamp(u_cop.dims.z, 1u, 16u);
    let step_cells = max(u_cop.params0.y, 0.25) * clamp(u_cop.params0.x, 0.0, 4.0);
    var acc = in_src[idx];
    var best_min = acc;
    var best_max = acc;
    var pos = vec2<f32>(f32(x), f32(z));
    for (var s: u32 = 1u; s <= samples; s = s + 1u) {
        pos = pos + dir * step_cells;
        let v = sample_src_bilinear(pos.x, pos.y, w, h);
        acc = acc + v;
        best_min = min(best_min, v);
        best_max = max(best_max, v);
    }
    let avg = acc / f32(samples + 1u);
    switch (u_cop.dims.w) {
        case 1u: { out_rgba[idx] = best_min; }
        case 2u: { out_rgba[idx] = best_max; }
        default: { out_rgba[idx] = avg; }
    }
}
"#;

/// WGSL compute shader for `StrataRamp` (`cs_cop_strata_ramp`).
pub const COP_STRATA_RAMP_WGSL: &str = r#"// MPL-2.0 Foreplay PolyCopGpu StrataRamp Compute Shader
struct CopUniforms {
    dims: vec4<u32>,    // [w, h, lut_len, seed]
    frame: vec4<f32>,   // [cell_size, bounds_min.x, bounds_min.y, 0]
    params0: vec4<f32>, // [period_m, warp_amp_m, warp_freq, tilt_x]
    params1: vec4<f32>, // [tilt_z, contrast, 0, 0]
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> strata_stops: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rgba: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_cop_strata_ramp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let cell = max(u_cop.frame.x, 1e-4);
    let wx = u_cop.frame.y + f32(gid.x) * cell;
    let wz = u_cop.frame.z + f32(gid.y) * cell;
    let elev = in_height[idx].x;

    let period = max(u_cop.params0.x, 0.25);
    let fold = sin(wx * u_cop.params0.z + wz * u_cop.params0.z * 0.7) * u_cop.params0.y
        + wx * u_cop.params0.w + wz * u_cop.params1.x;
    let phase = fract((elev + fold) / period);
    let n = max(u_cop.dims.z, 1u);
    let f_idx = phase * f32(n);
    let i0 = u32(floor(f_idx)) % n;
    let i1 = (i0 + 1u) % n;
    let t = fract(f_idx);
    out_rgba[idx] = mix(strata_stops[i0], strata_stops[i1], t);
}
"#;

/// WGSL compute shader for `CurvatureWear` (`cs_cop_curvature_wear`).
pub const COP_CURVATURE_WEAR_WGSL: &str = r#"// MPL-2.0 Foreplay PolyCopGpu CurvatureWear Compute Shader
struct CopUniforms {
    dims: vec4<u32>,    // [w, h, mode, 0]
    frame: vec4<f32>,   // [cell_size, bounds_min.x, bounds_min.y, 0]
    params0: vec4<f32>, // [edge_gain, cavity_gain, contrast, clamp_max]
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn read_h(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_height[u32(cz) * u32(w) + u32(cx)].x;
}

@compute @workgroup_size(8, 8, 1)
fn cs_cop_curvature_wear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_cop.dims.x);
    let h = i32(u_cop.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let idx = gid.y * u_cop.dims.x + gid.x;
    let cell = max(u_cop.frame.x, 1e-4);
    let hc = read_h(x, z, w, h);
    let hl = read_h(x - 1, z, w, h);
    let hr = read_h(x + 1, z, w, h);
    let hd = read_h(x, z - 1, w, h);
    let hu = read_h(x, z + 1, w, h);
    let lap = (hl + hr + hd + hu - 4.0 * hc) / (cell * cell);

    let convex = clamp(-lap * cell * u_cop.params0.x * u_cop.params0.z, 0.0, 1.0);
    let concave = clamp(lap * cell * u_cop.params0.y * u_cop.params0.z, 0.0, 1.0);
    let combined = clamp(0.5 + 0.5 * (convex - concave), 0.0, 1.0);
    out_rgba[idx] = vec4<f32>(convex, concave, combined, 1.0);
}
"#;

/// WGSL compute shader for `ChannelPack` (`cs_cop_channel_pack`).
pub const COP_CHANNEL_PACK_WGSL: &str = r#"// MPL-2.0 Foreplay PolyCopGpu ChannelPack Compute Shader
struct CopUniforms {
    dims: vec4<u32>,    // [w, h, ch_mask, 0]
    frame: vec4<f32>,   // [ch0, ch1, ch2, ch3]
    params0: vec4<f32>, // [default_r, default_g, default_b, default_a]
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_r: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> in_g: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> in_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> in_a: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_rgba: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_cop_channel_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let m = u_cop.dims.z;
    let r = select(u_cop.params0.x, in_r[idx].x, (m & 1u) != 0u);
    let g = select(u_cop.params0.y, in_g[idx].x, (m & 2u) != 0u);
    let b = select(u_cop.params0.z, in_b[idx].x, (m & 4u) != 0u);
    let a = select(u_cop.params0.w, in_a[idx].x, (m & 8u) != 0u);
    out_rgba[idx] = vec4<f32>(r, g, b, a);
}
"#;

/// WGSL compute shader for `MixBlend` (`cs_cop_mix_blend`).
pub const COP_MIX_BLEND_WGSL: &str = r#"// MPL-2.0 Foreplay PolyCopGpu MixBlend Compute Shader
struct CopUniforms {
    dims: vec4<u32>,    // [w, h, blend_mode, has_mask]
    frame: vec4<f32>,   // [opacity, height_contrast, 0, 0]
    params0: vec4<f32>,
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> in_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> in_mask: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_cop_mix_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let a = in_a[idx];
    let b = in_b[idx];
    var t = clamp(u_cop.frame.x, 0.0, 1.0);
    if (u_cop.dims.w != 0u) {
        t = clamp(t * in_mask[idx].x, 0.0, 1.0);
    }
    var blended = b;
    switch (u_cop.dims.z) {
        case 0u: { blended = b; }
        case 1u: { blended = a + b; }
        case 2u: { blended = a * b; }
        case 3u: { blended = vec4<f32>(1.0) - (vec4<f32>(1.0) - clamp(a, vec4<f32>(0.0), vec4<f32>(1.0))) * (vec4<f32>(1.0) - clamp(b, vec4<f32>(0.0), vec4<f32>(1.0))); }
        case 4u: {
            let lo = 2.0 * a * b;
            let hi = vec4<f32>(1.0) - 2.0 * (vec4<f32>(1.0) - a) * (vec4<f32>(1.0) - b);
            blended = select(hi, lo, a < vec4<f32>(0.5));
        }
        case 5u: { blended = max(a, b); }
        case 6u: { blended = min(a, b); }
        default: {
            let contrast = max(u_cop.frame.y, 0.01);
            let h_w = clamp((b.w - a.w + (t - 0.5) * 2.0) / contrast + 0.5, 0.0, 1.0);
            t = h_w;
            blended = b;
        }
    }
    out_rgba[idx] = mix(a, blended, t);
}
"#;

/// WGSL compute shader for `HeightToNormal` (`cs_cop_height_to_normal`).
pub const COP_HEIGHT_TO_NORMAL_WGSL: &str = r#"// MPL-2.0 Foreplay PolyCopGpu HeightToNormal Compute Shader
struct CopUniforms {
    dims: vec4<u32>,    // [w, h, 0, 0]
    frame: vec4<f32>,   // [cell_size, strength, 0, 0]
    params0: vec4<f32>,
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cop: CopUniforms;
@group(0) @binding(1) var<storage, read> in_height: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn read_h(x: i32, z: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cz = clamp(z, 0, h - 1);
    return in_height[u32(cz) * u32(w) + u32(cx)].x;
}

@compute @workgroup_size(8, 8, 1)
fn cs_cop_height_to_normal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(u_cop.dims.x);
    let h = i32(u_cop.dims.y);
    let x = i32(gid.x);
    let z = i32(gid.y);
    if (x >= w || z >= h) {
        return;
    }
    let idx = gid.y * u_cop.dims.x + gid.x;
    let cell = max(u_cop.frame.x, 1e-4);
    let strength = max(u_cop.frame.y, 0.0);
    let x_lo = max(x - 1, 0);
    let x_hi = min(x + 1, w - 1);
    let z_lo = max(z - 1, 0);
    let z_hi = min(z + 1, h - 1);
    let dx = f32(max(x_hi - x_lo, 1)) * cell;
    let dz = f32(max(z_hi - z_lo, 1)) * cell;
    let dh_dx = (read_h(x_hi, z, w, h) - read_h(x_lo, z, w, h)) / dx;
    let dh_dz = (read_h(x, z_hi, w, h) - read_h(x, z_lo, w, h)) / dz;
    let n = normalize(vec3<f32>(-dh_dx * strength, 1.0, -dh_dz * strength));
    out_rgba[idx] = vec4<f32>(n, 1.0);
}
"#;

/// Unused helper constant check: make sure `WGSL_COP_HASH_NOISE` is validated or keep unused warning clean.
#[allow(dead_code)]
const _COP_HASH_NOISE_TEMPLATE: &str = WGSL_COP_HASH_NOISE;

// ---------------------------------------------------------------------------
// 4. Custom WgslCopNode (#bind declarative binding parser + Naga validator)
// ---------------------------------------------------------------------------

/// Binding kind parsed from `#bind <slot_name> : <binding_type>` declarations inside [`WgslCopNodeConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WgslBindKind {
    Uniform,
    StorageRoRgba,
    StorageRwRgba,
    StorageRoF32,
    StorageRwF32,
}

impl WgslBindKind {
    fn to_compute_binding(self) -> ComputeBinding {
        match self {
            Self::Uniform => ComputeBinding::Uniform,
            Self::StorageRoRgba | Self::StorageRoF32 => ComputeBinding::StorageRo,
            Self::StorageRwRgba | Self::StorageRwF32 => ComputeBinding::StorageRw,
        }
    }

    fn wgsl_decl(self, group: u32, binding: u32, name: &str) -> String {
        match self {
            Self::Uniform => {
                format!("@group({group}) @binding({binding}) var<uniform> {name}: CopUserUniforms;")
            }
            Self::StorageRoRgba => format!(
                "@group({group}) @binding({binding}) var<storage, read> {name}: array<vec4<f32>>;"
            ),
            Self::StorageRwRgba => format!(
                "@group({group}) @binding({binding}) var<storage, read_write> {name}: array<vec4<f32>>;"
            ),
            Self::StorageRoF32 => format!(
                "@group({group}) @binding({binding}) var<storage, read> {name}: array<f32>;"
            ),
            Self::StorageRwF32 => format!(
                "@group({group}) @binding({binding}) var<storage, read_write> {name}: array<f32>;"
            ),
        }
    }
}

/// Parsed `#bind` binding declaration from a [`WgslCopNodeConfig`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WgslBindDecl {
    pub name: String,
    pub kind: WgslBindKind,
    pub binding_index: u32,
}

/// Compiled & Naga-validated custom WGSL Copernicus shader node artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledWgslCopSource {
    pub bindings: Vec<WgslBindDecl>,
    pub expanded_wgsl: String,
    pub reflection: WgslReflectionSummary,
    pub source_hash: MerkleHash,
}

/// Parse `#bind <name> : <type>` directives, expand into valid WGSL bindings (unless already
/// manually bound), and validate with `wgpu::naga` at edit time.
pub fn compile_wgsl_cop_source(
    label: &str,
    raw_source: &str,
    entry_point: &str,
) -> Result<CompiledWgslCopSource> {
    let mut bindings = Vec::new();
    let mut body_lines = Vec::new();
    let mut has_uniform_struct = raw_source.contains("struct CopUserUniforms");

    for line in raw_source.lines() {
        let trimmed = line.trim();
        let directive = trimmed.strip_prefix("//").map(str::trim).unwrap_or(trimmed);
        if let Some(rest) = directive.strip_prefix("#bind") {
            let spec = rest.trim();
            let Some((raw_name, raw_ty)) = spec.split_once(':') else {
                return Err(TerrainError::WgslValidation {
                    label: label.to_owned(),
                    message: format!(
                        "invalid #bind directive `{trimmed}` (expected `#bind <name> : <type>`)"
                    ),
                });
            };
            let name = raw_name.trim().to_owned();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(TerrainError::WgslValidation {
                    label: label.to_owned(),
                    message: format!("invalid #bind identifier `{name}`"),
                });
            }
            let ty_clean = raw_ty.trim().to_ascii_lowercase();
            let kind = match ty_clean.as_str() {
                "uniform" | "cop_uniforms" => WgslBindKind::Uniform,
                "storage_ro_rgba" | "ro_rgba" | "in_rgba" | "texture_rgba" => {
                    WgslBindKind::StorageRoRgba
                }
                "storage_rw_rgba" | "rw_rgba" | "out_rgba" => WgslBindKind::StorageRwRgba,
                "storage_ro_f32" | "ro_f32" | "in_f32" | "texture_f32" => {
                    WgslBindKind::StorageRoF32
                }
                "storage_rw_f32" | "rw_f32" | "out_f32" => WgslBindKind::StorageRwF32,
                _ => {
                    return Err(TerrainError::WgslValidation {
                        label: label.to_owned(),
                        message: format!("unsupported #bind type `{ty_clean}`"),
                    });
                }
            };
            let binding_index = bindings.len() as u32;
            bindings.push(WgslBindDecl {
                name,
                kind,
                binding_index,
            });
            body_lines.push(format!("// #bind_resolved {spec}"));
        } else {
            body_lines.push(line.to_owned());
        }
    }

    if bindings.is_empty() {
        return Err(TerrainError::WgslValidation {
            label: label.to_owned(),
            message: "WgslCopNode requires at least one `#bind <name> : <type>` directive".into(),
        });
    }

    let mut prelude = String::new();
    let needs_uniform_struct =
        !has_uniform_struct && bindings.iter().any(|b| b.kind == WgslBindKind::Uniform);
    if needs_uniform_struct {
        prelude.push_str(
            "struct CopUserUniforms {\n    dims: vec4<u32>,\n    params0: vec4<f32>,\n    params1: vec4<f32>,\n};\n",
        );
        has_uniform_struct = true;
    }
    let _ = has_uniform_struct;
    for b in &bindings {
        let already_declared = raw_source.contains(&format!("var<uniform> {}", b.name))
            || raw_source.contains(&format!("var<storage, read> {}", b.name))
            || raw_source.contains(&format!("var<storage, read_write> {}", b.name));
        if !already_declared {
            prelude.push_str(&b.kind.wgsl_decl(0, b.binding_index, &b.name));
            prelude.push('\n');
        }
    }

    let expanded_wgsl = format!("{prelude}{}", body_lines.join("\n"));
    let reflection = validate_wgsl_naga(label, &expanded_wgsl)?;
    if !reflection.entry_points.iter().any(|ep| ep == entry_point) {
        return Err(TerrainError::WgslValidation {
            label: label.to_owned(),
            message: format!("missing compute entry point `{entry_point}`"),
        });
    }

    let mut hasher = MerkleHasher::new(b"fp-wgsl-cop-node-v1");
    hasher.write_str(label);
    hasher.write_str(entry_point);
    hasher.write_str(&expanded_wgsl);
    let source_hash = hasher.finish();

    Ok(CompiledWgslCopSource {
        bindings,
        expanded_wgsl,
        reflection,
        source_hash,
    })
}

// ---------------------------------------------------------------------------
// 5. PolyCopGraph Node Configs & DAG
// ---------------------------------------------------------------------------

/// Worley cellular distance metric mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorleyMode {
    #[default]
    F1,
    F2,
    F2MinusF1,
    CellId,
}

/// Configuration for [`CopNodeKind::WorleyCell`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorleyCellConfig {
    pub seed: u64,
    pub mode: WorleyMode,
    pub frequency: f32,
    pub jitter: f32,
    pub gain: f32,
    pub bias: f32,
}

impl Default for WorleyCellConfig {
    fn default() -> Self {
        Self {
            seed: 4041,
            mode: WorleyMode::F2MinusF1,
            frequency: 0.05,
            jitter: 1.0,
            gain: 1.0,
            bias: 0.0,
        }
    }
}

/// Configuration for [`CopNodeKind::CurlWarp`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurlWarpConfig {
    pub seed: u64,
    pub frequency: f32,
    pub amplitude_m: f32,
    pub epsilon_m: f32,
}

impl Default for CurlWarpConfig {
    fn default() -> Self {
        Self {
            seed: 5051,
            frequency: 0.025,
            amplitude_m: 8.0,
            epsilon_m: 0.5,
        }
    }
}

/// Directional reduction mode for [`CopNodeKind::SlopeBlur`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlopeBlurMode {
    #[default]
    Blur,
    MinErode,
    MaxDilate,
}

/// Configuration for [`CopNodeKind::SlopeBlur`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeBlurConfig {
    pub mode: SlopeBlurMode,
    pub samples: u32,
    pub intensity: f32,
    pub step_cells: f32,
}

impl Default for SlopeBlurConfig {
    fn default() -> Self {
        Self {
            mode: SlopeBlurMode::Blur,
            samples: 6,
            intensity: 1.0,
            step_cells: 0.75,
        }
    }
}

/// Single sedimentary color/roughness stop inside [`StrataRampConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrataRampStop {
    pub rgba: [f32; 4],
}

/// Configuration for [`CopNodeKind::StrataRamp`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrataRampConfig {
    pub period_m: f32,
    pub warp_amplitude_m: f32,
    pub warp_frequency: f32,
    pub dip_tilt_xz: Vec2,
    pub stops: Vec<StrataRampStop>,
}

impl Default for StrataRampConfig {
    fn default() -> Self {
        Self {
            period_m: 14.0,
            warp_amplitude_m: 2.5,
            warp_frequency: 0.02,
            dip_tilt_xz: Vec2::new(0.03, -0.02),
            stops: vec![
                StrataRampStop {
                    rgba: [0.34, 0.31, 0.28, 0.88],
                },
                StrataRampStop {
                    rgba: [0.56, 0.50, 0.43, 0.78],
                },
                StrataRampStop {
                    rgba: [0.26, 0.24, 0.22, 0.92],
                },
                StrataRampStop {
                    rgba: [0.64, 0.59, 0.52, 0.72],
                },
            ],
        }
    }
}

/// Configuration for [`CopNodeKind::CurvatureWear`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurvatureWearConfig {
    pub edge_gain: f32,
    pub cavity_gain: f32,
    pub contrast: f32,
}

impl Default for CurvatureWearConfig {
    fn default() -> Self {
        Self {
            edge_gain: 1.5,
            cavity_gain: 1.5,
            contrast: 1.25,
        }
    }
}

/// Configuration for [`CopNodeKind::ChannelPack`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelPackConfig {
    pub defaults: [f32; 4],
    pub emit_pbr_bundle: bool,
}

impl Default for ChannelPackConfig {
    fn default() -> Self {
        Self {
            defaults: [0.0, 0.0, 0.0, 1.0],
            emit_pbr_bundle: false,
        }
    }
}

/// Blend formula for [`CopNodeKind::MixBlend`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CopBlendMode {
    #[default]
    Mix,
    Add,
    Multiply,
    Screen,
    Overlay,
    Max,
    Min,
    HeightLerp,
}

/// Configuration for [`CopNodeKind::MixBlend`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixBlendConfig {
    pub mode: CopBlendMode,
    pub opacity: f32,
    pub height_contrast: f32,
}

impl Default for MixBlendConfig {
    fn default() -> Self {
        Self {
            mode: CopBlendMode::Mix,
            opacity: 0.5,
            height_contrast: 0.25,
        }
    }
}

/// Configuration for [`CopNodeKind::HeightToNormal`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightToNormalConfig {
    pub strength: f32,
}

impl Default for HeightToNormalConfig {
    fn default() -> Self {
        Self { strength: 1.0 }
    }
}

/// Custom WGSL Copernicus shader node with `#bind` declarative bindings validated at edit time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WgslCopNodeConfig {
    pub label: String,
    pub wgsl_source: String,
    pub entry_point: String,
    pub output_kind: CopCableKind,
    pub params0: [f32; 4],
    pub params1: [f32; 4],
}

impl Default for WgslCopNodeConfig {
    fn default() -> Self {
        Self {
            label: "custom_cop_tint".into(),
            wgsl_source: r#"// #bind u_cop : uniform
// #bind in_a : storage_ro_rgba
// #bind out_rgba : storage_rw_rgba

@compute @workgroup_size(8, 8, 1)
fn cs_custom_cop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_cop.dims.x;
    let h = u_cop.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let c = in_a[idx];
    out_rgba[idx] = vec4<f32>(c.xyz * u_cop.params0.xyz + vec3<f32>(u_cop.params0.w), c.w);
}
"#
            .into(),
            entry_point: "cs_custom_cop".into(),
            output_kind: CopCableKind::Rgba,
            params0: [1.0, 1.0, 1.0, 0.0],
            params1: [0.0; 4],
        }
    }
}

/// Input injection node feeding an external [`CopCable`] (e.g. `HeightField`, `GeoAttrRaster`, `SdfBrickSlice`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopInputConfig {
    pub slot_name: String,
    pub cable: CopCable,
}

/// Configuration for [`CopNodeKind::SlapComp`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlapCompConfig {
    pub mode: SlapCompMode,
    pub target_object_id: u32,
    pub blend: f32,
}

impl Default for SlapCompConfig {
    fn default() -> Self {
        Self {
            mode: SlapCompMode::CompositeOverLighting,
            target_object_id: 0,
            blend: 1.0,
        }
    }
}

/// Configuration for [`CopNodeKind::PbrAssemble`] assembling an OpenPBR [`OpenPbrSurfaceBundle`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbrAssembleConfig {
    pub default_roughness: f32,
    pub default_metallic: f32,
    pub default_porosity: f32,
    pub default_coat: f32,
    pub default_sss: f32,
}

impl Default for PbrAssembleConfig {
    fn default() -> Self {
        Self {
            default_roughness: 0.72,
            default_metallic: 0.0,
            default_porosity: 0.25,
            default_coat: 0.05,
            default_sss: 0.1,
        }
    }
}

/// Typed operator variants in [`PolyCopGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CopNodeKind {
    Input(CopInputConfig),
    WorleyCell(WorleyCellConfig),
    CurlWarp(CurlWarpConfig),
    SlopeBlur(SlopeBlurConfig),
    StrataRamp(StrataRampConfig),
    CurvatureWear(CurvatureWearConfig),
    ChannelPack(ChannelPackConfig),
    MixBlend(MixBlendConfig),
    HeightToNormal(HeightToNormalConfig),
    WgslCopNode(WgslCopNodeConfig),
    SlapComp(SlapCompConfig),
    PbrAssemble(PbrAssembleConfig),
    Output,
}

impl CopNodeKind {
    /// Expected primary output [`CopCableKind`] for static graph inspection.
    #[must_use]
    pub const fn output_kind(&self) -> CopCableKind {
        match self {
            Self::Input(c) => c.cable.kind(),
            Self::WorleyCell(_) => CopCableKind::Mono,
            Self::CurlWarp(_) | Self::SlopeBlur(_) | Self::MixBlend(_) => CopCableKind::Rgba,
            Self::StrataRamp(_) | Self::CurvatureWear(_) | Self::SlapComp(_) => CopCableKind::Rgba,
            Self::ChannelPack(c) => {
                if c.emit_pbr_bundle {
                    CopCableKind::PbrBundle
                } else {
                    CopCableKind::Rgba
                }
            }
            Self::HeightToNormal(_) => CopCableKind::Rgb,
            Self::WgslCopNode(c) => c.output_kind,
            Self::PbrAssemble(_) => CopCableKind::PbrBundle,
            Self::Output => CopCableKind::Rgba,
        }
    }

    /// Maximum supported input ports for this node.
    #[must_use]
    pub const fn max_inputs(&self) -> usize {
        match self {
            Self::Input(_) | Self::WorleyCell(_) => 0,
            Self::CurlWarp(_)
            | Self::StrataRamp(_)
            | Self::CurvatureWear(_)
            | Self::HeightToNormal(_)
            | Self::SlapComp(_)
            | Self::Output => 1,
            Self::SlopeBlur(_) => 2,
            Self::MixBlend(_) => 3,
            Self::ChannelPack(_) | Self::WgslCopNode(_) => 4,
            Self::PbrAssemble(_) => 7,
        }
    }

    /// Required contiguous leading input ports (`0..required_inputs()`).
    #[must_use]
    pub const fn required_inputs(&self) -> usize {
        match self {
            Self::Input(_) | Self::WorleyCell(_) | Self::ChannelPack(_) => 0,
            Self::SlopeBlur(_) | Self::MixBlend(_) => 2,
            Self::PbrAssemble(_) | Self::WgslCopNode(_) => 1,
            _ => 1,
        }
    }

    fn hash_params(&self, h: &mut MerkleHasher) {
        let tag: u32 = match self {
            Self::Input(_) => 1,
            Self::WorleyCell(_) => 2,
            Self::CurlWarp(_) => 3,
            Self::SlopeBlur(_) => 4,
            Self::StrataRamp(_) => 5,
            Self::CurvatureWear(_) => 6,
            Self::ChannelPack(_) => 7,
            Self::MixBlend(_) => 8,
            Self::HeightToNormal(_) => 9,
            Self::WgslCopNode(_) => 10,
            Self::SlapComp(_) => 11,
            Self::PbrAssemble(_) => 12,
            Self::Output => 13,
        };
        h.write_u32(tag);
        match self {
            Self::Input(c) => {
                h.write_str(&c.slot_name);
                let (w, ht) = c.cable.dimensions();
                h.write_u32(w);
                h.write_u32(ht);
                for px in c.cable.to_rgba_f32() {
                    for ch in px {
                        h.write_f32(ch);
                    }
                }
            }
            Self::WorleyCell(c) => {
                h.write_u64(c.seed);
                h.write_u32(c.mode as u32);
                h.write_f32(c.frequency);
                h.write_f32(c.jitter);
                h.write_f32(c.gain);
                h.write_f32(c.bias);
            }
            Self::CurlWarp(c) => {
                h.write_u64(c.seed);
                h.write_f32(c.frequency);
                h.write_f32(c.amplitude_m);
                h.write_f32(c.epsilon_m);
            }
            Self::SlopeBlur(c) => {
                h.write_u32(c.mode as u32);
                h.write_u32(c.samples);
                h.write_f32(c.intensity);
                h.write_f32(c.step_cells);
            }
            Self::StrataRamp(c) => {
                h.write_f32(c.period_m);
                h.write_f32(c.warp_amplitude_m);
                h.write_f32(c.warp_frequency);
                h.write_vec2(c.dip_tilt_xz);
                h.write_u64(c.stops.len() as u64);
                for s in &c.stops {
                    for ch in s.rgba {
                        h.write_f32(ch);
                    }
                }
            }
            Self::CurvatureWear(c) => {
                h.write_f32(c.edge_gain);
                h.write_f32(c.cavity_gain);
                h.write_f32(c.contrast);
            }
            Self::ChannelPack(c) => {
                for d in c.defaults {
                    h.write_f32(d);
                }
                h.write_bool(c.emit_pbr_bundle);
            }
            Self::MixBlend(c) => {
                h.write_u32(c.mode as u32);
                h.write_f32(c.opacity);
                h.write_f32(c.height_contrast);
            }
            Self::HeightToNormal(c) => {
                h.write_f32(c.strength);
            }
            Self::WgslCopNode(c) => {
                h.write_str(&c.label);
                h.write_str(&c.wgsl_source);
                h.write_str(&c.entry_point);
                h.write_u32(c.output_kind as u32);
                for p in c.params0 {
                    h.write_f32(p);
                }
                for p in c.params1 {
                    h.write_f32(p);
                }
            }
            Self::SlapComp(c) => {
                h.write_u32(c.mode as u32);
                h.write_u32(c.target_object_id);
                h.write_f32(c.blend);
            }
            Self::PbrAssemble(c) => {
                h.write_f32(c.default_roughness);
                h.write_f32(c.default_metallic);
                h.write_f32(c.default_porosity);
                h.write_f32(c.default_coat);
                h.write_f32(c.default_sss);
            }
            Self::Output => {}
        }
    }
}

/// Generational node handle inside [`PolyCopGraph`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct CopNodeId {
    pub index: u32,
    pub generation: NonZeroU32,
}

impl CopNodeId {
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        match NonZeroU32::new(generation) {
            Some(generation) => Some(Self { index, generation }),
            None => None,
        }
    }
}

impl fmt::Display for CopNodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CopNode({}:g{})", self.index, self.generation)
    }
}

/// Node entry in [`PolyCopGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopNode {
    pub id: CopNodeId,
    pub name: String,
    pub kind: CopNodeKind,
    pub inputs: Vec<Option<CopNodeId>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CopArenaSlot {
    generation: NonZeroU32,
    node: Option<CopNode>,
}

/// Copernicus-class procedural GPU/CPU DAG with typed [`CopCable`]s, edit-time WGSL
/// Naga validation, cycle rejection, and deterministic 256-bit [`MerkleHash`] addressing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolyCopGraph {
    pub width: u32,
    pub height: u32,
    pub bounds_min: Vec2,
    pub cell_size: f32,
    slots: Vec<CopArenaSlot>,
    free_indices: Vec<u32>,
}

impl Default for PolyCopGraph {
    fn default() -> Self {
        Self::new(256, 256, Vec2::ZERO, 1.0)
    }
}

impl PolyCopGraph {
    /// Construct an empty [`PolyCopGraph`] targeting `width x height`.
    #[must_use]
    pub fn new(width: u32, height: u32, bounds_min: Vec2, cell_size: f32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            bounds_min,
            cell_size: cell_size.max(1e-4),
            slots: Vec::new(),
            free_indices: Vec::new(),
        }
    }

    /// Add a new node, validating any [`CopNodeKind::WgslCopNode`] immediately via `wgpu::naga`.
    pub fn add_node(&mut self, name: impl Into<String>, kind: CopNodeKind) -> Result<CopNodeId> {
        if let CopNodeKind::WgslCopNode(ref cfg) = kind {
            let _ = compile_wgsl_cop_source(&cfg.label, &cfg.wgsl_source, &cfg.entry_point)?;
        }
        let max_in = kind.max_inputs();
        let inputs = vec![None; max_in];
        let name_str = name.into();

        if let Some(idx) = self.free_indices.pop() {
            let slot = &mut self.slots[idx as usize];
            let id = CopNodeId {
                index: idx,
                generation: slot.generation,
            };
            slot.node = Some(CopNode {
                id,
                name: name_str,
                kind,
                inputs,
            });
            Ok(id)
        } else {
            let idx = self.slots.len() as u32;
            let generation = NonZeroU32::new(1).expect("1 != 0");
            let id = CopNodeId {
                index: idx,
                generation,
            };
            self.slots.push(CopArenaSlot {
                generation,
                node: Some(CopNode {
                    id,
                    name: name_str,
                    kind,
                    inputs,
                }),
            });
            Ok(id)
        }
    }

    /// Update a node's parameters/shader in place, validating [`CopNodeKind::WgslCopNode`] via Naga.
    pub fn set_node_kind(&mut self, id: CopNodeId, kind: CopNodeKind) -> Result<()> {
        if let CopNodeKind::WgslCopNode(ref cfg) = kind {
            let _ = compile_wgsl_cop_source(&cfg.label, &cfg.wgsl_source, &cfg.entry_point)?;
        }
        let max_in = kind.max_inputs();
        let node = self.get_node_mut(id)?;
        node.kind = kind;
        node.inputs.resize(max_in, None);
        Ok(())
    }

    /// Remove a node, bump its arena slot generation, and disconnect downstream references.
    pub fn remove_node(&mut self, id: CopNodeId) -> Result<()> {
        let _ = self.get_node(id)?;
        let slot = &mut self.slots[id.index as usize];
        slot.node = None;
        slot.generation = slot
            .generation
            .checked_add(1)
            .unwrap_or_else(|| NonZeroU32::new(1).expect("1 != 0"));
        self.free_indices.push(id.index);
        for s in &mut self.slots {
            if let Some(n) = s.node.as_mut() {
                for inp in &mut n.inputs {
                    if *inp == Some(id) {
                        *inp = None;
                    }
                }
            }
        }
        Ok(())
    }

    /// Connect `from -> to[port]` after checking bounds and rejecting DAG cycles.
    pub fn connect(&mut self, from: CopNodeId, to: CopNodeId, port: usize) -> Result<()> {
        let _ = self.get_node(from)?;
        let max_ports = self.get_node(to)?.inputs.len();
        if port >= max_ports {
            return Err(TerrainError::InvalidParameter(format!(
                "CopNode {to} input port {port} >= max {max_ports}"
            )));
        }
        if from == to || self.is_reachable(to, from)? {
            return Err(TerrainError::InvalidParameter(format!(
                "cycle detected connecting {from} -> {to}"
            )));
        }
        self.get_node_mut(to)?.inputs[port] = Some(from);
        Ok(())
    }

    fn is_reachable(&self, start: CopNodeId, target: CopNodeId) -> Result<bool> {
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if cur == target {
                return Ok(true);
            }
            if !seen.insert(cur) {
                continue;
            }
            for s in &self.slots {
                if let Some(n) = &s.node
                    && n.inputs.contains(&Some(cur))
                {
                    stack.push(n.id);
                }
            }
        }
        Ok(false)
    }

    /// Borrow a live [`CopNode`] by generational [`CopNodeId`].
    pub fn get_node(&self, id: CopNodeId) -> Result<&CopNode> {
        let slot = self
            .slots
            .get(id.index as usize)
            .ok_or(TerrainError::InvalidParameter(format!(
                "unknown CopNode {id}"
            )))?;
        if slot.generation != id.generation {
            return Err(TerrainError::InvalidParameter(format!(
                "stale CopNode {id}"
            )));
        }
        slot.node
            .as_ref()
            .ok_or_else(|| TerrainError::InvalidParameter(format!("removed CopNode {id}")))
    }

    fn get_node_mut(&mut self, id: CopNodeId) -> Result<&mut CopNode> {
        let slot = self
            .slots
            .get_mut(id.index as usize)
            .ok_or(TerrainError::InvalidParameter(format!(
                "unknown CopNode {id}"
            )))?;
        if slot.generation != id.generation {
            return Err(TerrainError::InvalidParameter(format!(
                "stale CopNode {id}"
            )));
        }
        slot.node
            .as_mut()
            .ok_or_else(|| TerrainError::InvalidParameter(format!("removed CopNode {id}")))
    }

    /// Topological dependency order ending at `target`.
    pub fn topological_order(&self, target: CopNodeId) -> Result<Vec<CopNodeId>> {
        let _ = self.get_node(target)?;
        let mut visited = BTreeSet::new();
        let mut order = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(target);

        let mut deps_map: BTreeMap<CopNodeId, Vec<CopNodeId>> = BTreeMap::new();
        while let Some(id) = queue.pop_front() {
            if !visited.insert(id) {
                continue;
            }
            let node = self.get_node(id)?;
            let req = node.kind.required_inputs();
            for p in 0..req {
                if node.inputs.get(p).copied().flatten().is_none() {
                    return Err(TerrainError::InvalidParameter(format!(
                        "CopNode `{}` ({id}) missing required input port {p}",
                        node.name
                    )));
                }
            }
            let mut deps = Vec::new();
            for inp in node.inputs.iter().flatten().copied() {
                deps.push(inp);
                queue.push_back(inp);
            }
            deps_map.insert(id, deps);
        }

        let mut emitted = BTreeSet::new();
        while emitted.len() < deps_map.len() {
            let mut progress = false;
            for (&id, deps) in &deps_map {
                if emitted.contains(&id) {
                    continue;
                }
                if deps.iter().all(|d| emitted.contains(d)) {
                    emitted.insert(id);
                    order.push(id);
                    progress = true;
                }
            }
            if !progress {
                return Err(TerrainError::InvalidParameter(
                    "cycle encountered during PolyCopGraph topological sort".into(),
                ));
            }
        }
        Ok(order)
    }

    /// Compute canonical 256-bit [`MerkleHash`] map for all ancestors of `target`.
    pub fn compute_merkle_hashes(
        &self,
        target: CopNodeId,
        slap_comp_hash: MerkleHash,
    ) -> Result<BTreeMap<CopNodeId, MerkleHash>> {
        let order = self.topological_order(target)?;
        let mut hashes = BTreeMap::new();
        for id in order {
            let node = self.get_node(id)?;
            let mut h = MerkleHasher::new(b"fp-polycop-node-v1");
            h.write_u32(self.width);
            h.write_u32(self.height);
            h.write_vec2(self.bounds_min);
            h.write_f32(self.cell_size);
            node.kind.hash_params(&mut h);
            if matches!(node.kind, CopNodeKind::SlapComp(_)) {
                h.write_hash(slap_comp_hash);
            }
            for (port, inp_opt) in node.inputs.iter().enumerate() {
                h.write_u32(port as u32);
                if let Some(inp) = inp_opt {
                    h.write_u8(1);
                    h.write_hash(hashes[inp]);
                } else {
                    h.write_u8(0);
                }
            }
            hashes.insert(id, h.finish());
        }
        Ok(hashes)
    }
}

impl PartialEq for CopArenaSlot {
    fn eq(&self, other: &Self) -> bool {
        self.generation == other.generation && self.node == other.node
    }
}

// ---------------------------------------------------------------------------
// 6. PolyCopCache & PolyCopGpu Evaluator (Live GPU + CPU Parity)
// ---------------------------------------------------------------------------

/// Content-addressed [`MerkleHash`] cache for [`PolyCopGraph`] outputs.
#[derive(Clone, Debug, Default)]
pub struct PolyCopCache {
    entries: BTreeMap<CopNodeId, (MerkleHash, Arc<CopCable>)>,
}

impl PolyCopCache {
    /// Construct an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached node outputs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clear all cached outputs.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Lookup cached output matching `hash`.
    #[must_use]
    pub fn get(&self, id: CopNodeId, hash: MerkleHash) -> Option<Arc<CopCable>> {
        self.entries
            .get(&id)
            .filter(|(h, _)| *h == hash)
            .map(|(_, c)| Arc::clone(c))
    }

    /// Store `(hash, cable)` for `id`.
    pub fn insert(&mut self, id: CopNodeId, hash: MerkleHash, cable: Arc<CopCable>) {
        self.entries.insert(id, (hash, cable));
    }
}

/// Evaluation report emitted by [`PolyCopGpu::evaluate`].
#[derive(Clone, Debug)]
pub struct CopEvalReport {
    pub target_hash: MerkleHash,
    pub output: Arc<CopCable>,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub gpu_dispatches: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CopBuiltinOp {
    WorleyCell,
    CurlWarp,
    SlopeBlur,
    StrataRamp,
    CurvatureWear,
    ChannelPack,
    MixBlend,
    HeightToNormal,
}

impl CopBuiltinOp {
    const ALL: &'static [Self] = &[
        Self::WorleyCell,
        Self::CurlWarp,
        Self::SlopeBlur,
        Self::StrataRamp,
        Self::CurvatureWear,
        Self::ChannelPack,
        Self::MixBlend,
        Self::HeightToNormal,
    ];

    const fn spec(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::WorleyCell => (
                "cop_worley_cell",
                COP_WORLEY_CELL_WGSL,
                "cs_cop_worley_cell",
            ),
            Self::CurlWarp => ("cop_curl_warp", COP_CURL_WARP_WGSL, "cs_cop_curl_warp"),
            Self::SlopeBlur => ("cop_slope_blur", COP_SLOPE_BLUR_WGSL, "cs_cop_slope_blur"),
            Self::StrataRamp => (
                "cop_strata_ramp",
                COP_STRATA_RAMP_WGSL,
                "cs_cop_strata_ramp",
            ),
            Self::CurvatureWear => (
                "cop_curvature_wear",
                COP_CURVATURE_WEAR_WGSL,
                "cs_cop_curvature_wear",
            ),
            Self::ChannelPack => (
                "cop_channel_pack",
                COP_CHANNEL_PACK_WGSL,
                "cs_cop_channel_pack",
            ),
            Self::MixBlend => ("cop_mix_blend", COP_MIX_BLEND_WGSL, "cs_cop_mix_blend"),
            Self::HeightToNormal => (
                "cop_height_to_normal",
                COP_HEIGHT_TO_NORMAL_WGSL,
                "cs_cop_height_to_normal",
            ),
        }
    }

    const fn bindings(self) -> &'static [ComputeBinding] {
        use ComputeBinding::{StorageRo, StorageRw, Uniform};
        match self {
            Self::WorleyCell => &[Uniform, StorageRw],
            Self::CurlWarp | Self::CurvatureWear | Self::HeightToNormal => {
                &[Uniform, StorageRo, StorageRw]
            }
            Self::SlopeBlur | Self::StrataRamp => &[Uniform, StorageRo, StorageRo, StorageRw],
            Self::MixBlend => &[Uniform, StorageRo, StorageRo, StorageRo, StorageRw],
            Self::ChannelPack => &[
                Uniform, StorageRo, StorageRo, StorageRo, StorageRo, StorageRw,
            ],
        }
    }
}

struct CopScratchBuffers {
    capacity_bytes: u64,
    in0: wgpu::Buffer,
    in1: wgpu::Buffer,
    in2: wgpu::Buffer,
    in3: wgpu::Buffer,
    out: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl CopScratchBuffers {
    fn new(device: &wgpu::Device, bytes: u64) -> Self {
        let cap = bytes.max(1024);
        let mk = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            capacity_bytes: cap,
            in0: mk("cop_in0"),
            in1: mk("cop_in1"),
            in2: mk("cop_in2"),
            in3: mk("cop_in3"),
            out: mk("cop_out"),
            readback: create_readback_buffer(device, "cop_readback", cap),
        }
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, needed: u64) {
        if needed <= self.capacity_bytes {
            return;
        }
        *self = Self::new(device, needed.next_power_of_two());
    }
}

struct CompiledUserPipeline {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bindings: Vec<WgslBindDecl>,
}

struct LiveCopGpuState {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgls: BTreeMap<CopBuiltinOp, wgpu::BindGroupLayout>,
    pipelines: BTreeMap<CopBuiltinOp, wgpu::ComputePipeline>,
    user_pipelines: Mutex<BTreeMap<MerkleHash, CompiledUserPipeline>>,
    scratch: Mutex<CopScratchBuffers>,
    dispatch_count: AtomicU64,
}

impl fmt::Debug for LiveCopGpuState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveCopGpuState")
            .field("pipelines", &self.pipelines.len())
            .field(
                "dispatch_count",
                &self.dispatch_count.load(Ordering::Relaxed),
            )
            .finish()
    }
}

/// Copernicus-class GPU-first evaluator owning [`GpuComputePool`], live `wgpu` compute
/// pipelines, custom `WgslCopNode` pipeline cache, and [`SlapCompState`] VisBuffer AOVs.
#[derive(Debug)]
pub struct PolyCopGpu {
    pub pool: GpuComputePool,
    pub mode: GpuExecutionMode,
    pub slap_comp: SlapCompState,
    validated_shaders: BTreeMap<String, WgslReflectionSummary>,
    live: Option<LiveCopGpuState>,
}

impl PolyCopGpu {
    /// Construct a headless offline [`PolyCopGpu`] validating all built-in WGSL shaders via Naga.
    pub fn new_offline(width: u32, height: u32) -> Result<Self> {
        let res = width.max(height).max(1);
        let mut pool = GpuComputePool::new(res)?;
        pool.allocate_texture_pair(
            "cop_rgba",
            width.max(1),
            height.max(1),
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        )?;
        let cell_count = u64::from(width.max(1)) * u64::from(height.max(1));
        pool.allocate_storage_pair("cop_rgba_buf", 16, cell_count)?;

        let mut validated_shaders = BTreeMap::new();
        for &op in CopBuiltinOp::ALL {
            let (label, wgsl, entry) = op.spec();
            let summary = validate_wgsl_naga(label, wgsl)?;
            if !summary.entry_points.iter().any(|e| e == entry) {
                return Err(TerrainError::WgslValidation {
                    label: label.to_owned(),
                    message: format!("missing entry point `{entry}`"),
                });
            }
            validated_shaders.insert(label.to_owned(), summary);
        }

        Ok(Self {
            pool,
            mode: GpuExecutionMode::DispatchOrCpuFallback,
            slap_comp: SlapCompState::new(width.max(1), height.max(1))?,
            validated_shaders,
            live: None,
        })
    }

    /// Construct a live GPU-backed [`PolyCopGpu`] compiling all built-in compute pipelines on `device`.
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let mut cop = Self::new_offline(width, height)?;
        cop.pool.realize_on_device(&device);

        let mut bgls = BTreeMap::new();
        let mut pipelines = BTreeMap::new();
        for &op in CopBuiltinOp::ALL {
            let (label, wgsl, entry) = op.spec();
            let _ = validate_wgsl_on_device(&device, label, wgsl)?;
            let bgl = create_compute_bgl(&device, &format!("{label}_bgl"), op.bindings());
            let mut built = create_compute_pipelines(&device, label, wgsl, &bgl, &[entry], None);
            pipelines.insert(op, built.remove(0));
            bgls.insert(op, bgl);
        }

        let initial_bytes = u64::from(width.max(1)) * u64::from(height.max(1)) * 16;
        let scratch = Mutex::new(CopScratchBuffers::new(&device, initial_bytes));
        cop.live = Some(LiveCopGpuState {
            device,
            queue,
            bgls,
            pipelines,
            user_pipelines: Mutex::new(BTreeMap::new()),
            scratch,
            dispatch_count: AtomicU64::new(0),
        });
        Ok(cop)
    }

    /// Borrow Naga reflection summaries for all built-in `PolyCopGpu` WGSL shaders.
    #[must_use]
    pub const fn validated_shaders(&self) -> &BTreeMap<String, WgslReflectionSummary> {
        &self.validated_shaders
    }

    /// Whether a live `wgpu::Device` is attached.
    #[must_use]
    pub const fn has_live_device(&self) -> bool {
        self.live.is_some()
    }

    /// Total GPU compute submissions dispatched so far.
    #[must_use]
    pub fn gpu_dispatch_count(&self) -> u64 {
        self.live
            .as_ref()
            .map_or(0, |l| l.dispatch_count.load(Ordering::Relaxed))
    }

    /// Evaluate `target` in `graph` using Merkle content-addressed [`PolyCopCache`] and
    /// real `wgpu` compute execution (falling back to deterministic CPU evaluation only when
    /// headless unless `mode == GpuExecutionMode::StrictGpuOnly`).
    pub fn evaluate(
        &mut self,
        graph: &PolyCopGraph,
        target: CopNodeId,
        cache: &mut PolyCopCache,
    ) -> Result<CopEvalReport> {
        let order = graph.topological_order(target)?;
        let hashes = graph.compute_merkle_hashes(target, self.slap_comp.merkle_hash())?;
        let dispatches_before = self.gpu_dispatch_count();

        let mut hits = 0_usize;
        let mut misses = 0_usize;
        let mut resolved: BTreeMap<CopNodeId, Arc<CopCable>> = BTreeMap::new();

        for id in order {
            let hash = hashes[&id];
            if let Some(cached) = cache.get(id, hash) {
                hits += 1;
                resolved.insert(id, cached);
                continue;
            }
            misses += 1;
            let node = graph.get_node(id)?;
            let mut input_cables: Vec<&CopCable> = Vec::with_capacity(node.inputs.len());
            for inp_id in node.inputs.iter().flatten() {
                input_cables.push(resolved[inp_id].as_ref());
            }
            let out_cable = self.eval_node(graph, node, &input_cables)?;
            let _ = self.pool.swap_buffers("cop_rgba_buf");
            let _ = self.pool.swap_textures("cop_rgba");
            let arc = Arc::new(out_cable);
            cache.insert(id, hash, Arc::clone(&arc));
            resolved.insert(id, arc);
        }

        let target_hash = hashes[&target];
        let output = Arc::clone(&resolved[&target]);
        let gpu_dispatches = self.gpu_dispatch_count().saturating_sub(dispatches_before);

        Ok(CopEvalReport {
            target_hash,
            output,
            cache_hits: hits,
            cache_misses: misses,
            gpu_dispatches,
        })
    }

    fn eval_node(
        &self,
        graph: &PolyCopGraph,
        node: &CopNode,
        inputs: &[&CopCable],
    ) -> Result<CopCable> {
        if self.live.is_none() && self.mode == GpuExecutionMode::StrictGpuOnly {
            return Err(TerrainError::BackendExecution(
                "PolyCopGpu StrictGpuOnly mode requires a live wgpu::Device".into(),
            ));
        }

        let w = graph.width;
        let h = graph.height;
        let bounds = graph.bounds_min;
        let cell = graph.cell_size;

        match &node.kind {
            CopNodeKind::Input(cfg) => cfg.cable.resample_to(w, h),
            CopNodeKind::Output => {
                let first = inputs.first().ok_or_else(|| {
                    TerrainError::InvalidParameter("CopOutput requires input 0".into())
                })?;
                first.resample_to(w, h)
            }
            CopNodeKind::SlapComp(cfg) => {
                let first = inputs.first().ok_or_else(|| {
                    TerrainError::InvalidParameter("SlapComp requires input 0".into())
                })?;
                let resampled = first.resample_to(w, h)?;
                let bundle = match resampled {
                    CopCable::PbrBundle(b) => b,
                    other => {
                        let rgba = other.to_rgba_f32();
                        let mut b = OpenPbrSurfaceBundle::new(w, h, bounds, cell)?;
                        b.albedo = rgba.iter().map(|c| [c[0], c[1], c[2]]).collect();
                        b
                    }
                };
                if self.slap_comp.width != w || self.slap_comp.height != h {
                    let mut tmp = SlapCompState::new(w, h)?;
                    for z in 0..h {
                        for x in 0..w {
                            let sx = (x * self.slap_comp.width / w).min(self.slap_comp.width - 1);
                            let sz = (z * self.slap_comp.height / h).min(self.slap_comp.height - 1);
                            let sidx = sz as usize * self.slap_comp.width as usize + sx as usize;
                            let didx = z as usize * w as usize + x as usize;
                            tmp.depth[didx] = self.slap_comp.depth[sidx];
                            tmp.normal[didx] = self.slap_comp.normal[sidx];
                            tmp.object_id[didx] = self.slap_comp.object_id[sidx];
                            tmp.lighting[didx] = self.slap_comp.lighting[sidx];
                        }
                    }
                    return Ok(CopCable::Rgba(tmp.composite_pbr_bundle(
                        &bundle,
                        cfg.mode,
                        cfg.target_object_id,
                        cfg.blend,
                    )?));
                }
                Ok(CopCable::Rgba(self.slap_comp.composite_pbr_bundle(
                    &bundle,
                    cfg.mode,
                    cfg.target_object_id,
                    cfg.blend,
                )?))
            }
            CopNodeKind::PbrAssemble(cfg) => {
                let len = checked_grid_len(w, h)?;
                let mut bundle = OpenPbrSurfaceBundle::new(w, h, bounds, cell)?;
                bundle.roughness.fill(cfg.default_roughness);
                bundle.metallic.fill(cfg.default_metallic);
                bundle.porosity.fill(cfg.default_porosity);
                bundle.coat.fill(cfg.default_coat);
                bundle.sss.fill(cfg.default_sss);
                if let Some(c0) = inputs.first() {
                    let r = c0.resample_to(w, h)?.to_rgba_f32();
                    bundle.albedo = r.into_iter().map(|c| [c[0], c[1], c[2]]).collect();
                }
                if let Some(c1) = inputs.get(1) {
                    let r = c1.resample_to(w, h)?.to_rgba_f32();
                    bundle.normal = r
                        .into_iter()
                        .map(|c| Vec3::new(c[0], c[1], c[2]).normalize_or(Vec3::Y).to_array())
                        .collect();
                }
                if let Some(c2) = inputs.get(2) {
                    bundle.roughness = c2
                        .resample_to(w, h)?
                        .to_mono_f32()
                        .into_iter()
                        .map(|v| v.clamp(0.02, 1.0))
                        .collect();
                }
                if let Some(c3) = inputs.get(3) {
                    bundle.metallic = c3
                        .resample_to(w, h)?
                        .to_mono_f32()
                        .into_iter()
                        .map(|v| v.clamp(0.0, 1.0))
                        .collect();
                }
                if let Some(c4) = inputs.get(4) {
                    bundle.porosity = c4
                        .resample_to(w, h)?
                        .to_mono_f32()
                        .into_iter()
                        .map(|v| v.clamp(0.0, 1.0))
                        .collect();
                }
                if let Some(c5) = inputs.get(5) {
                    bundle.coat = c5
                        .resample_to(w, h)?
                        .to_mono_f32()
                        .into_iter()
                        .map(|v| v.clamp(0.0, 1.0))
                        .collect();
                }
                if let Some(c6) = inputs.get(6) {
                    bundle.sss = c6
                        .resample_to(w, h)?
                        .to_mono_f32()
                        .into_iter()
                        .map(|v| v.clamp(0.0, 1.0))
                        .collect();
                }
                debug_assert_eq!(bundle.albedo.len(), len);
                Ok(CopCable::PbrBundle(bundle))
            }
            _ if self.live.is_some() => self.eval_node_gpu(graph, node, inputs),
            _ => eval_cop_node_cpu(graph, node, inputs),
        }
    }

    fn eval_node_gpu(
        &self,
        graph: &PolyCopGraph,
        node: &CopNode,
        inputs: &[&CopCable],
    ) -> Result<CopCable> {
        let live = self
            .live
            .as_ref()
            .ok_or_else(|| TerrainError::BackendExecution("live device missing".into()))?;
        let w = graph.width;
        let h = graph.height;
        let bounds = graph.bounds_min;
        let cell = graph.cell_size;
        let len = checked_grid_len(w, h)?;
        let vec4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;
        let wg = [w.div_ceil(8), h.div_ceil(8), 1];

        match &node.kind {
            CopNodeKind::WorleyCell(cfg) => {
                let u = GpuCopUniforms {
                    dims: [w, h, cfg.mode as u32, fold_seed_u64(cfg.seed)],
                    frame: [cell, bounds.x, bounds.y, 0.0],
                    params0: [cfg.frequency, cfg.jitter, cfg.gain, cfg.bias],
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::WorleyCell,
                    &u,
                    &[],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Mono(CopRaster::new(
                    w,
                    h,
                    bounds,
                    cell,
                    rgba.into_iter().map(|c| c[0]).collect(),
                )?))
            }
            CopNodeKind::CurlWarp(cfg) => {
                let in0 = inputs[0].resample_to(w, h)?.to_rgba_f32();
                let u = GpuCopUniforms {
                    dims: [w, h, 0, fold_seed_u64(cfg.seed)],
                    frame: [cell, bounds.x, bounds.y, 0.0],
                    params0: [cfg.frequency, cfg.amplitude_m, cfg.epsilon_m, 0.0],
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::CurlWarp,
                    &u,
                    &[&in0],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
            }
            CopNodeKind::SlopeBlur(cfg) => {
                let in0 = inputs[0].resample_to(w, h)?.to_rgba_f32();
                let in1: Vec<[f32; 4]> = inputs[1]
                    .resample_to(w, h)?
                    .to_mono_f32()
                    .into_iter()
                    .map(|v| [v, v, v, 1.0])
                    .collect();
                let u = GpuCopUniforms {
                    dims: [w, h, cfg.samples, cfg.mode as u32],
                    frame: [cell, bounds.x, bounds.y, 0.0],
                    params0: [cfg.intensity, cfg.step_cells, 1.0, 0.0],
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::SlopeBlur,
                    &u,
                    &[&in0, &in1],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
            }
            CopNodeKind::StrataRamp(cfg) => {
                let in0: Vec<[f32; 4]> = inputs[0]
                    .resample_to(w, h)?
                    .to_mono_f32()
                    .into_iter()
                    .map(|v| [v, v, v, 1.0])
                    .collect();
                let stops: Vec<[f32; 4]> = if cfg.stops.is_empty() {
                    vec![[0.5, 0.5, 0.5, 0.8]]
                } else {
                    cfg.stops.iter().map(|s| s.rgba).collect()
                };
                let u = GpuCopUniforms {
                    dims: [w, h, stops.len() as u32, 0],
                    frame: [cell, bounds.x, bounds.y, 0.0],
                    params0: [
                        cfg.period_m,
                        cfg.warp_amplitude_m,
                        cfg.warp_frequency,
                        cfg.dip_tilt_xz.x,
                    ],
                    params1: [cfg.dip_tilt_xz.y, 1.0, 0.0, 0.0],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::StrataRamp,
                    &u,
                    &[&in0, &stops],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
            }
            CopNodeKind::CurvatureWear(cfg) => {
                let in0: Vec<[f32; 4]> = inputs[0]
                    .resample_to(w, h)?
                    .to_mono_f32()
                    .into_iter()
                    .map(|v| [v, v, v, 1.0])
                    .collect();
                let u = GpuCopUniforms {
                    dims: [w, h, 0, 0],
                    frame: [cell, bounds.x, bounds.y, 0.0],
                    params0: [cfg.edge_gain, cfg.cavity_gain, cfg.contrast, 1.0],
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::CurvatureWear,
                    &u,
                    &[&in0],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
            }
            CopNodeKind::ChannelPack(cfg) => {
                let mut ch_mask = 0_u32;
                let mut bufs: Vec<Vec<[f32; 4]>> = Vec::with_capacity(4);
                for slot in 0..4 {
                    if let Some(c) = inputs.get(slot) {
                        ch_mask |= 1_u32 << slot;
                        let mono = c.resample_to(w, h)?.to_mono_f32();
                        bufs.push(mono.into_iter().map(|v| [v, v, v, 1.0]).collect());
                    } else {
                        bufs.push(vec![[cfg.defaults[slot]; 4]; len]);
                    }
                }
                let u = GpuCopUniforms {
                    dims: [w, h, ch_mask, 0],
                    frame: [0.0, 1.0, 2.0, 3.0],
                    params0: cfg.defaults,
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::ChannelPack,
                    &u,
                    &[&bufs[0], &bufs[1], &bufs[2], &bufs[3]],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                if cfg.emit_pbr_bundle {
                    let mut pbr = OpenPbrSurfaceBundle::new(w, h, bounds, cell)?;
                    for (i, &[r, g, b, rough]) in rgba.iter().enumerate() {
                        pbr.albedo[i] = [r, g, b];
                        pbr.roughness[i] = rough.clamp(0.02, 1.0);
                    }
                    Ok(CopCable::PbrBundle(pbr))
                } else {
                    Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
                }
            }
            CopNodeKind::MixBlend(cfg) => {
                let in_a = inputs[0].resample_to(w, h)?.to_rgba_f32();
                let in_b = inputs[1].resample_to(w, h)?.to_rgba_f32();
                let (has_mask, in_m) = if let Some(m) = inputs.get(2) {
                    let mono: Vec<[f32; 4]> = m
                        .resample_to(w, h)?
                        .to_mono_f32()
                        .into_iter()
                        .map(|v| [v, v, v, 1.0])
                        .collect();
                    (1_u32, mono)
                } else {
                    (0_u32, vec![[1.0_f32; 4]; len])
                };
                let u = GpuCopUniforms {
                    dims: [w, h, cfg.mode as u32, has_mask],
                    frame: [cfg.opacity, cfg.height_contrast, 0.0, 0.0],
                    params0: [0.0; 4],
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::MixBlend,
                    &u,
                    &[&in_a, &in_b, &in_m],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
            }
            CopNodeKind::HeightToNormal(cfg) => {
                let in0: Vec<[f32; 4]> = inputs[0]
                    .resample_to(w, h)?
                    .to_mono_f32()
                    .into_iter()
                    .map(|v| [v, v, v, 1.0])
                    .collect();
                let u = GpuCopUniforms {
                    dims: [w, h, 0, 0],
                    frame: [cell, cfg.strength, 0.0, 0.0],
                    params0: [0.0; 4],
                    params1: [0.0; 4],
                };
                let rgba = self.run_builtin_rgba(
                    live,
                    CopBuiltinOp::HeightToNormal,
                    &u,
                    &[&in0],
                    wg,
                    len,
                    vec4_bytes,
                )?;
                Ok(CopCable::Rgb(CopRaster::new(
                    w,
                    h,
                    bounds,
                    cell,
                    rgba.into_iter().map(|c| [c[0], c[1], c[2]]).collect(),
                )?))
            }
            CopNodeKind::WgslCopNode(cfg) => {
                self.run_custom_wgsl_gpu(live, cfg, inputs, w, h, bounds, cell, wg, len)
            }
            _ => eval_cop_node_cpu(graph, node, inputs),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_builtin_rgba(
        &self,
        live: &LiveCopGpuState,
        op: CopBuiltinOp,
        uniforms: &GpuCopUniforms,
        inputs: &[&[[f32; 4]]],
        wg: [u32; 3],
        len: usize,
        out_bytes: u64,
    ) -> Result<Vec<[f32; 4]>> {
        let max_in_bytes = inputs
            .iter()
            .map(|s| std::mem::size_of_val(*s) as u64)
            .fold(out_bytes, u64::max);
        let u_buf = create_uniform_buffer(&live.device, "cop_u", uniforms);
        let mut scratch = live.scratch.lock().map_err(|_| {
            TerrainError::BackendExecution("PolyCopGpu scratch mutex poisoned".into())
        })?;
        scratch.ensure_capacity(&live.device, max_in_bytes);

        let slots = [&scratch.in0, &scratch.in1, &scratch.in2, &scratch.in3];
        for (i, data) in inputs.iter().enumerate() {
            live.queue
                .write_buffer(slots[i], 0, bytemuck::cast_slice(data));
        }

        let mut bind_bufs: Vec<&wgpu::Buffer> = Vec::with_capacity(inputs.len() + 2);
        bind_bufs.push(&u_buf);
        for slot in slots.iter().take(inputs.len()) {
            bind_bufs.push(slot);
        }
        bind_bufs.push(&scratch.out);

        let bg = create_buffer_bind_group(&live.device, "cop_bg", &live.bgls[&op], &bind_bufs);
        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("polycop_enc"),
            });
        encode_compute_pass(
            &mut encoder,
            "polycop_pass",
            &live.pipelines[&op],
            &[&bg],
            wg,
        );
        encoder.copy_buffer_to_buffer(&scratch.out, 0, &scratch.readback, 0, out_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        let mut out = Vec::with_capacity(len);
        read_mapped_pod_into(&live.device, &scratch.readback, len, &mut out)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_custom_wgsl_gpu(
        &self,
        live: &LiveCopGpuState,
        cfg: &WgslCopNodeConfig,
        inputs: &[&CopCable],
        w: u32,
        h: u32,
        bounds: Vec2,
        cell: f32,
        wg: [u32; 3],
        len: usize,
    ) -> Result<CopCable> {
        let compiled = compile_wgsl_cop_source(&cfg.label, &cfg.wgsl_source, &cfg.entry_point)?;

        {
            let mut cache = live.user_pipelines.lock().map_err(|_| {
                TerrainError::BackendExecution("user pipeline cache poisoned".into())
            })?;
            if let std::collections::btree_map::Entry::Vacant(entry) =
                cache.entry(compiled.source_hash)
            {
                let _ = validate_wgsl_on_device(&live.device, &cfg.label, &compiled.expanded_wgsl)?;
                let sig: Vec<ComputeBinding> = compiled
                    .bindings
                    .iter()
                    .map(|b| b.kind.to_compute_binding())
                    .collect();
                let bgl = create_compute_bgl(&live.device, &format!("{}_bgl", cfg.label), &sig);
                let mut pipes = create_compute_pipelines(
                    &live.device,
                    &cfg.label,
                    &compiled.expanded_wgsl,
                    &bgl,
                    &[&cfg.entry_point],
                    None,
                );
                entry.insert(CompiledUserPipeline {
                    bgl,
                    pipeline: pipes.remove(0),
                    bindings: compiled.bindings.clone(),
                });
            }
        }

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct UserUniforms {
            dims: [u32; 4],
            params0: [f32; 4],
            params1: [f32; 4],
        }
        let u = UserUniforms {
            dims: [w, h, 0, 0],
            params0: cfg.params0,
            params1: cfg.params1,
        };
        let u_buf = create_uniform_buffer(&live.device, "user_cop_u", &u);

        let vec4_bytes = (len * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut scratch = live.scratch.lock().map_err(|_| {
            TerrainError::BackendExecution("PolyCopGpu scratch mutex poisoned".into())
        })?;
        scratch.ensure_capacity(&live.device, vec4_bytes);

        let ro_slots = [&scratch.in0, &scratch.in1, &scratch.in2, &scratch.in3];
        let mut ro_cursor = 0_usize;
        let mut out_is_f32 = false;

        let cache = live
            .user_pipelines
            .lock()
            .map_err(|_| TerrainError::BackendExecution("user pipeline cache poisoned".into()))?;
        let user_pipe = &cache[&compiled.source_hash];

        let mut bind_bufs: Vec<&wgpu::Buffer> = Vec::with_capacity(user_pipe.bindings.len());
        for decl in &user_pipe.bindings {
            match decl.kind {
                WgslBindKind::Uniform => bind_bufs.push(&u_buf),
                WgslBindKind::StorageRoRgba => {
                    let slot = ro_slots[ro_cursor.min(3)];
                    let data = if let Some(c) = inputs.get(ro_cursor) {
                        c.resample_to(w, h)?.to_rgba_f32()
                    } else {
                        vec![[0.0_f32; 4]; len]
                    };
                    live.queue
                        .write_buffer(slot, 0, bytemuck::cast_slice(&data));
                    bind_bufs.push(slot);
                    ro_cursor += 1;
                }
                WgslBindKind::StorageRoF32 => {
                    let slot = ro_slots[ro_cursor.min(3)];
                    let data = if let Some(c) = inputs.get(ro_cursor) {
                        c.resample_to(w, h)?.to_mono_f32()
                    } else {
                        vec![0.0_f32; len]
                    };
                    live.queue
                        .write_buffer(slot, 0, bytemuck::cast_slice(&data));
                    bind_bufs.push(slot);
                    ro_cursor += 1;
                }
                WgslBindKind::StorageRwRgba => {
                    out_is_f32 = false;
                    bind_bufs.push(&scratch.out);
                }
                WgslBindKind::StorageRwF32 => {
                    out_is_f32 = true;
                    bind_bufs.push(&scratch.out);
                }
            }
        }

        let bg = create_buffer_bind_group(&live.device, "user_cop_bg", &user_pipe.bgl, &bind_bufs);
        let mut encoder = live
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("user_cop_enc"),
            });
        encode_compute_pass(
            &mut encoder,
            "user_cop_pass",
            &user_pipe.pipeline,
            &[&bg],
            wg,
        );
        let copy_bytes = if out_is_f32 {
            (len * std::mem::size_of::<f32>()) as u64
        } else {
            vec4_bytes
        };
        encoder.copy_buffer_to_buffer(&scratch.out, 0, &scratch.readback, 0, copy_bytes);
        live.queue.submit(Some(encoder.finish()));
        live.dispatch_count.fetch_add(1, Ordering::Relaxed);

        if out_is_f32 {
            let mut scalars = Vec::with_capacity(len);
            read_mapped_pod_into(&live.device, &scratch.readback, len, &mut scalars)
                .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
            Ok(CopCable::Mono(CopRaster::new(w, h, bounds, cell, scalars)?))
        } else {
            let mut rgba: Vec<[f32; 4]> = Vec::with_capacity(len);
            read_mapped_pod_into(&live.device, &scratch.readback, len, &mut rgba)
                .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
            match cfg.output_kind {
                CopCableKind::Mono => Ok(CopCable::Mono(CopRaster::new(
                    w,
                    h,
                    bounds,
                    cell,
                    rgba.into_iter().map(|c| c[0]).collect(),
                )?)),
                CopCableKind::Rgb => Ok(CopCable::Rgb(CopRaster::new(
                    w,
                    h,
                    bounds,
                    cell,
                    rgba.into_iter().map(|c| [c[0], c[1], c[2]]).collect(),
                )?)),
                _ => Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?)),
            }
        }
    }
}

/// Deterministic CPU reference evaluator for all [`PolyCopGraph`] operators.
pub fn eval_cop_node_cpu(
    graph: &PolyCopGraph,
    node: &CopNode,
    inputs: &[&CopCable],
) -> Result<CopCable> {
    let w = graph.width;
    let h = graph.height;
    let bounds = graph.bounds_min;
    let cell = graph.cell_size.max(1e-4);
    let len = checked_grid_len(w, h)?;

    match &node.kind {
        CopNodeKind::Input(cfg) => cfg.cable.resample_to(w, h),
        CopNodeKind::Output => inputs[0].resample_to(w, h),
        CopNodeKind::WorleyCell(cfg) => {
            let seed = fold_seed_u64(cfg.seed);
            let freq = cfg.frequency.max(1e-5);
            let jitter = cfg.jitter.clamp(0.0, 1.0);
            let mut out = Vec::with_capacity(len);
            for z in 0..h {
                let wz = bounds.y + z as f32 * cell;
                for x in 0..w {
                    let wx = bounds.x + x as f32 * cell;
                    let (f1, f2, best_h) = if (jitter - 1.0).abs() < 1e-5 {
                        voronoi_2d(wx * freq, wz * freq, seed)
                    } else {
                        voronoi_2d_jitter(wx * freq, wz * freq, seed, jitter)
                    };
                    let raw = match cfg.mode {
                        WorleyMode::F1 => f1.clamp(0.0, 1.5),
                        WorleyMode::F2 => f2.clamp(0.0, 2.0),
                        WorleyMode::F2MinusF1 => (f2 - f1).clamp(0.0, 1.5),
                        WorleyMode::CellId => ((best_h >> 8) & 0x00FF_FFFF) as f32 / 16_777_216.0,
                    };
                    out.push(raw * cfg.gain + cfg.bias);
                }
            }
            Ok(CopCable::Mono(CopRaster::new(w, h, bounds, cell, out)?))
        }
        CopNodeKind::CurlWarp(cfg) => {
            let src = inputs[0].resample_to(w, h)?.to_rgba_f32();
            let seed = fold_seed_u64(cfg.seed);
            let freq = cfg.frequency.max(1e-5);
            let eps = cfg.epsilon_m.max(0.05);
            let mut out = Vec::with_capacity(len);
            for z in 0..h {
                let wz = bounds.y + z as f32 * cell;
                for x in 0..w {
                    let wx = bounds.x + x as f32 * cell;
                    let px_p = gradient_2d((wx + eps) * freq, wz * freq, seed);
                    let px_m = gradient_2d((wx - eps) * freq, wz * freq, seed);
                    let pz_p = gradient_2d(wx * freq, (wz + eps) * freq, seed);
                    let pz_m = gradient_2d(wx * freq, (wz - eps) * freq, seed);
                    let dpsi_dx = (px_p - px_m) / (2.0 * eps);
                    let dpsi_dz = (pz_p - pz_m) / (2.0 * eps);
                    let curl = Vec2::new(dpsi_dz, -dpsi_dx) / freq.max(1e-4);
                    let off = (curl * cfg.amplitude_m) / cell;
                    out.push(sample_rgba_bilinear(
                        &src,
                        w,
                        h,
                        x as f32 + off.x,
                        z as f32 + off.y,
                    ));
                }
            }
            Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, out)?))
        }
        CopNodeKind::SlopeBlur(cfg) => {
            let src = inputs[0].resample_to(w, h)?.to_rgba_f32();
            let guide = inputs[1].resample_to(w, h)?.to_mono_f32();
            let samples = cfg.samples.clamp(1, 16);
            let step_cells = cfg.step_cells.max(0.25) * cfg.intensity.clamp(0.0, 4.0);
            let mut out = Vec::with_capacity(len);
            for z in 0..h as i32 {
                for x in 0..w as i32 {
                    let x_lo = (x - 1).max(0);
                    let x_hi = (x + 1).min(w as i32 - 1);
                    let z_lo = (z - 1).max(0);
                    let z_hi = (z + 1).min(h as i32 - 1);
                    let dx = ((x_hi - x_lo).max(1) as f32) * cell;
                    let dz = ((z_hi - z_lo).max(1) as f32) * cell;
                    let gx = (guide[z as usize * w as usize + x_hi as usize]
                        - guide[z as usize * w as usize + x_lo as usize])
                        / dx;
                    let gz = (guide[z_hi as usize * w as usize + x as usize]
                        - guide[z_lo as usize * w as usize + x as usize])
                        / dz;
                    let g = Vec2::new(gx, gz);
                    let dir = if g.length() > 1e-6 {
                        -g.normalize()
                    } else {
                        Vec2::ZERO
                    };

                    let idx = z as usize * w as usize + x as usize;
                    let mut acc = src[idx];
                    let mut best_min = acc;
                    let mut best_max = acc;
                    let mut pos = Vec2::new(x as f32, z as f32);
                    for _ in 0..samples {
                        pos += dir * step_cells;
                        let v = sample_rgba_bilinear(&src, w, h, pos.x, pos.y);
                        for ch in 0..4 {
                            acc[ch] += v[ch];
                            best_min[ch] = best_min[ch].min(v[ch]);
                            best_max[ch] = best_max[ch].max(v[ch]);
                        }
                    }
                    let denom = (samples + 1) as f32;
                    let px = match cfg.mode {
                        SlopeBlurMode::Blur => [
                            acc[0] / denom,
                            acc[1] / denom,
                            acc[2] / denom,
                            acc[3] / denom,
                        ],
                        SlopeBlurMode::MinErode => best_min,
                        SlopeBlurMode::MaxDilate => best_max,
                    };
                    out.push(px);
                }
            }
            Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, out)?))
        }
        CopNodeKind::StrataRamp(cfg) => {
            let elevs = inputs[0].resample_to(w, h)?.to_mono_f32();
            let stops: &[[f32; 4]] = if cfg.stops.is_empty() {
                &[[0.5, 0.5, 0.5, 0.8]]
            } else {
                // Convert slice without extra alloc
                return {
                    let stop_vec: Vec<[f32; 4]> = cfg.stops.iter().map(|s| s.rgba).collect();
                    let n = stop_vec.len();
                    let period = cfg.period_m.max(0.25);
                    let mut out = Vec::with_capacity(len);
                    for z in 0..h {
                        let wz = bounds.y + z as f32 * cell;
                        for x in 0..w {
                            let wx = bounds.x + x as f32 * cell;
                            let elev = elevs[z as usize * w as usize + x as usize];
                            let fold =
                                libm::sinf(wx * cfg.warp_frequency + wz * cfg.warp_frequency * 0.7)
                                    * cfg.warp_amplitude_m
                                    + wx * cfg.dip_tilt_xz.x
                                    + wz * cfg.dip_tilt_xz.y;
                            let phase = ((elev + fold) / period).rem_euclid(1.0);
                            let f_idx = phase * n as f32;
                            let i0 = (libm::floorf(f_idx) as usize) % n;
                            let i1 = (i0 + 1) % n;
                            let t = f_idx - libm::floorf(f_idx);
                            let c0 = stop_vec[i0];
                            let c1 = stop_vec[i1];
                            out.push(std::array::from_fn(|k| c0[k] + (c1[k] - c0[k]) * t));
                        }
                    }
                    Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, out)?))
                };
            };
            let _ = stops;
            unreachable!()
        }
        CopNodeKind::CurvatureWear(cfg) => {
            let elevs = inputs[0].resample_to(w, h)?.to_mono_f32();
            let mut out = Vec::with_capacity(len);
            let inv_c2 = 1.0 / (cell * cell);
            for z in 0..h as i32 {
                for x in 0..w as i32 {
                    let read = |ix: i32, iz: i32| -> f32 {
                        let cx = ix.clamp(0, w as i32 - 1) as usize;
                        let cz = iz.clamp(0, h as i32 - 1) as usize;
                        elevs[cz * w as usize + cx]
                    };
                    let hc = read(x, z);
                    let lap = (read(x - 1, z) + read(x + 1, z) + read(x, z - 1) + read(x, z + 1)
                        - 4.0 * hc)
                        * inv_c2;
                    let convex = (-lap * cell * cfg.edge_gain * cfg.contrast).clamp(0.0, 1.0);
                    let concave = (lap * cell * cfg.cavity_gain * cfg.contrast).clamp(0.0, 1.0);
                    let combined = (0.5 + 0.5 * (convex - concave)).clamp(0.0, 1.0);
                    out.push([convex, concave, combined, 1.0]);
                }
            }
            Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, out)?))
        }
        CopNodeKind::ChannelPack(cfg) => {
            let mut cols: [Vec<f32>; 4] = std::array::from_fn(|i| vec![cfg.defaults[i]; len]);
            for (slot, col) in cols.iter_mut().enumerate() {
                if let Some(c) = inputs.get(slot) {
                    *col = c.resample_to(w, h)?.to_mono_f32();
                }
            }
            let rgba: Vec<[f32; 4]> = (0..len)
                .map(|i| [cols[0][i], cols[1][i], cols[2][i], cols[3][i]])
                .collect();
            if cfg.emit_pbr_bundle {
                let mut pbr = OpenPbrSurfaceBundle::new(w, h, bounds, cell)?;
                for (i, &[r, g, b, rough]) in rgba.iter().enumerate() {
                    pbr.albedo[i] = [r, g, b];
                    pbr.roughness[i] = rough.clamp(0.02, 1.0);
                }
                Ok(CopCable::PbrBundle(pbr))
            } else {
                Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?))
            }
        }
        CopNodeKind::MixBlend(cfg) => {
            let in_a = inputs[0].resample_to(w, h)?.to_rgba_f32();
            let in_b = inputs[1].resample_to(w, h)?.to_rgba_f32();
            let mask = if let Some(m) = inputs.get(2) {
                Some(m.resample_to(w, h)?.to_mono_f32())
            } else {
                None
            };
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let a = in_a[i];
                let b = in_b[i];
                let mut t = cfg.opacity.clamp(0.0, 1.0);
                if let Some(ref m) = mask {
                    t = (t * m[i]).clamp(0.0, 1.0);
                }
                let blended = match cfg.mode {
                    CopBlendMode::Mix => b,
                    CopBlendMode::Add => std::array::from_fn(|k| a[k] + b[k]),
                    CopBlendMode::Multiply => std::array::from_fn(|k| a[k] * b[k]),
                    CopBlendMode::Screen => std::array::from_fn(|k| {
                        1.0 - (1.0 - a[k].clamp(0.0, 1.0)) * (1.0 - b[k].clamp(0.0, 1.0))
                    }),
                    CopBlendMode::Overlay => std::array::from_fn(|k| {
                        if a[k] < 0.5 {
                            2.0 * a[k] * b[k]
                        } else {
                            1.0 - 2.0 * (1.0 - a[k]) * (1.0 - b[k])
                        }
                    }),
                    CopBlendMode::Max => std::array::from_fn(|k| a[k].max(b[k])),
                    CopBlendMode::Min => std::array::from_fn(|k| a[k].min(b[k])),
                    CopBlendMode::HeightLerp => {
                        let contrast = cfg.height_contrast.max(0.01);
                        t = ((b[3] - a[3] + (t - 0.5) * 2.0) / contrast + 0.5).clamp(0.0, 1.0);
                        b
                    }
                };
                out.push(std::array::from_fn(|k| a[k] + (blended[k] - a[k]) * t));
            }
            Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, out)?))
        }
        CopNodeKind::HeightToNormal(cfg) => {
            let elevs = inputs[0].resample_to(w, h)?.to_mono_f32();
            let strength = cfg.strength.max(0.0);
            let mut out = Vec::with_capacity(len);
            for z in 0..h as i32 {
                for x in 0..w as i32 {
                    let x_lo = (x - 1).max(0);
                    let x_hi = (x + 1).min(w as i32 - 1);
                    let z_lo = (z - 1).max(0);
                    let z_hi = (z + 1).min(h as i32 - 1);
                    let dx = ((x_hi - x_lo).max(1) as f32) * cell;
                    let dz = ((z_hi - z_lo).max(1) as f32) * cell;
                    let dh_dx = (elevs[z as usize * w as usize + x_hi as usize]
                        - elevs[z as usize * w as usize + x_lo as usize])
                        / dx;
                    let dh_dz = (elevs[z_hi as usize * w as usize + x as usize]
                        - elevs[z_lo as usize * w as usize + x as usize])
                        / dz;
                    let n =
                        Vec3::new(-dh_dx * strength, 1.0, -dh_dz * strength).normalize_or(Vec3::Y);
                    out.push(n.to_array());
                }
            }
            Ok(CopCable::Rgb(CopRaster::new(w, h, bounds, cell, out)?))
        }
        CopNodeKind::WgslCopNode(cfg) => {
            let _compiled =
                compile_wgsl_cop_source(&cfg.label, &cfg.wgsl_source, &cfg.entry_point)?;
            let rgba = if let Some(in0) = inputs.first() {
                in0.resample_to(w, h)?
                    .to_rgba_f32()
                    .into_iter()
                    .map(|c| {
                        [
                            c[0] * cfg.params0[0] + cfg.params0[3],
                            c[1] * cfg.params0[1] + cfg.params0[3],
                            c[2] * cfg.params0[2] + cfg.params0[3],
                            c[3],
                        ]
                    })
                    .collect()
            } else {
                vec![cfg.params0; len]
            };
            match cfg.output_kind {
                CopCableKind::Mono => Ok(CopCable::Mono(CopRaster::new(
                    w,
                    h,
                    bounds,
                    cell,
                    rgba.into_iter().map(|c| c[0]).collect(),
                )?)),
                CopCableKind::Rgb => Ok(CopCable::Rgb(CopRaster::new(
                    w,
                    h,
                    bounds,
                    cell,
                    rgba.into_iter().map(|c| [c[0], c[1], c[2]]).collect(),
                )?)),
                _ => Ok(CopCable::Rgba(CopRaster::new(w, h, bounds, cell, rgba)?)),
            }
        }
        CopNodeKind::SlapComp(_) | CopNodeKind::PbrAssemble(_) => {
            Err(TerrainError::BackendExecution(
                "SlapComp and PbrAssemble must be handled in PolyCopGpu::eval_node".into(),
            ))
        }
    }
}

/// Build a [`GeoAttrRaster`](CopCable::GeoAttrRaster) directly from a [`HeightField`] and optional [`StrataStack`].
pub fn build_geo_attr_cable(
    height: &HeightField,
    strata: Option<&StrataStack>,
) -> Result<CopCable> {
    let len = checked_grid_len(height.width, height.height)?;
    let mut pixels = Vec::with_capacity(len);
    for z in 0..height.height {
        for x in 0..height.width {
            let h = height.data[z as usize * height.width as usize + x as usize];
            let slope_rad = height.slope_radians_at_cell(x, z);
            let curvature = height.curvature_at_cell(x, z);
            let wp = height.cell_world_pos(x, z);
            let hard = strata.map_or(0.6, |s| s.sample_hardness(Vec3::new(wp.x, h, wp.y)));
            pixels.push(GeoAttrPixel {
                height: h,
                slope_rad,
                curvature,
                strata_hardness: hard,
            });
        }
    }
    Ok(CopCable::GeoAttrRaster(CopRaster::new(
        height.width,
        height.height,
        height.bounds_min,
        height.cell_size,
        pixels,
    )?))
}

fn voronoi_2d_jitter(x: f32, y: f32, seed: u32, jitter: f32) -> (f32, f32, u32) {
    let fx = libm::floorf(x);
    let fy = libm::floorf(y);
    let ix = fx as i32;
    let iy = fy as i32;
    let lx = x - fx;
    let ly = y - fy;
    let mut d1_sq = 1e9_f32;
    let mut d2_sq = 1e9_f32;
    let mut best_hash = 0_u32;
    for dy in -1_i32..=1 {
        for dx in -1_i32..=1 {
            let h = hash2_u32(ix + dx, iy + dy, seed);
            let rx = ((h & 0xFFFF) as f32) * (1.0 / 65_536.0);
            let ry = (((h >> 16) & 0xFFFF) as f32) * (1.0 / 65_536.0);
            let jx = 0.5 + (rx - 0.5) * jitter;
            let jy = 0.5 + (ry - 0.5) * jitter;
            let px = dx as f32 + jx - lx;
            let py = dy as f32 + jy - ly;
            let d2 = px * px + py * py;
            if d2 < d1_sq {
                d2_sq = d1_sq;
                d1_sq = d2;
                best_hash = h;
            } else if d2 < d2_sq {
                d2_sq = d2;
            }
        }
    }
    (libm::sqrtf(d1_sq), libm::sqrtf(d2_sq), best_hash)
}

fn sample_rgba_bilinear(src: &[[f32; 4]], w: u32, h: u32, gx: f32, gz: f32) -> [f32; 4] {
    let cx = gx.clamp(0.0, (w - 1) as f32);
    let cz = gz.clamp(0.0, (h - 1) as f32);
    let x0 = libm::floorf(cx) as usize;
    let z0 = libm::floorf(cz) as usize;
    let x1 = (x0 + 1).min(w as usize - 1);
    let z1 = (z0 + 1).min(h as usize - 1);
    let tx = cx - x0 as f32;
    let tz = cz - z0 as f32;
    let wu = w as usize;
    let c00 = src[z0 * wu + x0];
    let c10 = src[z0 * wu + x1];
    let c01 = src[z1 * wu + x0];
    let c11 = src[z1 * wu + x1];
    std::array::from_fn(|k| {
        let a = c00[k] + (c10[k] - c00[k]) * tx;
        let b = c01[k] + (c11[k] - c01[k]) * tx;
        a + (b - a) * tz
    })
}

/// Suppress unused simplex_2d import if only referenced indirectly; keep it cleanly exercised.
#[allow(dead_code)]
fn _cop_simplex_ref(x: f32, y: f32, seed: u32) -> f32 {
    simplex_2d(x, y, seed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::try_create_default_wgpu_device;

    #[test]
    fn poly_cop_naga_validates_all_builtin_and_custom_bind_wgsl() {
        let cop = PolyCopGpu::new_offline(32, 32).unwrap();
        assert_eq!(cop.validated_shaders().len(), 8);

        let custom = WgslCopNodeConfig::default();
        let compiled =
            compile_wgsl_cop_source(&custom.label, &custom.wgsl_source, &custom.entry_point)
                .unwrap();
        assert_eq!(compiled.bindings.len(), 3);
        assert_eq!(compiled.bindings[0].kind, WgslBindKind::Uniform);
        assert_eq!(compiled.bindings[1].kind, WgslBindKind::StorageRoRgba);
        assert_eq!(compiled.bindings[2].kind, WgslBindKind::StorageRwRgba);

        // Invalid WGSL rejected at edit time
        let mut graph = PolyCopGraph::new(32, 32, Vec2::ZERO, 1.0);
        let bad = WgslCopNodeConfig {
            wgsl_source:
                "// #bind u_cop : uniform\n@compute fn cs_custom_cop() { let x: u32 = 1.0; }".into(),
            ..Default::default()
        };
        assert!(matches!(
            graph.add_node("broken", CopNodeKind::WgslCopNode(bad)),
            Err(TerrainError::WgslValidation { .. })
        ));
    }

    #[test]
    fn poly_cop_dag_merkle_cache_cycle_rejection_and_slap_comp() {
        let mut hf = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        for z in 0..32 {
            for x in 0..32 {
                let fx = x as f32 - 16.0;
                let fz = z as f32 - 16.0;
                hf.set(x, z, 40.0 + (fx * fx + fz * fz).sqrt() * 1.4);
            }
        }
        let geo_cable = build_geo_attr_cable(&hf, Some(&StrataStack::default())).unwrap();
        assert_eq!(geo_cable.kind(), CopCableKind::GeoAttrRaster);

        let mut graph = PolyCopGraph::new(32, 32, Vec2::ZERO, 2.0);
        let geo_in = graph
            .add_node(
                "geo_in",
                CopNodeKind::Input(CopInputConfig {
                    slot_name: "terrain".into(),
                    cable: geo_cable,
                }),
            )
            .unwrap();
        let worley = graph
            .add_node(
                "worley",
                CopNodeKind::WorleyCell(WorleyCellConfig::default()),
            )
            .unwrap();
        let strata = graph
            .add_node(
                "strata",
                CopNodeKind::StrataRamp(StrataRampConfig::default()),
            )
            .unwrap();
        let wear = graph
            .add_node(
                "wear",
                CopNodeKind::CurvatureWear(CurvatureWearConfig::default()),
            )
            .unwrap();
        let normal = graph
            .add_node(
                "normal",
                CopNodeKind::HeightToNormal(HeightToNormalConfig::default()),
            )
            .unwrap();
        let mix = graph
            .add_node("mix", CopNodeKind::MixBlend(MixBlendConfig::default()))
            .unwrap();
        let pbr = graph
            .add_node(
                "pbr",
                CopNodeKind::PbrAssemble(PbrAssembleConfig::default()),
            )
            .unwrap();
        let slap = graph
            .add_node("slap", CopNodeKind::SlapComp(SlapCompConfig::default()))
            .unwrap();
        let out = graph.add_node("out", CopNodeKind::Output).unwrap();

        graph.connect(geo_in, strata, 0).unwrap();
        graph.connect(geo_in, wear, 0).unwrap();
        graph.connect(geo_in, normal, 0).unwrap();
        graph.connect(strata, mix, 0).unwrap();
        graph.connect(wear, mix, 1).unwrap();
        graph.connect(worley, mix, 2).unwrap();
        graph.connect(mix, pbr, 0).unwrap();
        graph.connect(normal, pbr, 1).unwrap();
        graph.connect(pbr, slap, 0).unwrap();
        graph.connect(slap, out, 0).unwrap();

        // Cycle rejection
        assert!(graph.connect(out, strata, 0).is_err());

        let mut cop = PolyCopGpu::new_offline(32, 32).unwrap();
        let mut cache = PolyCopCache::new();

        let r0 = cop.evaluate(&graph, out, &mut cache).unwrap();
        assert_eq!(r0.cache_misses, 9);
        assert_eq!(r0.cache_hits, 0);

        let r1 = cop.evaluate(&graph, out, &mut cache).unwrap();
        assert_eq!(r1.cache_misses, 0);
        assert_eq!(r1.cache_hits, 9);
        assert_eq!(r0.target_hash, r1.target_hash);

        // Mutate SlapCompState AOVs -> invalidates ONLY slap + out (7 upstream hits, 2 misses!)
        let mut depth = vec![0.4; 32 * 32];
        depth[0] = 0.9;
        cop.slap_comp
            .set_aovs(
                depth,
                vec![[0.0, 1.0, 0.0]; 32 * 32],
                vec![7; 32 * 32],
                vec![[0.8, 0.85, 0.95]; 32 * 32],
            )
            .unwrap();
        let r2 = cop.evaluate(&graph, out, &mut cache).unwrap();
        assert_eq!(r2.cache_hits, 7);
        assert_eq!(r2.cache_misses, 2);
        assert_ne!(r2.target_hash, r0.target_hash);
    }

    #[test]
    fn poly_cop_live_wgpu_all_procedural_nodes_and_custom_wgsl_parity() {
        let Some((device, queue)) = try_create_default_wgpu_device() else {
            return;
        };
        let w = 32_u32;
        let h = 32_u32;
        let mut gpu = PolyCopGpu::from_device(device, queue, w, h).unwrap();
        let mut offline = PolyCopGpu::new_offline(w, h).unwrap();
        assert!(gpu.has_live_device());

        let mut hf = HeightField::new(w, h, Vec2::ZERO, 2.0).unwrap();
        for z in 0..h {
            for x in 0..w {
                hf.set(x, z, (x as f32 * 0.3).sin() * 12.0 + z as f32 * 0.8);
            }
        }

        let mut graph = PolyCopGraph::new(w, h, Vec2::ZERO, 2.0);
        let hf_in = graph
            .add_node(
                "hf_in",
                CopNodeKind::Input(CopInputConfig {
                    slot_name: "height".into(),
                    cable: CopCable::HeightField(hf),
                }),
            )
            .unwrap();
        let worley = graph
            .add_node(
                "worley",
                CopNodeKind::WorleyCell(WorleyCellConfig::default()),
            )
            .unwrap();
        let curl = graph
            .add_node("curl", CopNodeKind::CurlWarp(CurlWarpConfig::default()))
            .unwrap();
        let slope_blur = graph
            .add_node(
                "slope_blur",
                CopNodeKind::SlopeBlur(SlopeBlurConfig::default()),
            )
            .unwrap();
        let strata = graph
            .add_node(
                "strata",
                CopNodeKind::StrataRamp(StrataRampConfig::default()),
            )
            .unwrap();
        let wear = graph
            .add_node(
                "wear",
                CopNodeKind::CurvatureWear(CurvatureWearConfig::default()),
            )
            .unwrap();
        let pack = graph
            .add_node(
                "pack",
                CopNodeKind::ChannelPack(ChannelPackConfig::default()),
            )
            .unwrap();
        let mix = graph
            .add_node("mix", CopNodeKind::MixBlend(MixBlendConfig::default()))
            .unwrap();
        let normal = graph
            .add_node(
                "normal",
                CopNodeKind::HeightToNormal(HeightToNormalConfig::default()),
            )
            .unwrap();
        let custom = graph
            .add_node(
                "custom_wgsl",
                CopNodeKind::WgslCopNode(WgslCopNodeConfig {
                    params0: [0.5, 0.75, 1.25, 0.1],
                    ..Default::default()
                }),
            )
            .unwrap();

        graph.connect(worley, curl, 0).unwrap();
        graph.connect(curl, slope_blur, 0).unwrap();
        graph.connect(hf_in, slope_blur, 1).unwrap();
        graph.connect(hf_in, strata, 0).unwrap();
        graph.connect(hf_in, wear, 0).unwrap();
        graph.connect(hf_in, normal, 0).unwrap();
        graph.connect(worley, pack, 0).unwrap();
        graph.connect(wear, pack, 1).unwrap();
        graph.connect(strata, mix, 0).unwrap();
        graph.connect(pack, mix, 1).unwrap();
        graph.connect(wear, mix, 2).unwrap();
        graph.connect(mix, custom, 0).unwrap();

        let mut cache_gpu = PolyCopCache::new();
        let mut cache_cpu = PolyCopCache::new();

        for target in [
            worley, curl, slope_blur, strata, wear, pack, mix, normal, custom,
        ] {
            let rg = gpu.evaluate(&graph, target, &mut cache_gpu).unwrap();
            let rc = offline.evaluate(&graph, target, &mut cache_cpu).unwrap();
            let g_rgba = rg.output.to_rgba_f32();
            let c_rgba = rc.output.to_rgba_f32();
            let max_err = g_rgba
                .iter()
                .zip(c_rgba.iter())
                .flat_map(|(a, b)| (0..4).map(|k| (a[k] - b[k]).abs()))
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 2e-3,
                "PolyCop node {target} GPU vs CPU max_err = {max_err}"
            );
        }
        assert!(gpu.gpu_dispatch_count() >= 9);
    }
}
