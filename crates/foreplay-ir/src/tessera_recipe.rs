// SPDX-License-Identifier: MPL-2.0
//! Data-only authoring recipes and budgets for Tessera virtual geometry.
//!
//! The recipe mirrors the scalar authoring fields of Tessera's cluster builder,
//! cluster encoder, LOD selector, and VRAM pool budget without depending on
//! `foreplay-render` (which itself depends on `foreplay-ir`). It contains no
//! `wgpu` handles, GPU types, or live buffers.
//!
//! The canonical [`TesseraGeometryRecipe::beech_budget`] recipe is anchored to
//! the authored `beech-2.glb` source counts recorded by the Tessera GPU first
//! slice (`5708` triangles, `5708` vertices, max `2048` compressed work items).
//! It is an authoring budget only; declaring it does not measure a frame.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// Version of the serialized Tessera geometry recipe document.
pub const FORMAT_VERSION: u32 = 1;
pub const TESSERA_GEOMETRY_RECIPE_FORMAT_VERSION: u32 = FORMAT_VERSION;
/// Stable schema identifier written next to versioned recipe documents.
pub const SCHEMA: &str = "foreplay.ir.tessera-geometry-recipe/v1";
pub const TESSERA_GEOMETRY_RECIPE_SCHEMA: &str = SCHEMA;
/// `NodeClassSpec`-style kind label for future catalog binding.
pub const KIND: &str = "TesseraGeometryRecipe";
pub const TESSERA_GEOMETRY_RECIPE_KIND: &str = KIND;
pub const TESSERA_CANONICAL_SOURCE_REVISION: &str = "tessera-gpu-first-slice-v1";

/// Mirrors `nanite_cluster_gpu::MAX_MESHLET_TRIS` (128).
pub const MAX_TRIS_PER_CLUSTER: u32 = 128;
/// Mirrors `nanite_cluster_gpu::MAX_MESHLET_VERTS` (128) as consumed by
/// `ClusterDagBuilder::try_build_with_config`.
pub const MAX_VERTS_PER_CLUSTER: u32 = 128;
/// Authoring bound on LOD hierarchy levels.
pub const MAX_LOD_LEVELS: u32 = 16;
/// Mirrors `nanite_cluster_gpu::DEFAULT_CLUSTER_GROUP_SIZE` upper clamp (8).
pub const MAX_GROUP_SIZE: u32 = 8;
/// Mirrors `tessera::VELOCLUSTER_MAX_INDIRECT_DRAWS` (2).
pub const MAX_INDIRECT_DRAW_CALLS: u16 = 2;

/// Default physical VRAM cap, mirroring `DEFAULT_VRAM_POOL_BUDGET_BYTES` (256 MiB).
pub const DEFAULT_MAX_VRAM_BYTES: u64 = 256 * 1024 * 1024;
/// Default virtual page size, mirroring `DEFAULT_VIRTUAL_PAGE_BYTES` (128 KiB).
pub const DEFAULT_PAGE_SIZE_BYTES: u64 = 128 * 1024;
/// Default virtual geometry working set, mirroring `DEFAULT_VIRTUAL_GEOMETRY_BYTES` (20 GiB).
pub const DEFAULT_VIRTUAL_GEOMETRY_BYTES: u64 = 20 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraGeometryRecipe {
    /// Must equal [`FORMAT_VERSION`].
    pub format_version: u32,
    /// Stable asset identifier (`[a-z0-9]` first, then `[a-z0-9._:-]`, at most 128 bytes).
    pub asset_id: String,
    /// Immutable revision label of the authored source this recipe was derived from.
    pub source_revision: String,
    /// Reserved for deterministic authoring order/tie-breaks; no runtime RNG input yet.
    pub seed: u32,
    pub units: TesseraUnits,
    /// Authority that owns the authored geometry budget and its interpretation.
    pub owner: String,
    /// Behaviour declared for runtimes that cannot satisfy `capabilities`.
    pub fallback: TesseraFallback,
    /// Declarative requirements on the runtime; names are labels, not probes.
    pub capabilities: BTreeSet<TesseraCapability>,
    pub source: TesseraSourceGeometry,
    /// Mirrors `nanite_cluster_gpu::ClusterBuildConfig`.
    pub cluster_build: TesseraClusterBuildConfig,
    /// Mirrors `nanite_cluster_codec::ClusterEncodeOptions`.
    pub encode: TesseraEncodeConfig,
    /// Mirrors `tessera::VeloClusterConfig`.
    pub lod: TesseraLodConfig,
    /// Mirrors `nanite_virtual_stream::VramPoolBudget`.
    pub vram: TesseraVramBudget,
    pub budget: TesseraGeometryBudget,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TesseraLengthUnit {
    #[default]
    #[serde(rename = "m")]
    Meters,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TesseraScreenUnit {
    #[default]
    #[serde(rename = "px")]
    Pixels,
}

/// Explicit units for Tessera geometry lengths and LOD pixel thresholds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraUnits {
    pub length: TesseraLengthUnit,
    pub screen: TesseraScreenUnit,
}

impl TesseraUnits {
    pub const fn meters_pixels() -> Self {
        Self {
            length: TesseraLengthUnit::Meters,
            screen: TesseraScreenUnit::Pixels,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TesseraCapability {
    #[serde(rename = "cluster_dag_v1")]
    ClusterDagV1,
    #[serde(rename = "packed_cluster_codec_v1")]
    PackedClusterCodecV1,
    #[serde(rename = "compressed_visbuf_v1")]
    CompressedVisBufV1,
    #[serde(rename = "virtual_geometry_streaming_v1")]
    VirtualGeometryStreamingV1,
    #[serde(rename = "meshlet_lod_selection_v1")]
    MeshletLodSelectionV1,
}

impl TesseraCapability {
    /// The stable serialized spelling of this capability.
    pub const fn key(self) -> &'static str {
        match self {
            Self::ClusterDagV1 => "cluster_dag_v1",
            Self::PackedClusterCodecV1 => "packed_cluster_codec_v1",
            Self::CompressedVisBufV1 => "compressed_visbuf_v1",
            Self::VirtualGeometryStreamingV1 => "virtual_geometry_streaming_v1",
            Self::MeshletLodSelectionV1 => "meshlet_lod_selection_v1",
        }
    }
}

/// Declared result when required capabilities are unavailable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TesseraFallback {
    /// Draw the original LOD0 source mesh without virtual geometry.
    SourceLod0Mesh,
    /// Omit the geometry; do not synthesize substitute clusters.
    Omit,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TesseraVertexProfile {
    /// 12 B/vert: 11-11-10 position + oct normal + UV.
    #[default]
    #[serde(rename = "full_12b")]
    Full12B,
    /// 8 B/vert depth/impostor pass.
    #[serde(rename = "depth_only_8b")]
    DepthOnly8B,
    /// 8 B/vert compact full attributes.
    #[serde(rename = "compact_full_8b")]
    CompactFull8B,
    /// 4 B/vert position-only.
    #[serde(rename = "position_only_4b")]
    PositionOnly4B,
    /// 16 B/vert high-precision position.
    #[serde(rename = "high_precision_16b")]
    HighPrecision16B,
}

impl TesseraVertexProfile {
    pub const ALL: [Self; 5] = [
        Self::Full12B,
        Self::DepthOnly8B,
        Self::CompactFull8B,
        Self::PositionOnly4B,
        Self::HighPrecision16B,
    ];

    /// The corresponding Rust variant name in `ClusterVertexProfile`.
    pub const fn current_variant(self) -> &'static str {
        match self {
            Self::Full12B => "Full12B",
            Self::DepthOnly8B => "DepthOnly8B",
            Self::CompactFull8B => "CompactFull8B",
            Self::PositionOnly4B => "PositionOnly4B",
            Self::HighPrecision16B => "HighPrecision16B",
        }
    }

    /// Map a `ClusterVertexProfile` variant name into the IR profile.
    pub fn from_current_variant(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|profile| profile.current_variant() == name)
    }

    /// Packed bytes per vertex, matching `ClusterVertexProfile::stride_bytes`.
    pub const fn stride_bytes(self) -> u8 {
        match self {
            Self::Full12B => 12,
            Self::DepthOnly8B | Self::CompactFull8B => 8,
            Self::PositionOnly4B => 4,
            Self::HighPrecision16B => 16,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraSourceGeometry {
    /// Source-relative locator (for example `rainline/data/beech-2.glb`), not a GPU resource.
    pub source_asset: String,
    pub triangle_count: u32,
    pub vertex_count: u32,
}

/// Data-only mirror of `nanite_cluster_gpu::ClusterBuildConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraClusterBuildConfig {
    pub max_tris_per_cluster: u32,
    pub max_verts_per_cluster: u32,
    pub max_lod_levels: u32,
    pub group_size: u32,
}

impl Default for TesseraClusterBuildConfig {
    fn default() -> Self {
        Self {
            max_tris_per_cluster: MAX_TRIS_PER_CLUSTER,
            max_verts_per_cluster: MAX_VERTS_PER_CLUSTER,
            max_lod_levels: 4,
            group_size: 4,
        }
    }
}

impl TesseraClusterBuildConfig {
    /// Convert the scalar fields of a current `ClusterBuildConfig` without depending on it.
    pub fn from_cluster_build_fields(
        max_tris_per_cluster: usize,
        max_verts_per_cluster: usize,
        max_lod_levels: usize,
        group_size: usize,
    ) -> Result<Self, TesseraRecipeError> {
        let to_u32 = |field: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| TesseraRecipeError::field(field, "does not fit in u32"))
        };
        let config = Self {
            max_tris_per_cluster: to_u32(
                "cluster_build.max_tris_per_cluster",
                max_tris_per_cluster,
            )?,
            max_verts_per_cluster: to_u32(
                "cluster_build.max_verts_per_cluster",
                max_verts_per_cluster,
            )?,
            max_lod_levels: to_u32("cluster_build.max_lod_levels", max_lod_levels)?,
            group_size: to_u32("cluster_build.group_size", group_size)?,
        };
        config.validate()?;
        Ok(config)
    }

    /// Fields to assign to `ClusterBuildConfig` in the renderer.
    pub const fn to_cluster_build_fields(&self) -> (usize, usize, usize, usize) {
        (
            self.max_tris_per_cluster as usize,
            self.max_verts_per_cluster as usize,
            self.max_lod_levels as usize,
            self.group_size as usize,
        )
    }

    pub fn validate(&self) -> Result<(), TesseraRecipeError> {
        if !(1..=MAX_TRIS_PER_CLUSTER).contains(&self.max_tris_per_cluster) {
            return Err(TesseraRecipeError::field(
                "cluster_build.max_tris_per_cluster",
                format!("must be in 1..={MAX_TRIS_PER_CLUSTER}"),
            ));
        }
        if !(3..=MAX_VERTS_PER_CLUSTER).contains(&self.max_verts_per_cluster) {
            return Err(TesseraRecipeError::field(
                "cluster_build.max_verts_per_cluster",
                format!("must be in 3..={MAX_VERTS_PER_CLUSTER}"),
            ));
        }
        if !(1..=MAX_LOD_LEVELS).contains(&self.max_lod_levels) {
            return Err(TesseraRecipeError::field(
                "cluster_build.max_lod_levels",
                format!("must be in 1..={MAX_LOD_LEVELS}"),
            ));
        }
        if !(2..=MAX_GROUP_SIZE).contains(&self.group_size) {
            return Err(TesseraRecipeError::field(
                "cluster_build.group_size",
                format!("must be in 2..={MAX_GROUP_SIZE}"),
            ));
        }
        Ok(())
    }
}

/// Data-only mirror of `nanite_cluster_codec::ClusterEncodeOptions`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraEncodeConfig {
    pub vertex_profile: TesseraVertexProfile,
    /// Optional global grid snap step in metres (`GlobalGridSnap::new`).
    #[serde(default)]
    pub global_grid_snap_m: Option<f32>,
}

impl Default for TesseraEncodeConfig {
    fn default() -> Self {
        Self {
            vertex_profile: TesseraVertexProfile::Full12B,
            global_grid_snap_m: None,
        }
    }
}

impl TesseraEncodeConfig {
    pub fn validate(&self) -> Result<(), TesseraRecipeError> {
        if let Some(step_m) = self.global_grid_snap_m {
            check_range(
                "encode.global_grid_snap_m",
                step_m,
                f32::MIN_POSITIVE,
                1_000_000.0,
            )?;
        }
        Ok(())
    }
}

/// Data-only mirror of `tessera::VeloClusterConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraLodConfig {
    pub full_meshlet_min_px: f32,
    pub coarse_meshlet_min_px: f32,
    pub impostor_min_px: f32,
}

impl Default for TesseraLodConfig {
    fn default() -> Self {
        Self {
            full_meshlet_min_px: 128.0,
            coarse_meshlet_min_px: 36.0,
            impostor_min_px: 1.0,
        }
    }
}

impl TesseraLodConfig {
    /// Convert the scalar fields of a current `VeloClusterConfig`.
    pub fn from_velo_cluster_fields(
        full_meshlet_min_px: f32,
        coarse_meshlet_min_px: f32,
        impostor_min_px: f32,
    ) -> Result<Self, TesseraRecipeError> {
        let config = Self {
            full_meshlet_min_px,
            coarse_meshlet_min_px,
            impostor_min_px,
        };
        config.validate()?;
        Ok(config)
    }

    /// Fields to assign to `VeloClusterConfig` in the renderer.
    pub const fn to_velo_cluster_fields(&self) -> (f32, f32, f32) {
        (
            self.full_meshlet_min_px,
            self.coarse_meshlet_min_px,
            self.impostor_min_px,
        )
    }

    pub fn validate(&self) -> Result<(), TesseraRecipeError> {
        check_range(
            "lod.full_meshlet_min_px",
            self.full_meshlet_min_px,
            f32::MIN_POSITIVE,
            1_000_000.0,
        )?;
        check_range(
            "lod.coarse_meshlet_min_px",
            self.coarse_meshlet_min_px,
            f32::MIN_POSITIVE,
            1_000_000.0,
        )?;
        check_range(
            "lod.impostor_min_px",
            self.impostor_min_px,
            f32::MIN_POSITIVE,
            1_000_000.0,
        )?;
        if self.full_meshlet_min_px < self.coarse_meshlet_min_px
            || self.coarse_meshlet_min_px < self.impostor_min_px
        {
            return Err(TesseraRecipeError::field(
                "lod",
                "thresholds must satisfy full_meshlet_min_px >= coarse_meshlet_min_px >= impostor_min_px",
            ));
        }
        Ok(())
    }
}

/// Data-only mirror of `nanite_virtual_stream::VramPoolBudget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraVramBudget {
    pub max_vram_bytes: u64,
    pub page_size_bytes: u64,
    pub virtual_geometry_bytes: u64,
}

impl Default for TesseraVramBudget {
    fn default() -> Self {
        Self {
            max_vram_bytes: DEFAULT_MAX_VRAM_BYTES,
            page_size_bytes: DEFAULT_PAGE_SIZE_BYTES,
            virtual_geometry_bytes: DEFAULT_VIRTUAL_GEOMETRY_BYTES,
        }
    }
}

impl TesseraVramBudget {
    /// Convert the scalar fields of a current `VramPoolBudget` and validate them.
    pub fn from_vram_pool_fields(
        max_vram_bytes: u64,
        page_size_bytes: u64,
        virtual_geometry_bytes: u64,
    ) -> Result<Self, TesseraRecipeError> {
        let budget = Self {
            max_vram_bytes,
            page_size_bytes,
            virtual_geometry_bytes,
        };
        budget.validate()?;
        Ok(budget)
    }

    /// Fields to assign to `VramPoolBudget` in the renderer.
    pub const fn to_vram_pool_fields(&self) -> (u64, u64, u64) {
        (
            self.max_vram_bytes,
            self.page_size_bytes,
            self.virtual_geometry_bytes,
        )
    }

    pub fn validate(&self) -> Result<(), TesseraRecipeError> {
        if self.max_vram_bytes == 0 {
            return Err(TesseraRecipeError::field(
                "vram.max_vram_bytes",
                "must be positive",
            ));
        }
        if self.page_size_bytes == 0 {
            return Err(TesseraRecipeError::field(
                "vram.page_size_bytes",
                "must be positive",
            ));
        }
        if !self.page_size_bytes.is_power_of_two() {
            return Err(TesseraRecipeError::field(
                "vram.page_size_bytes",
                "must be a power of two",
            ));
        }
        if self.max_vram_bytes < self.page_size_bytes {
            return Err(TesseraRecipeError::field(
                "vram.max_vram_bytes",
                "must be at least one page",
            ));
        }
        if !self.max_vram_bytes.is_multiple_of(self.page_size_bytes) {
            return Err(TesseraRecipeError::field(
                "vram.max_vram_bytes",
                "must be a whole number of pages",
            ));
        }
        if self.virtual_geometry_bytes == 0 {
            return Err(TesseraRecipeError::field(
                "vram.virtual_geometry_bytes",
                "must be positive",
            ));
        }
        if self.virtual_geometry_bytes < self.max_vram_bytes {
            return Err(TesseraRecipeError::field(
                "vram.virtual_geometry_bytes",
                "must be at least max_vram_bytes",
            ));
        }
        if !self
            .virtual_geometry_bytes
            .is_multiple_of(self.page_size_bytes)
        {
            return Err(TesseraRecipeError::field(
                "vram.virtual_geometry_bytes",
                "must be a whole number of pages",
            ));
        }
        Ok(())
    }

    /// Floor of `max_vram_bytes / page_size_bytes`.
    pub fn max_resident_pages(&self) -> u64 {
        self.max_vram_bytes / self.page_size_bytes.max(1)
    }

    /// Floor of `virtual_geometry_bytes / page_size_bytes`.
    pub fn total_virtual_pages(&self) -> u64 {
        self.virtual_geometry_bytes / self.page_size_bytes.max(1)
    }

    /// Virtual working set divided by the physical VRAM cap.
    pub fn oversubscription_ratio(&self) -> f64 {
        if self.max_vram_bytes == 0 {
            0.0
        } else {
            self.virtual_geometry_bytes as f64 / self.max_vram_bytes as f64
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TesseraGeometryBudget {
    /// Hard upper bound on triangles visible in one frame.
    pub max_visible_triangles: u32,
    /// Hard upper bound on simultaneously resident clusters.
    pub max_resident_clusters: u32,
    /// Hard upper bound on indirect draw calls (VeloCluster plans at most 2).
    pub max_draws_per_frame: u16,
    /// Optional authored CPU-frame-time goal, not a measured GPU time.
    #[serde(default)]
    pub target_frame_time_ms: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TesseraRecipeError {
    #[error("tessera geometry recipe JSON: {0}")]
    Json(String),
    #[error("tessera geometry recipe field `{field}`: {message}")]
    Invalid { field: String, message: String },
}

impl TesseraRecipeError {
    fn field(field: &str, message: impl Into<String>) -> Self {
        Self::Invalid {
            field: field.to_owned(),
            message: message.into(),
        }
    }
}

impl TesseraSourceGeometry {
    pub fn validate(&self) -> Result<(), TesseraRecipeError> {
        validate_text("source.source_asset", &self.source_asset, 256)?;
        if self.triangle_count == 0 {
            return Err(TesseraRecipeError::field(
                "source.triangle_count",
                "must be positive",
            ));
        }
        if self.vertex_count == 0 {
            return Err(TesseraRecipeError::field(
                "source.vertex_count",
                "must be positive",
            ));
        }
        Ok(())
    }
}

impl TesseraGeometryBudget {
    pub fn validate(&self, source_triangle_count: u32) -> Result<(), TesseraRecipeError> {
        if self.max_visible_triangles == 0 || self.max_visible_triangles > source_triangle_count {
            return Err(TesseraRecipeError::field(
                "budget.max_visible_triangles",
                format!("must be in 1..={source_triangle_count}"),
            ));
        }
        if self.max_resident_clusters == 0 {
            return Err(TesseraRecipeError::field(
                "budget.max_resident_clusters",
                "must be positive",
            ));
        }
        if self.max_resident_clusters > self.max_visible_triangles {
            return Err(TesseraRecipeError::field(
                "budget.max_resident_clusters",
                "cannot exceed max_visible_triangles (each cluster owns at least one triangle)",
            ));
        }
        if !(1..=MAX_INDIRECT_DRAW_CALLS).contains(&self.max_draws_per_frame) {
            return Err(TesseraRecipeError::field(
                "budget.max_draws_per_frame",
                format!("must be in 1..={MAX_INDIRECT_DRAW_CALLS}"),
            ));
        }
        if let Some(ms) = self.target_frame_time_ms {
            check_range("budget.target_frame_time_ms", ms, f32::MIN_POSITIVE, 1000.0)?;
        }
        Ok(())
    }
}

impl TesseraGeometryRecipe {
    /// Canonical geometry-budget recipe anchored to the documented `beech-2.glb` slice.
    pub fn beech_budget() -> Self {
        Self {
            format_version: FORMAT_VERSION,
            asset_id: "tessera.geometry.beech_budget.v1".to_owned(),
            source_revision: TESSERA_CANONICAL_SOURCE_REVISION.to_owned(),
            seed: 1337,
            units: TesseraUnits::meters_pixels(),
            owner: "tessera".to_owned(),
            fallback: TesseraFallback::SourceLod0Mesh,
            capabilities: BTreeSet::from([
                TesseraCapability::ClusterDagV1,
                TesseraCapability::PackedClusterCodecV1,
                TesseraCapability::CompressedVisBufV1,
                TesseraCapability::VirtualGeometryStreamingV1,
                TesseraCapability::MeshletLodSelectionV1,
            ]),
            source: TesseraSourceGeometry {
                source_asset: "rainline/data/beech-2.glb".to_owned(),
                triangle_count: 5_708,
                vertex_count: 5_708,
            },
            cluster_build: TesseraClusterBuildConfig::default(),
            encode: TesseraEncodeConfig::default(),
            lod: TesseraLodConfig::default(),
            vram: TesseraVramBudget::default(),
            budget: TesseraGeometryBudget {
                max_visible_triangles: 5_708,
                max_resident_clusters: 2_048,
                max_draws_per_frame: 2,
                target_frame_time_ms: Some(16.666_668),
            },
        }
    }

    pub fn validate(&self) -> Result<(), TesseraRecipeError> {
        if self.format_version != FORMAT_VERSION {
            return Err(TesseraRecipeError::field(
                "format_version",
                format!("expected {FORMAT_VERSION}, got {}", self.format_version),
            ));
        }
        validate_asset_id(&self.asset_id)?;
        validate_text("source_revision", &self.source_revision, 256)?;
        validate_text("owner", &self.owner, 128)?;
        if self.capabilities.is_empty() {
            return Err(TesseraRecipeError::field(
                "capabilities",
                "must declare at least one capability",
            ));
        }
        self.source.validate()?;
        self.cluster_build.validate()?;
        self.encode.validate()?;
        self.lod.validate()?;
        self.vram.validate()?;
        self.budget.validate(self.source.triangle_count)?;
        Ok(())
    }

    pub fn from_json(source: &str) -> Result<Self, TesseraRecipeError> {
        let recipe: Self =
            serde_json::from_str(source).map_err(|e| TesseraRecipeError::Json(e.to_string()))?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn to_json(&self) -> Result<String, TesseraRecipeError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| TesseraRecipeError::Json(e.to_string()))
    }
}

fn validate_asset_id(asset_id: &str) -> Result<(), TesseraRecipeError> {
    if asset_id.is_empty() || asset_id.len() > 128 {
        return Err(TesseraRecipeError::field(
            "asset_id",
            "must be 1..=128 bytes",
        ));
    }
    let mut chars = asset_id.chars();
    let Some(first) = chars.next() else {
        unreachable!();
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return Err(TesseraRecipeError::field(
            "asset_id",
            "must start with a lowercase ASCII letter or digit",
        ));
    }
    if !chars
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-' | ':'))
    {
        return Err(TesseraRecipeError::field(
            "asset_id",
            "may only contain lowercase ASCII letters, digits, and . _ - :",
        ));
    }
    Ok(())
}

fn validate_text(field: &str, value: &str, max_bytes: usize) -> Result<(), TesseraRecipeError> {
    if value.is_empty() || value.len() > max_bytes {
        return Err(TesseraRecipeError::field(
            field,
            format!("must be 1..={max_bytes} bytes"),
        ));
    }
    if value.trim() != value {
        return Err(TesseraRecipeError::field(
            field,
            "must not have leading or trailing whitespace",
        ));
    }
    if value.chars().any(char::is_control) {
        return Err(TesseraRecipeError::field(
            field,
            "must not contain control characters",
        ));
    }
    Ok(())
}

fn check_range(field: &str, value: f32, min: f32, max: f32) -> Result<(), TesseraRecipeError> {
    if !value.is_finite() {
        return Err(TesseraRecipeError::field(field, "must be finite"));
    }
    if value < min || value > max {
        return Err(TesseraRecipeError::field(
            field,
            format!("must be in [{min}, {max}], got {value}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beech_geometry_budget_roundtrips_and_has_expected_budget() {
        let recipe = TesseraGeometryRecipe::beech_budget();
        recipe.validate().unwrap();
        assert_eq!(recipe.format_version, FORMAT_VERSION);
        assert_eq!(recipe.asset_id, "tessera.geometry.beech_budget.v1");
        assert_eq!(recipe.source.source_asset, "rainline/data/beech-2.glb");
        assert_eq!(recipe.source.triangle_count, 5_708);
        assert_eq!(recipe.source.vertex_count, 5_708);
        assert_eq!(recipe.budget.max_visible_triangles, 5_708);
        assert_eq!(recipe.budget.max_resident_clusters, 2_048);
        assert_eq!(recipe.budget.max_draws_per_frame, 2);
        assert_eq!(recipe.vram, TesseraVramBudget::default());
        assert_eq!(recipe.vram.max_resident_pages(), 2_048);
        assert_eq!(recipe.vram.total_virtual_pages(), 163_840);
        assert_eq!(recipe.vram.oversubscription_ratio(), 80.0);
        assert_eq!(recipe.units, TesseraUnits::meters_pixels());

        let json = recipe.to_json().unwrap();
        let parsed: TesseraGeometryRecipe = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, recipe);
        assert_eq!(TesseraGeometryRecipe::from_json(&json).unwrap(), recipe);
        assert_eq!(parsed.to_json().unwrap(), json);
    }

    #[test]
    fn unknown_fields_and_enum_values_are_rejected() {
        let mut value = serde_json::to_value(TesseraGeometryRecipe::beech_budget()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .insert("unexpected".into(), serde_json::json!(1));
        let error = TesseraGeometryRecipe::from_json(&value.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown field"), "{error}");

        let mut profile = serde_json::to_value(TesseraGeometryRecipe::beech_budget()).unwrap();
        profile["encode"]["vertex_profile"] = serde_json::json!("floating_point_96b");
        let error = TesseraGeometryRecipe::from_json(&profile.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");

        let mut capability = serde_json::to_value(TesseraGeometryRecipe::beech_budget()).unwrap();
        capability["capabilities"] = serde_json::json!(["ray_tracing_nanite"]);
        let error = TesseraGeometryRecipe::from_json(&capability.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");

        let mut fallback = serde_json::to_value(TesseraGeometryRecipe::beech_budget()).unwrap();
        fallback["fallback"] = serde_json::json!("random_point_cloud");
        let error = TesseraGeometryRecipe::from_json(&fallback.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");

        let mut unit = serde_json::to_value(TesseraGeometryRecipe::beech_budget()).unwrap();
        unit["units"]["screen"] = serde_json::json!("percent");
        let error = TesseraGeometryRecipe::from_json(&unit.to_string()).unwrap_err();
        assert!(error.to_string().contains("unknown variant"), "{error}");
    }

    #[test]
    fn cluster_and_lod_ranges_are_validated() {
        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.max_tris_per_cluster = 0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("cluster_build.max_tris_per_cluster")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.max_tris_per_cluster = MAX_TRIS_PER_CLUSTER + 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.max_verts_per_cluster = 2;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.max_verts_per_cluster = MAX_VERTS_PER_CLUSTER + 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.max_lod_levels = 0;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.group_size = 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.cluster_build.group_size = MAX_GROUP_SIZE + 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.encode.global_grid_snap_m = Some(f32::NAN);
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("encode.global_grid_snap_m")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.encode.global_grid_snap_m = Some(0.0);
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.lod.impostor_min_px = 0.0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("lod.impostor_min_px")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.lod.coarse_meshlet_min_px = 256.0;
        assert!(recipe.validate().unwrap_err().to_string().contains("lod"));
    }

    #[test]
    fn vram_and_geometry_budget_ranges_are_validated() {
        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.vram.page_size_bytes = 3;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("vram.page_size_bytes")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.vram.max_vram_bytes = 0;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.vram.max_vram_bytes = DEFAULT_PAGE_SIZE_BYTES - 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.vram.max_vram_bytes = DEFAULT_PAGE_SIZE_BYTES * 3 + 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.vram.virtual_geometry_bytes = DEFAULT_MAX_VRAM_BYTES - DEFAULT_PAGE_SIZE_BYTES;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.vram.virtual_geometry_bytes = DEFAULT_VIRTUAL_GEOMETRY_BYTES + 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.max_visible_triangles = 0;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.max_visible_triangles = recipe.source.triangle_count + 1;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.max_visible_triangles")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.max_resident_clusters = 0;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.max_resident_clusters")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.max_resident_clusters = recipe.budget.max_visible_triangles + 1;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.max_resident_clusters")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.max_draws_per_frame = 0;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.max_draws_per_frame = MAX_INDIRECT_DRAW_CALLS + 1;
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.budget.target_frame_time_ms = Some(f32::NAN);
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("budget.target_frame_time_ms")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.format_version = FORMAT_VERSION + 1;
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("format_version")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.asset_id.clear();
        assert!(recipe.validate().is_err());

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.capabilities.clear();
        assert!(
            recipe
                .validate()
                .unwrap_err()
                .to_string()
                .contains("capabilities")
        );

        let mut recipe = TesseraGeometryRecipe::beech_budget();
        recipe.source.triangle_count = 0;
        assert!(recipe.validate().is_err());
    }

    #[test]
    fn current_config_shape_conversions_are_trivial_and_checked() {
        let build = TesseraClusterBuildConfig::from_cluster_build_fields(128, 128, 4, 4).unwrap();
        assert_eq!(build, TesseraClusterBuildConfig::default());
        assert_eq!(build.to_cluster_build_fields(), (128, 128, 4, 4));
        assert!(TesseraClusterBuildConfig::from_cluster_build_fields(129, 128, 4, 4).is_err());
        assert!(
            TesseraClusterBuildConfig::from_cluster_build_fields(usize::MAX, 128, 4, 4).is_err()
        );

        let lod = TesseraLodConfig::from_velo_cluster_fields(128.0, 36.0, 1.0).unwrap();
        assert_eq!(lod, TesseraLodConfig::default());
        assert_eq!(lod.to_velo_cluster_fields(), (128.0, 36.0, 1.0));
        assert!(TesseraLodConfig::from_velo_cluster_fields(128.0, 36.0, 0.0).is_err());

        let vram = TesseraVramBudget::from_vram_pool_fields(
            DEFAULT_MAX_VRAM_BYTES,
            DEFAULT_PAGE_SIZE_BYTES,
            DEFAULT_VIRTUAL_GEOMETRY_BYTES,
        )
        .unwrap();
        assert_eq!(vram, TesseraVramBudget::default());
        assert_eq!(
            vram.to_vram_pool_fields(),
            (
                DEFAULT_MAX_VRAM_BYTES,
                DEFAULT_PAGE_SIZE_BYTES,
                DEFAULT_VIRTUAL_GEOMETRY_BYTES
            )
        );
        assert!(
            TesseraVramBudget::from_vram_pool_fields(
                DEFAULT_MAX_VRAM_BYTES,
                DEFAULT_PAGE_SIZE_BYTES + 1,
                DEFAULT_VIRTUAL_GEOMETRY_BYTES
            )
            .is_err()
        );

        for profile in TesseraVertexProfile::ALL {
            assert_eq!(
                TesseraVertexProfile::from_current_variant(profile.current_variant()),
                Some(profile)
            );
        }
        assert_eq!(
            TesseraVertexProfile::ALL.map(TesseraVertexProfile::stride_bytes),
            [12, 8, 8, 4, 16]
        );
        assert_eq!(
            TesseraVertexProfile::from_current_variant("Full12B"),
            Some(TesseraVertexProfile::Full12B)
        );
        assert_eq!(TesseraVertexProfile::from_current_variant("Bogus"), None);
    }
}
