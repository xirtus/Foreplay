// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust GPU-first procedural terrain synthesis (`foreplay-terrain`, `MPL-2.0`).
//!
//! Provides:
//! - [`graph`]: Arena-backed [`TerrainGraph`] DAG with generational [`NodeId`]s,
//!   per-node [`ResolutionTier`] inheritance/overrides (`256`–`8K`), deterministic
//!   256-bit [`MerkleHash`] content-addressing, cycle rejection, and lazy dirty-node
//!   caching ([`GraphCache`]).
//! - [`field`]: [`HeightField`] (`f32` grid, `u16` quantized round-trip export,
//!   bilinear/bicubic sampling, analytical normal/slope/curvature queries),
//!   named [`MaskField`] layers (`f32`/`u8`), `RGBA16F`-compatible [`RoadsideField`],
//!   and [`TerrainChunkOutput`].
//! - [`layered_erosion`]: rock, debris, sediment and water in metres, with a feature
//!   size in metres so that gullies do not follow the grid resolution.
//! - [`noise`]: Seed-deterministic SIMD-friendly CPU and WGSL (`FBM_WGSL`,
//!   `RIDGED_WGSL`, `DOMAIN_WARP_WGSL`) value, gradient, simplex, and Voronoi noise.
//! - [`gpu_pool`]: [`GpuComputePool`] managing ping-pong `wgpu::Texture` and storage
//!   buffer descriptors, Naga/device WGSL validation helpers, and dual
//!   [`TerrainComputeBackend`] implementations ([`CpuParallelBackend`] over
//!   `std::thread::scope` and [`WgpuComputeBackend`]).

#![forbid(unsafe_code)]

pub mod aeolian;
pub mod cliffs;
pub mod clipmap;
pub mod colorize;
pub mod contact_trail;
pub mod erosion;
pub mod field;
pub mod genesis_ecology;
pub mod glaciation;
pub mod gpu_pool;
pub mod graph;
pub mod hydrology;
pub mod interchange;
pub mod landform;
pub mod layered_erosion;
pub mod local_edit;
pub mod moonshots;
pub mod noise;
pub mod poly_cop;
pub mod roads;
pub mod roadside;
pub mod rockforge;
pub mod shore_contact;
pub mod shore_pulse;
pub mod shore_recipe_runtime;
pub mod terrain_brush;
pub mod terrain_recipe;
pub mod vector;

pub use clipmap::{
    ClipmapLodRange, ClipmapVertex, EMPTY_REGION_SLOT, GpuClipmapPbrUniforms,
    PackedTerrainControl32, REGION_PAGE_TABLE_DIM, REGION_PAGE_TABLE_SLOTS, SparseRegionGrid,
    TERRAIN_CLIPMAP_PBR_WGSL, TerrainClipmapMesh, TerrainRegionPage, UnpackedTerrainControl,
};
pub use field::{
    CurvatureInfo, HeightField, MaskData, MaskField, QuantizedHeightMap, RoadsideCell,
    RoadsideField, ScatterPoint, TerrainChunkOutput,
};
pub use gpu_pool::{
    BufferSlotDesc, CpuParallelBackend, GpuCliffStrataUniforms, GpuCombineUniforms, GpuComputePool,
    GpuExecutionMode, GpuHydraulicStepUniforms, GpuNormalizeWarpUniforms, GpuTerraceUniforms,
    GpuThermalStepUniforms, PingPongPair, TERRAIN_ANALYTICAL_MASKS_WGSL, TERRAIN_CLIFF_STRATA_WGSL,
    TERRAIN_COMBINE_WGSL, TERRAIN_HYDRAULIC_STEP_WGSL, TERRAIN_NORMALIZE_WARP_WGSL,
    TERRAIN_TERRACE_WGSL, TERRAIN_THERMAL_EXACT_WGSL, TerrainComputeBackend, TerrainPipelineKind,
    TextureSlotDesc, WgpuComputeBackend, WgslReflectionSummary, apply_domain_warp_field_cpu,
    apply_terrace_cpu, try_create_default_wgpu_device, validate_wgsl_naga, validate_wgsl_on_device,
};
pub use graph::{
    AeolianDunesConfig, Cliff27DConfig, ColorizeConfig, CombineConfig, CombineOp, EvalReport,
    GlaciationConfig, GraphCache, HydraulicErosionConfig, LivingWeatheringConfig, MerkleHash,
    MerkleHasher, MountainConfig, MountainMode, NodeBlend, NodeId, NoiseFbmConfig, OutputConfig,
    ResolutionTier, RoadNetworkConfig, SRiverConfig, StochasticTransportConfig, TerrainGraph,
    TerrainNode, TerrainNodeKind, ThermalErosionConfig, VectorReshapeConfig,
};
pub use layered_erosion::{
    ErosionMasks, ErosionPreset, LayeredErosion, LayeredErosionConfig, LayeredErosionOutput,
    MassLedger, erode_layered,
};
pub use moonshots::{
    GpuMicroReliefUniforms, MAX_MICRO_RELIEF_WEIGHTS, MICRO_RELIEF_UPSAMPLE_WGSL,
    MICRO_RELIEF_UPSCALER_WGSL, MicroReliefSample, MicroReliefTileOutput,
    MicroReliefWaveletUpscaler,
};
pub use noise::{
    DOMAIN_WARP_WGSL, FBM_WGSL, GpuNoiseUniforms, NOISE_COMMON_WGSL, NoiseBasis, NoiseConfig,
    NoiseMode, RIDGED_WGSL,
};
pub use poly_cop::{
    COP_CHANNEL_PACK_WGSL, COP_CURL_WARP_WGSL, COP_CURVATURE_WEAR_WGSL, COP_HEIGHT_TO_NORMAL_WGSL,
    COP_MIX_BLEND_WGSL, COP_SLOPE_BLUR_WGSL, COP_STRATA_RAMP_WGSL, COP_WORLEY_CELL_WGSL,
    ChannelPackConfig, CompiledWgslCopSource, CopBlendMode, CopCable, CopCableKind, CopEvalReport,
    CopInputConfig, CopNode, CopNodeId, CopNodeKind, CopRaster, CurlWarpConfig,
    CurvatureWearConfig, GeoAttrPixel, GpuCopUniforms, HeightToNormalConfig, MixBlendConfig,
    OpenPbrSurfaceBundle, PbrAssembleConfig, PolyCopCache, PolyCopGpu, PolyCopGraph,
    SdfBrickSliceData, SlapCompConfig, SlapCompMode, SlapCompState, SlopeBlurConfig, SlopeBlurMode,
    StrataRampConfig, StrataRampStop, WgslBindDecl, WgslBindKind, WgslCopNodeConfig,
    WorleyCellConfig, WorleyMode, build_geo_attr_cable, compile_wgsl_cop_source,
};

use thiserror::Error;

/// Errors returned by `foreplay-terrain` graph, field, noise, and compute operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TerrainError {
    /// Grid width or height was zero or overflowed element count.
    #[error("invalid grid dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    /// Input field dimensions did not match the expected dimensions.
    #[error("grid dimension mismatch: expected {expected_w}x{expected_h}, got {got_w}x{got_h}")]
    DimensionMismatch {
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },

    /// Buffer or byte slice length did not match grid dimensions.
    #[error("data length mismatch for {context}: expected {expected}, got {got}")]
    LengthMismatch {
        context: &'static str,
        expected: usize,
        got: usize,
    },

    /// Invalid scalar parameter, cell size, or range.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Referenced node ID does not exist or its generation is stale.
    #[error("unknown or stale node id: index={index}, generation={generation}")]
    UnknownNode { index: u32, generation: u32 },

    /// Adding an edge would create a cycle in the DAG.
    #[error("cycle detected connecting {from:?} -> {to:?}")]
    CycleDetected { from: NodeId, to: NodeId },

    /// Input port index exceeds the target node's supported port count.
    #[error("invalid input port {port} on node {node:?} (max {max_ports})")]
    InvalidInputPort {
        node: NodeId,
        port: usize,
        max_ports: usize,
    },

    /// A required input port on a node was left disconnected.
    #[error("missing required input port {port} on node {node:?}")]
    MissingRequiredInput { node: NodeId, port: usize },

    /// Graph has no `Output` node when `evaluate` was called without an explicit target.
    #[error("terrain graph has no Output node")]
    MissingOutputNode,

    /// Graph has multiple `Output` nodes when `evaluate` was called without a target node.
    #[error("terrain graph has multiple Output nodes ({count}); evaluate an explicit node")]
    AmbiguousOutputNodes { count: usize },

    /// Named resource slot was not found in the GPU compute pool.
    #[error("unknown GPU pool slot `{0}`")]
    UnknownPoolSlot(String),

    /// WGSL parse or Naga validation failure.
    #[error("WGSL validation failed for `{label}`: {message}")]
    WgslValidation { label: String, message: String },

    /// Compute backend execution failure.
    #[error("compute backend error: {0}")]
    BackendExecution(String),

    /// Serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Convenience result alias for `foreplay-terrain`.
pub type Result<T> = std::result::Result<T, TerrainError>;
