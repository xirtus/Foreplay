pub mod anatomy;
pub mod arbor_nanite_gpu;
pub mod arbor_workgraph_pass;
pub mod flora_cwbvh_bridge;
pub mod atmosphere;
pub mod beauty_clay;
pub mod benchmark;
pub mod coverage_mips;
pub mod canopy_horizon;
pub mod det_math;
pub mod bobbin_jit;
pub mod canvas2d;
pub mod canvas2d_gpu;
pub mod celestial;
pub mod cine_postprocess;
pub mod clob_v2;
pub mod clustered_decals;
pub mod clustered_lighting;
pub mod console_magic;
pub mod continuum;
pub mod continuum_vfx;
pub mod crowd_impostor;
pub mod crowd_renderer;
pub mod iguazu;
pub mod cwbvh_batch_ray;
pub mod destructible_meshlet;
pub mod fabric_optics;
pub mod fluid_flip_gpu;
pub mod fluid_flux_exact_gpu;
pub mod fluid_flux_gpu;
pub mod fluid_houdini_upgrade;
pub mod fluid_particles_gpu;
pub mod fluid_ssfr_gpu;
pub mod fluid_surface;
pub use neptune;
pub use neptune::acoustics as fluid_acoustics;
pub use neptune::lip_extractor as fluid_lip_extractor;
pub mod ifft_ocean;
pub mod ifft_ocean_cpu;
pub use neptune::ocean_render;
pub use neptune::vapor as fluid_spray_volume;
pub use neptune::waterfall as fluid_waterfall_streaks;
pub use neptune::world as neptune_world;
pub mod flux_swarm;
pub mod frame_pipeline_1000fps;
pub mod gaussian_causal_splats;
pub mod gen2_moonshots;
pub mod gi_probes;
pub mod gpu_foliage_cull;
pub mod gpu_gi_compute;
pub mod gpu_grass_compute;
pub mod gpu_particles_advanced;
pub mod gpu_pathtracer;
pub mod gpu_scratch;
pub mod gpu_visbuf_3dgs_sr;
pub mod hybrid_rt_gi;
pub mod hybrid_visbuf_sdf;
pub mod instinct_crowd_gpu;
pub mod instinct_skin_palette;
pub mod late_frame_warp;
pub mod lightmapper_bake;
pub mod lumen_vsm_hair_volumes;
pub mod lumen_zero;
#[cfg(test)]
mod material_test;
pub mod megalights_substrate;
pub mod meshlet;
pub mod multimesh_indirect;
pub mod nanite_breakthroughs;
pub mod nanite_bvh_tile;
pub mod nanite_cluster_codec;
pub mod mst_ground_system;
mod cluster_carry;
pub mod nanite_cluster_gpu;
pub mod nanite_cluster_pages;
pub mod nanite_compressed_visbuf;
pub mod nanite_dag_heuristics;
pub mod nanite_frame_graph;
pub mod nanite_skinned_fastpath;
pub mod nanite_sw_raster;
pub mod nanite_virtual_stream;
pub mod nanite_vsm_sparse_sdf;
pub mod neural_cloth_gpu;
pub mod neptune_plugin;
pub mod water;
pub mod neural_microframe;
pub mod neural_wavelet_gi;
pub mod noir_atmosphere;
pub mod ntc;
pub mod occlusion_cull;
pub mod pbr_gi;
pub mod pbr_material_atlas;
pub mod perceptual;
pub mod persona_crowd_anim_gpu;
pub mod persona_frame_graph;
pub mod persona_gpu;
pub mod persona_hair_gpu;
pub mod persona_person_gpu;
pub mod persona_portrait;
pub mod persona_skin_eye_gpu;
pub mod pipeline;
pub mod pipeline_cache;
pub mod precipitation;
pub mod presentation;
pub mod rays_house;
pub use rays_house::pipeline::{PIXSOMA_V2_WEIGHTS_ENV, RealVideoPostConfig};
pub mod screen_space_gi;
pub mod sexos_gpu;
pub mod shader;
pub mod subsurface_taa;
pub mod temple_dispatch;
pub mod temple_gpu;
pub mod tessera;
pub mod textures;
pub mod unified_pipeline;
pub mod vellum_gpu;
pub mod velo_cluster;
pub mod visbuf_pipeline;
pub mod volumetric_fog;
pub mod vram_lean;
pub mod wavefront_restir;
pub mod weather_surface;
pub mod wgpu_backend;
pub mod zero_copy_viewport;

pub use benchmark::{DrawCommand, RenderBenchmarkReceipt, run_10k_entity_render_benchmark};
pub use bobbin_jit::{
    BOBBIN_FUTAMURA_TEMPLATE_WGSL, BOBBIN_SM86_ARCH, BOBBIN_SM86_MAGIC, BobbinLiveSpecializer,
    BobbinMaterialKernelKind, Fnv1aBuildHasher, Fnv1aHasher, FutamuraMicroKernel,
    FutamuraSpecializationKey, FutamuraTierFlags, ShaderSpecializationKey, SpecializedKernel,
    fnv1a_64, fold_wgsl_template, partial_evaluate_wgsl,
};
pub use canvas2d::{
    CanvasBatch2D, CanvasBoneWeight2D, CanvasItem, CanvasItemBatcher2D, CanvasItemKind,
    CanvasModulate, CanvasPolygon2D, CanvasVertex2D, DirectionalLight2D, LightOccluder2D,
    OccluderCullMode, PointLight2D, Rect2D, SdfLightField2D,
};
pub use canvas2d_gpu::{
    CANVAS2D_GEOMETRY_WGSL, CANVAS2D_GROUP_COMPOSITE_WGSL, CANVAS2D_JFA_SDF_WGSL,
    CANVAS2D_LIGHT_RESOLVE_WGSL, Canvas2DGpuConfig, Canvas2DGpuInput, Canvas2DGpuOutput,
    Canvas2DGpuRenderer, Canvas2DSurfaceTexture, CanvasGroup2D, CanvasGroupBlendMode,
    compute_exact_sdf_cpu,
};
pub use celestial::{
    CelestialClock, CelestialFeelSpec, CelestialVault, DayPhase, EARTH_OBLIQUITY_DEG,
    SIDEREAL_MONTH_DAYS, SYNODIC_MONTH_DAYS, SkyAtmosphereConfig, SkyPalette, StarRecord,
    SunMoonEphemeris, evaluate_sky_direction_color, evaluate_sky_palette, kelvin_to_linear_rgb,
    mie_phase_hg, rayleigh_phase,
};
pub use cine_postprocess::{
    COLOR_GRADE_LUT_LEN, COLOR_GRADE_LUT_SIZE, CineCameraLens, ColorGradeLut3D, ColorGradePreset,
    FilmPostConfig, FilmPostReceipt, REAL_VIDEO_FLAG_LOCKED_TEXT_UI, RealVideoGpuTiming,
    RealVideoGuidePixel, TemporalCinemaConfig, TemporalCinemaStabilizerGpuRunner,
    TemporalExposureState, UnifiedFilmPostPass,
};
pub use clob_v2::{
    CLOB_V2_MAGIC, CLOB_V2_TOTAL_BYTES, ClobV2, ClobV2Error, PAIRED_CARTRIDGE_BYTES,
    ShadowFloor32,
};
pub use clustered_lighting::{
    CLUSTER_BINNING_COMPUTE_WGSL, CSM_CASCADE_COUNT, ClusterAabb, ClusterGridConfig,
    ClusteredLight3D, CpuClusterBinResult, DEFAULT_CLUSTER_GRID_X, DEFAULT_CLUSTER_GRID_Y,
    DEFAULT_CLUSTER_GRID_Z, DEFAULT_MAX_LIGHTS_PER_CLUSTER, DEFAULT_SHADOW_MAP_RESOLUTION,
    GpuClusterUniforms, GpuClusteredLight, GpuCsmCascade, GpuShadowEntry, GpuTonemapUniforms,
    HdrExposureConfig, MAX_CLUSTERED_LIGHTS, MAX_OMNI_SHADOW_CASTERS, MAX_SPOT_SHADOW_CASTERS,
    ShadowAtlasPlan, ShadowConfig, ShadowRenderJob, ShadowStabilizationMode, TONEMAP_RESOLVE_WGSL,
    TonemapOperator, apply_exposure_and_tonemap_cpu, bin_lights_cpu,
    build_clustered_lights_and_shadow_plan, compute_cluster_aabbs_cpu, compute_csm_cascades,
    compute_pssm_splits, compute_single_cluster_aabb, compute_temporal_shadow_jitter,
    evaluate_light_attenuation, f16_bits_to_f32, f32_to_f16_bits, halton_sequence,
    linear_to_srgb_channel, octahedral_decode, octahedral_encode, sphere_intersects_aabb,
    spot_cone_intersects_aabb, vogel_disk_sample,
};
pub use console_magic::{
    AnalyticMaterialPreset, AnalyticPbrOutput, CHECKERBOARD_BAYER_PATTERN,
    CheckerboardTemporalScheduler, DEFAULT_IMPOSTOR_DISTANCE_M, IMPOSTOR_QUAD_TRIANGLES,
    MathMaterialTier, OctahedralImpostorAtlas, OctahedralSample, PALETTE_INDEX_BYTES,
    PALETTE_MATERIAL_CAPACITY, PaletteIndexedMaterialTable, PaletteMaterialEntry,
    STANDARD_INSTANCE_MATERIAL_BYTES, TIER0_MAX_DISTANCE_M, TIER1_MAX_DISTANCE_M,
    evaluate_analytic_pbr, evaluate_math_material_lod, evaluate_vertex_sh_pbr,
    select_material_tier,
};
pub use cwbvh_batch_ray::{
    AcousticProbeSnapshot, BatchRayDesc, BatchRayHit, BatchRayKind, BatchRayReceipt,
    CwbvhBatchRaycaster,
};
pub use destructible_meshlet::{
    DEFAULT_MAX_MESHLET_PAGES, DEFAULT_MESHLETS_PER_PAGE, DEFAULT_TRIANGLES_PER_PAGE,
    DestructibleBrickInput, DestructibleWorldMutator, DynamicMeshletPagePool, MeshletPageSlot,
    MutationReceipt, brick_mesh_id, triangles_from_indexed_mesh,
};
pub use fluid_flux_exact_gpu::{
    FLUID_FLUX_CAUSTICS_WGSL, FLUID_FLUX_EXACT_WGSL, FLUID_FLUX_HEIGHT_WET_WGSL,
    FLUID_FLUX_INVERSE_MASK_WGSL, FLUID_FLUX_NORMAL_MAP_WGSL, FLUX_INVERSE_EMPTY_DIST,
    FluidFluxExactConfig, FluidFluxExactGpu, FluxCausticsGpu, FluxExactModifier,
    FluxExactModifierKind, FluxInverseMaskGpu, FluxInverseVolumeKind, FluxInverseVolumePrimitive,
    FluxNormalMapGpu, MAX_EXACT_MODIFIERS, MAX_INVERSE_VOLUMES, TensorParityReport,
    UE59_DRY_WALL_EPS, eval_inverse_sdf_cpu,
};
pub use flux_swarm::{
    AnalyticForceField, FLUX_PARTICLE_STRIDE_BYTES, FluxParticle32, FluxSwarmEngine,
    FluxSwarmStepReceipt,
};
pub use frame_pipeline_1000fps::{
    FULL_FRAME_STAGE_COUNT, FrameBudget1000FpsEngine, FrameBudgetReceipt,
    LATE_LATCH_ROOT_WORD_OFFSET, LateLatchCamera, PIPELINE_STAGES, PUSHBUF_CAPACITY_WORDS,
    PipelineStageRole, PipelinedFrameArena, PipelinedFrameSlot, SoaTransformBuffer,
};
pub use gen2_moonshots::{
    CHRONOS_EMITTER_BYTES, ChronosEmitter64, GEN2_MOONSHOTS_WGSL, Gen2EfficiencyScorecard,
    Gen2GpuSmokeInput, Gen2HardwareExecReceipt, HOLOBRICK_BYTES, HOLOBRICK_VOXEL_COUNT,
    HOLOBRICK_VOXEL_DIM, HOLOPRISM_FACE_BYTES, HOLOPRISM_MAX_FACES, HOLOPRISM_MODE_COUNT,
    HoloBrickHit, HoloPrismFace64, HoloPrismHit, HoloPrismIllumSample, HoloPrismJet2,
    HoloPrismSurface, HolographicCascadeConfig, MAX_VORTON_RINGS, PenumbraCascadeLevel,
    PenumbraHologramResult, PenumbraHologramSolver, PortalConnection, PortalHarmonicNetwork,
    PortalShTransferRoom, PortalTransferReceipt, SdfOccluderEmitter, SpectralSwarmFrameOutput,
    SpectralSwarmGridConfig, StatelessParticleSample, UnifiedHoloBrick64, VORTON_RING_BYTES,
    VortonFluidField, VortonRing64, benchmark_gen2_vs_ue5_and_gen1, evaluate_frustum_visible_swarm,
    execute_gen2_gpu_smoke_on_device,
};
pub use gi_probes::{
    DEFAULT_PMREM_MIP_COUNT, DEFAULT_PMREM_RESOLUTION, GiEnvironment, GpuGiUniforms,
    GpuIrradianceProbe, GpuLightmapSh9Probe, GpuReflectionProbe, GpuSdfGiCascade, LightmapShVolume,
    MAX_REFLECTION_PROBES, PmremCubemap, ReflectionProbe, SDF_CLIPMAP_GI_UPDATE_WGSL,
    SDF_GI_MAX_CASCADES, SdfClipmapCascade, SdfClipmapConfig, SdfClipmapGi, SdfScenePrimitive,
    Sh9Coefficients, SkyEnvironmentDesc, cube_face_uv_to_dir, dir_to_cube_face_uv, env_brdf_approx,
    evaluate_reflection_probes_cpu,
};
pub use gpu_gi_compute::{
    GpuEmitter, GpuRadianceCascadesResult, GpuRadianceCascadesSolver, GpuRadianceProbe,
};
pub use gpu_pathtracer::{
    GpuBvhNode, GpuComputePathTracer, GpuPathCamera, GpuPathScene, GpuPathTraceOutput,
    GpuPathTriangle,
};
pub use gpu_scratch::{
    ComputeBinding, ComputeEncoderHelper, GpuAllocMetrics, GpuBufferPool, GpuBufferSlot,
};
pub use gpu_visbuf_3dgs_sr::{
    Composite3dgsOutput, FOREPLAY_SR_WGSL, ForeplaySrConfig, ForeplaySrHistoryBuffer,
    ForeplaySrOutput, ForeplaySrUpscaler, GPU_VISBUF_CULL_RESOLVE_WGSL, GPU_VISBUF_RASTER_WGSL,
    GaussianSplat3D, GpuDispatchIndirectArgs, GpuGaussianSplat3D, GpuIndirectDrawIndexedArgs,
    GpuMeshletCullDesc, GpuVisBufCullStats, GpuVisBufCullUniforms, GpuVisBufFrameOutput,
    GpuVisBufInstance, GpuVisBufResolveStats, GpuVisBufVertex, GpuVisBufferTexel,
    HYBRID_3DGS_COMPOSITE_WGSL, HardwareVisBufferDispatcher, MAX_VISBUF_MESHLET_TRIS,
    ProjectedSplat2D, VISBUF_CLEAR_DEPTH_BITS, VISBUF_CLEAR_PAYLOAD, VISBUF_INSTANCE_BITS,
    VISBUF_MESHLET_BITS, VISBUF_PRIM_BITS, build_visbuf_meshlets, composite_3dgs_over_visbuffer,
    composite_3dgs_over_visbuffer_gpu, eval_sh_deg3_rgb, float_to_sortable_u32, halton_jitter_2_3,
    pack_visbuf_payload, project_and_sort_3dgs_splats, radix_sort_splat_depth_keys, rgb_to_ycocg,
    unpack_visbuf_payload, ycocg_to_rgb,
};
pub use lumen_zero::{
    LUMEN_ZERO_CHECKERBOARD_PATTERN, LUMEN_ZERO_DEFAULT_MID_MAX_M, LUMEN_ZERO_DEFAULT_NEAR_MAX_M,
    LUMEN_ZERO_MAX_TEMPORAL_M, LumenZeroConfig, LumenZeroFrameReceipt, LumenZeroGiEngine,
    LumenZeroTier, evaluate_far_sky_bounce, evaluate_mid_cascade,
};
pub use meshlet::{
    CLUSTERS_PER_PAGE, ClusterPageEntry, ClusterPageTable, GpuDrawIndexedIndirect,
    GpuMeshletBounds, GpuMeshletCullUniforms, GpuMeshletCuller, HiZPyramid, HiZTwoPassResult,
    MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, Meshlet, MeshletClusterNode, MeshletDag,
    VIS_CLEAR_PIXEL, VIS_CLUSTER_ID_MASK, VisBuffer, WGSL_MESHLET_CULL_COMPUTE, build_meshlet_dag,
    build_meshlet_dag_with_locks, build_meshlets, build_meshlets_ordered, cull_hiz_two_pass,
    cull_meshlets, depth_f32_to_u32, depth_u32_to_f32, pack_gpu_meshlets, pack_meshlet_indices,
    pack_vis_pixel, unpack_vis_pixel,
};
pub use neptune::{
    InfiniteOceanCamera, InfiniteOceanConfig, InfiniteOceanRenderer, NeptuneAcousticRing,
    NeptuneAcousticTelemetry, NeptuneCameraView, NeptunePreset, NeptuneRenderTargets, NeptuneWorld,
    NeptuneWorldConfig,
};
pub use neptune_plugin::{NeptuneAudioMix, NeptunePlugin, NeptunePluginConfig, NeptunePresetKind};
pub use neural_microframe::{
    CoResidentViewKind, CoResidentVramBridge, CoResidentVramView, DynamicWearLatents,
    InlineFntcMaterialEvaluator, InlinePbrSample, MicroFrameMultiplier, MicroFrameReceipt,
    TENSOR_CORE_WORKGROUP_TILE_BYTES, TensorMicroFrameExtrapolator,
    equivalent_bc7_pbr13_vram_bytes,
};
pub use noir_atmosphere::{
    GpuNoirAtmosphereUniforms, GpuNoirRainDrop, NOIR_CITY_BLOCK_SIZE_M, NOIR_CITY_PITCH_M,
    NOIR_CITY_ROAD_WIDTH_M, NOIR_CYBER_ATMOSPHERE_WGSL, NOIR_ISLAND_COAST_RADIUS_M, NOIR_WET_F0,
    NoirAtmosphereConfig, NoirCullDecision, NoirDetailKind, NoirDetailRangeCuller, NoirFeelSpec,
    NoirFogSample, NoirQualityTier, NoirSearchlight, NoirTierBudget, WetPuddleSample,
    bayer_dither_threshold, eval_noir_height_fog, eval_searchlight_rain_beam,
    eval_wet_puddle_ripple, fresnel_schlick_noir, henyey_greenstein_noir, rain_streak_modulation,
    should_draw_dithered,
};
pub use pbr_gi::{
    PbrMaterialDesc, PbrViewportParams, RadianceCascade2D, RenderTriangleMesh, VoxelGiGrid,
    agx_tonemap_srgb, render_shaded_pbr_viewport_rgba8,
};
pub use pbr_material_atlas::{
    HdrDepthResolvePipeline, HdrDepthResolvePixel, HdrDepthResolveResult, HdrDepthSceneQuad,
    PBR_ATLAS_LAYER_COUNT, PbrAtlasLayer, ProceduralPbrAtlas, ProceduralPbrLayerData,
    UploadedPbrAtlasTextures, compute_water_thickness_and_fade, linear_to_ndc_depth_wgpu,
    linearize_depth_wgpu,
};
pub use perceptual::{compute_psnr_rgba8, compute_ssim_rgba8};
pub use persona_crowd_anim_gpu::{
    CROWD_PGA_WORKGROUP_SIZE, CrowdAnimDispatchUniforms, CrowdAnimStepDesc, CrowdNpcStateGpu,
    PERSONA_CROWD_PGA_COMPUTE_WGSL, PersonaCrowdAnimGpuPipeline, validate_wgsl_on_device,
};
pub use persona_frame_graph::{
    PersonaFrameGraphConfig, PersonaFrameGraphPipeline, PersonaFrameGraphTelemetry,
};
pub use persona_gpu::{
    PERSONA_DEFORM_COMPUTE_WGSL, PERSONA_HAIR_CARD_WGSL, PERSONA_MESH_SSS_WGSL,
    PERSONA_SKIN_SSS_WGSL, PersonaAuthoredSkinChannels, PersonaCameraOverride,
    PersonaCharacterSubmesh,
    PersonaDeformUniforms, PersonaEyeIrisAuthored, PersonaEyeLookOverride, PersonaGpuFrameDispatch,
    PersonaHairCardQuadGpu, PersonaHairUniforms, PersonaLineupEntry, PersonaLodBudget,
    PersonaMeshInput, PersonaSkinFrameUniforms, PersonaSkinningMode, PersonaStudioLightingOverride,
};
pub use persona_hair_gpu::{
    HairCurveCwbvh8Upload, HairCurveSegGpu, HairParticleGpu, HairStrandMetaGpu,
    HairVoxelPressureGpu, HairXpbdGpuUpload, HairXpbdSimUniformsGpu, HeroStrandSegmentGpu,
    HeroStrandUniformsGpu, MarschnerHairUniformsGpu, PERSONA_HAIR_FTL_XPBD_WGSL,
    PERSONA_HAIR_MARSCHNER_WGSL, PERSONA_HAIR_STRAND_3D_WGSL, PersonaHairGpuPipeline,
    PersonaHeroStrandPass, evaluate_energy_conserving_marschner_dual_scatter,
};
pub use persona_skin_eye_gpu::{
    CORNEA_IOR, ChebyshevKanFasciaModel, KAN_FASCIA_CHEBYSHEV_DEGREE, KAN_FASCIA_CHEBYSHEV_TERMS,
    KAN_FASCIA_HIDDEN_DIM, KAN_FASCIA_INPUT_DIM, KAN_FASCIA_OUTPUT_DIM, KAN_FASCIA_WEIGHT_BYTES,
    KAN_FASCIA_WEIGHT_SCALARS, ML_DEFORMER_BASELINE_BYTES, PERSONA_EYE_WGSL,
    PERSONA_KAN_FASCIA_WGSL, PERSONA_SKIN_MICRO_WGSL, PersonaEyeGpuPass, PersonaEyeUniforms,
    PersonaEyeVertexGpu, PersonaEyeVertexLayout, PersonaFasciaVertexInGpu,
    PersonaFasciaVertexOutGpu, PersonaKanFasciaUniforms, PersonaSkinMicroUniforms, TEAR_FILM_IOR,
    TightGarmentContactVertex, eval_chebyshev_deg4_clenshaw, pack_tight_garment_contact_u32,
    unpack_tight_garment_contact_u32,
};
pub use pipeline::{
    EmissionShape, Frustum, GpuParticles3DSim, Particle3D, Plane, ViewportDebugDraw,
    cull_aabbs_frustum,
};
pub use sexos_gpu::{
    Aabb3, CachedBlas, Cwbvh8, Cwbvh8Node, Cwbvh8Stats, CwbvhRefitReceipt, DirectAssetKind,
    DirectTransferRecord, ForeplaySatinStage, GpuDirectAssetStreamer, IommuLendState,
    SasSharedCapability, SasStudioBus, SatinFrameBatch, SatinPlatformBridge, SatinRootTable,
    SatinStageDispatch, StudioPeer, TlasBlasCache, TlasInstanceDesc, TlasSyncStats,
    UsermodeSubmitRing,
};
pub use shader::{
    ShaderCompileError, ShaderType, ShaderUniform, UniformHint, UniformType, VisualShaderGraph,
    VisualShaderNode, compile_gdshader_to_wgsl,
};
pub use tessera::{
    DGF128_DEFAULT_GRID_EXP, DGF128_MAX_TRIS, DGF128_MAX_VERTS, DGF128_VISBUF_DECODE_WGSL,
    DecodedDgfBlock, DgfBlock128, DgfBlockPool, DielectricBoundaryResult, DielectricMedium,
    MAX_DIELECTRIC_DEPTH, NestedDielectricStack, TESSERA_NESTED_DIELECTRIC_RESOLVE_WGSL,
    TesseraClusterPipeline, TesseraFramePlan, TesseraWorkGraphOutput, TesseraWorkGraphStage,
};
pub use textures::{DecodedTexture, GpuTexture, MipFilter, TextureAssetLoader, TextureError};
pub use unified_pipeline::{
    CompiledWgpuMaterialPipeline, GdShaderDrawItem3D, GdShaderMaterialParams, GdShaderSceneLight,
    GdShaderSpatialSceneUniforms, GdShaderUniformValue, GdShaderVertex3D, ImportedImage,
    ImportedPbrTextures, UnifiedBakedLightingReceiver, UnifiedDrawExtras, UnifiedMultiMeshDraw,
    UnifiedPipelineConfig, UnifiedReadbackMode, UnifiedRenderFrameInput, UnifiedRenderFrameOutput,
    UnifiedSceneRenderer, compile_gdshader_for_wgpu_material,
    compile_gdshader_for_wgpu_material_with_options,
};
pub use velo_cluster::{
    VELOCLUSTER_COARSE_TRIANGLE_DIVISOR, VELOCLUSTER_IMPOSTOR_INDICES,
    VELOCLUSTER_IMPOSTOR_TRIANGLES, VELOCLUSTER_MAX_INDIRECT_DRAWS, VELOCLUSTER_VERTEX_BYTES,
    VeloClusterBucketCapacities, VeloClusterConfig, VeloClusterEngine, VeloClusterFramePlan,
    VeloClusterInstance, VeloLodRepresentation,
};
pub use visbuf_pipeline::{OneDrawVisBufPipeline, VisBufFrameStats};
pub use vram_lean::{
    AliasedPlacement, AliasingPlan, DEFAULT_VRAM_ALIGNMENT, QUANTIZED_VERTEX_BYTES,
    QuantizedMeshletVertex, STANDARD_VERTEX_BYTES, TransientResourceDesc, TransientVramAliaser,
    bandwidth_savings_vs_standard_48b, quantize_meshlet_vertices,
};
pub use water::{
    BuoyancyBodyState, BuoyancyProbe, BuoyancyResult, BuoyancySolver, CausticsSample,
    FluxEmitterMode, FluxEmitterShape, FluxObstacleMask, FluxSourceEmitter,
    GpuMeniscusCausticsUniforms, GpuOceanUniforms, GpuWaterCascade, GpuWaterImpactUniforms,
    GpuWaterOpticsUniforms, JerlovWaterOptics, JerlovWaterType, MAX_WATER_IMPACTS, MeniscusSample,
    MultiDomainFluxBorder, NUM_WATER_CASCADES, OceanWaveField, PETZOLD_ASYMMETRY_G,
    RiverSplineEmitter, ShallowWaterGrid, UNIVERSAL_WATER_WGSL, UnderwaterMeniscusAndCaustics,
    UnderwaterMeniscusConfig, WATER_F0, WATER_IOR, WaterCascadeConfig, WaterFeelSpec, WaterImpact,
    WaterImpactField, WaterSample,
};
pub use wavefront_restir::{
    RestirConfig, RestirLight, RestirReservoir, WGSL_RESTIR_DI_INITIAL_TEMPORAL_COMPUTE,
    WGSL_RESTIR_DI_SPATIAL_RESOLVE_COMPUTE, WGSL_WF_INTERSECT_COMPUTE, WGSL_WF_RAYGEN_COMPUTE,
    WavefrontFrameResult, WavefrontHit, WavefrontRay, WavefrontRestirEngine, WavefrontUniforms,
};
pub use weather_surface::{
    DeformableSurfaceField, MAX_PUDDLE_DEPTH_M, MAX_RUT_DEPTH_M, MAX_SNOW_DEPTH_M,
    SurfaceCouplingSample, SurfaceMaterialType, WeatherCondition,
};
pub use wgpu_backend::{
    ComputeParticle3D, HardwareBonePalette, HardwareCapabilities, HardwareDrawItem3D,
    HardwareFrameOutput, HardwareHdrFrameOutput, HardwareLight3D, HardwareLightType,
    HardwareSceneConfig, HardwareTier, HardwareVertex3D, RenderHardwareError, WgpuFrameTelemetry,
    WgpuRenderDevice,
};
pub use zero_copy_viewport::{SurfaceError, SurfaceSwapchainPresenter, ZeroCopyViewportBridge};

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use foreplay_ir::Rid;
use std::collections::BTreeMap;

#[derive(Debug)]
pub enum MeshTag {}
#[derive(Debug)]
pub enum MaterialTag {}
#[derive(Debug)]
pub enum ViewportTag {}
#[derive(Debug)]
pub enum Camera3DTag {}
#[derive(Debug)]
pub enum DirectionalLightTag {}

pub type MeshRid = Rid<MeshTag>;
pub type MaterialRid = Rid<MaterialTag>;
pub type ViewportRid = Rid<ViewportTag>;
pub type Camera3DRid = Rid<Camera3DTag>;
pub type LightRid = Rid<DirectionalLightTag>;

/// 3D ray for screen-space picking and intersection tests.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ray3D {
    pub origin: Vec3,
    pub direction: Vec3,
}

/// Perspective 3D camera with view-projection transforms, world-to-screen projection,
/// and screen-to-ray mouse picking.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PerspectiveCamera3D {
    pub position: Vec3,
    pub rotation: Quat,
    pub fov_y_radians: f32,
    pub aspect_ratio: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for PerspectiveCamera3D {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.0, 5.0),
            rotation: Quat::IDENTITY,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl PerspectiveCamera3D {
    /// Create a perspective camera looking towards -Z.
    #[must_use]
    pub fn new(position: Vec3, fov_y_degrees: f32, aspect_ratio: f32) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            fov_y_radians: fov_y_degrees.to_radians(),
            aspect_ratio,
            near: 0.1,
            far: 1000.0,
        }
    }

    /// Orient camera to look at a target point.
    pub fn look_at(&mut self, target: Vec3, up: Vec3) {
        let forward = (target - self.position).normalize_or_zero();
        if forward.length_squared() > 1e-6 {
            let right = forward.cross(up).normalize_or_zero();
            let true_up = right.cross(forward).normalize_or_zero();
            if right.length_squared() > 1e-6 && true_up.length_squared() > 1e-6 {
                let rot_mat = bevy_math::Mat3::from_cols(right, true_up, -forward);
                self.rotation = Quat::from_mat3(&rot_mat);
            }
        }
    }

    /// World-to-view matrix.
    #[must_use]
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.position).inverse()
    }

    /// View-to-clip projection matrix (Right-Handed Vulkan/wgpu [0, 1] depth range).
    #[must_use]
    pub fn projection_matrix(&self) -> Mat4 {
        let inv_length = 1.0 / (self.near - self.far);
        let f = 1.0 / (self.fov_y_radians * 0.5).tan();
        let a = f / self.aspect_ratio;
        let b = f;
        let c = self.far * inv_length;
        let d = (self.near * self.far) * inv_length;

        Mat4::from_cols(
            Vec4::new(a, 0.0, 0.0, 0.0),
            Vec4::new(0.0, b, 0.0, 0.0),
            Vec4::new(0.0, 0.0, c, -1.0),
            Vec4::new(0.0, 0.0, d, 0.0),
        )
    }

    /// Combined view-projection matrix.
    #[must_use]
    pub fn view_projection_matrix(&self) -> Mat4 {
        self.projection_matrix() * self.view_matrix()
    }

    /// Project a 3D world position into 2D viewport coordinates `(x, y)` in `[0, width)` x `[0, height)`.
    /// Returns `None` if the point is behind the camera or clipped outside the near/far planes.
    #[must_use]
    pub fn project_point(
        &self,
        world_pos: Vec3,
        viewport_width: f32,
        viewport_height: f32,
    ) -> Option<Vec2> {
        let vp = self.view_projection_matrix();
        let clip = vp * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);

        // Point is behind camera or too close to near plane
        if clip.w <= 1e-6 {
            return None;
        }

        let ndc = clip.truncate() / clip.w;
        // Check depth within [0.0, 1.0]
        if ndc.z < 0.0 || ndc.z > 1.0 {
            return None;
        }

        let screen_x = (ndc.x * 0.5 + 0.5) * viewport_width;
        let screen_y = (1.0 - (ndc.y * 0.5 + 0.5)) * viewport_height;

        Some(Vec2::new(screen_x, screen_y))
    }

    /// Construct a 3D ray passing from camera through screen coordinate `(x, y)` for picking.
    #[must_use]
    pub fn viewport_to_ray(
        &self,
        screen_pos: Vec2,
        viewport_width: f32,
        viewport_height: f32,
    ) -> Ray3D {
        let ndc_x = (screen_pos.x / viewport_width.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (screen_pos.y / viewport_height.max(1.0)) * 2.0;

        let inv_vp = self.view_projection_matrix().inverse();
        let p_near_clip = Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let p_far_clip = Vec4::new(ndc_x, ndc_y, 1.0, 1.0);

        let p_near = inv_vp * p_near_clip;
        let p_far = inv_vp * p_far_clip;

        let p_near_w = if p_near.w.abs() > 1e-7 {
            p_near.truncate() / p_near.w
        } else {
            self.position
        };
        let p_far_w = if p_far.w.abs() > 1e-7 {
            p_far.truncate() / p_far.w
        } else {
            self.position + Vec3::NEG_Z * 1000.0
        };

        let direction = (p_far_w - p_near_w).normalize_or_zero();
        Ray3D {
            origin: p_near_w,
            direction,
        }
    }
}

/// A line segment in 3D space with RGBA color.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GizmoLine {
    pub start: Vec3,
    pub end: Vec3,
    pub color: [f32; 4],
}

/// Immediate-mode debug gizmo draw list for grid, axis indicators, and collider bounds.
#[derive(Clone, Debug, Default)]
pub struct GizmoDrawList {
    lines: Vec<GizmoLine>,
}

impl GizmoDrawList {
    #[must_use]
    pub fn new() -> Self {
        Self { lines: Vec::new() }
    }

    /// Add a colored 3D line segment.
    pub fn add_line(&mut self, start: Vec3, end: Vec3, color: [f32; 4]) {
        self.lines.push(GizmoLine { start, end, color });
    }

    /// Add an axis-aligned bounding box (12 line segments).
    pub fn add_aabb(&mut self, min: Vec3, max: Vec3, color: [f32; 4]) {
        let c000 = Vec3::new(min.x, min.y, min.z);
        let c001 = Vec3::new(min.x, min.y, max.z);
        let c010 = Vec3::new(min.x, max.y, min.z);
        let c011 = Vec3::new(min.x, max.y, max.z);
        let c100 = Vec3::new(max.x, min.y, min.z);
        let c101 = Vec3::new(max.x, min.y, max.z);
        let c110 = Vec3::new(max.x, max.y, min.z);
        let c111 = Vec3::new(max.x, max.y, max.z);

        // Bottom quad
        self.add_line(c000, c100, color);
        self.add_line(c100, c101, color);
        self.add_line(c101, c001, color);
        self.add_line(c001, c000, color);

        // Top quad
        self.add_line(c010, c110, color);
        self.add_line(c110, c111, color);
        self.add_line(c111, c011, color);
        self.add_line(c011, c010, color);

        // Vertical pillars
        self.add_line(c000, c010, color);
        self.add_line(c100, c110, color);
        self.add_line(c101, c111, color);
        self.add_line(c001, c011, color);
    }

    /// Add a ground plane grid centered at the origin on the XZ plane.
    pub fn add_grid(&mut self, size: f32, subdivisions: u32, color: [f32; 4]) {
        let half = size * 0.5;
        let steps = subdivisions.max(1);
        let step = size / (steps as f32);

        for i in 0..=steps {
            let offset = -half + (i as f32) * step;
            // Lines parallel to Z
            self.add_line(
                Vec3::new(offset, 0.0, -half),
                Vec3::new(offset, 0.0, half),
                color,
            );
            // Lines parallel to X
            self.add_line(
                Vec3::new(-half, 0.0, offset),
                Vec3::new(half, 0.0, offset),
                color,
            );
        }
    }

    /// Add 3D coordinate axis indicators (X: Red, Y: Green, Z: Blue).
    pub fn add_axis_gizmo(&mut self, origin: Vec3, length: f32) {
        self.add_line(origin, origin + Vec3::X * length, [1.0, 0.0, 0.0, 1.0]);
        self.add_line(origin, origin + Vec3::Y * length, [0.0, 1.0, 0.0, 1.0]);
        self.add_line(origin, origin + Vec3::Z * length, [0.0, 0.0, 1.0, 1.0]);
    }

    /// Clear all recorded gizmo lines.
    pub fn clear(&mut self) {
        self.lines.clear();
    }

    /// Slice of active gizmo lines.
    #[must_use]
    pub fn lines(&self) -> &[GizmoLine] {
        &self.lines
    }
}

/// Standard 3D vertex layout.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Vertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// Mesh geometry descriptor containing vertex and index buffers.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct MeshDescriptor {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
}

impl MeshDescriptor {
    /// Generate a 3D unit cube centered at origin with edge length `size`.
    #[must_use]
    pub fn cube(size: f32) -> Self {
        let h = size * 0.5;
        let corners = [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ];

        let mut vertices = Vec::with_capacity(8);
        for c in corners {
            vertices.push(Vertex3D {
                position: c,
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }

        let indices = vec![
            // Front (-Z)
            0, 2, 1, 0, 3, 2, // Back (+Z)
            4, 5, 6, 4, 6, 7, // Left (-X)
            0, 7, 3, 0, 4, 7, // Right (+X)
            1, 2, 6, 1, 6, 5, // Top (+Y)
            3, 7, 6, 3, 6, 2, // Bottom (-Y)
            0, 1, 5, 0, 5, 4,
        ];

        Self { vertices, indices }
    }

    /// Generate a planar grid on the XZ plane.
    #[must_use]
    pub fn grid(size: f32, subdivisions: u32) -> Self {
        let half = size * 0.5;
        let divs = subdivisions.max(1);
        let step = size / (divs as f32);

        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for z_i in 0..=divs {
            let z = -half + (z_i as f32) * step;
            for x_i in 0..=divs {
                let x = -half + (x_i as f32) * step;
                let u = (x_i as f32) / (divs as f32);
                let v = (z_i as f32) / (divs as f32);
                vertices.push(Vertex3D {
                    position: [x, 0.0, z],
                    normal: [0.0, 1.0, 0.0],
                    uv: [u, v],
                    color: [0.8, 0.8, 0.8, 1.0],
                });
            }
        }

        let stride = divs + 1;
        for z_i in 0..divs {
            for x_i in 0..divs {
                let top_left = z_i * stride + x_i;
                let top_right = top_left + 1;
                let bottom_left = (z_i + 1) * stride + x_i;
                let bottom_right = bottom_left + 1;

                indices.push(top_left);
                indices.push(bottom_left);
                indices.push(top_right);

                indices.push(top_right);
                indices.push(bottom_left);
                indices.push(bottom_right);
            }
        }

        Self { vertices, indices }
    }

    /// Generate line arrows representing X, Y, and Z axes.
    #[must_use]
    pub fn gizmo_arrows(length: f32) -> Self {
        let vertices = vec![
            Vertex3D {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex3D {
                position: [length, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex3D {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
            },
            Vertex3D {
                position: [0.0, length, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
            },
            Vertex3D {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [0.0, 0.0, 1.0, 1.0],
            },
            Vertex3D {
                position: [0.0, 0.0, length],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [0.0, 0.0, 1.0, 1.0],
            },
        ];
        let indices = vec![0, 1, 2, 3, 4, 5];
        Self { vertices, indices }
    }
}

/// Material properties descriptor.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MaterialDescriptor {
    pub albedo_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub wireframe: bool,
}

impl Default for MaterialDescriptor {
    fn default() -> Self {
        Self {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            wireframe: false,
        }
    }
}

/// Directional light descriptor.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DirectionalLightDescriptor {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub energy: f32,
}

impl Default for DirectionalLightDescriptor {
    fn default() -> Self {
        Self {
            direction: [-0.5, -1.0, -0.5],
            color: [1.0, 1.0, 1.0],
            energy: 1.0,
        }
    }
}

/// Viewport configuration and state.
#[derive(Clone, Debug)]
struct ViewportData {
    width: u32,
    height: u32,
    clear_color: [u8; 4],
    camera: Option<Camera3DRid>,
    debug_draw: ViewportDebugDraw,
}

/// FNV-1a 64-bit deterministic golden-frame hash helper.
#[must_use]
pub fn compute_golden_frame_hash(framebuffer: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = FNV_OFFSET_BASIS;
    for &byte in framebuffer {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// High-performance `RenderingServer` with typed RID arenas, gizmo lists,
/// and headless deterministic RGBA8 software rasterization.
#[derive(Debug)]
pub struct RenderingServer {
    next_raw_rid: u64,
    meshes: BTreeMap<u64, MeshDescriptor>,
    materials: BTreeMap<u64, MaterialDescriptor>,
    cameras: BTreeMap<u64, PerspectiveCamera3D>,
    lights: BTreeMap<u64, DirectionalLightDescriptor>,
    viewports: BTreeMap<u64, ViewportData>,
    pub gizmos: GizmoDrawList,
}

impl Default for RenderingServer {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderingServer {
    /// Create an initialized `RenderingServer`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_raw_rid: 1,
            meshes: BTreeMap::new(),
            materials: BTreeMap::new(),
            cameras: BTreeMap::new(),
            lights: BTreeMap::new(),
            viewports: BTreeMap::new(),
            gizmos: GizmoDrawList::new(),
        }
    }

    fn alloc_rid<Tag>(&mut self) -> Rid<Tag> {
        let id = self.next_raw_rid;
        self.next_raw_rid += 1;
        Rid::from_raw(id)
    }

    /// Create a new viewport handle with default dimensions (1280x720) and dark clear color.
    pub fn create_viewport(&mut self) -> ViewportRid {
        let rid = self.alloc_rid::<ViewportTag>();
        self.viewports.insert(
            rid.raw,
            ViewportData {
                width: 1280,
                height: 720,
                clear_color: [20, 24, 32, 255],
                camera: None,
                debug_draw: ViewportDebugDraw::LitPbr,
            },
        );
        rid
    }

    /// Set viewport debug draw visualization mode.
    pub fn set_viewport_debug_draw(&mut self, viewport: ViewportRid, mode: ViewportDebugDraw) {
        if let Some(vp) = self.viewports.get_mut(&viewport.raw) {
            vp.debug_draw = mode;
        }
    }

    /// Get viewport debug draw mode.
    #[must_use]
    pub fn get_viewport_debug_draw(&self, viewport: ViewportRid) -> ViewportDebugDraw {
        self.viewports
            .get(&viewport.raw)
            .map(|v| v.debug_draw)
            .unwrap_or_default()
    }

    /// Update viewport render resolution.
    pub fn set_viewport_size(&mut self, viewport: ViewportRid, width: u32, height: u32) {
        if let Some(vp) = self.viewports.get_mut(&viewport.raw) {
            vp.width = width.max(1);
            vp.height = height.max(1);
        }
    }

    /// Set background clear color for a viewport.
    pub fn set_viewport_clear_color(&mut self, viewport: ViewportRid, color: [u8; 4]) {
        if let Some(vp) = self.viewports.get_mut(&viewport.raw) {
            vp.clear_color = color;
        }
    }

    /// Assign active 3D camera to a viewport.
    pub fn set_viewport_camera(&mut self, viewport: ViewportRid, camera: Camera3DRid) {
        if let Some(vp) = self.viewports.get_mut(&viewport.raw) {
            vp.camera = Some(camera);
        }
    }

    /// Register a 3D mesh.
    pub fn create_mesh(&mut self, descriptor: MeshDescriptor) -> MeshRid {
        let rid = self.alloc_rid::<MeshTag>();
        self.meshes.insert(rid.raw, descriptor);
        rid
    }

    /// Register a material.
    pub fn create_material(&mut self, descriptor: MaterialDescriptor) -> MaterialRid {
        let rid = self.alloc_rid::<MaterialTag>();
        self.materials.insert(rid.raw, descriptor);
        rid
    }

    /// Register a perspective 3D camera.
    pub fn create_camera_3d(&mut self, camera: PerspectiveCamera3D) -> Camera3DRid {
        let rid = self.alloc_rid::<Camera3DTag>();
        self.cameras.insert(rid.raw, camera);
        rid
    }

    /// Register a directional light.
    pub fn create_directional_light(&mut self, light: DirectionalLightDescriptor) -> LightRid {
        let rid = self.alloc_rid::<DirectionalLightTag>();
        self.lights.insert(rid.raw, light);
        rid
    }

    /// Access camera reference.
    #[must_use]
    pub fn get_camera_3d(&self, camera: Camera3DRid) -> Option<&PerspectiveCamera3D> {
        self.cameras.get(&camera.raw)
    }

    /// Mutable access to camera.
    pub fn get_camera_3d_mut(&mut self, camera: Camera3DRid) -> Option<&mut PerspectiveCamera3D> {
        self.cameras.get_mut(&camera.raw)
    }

    /// Free a mesh resource handle.
    pub fn free_mesh(&mut self, rid: MeshRid) -> bool {
        self.meshes.remove(&rid.raw).is_some()
    }

    /// Free a material resource handle.
    pub fn free_material(&mut self, rid: MaterialRid) -> bool {
        self.materials.remove(&rid.raw).is_some()
    }

    /// Free a camera resource handle.
    pub fn free_camera_3d(&mut self, rid: Camera3DRid) -> bool {
        self.cameras.remove(&rid.raw).is_some()
    }

    /// Free a directional light resource handle.
    pub fn free_directional_light(&mut self, rid: LightRid) -> bool {
        self.lights.remove(&rid.raw).is_some()
    }

    /// Free a viewport resource handle.
    pub fn free_viewport(&mut self, rid: ViewportRid) -> bool {
        self.viewports.remove(&rid.raw).is_some()
    }

    /// Deterministic headless software RGBA8 wireframe & clear rasterizer.
    ///
    /// Ideal for SexOS userspace fallback and bit-for-bit reproducible golden CI tests.
    #[must_use]
    pub fn render_viewport_rgba8(&self, viewport: ViewportRid, width: u32, height: u32) -> Vec<u8> {
        let w = width.max(1);
        let h = height.max(1);
        let total_pixels = (w as usize) * (h as usize);
        let mut framebuffer = vec![0u8; total_pixels * 4];

        let (clear_color, camera_opt) = match self.viewports.get(&viewport.raw) {
            Some(vp) => (vp.clear_color, vp.camera),
            None => ([20, 24, 32, 255], None),
        };

        // Solid clear
        for chunk in framebuffer.chunks_exact_mut(4) {
            chunk.copy_from_slice(&clear_color);
        }

        // If a camera is assigned, render projected gizmo lines
        if let Some(camera) = camera_opt.and_then(|rid| self.cameras.get(&rid.raw)) {
            // Update aspect ratio for projection
            let mut active_cam = *camera;
            active_cam.aspect_ratio = (w as f32) / (h as f32);

            for line in self.gizmos.lines() {
                let p0_opt = active_cam.project_point(line.start, w as f32, h as f32);
                let p1_opt = active_cam.project_point(line.end, w as f32, h as f32);

                if let (Some(p0), Some(p1)) = (p0_opt, p1_opt) {
                    let color_u8 = [
                        (line.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (line.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (line.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (line.color[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                    ];

                    draw_line_bresenham(
                        &mut framebuffer,
                        (w, h),
                        [p0.x.round() as i32, p0.y.round() as i32],
                        [p1.x.round() as i32, p1.y.round() as i32],
                        color_u8,
                    );
                }
            }
        }

        framebuffer
    }
}

/// Integer Bresenham line rasterization clipped to viewport bounds.
fn draw_line_bresenham(
    fb: &mut [u8],
    (width, height): (u32, u32),
    [x0, y0]: [i32; 2],
    [x1, y1]: [i32; 2],
    color: [u8; 4],
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;

    let w_i32 = width as i32;
    let h_i32 = height as i32;

    loop {
        if x >= 0 && x < w_i32 && y >= 0 && y < h_i32 {
            let offset = ((y as usize) * (width as usize) + (x as usize)) * 4;
            fb[offset..offset + 4].copy_from_slice(&color);
        }

        if x == x1 && y == y1 {
            break;
        }

        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_projection_and_ray_math() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 0.0, 5.0), 60.0, 16.0 / 9.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        // Center origin should project to exact viewport center
        let screen = cam
            .project_point(Vec3::ZERO, 1920.0, 1080.0)
            .expect("visible point");
        assert!((screen.x - 960.0).abs() < 1.0);
        assert!((screen.y - 540.0).abs() < 1.0);

        // Point behind camera should return None
        let behind = cam.project_point(Vec3::new(0.0, 0.0, 10.0), 1920.0, 1080.0);
        assert!(behind.is_none());

        // Viewport center ray should point straight down -Z towards (0, 0, 0)
        let ray = cam.viewport_to_ray(Vec2::new(960.0, 540.0), 1920.0, 1080.0);
        assert!((ray.direction.z - (-1.0)).abs() < 1e-4);
        assert!(ray.direction.x.abs() < 1e-4);
        assert!(ray.direction.y.abs() < 1e-4);
    }

    #[test]
    fn server_rid_lifecycle() {
        let mut server = RenderingServer::new();
        let vp = server.create_viewport();
        let mesh = server.create_mesh(MeshDescriptor::cube(1.0));
        let mat = server.create_material(MaterialDescriptor::default());
        let cam = server.create_camera_3d(PerspectiveCamera3D::default());
        let light = server.create_directional_light(DirectionalLightDescriptor::default());

        assert!(server.free_mesh(mesh));
        assert!(!server.free_mesh(mesh));
        assert!(server.free_material(mat));
        assert!(server.free_camera_3d(cam));
        assert!(server.free_directional_light(light));
        assert!(server.free_viewport(vp));
    }

    #[test]
    fn software_rasterizer_deterministic_hash() {
        let mut server = RenderingServer::new();
        let vp = server.create_viewport();
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.0, 6.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let cam_rid = server.create_camera_3d(cam);
        server.set_viewport_camera(vp, cam_rid);

        // Add 3D gizmo lines
        server.gizmos.add_grid(4.0, 4, [0.5, 0.5, 0.5, 1.0]);
        server.gizmos.add_axis_gizmo(Vec3::ZERO, 1.0);

        let fb1 = server.render_viewport_rgba8(vp, 128, 128);
        let fb2 = server.render_viewport_rgba8(vp, 128, 128);

        let hash1 = compute_golden_frame_hash(&fb1);
        let hash2 = compute_golden_frame_hash(&fb2);

        assert_eq!(fb1.len(), 128 * 128 * 4);
        assert_eq!(hash1, hash2);
        assert_ne!(hash1, 0xcbf2_9ce4_8422_2325); // Hash must not equal empty basis
    }

    #[test]
    fn gizmo_aabb_and_grid_counts() {
        let mut gizmos = GizmoDrawList::new();
        assert_eq!(gizmos.lines().len(), 0);

        gizmos.add_aabb(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            [1.0; 4],
        );
        assert_eq!(gizmos.lines().len(), 12);

        gizmos.clear();
        assert_eq!(gizmos.lines().len(), 0);

        // 4 subdivisions -> 5 lines along X, 5 along Z = 10 lines
        gizmos.add_grid(10.0, 4, [0.5; 4]);
        assert_eq!(gizmos.lines().len(), 10);
    }

    #[test]
    fn picking_ray_ground_plane_intersection() {
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 10.0, 10.0), 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);

        let ray = cam.viewport_to_ray(Vec2::new(500.0, 500.0), 1000.0, 1000.0);
        // Intersect ray with ground plane Y = 0: origin.y + t * dir.y = 0 -> t = -origin.y / dir.y
        assert!(ray.direction.y < -1e-4);
        let t = -ray.origin.y / ray.direction.y;
        assert!(t > 0.0);
        let hit = ray.origin + ray.direction * t;
        assert!(hit.x.abs() < 1e-3);
        assert!(hit.y.abs() < 1e-4);
        assert!(hit.z.abs() < 1e-3);
    }

    #[test]
    fn gdshader_to_wgsl_compilation() {
        let shader_src = r#"
shader_type spatial;
render_mode cull_back, unshaded;

uniform vec4 albedo_color : source_color = vec4(1.0, 0.5, 0.2, 1.0);
uniform float roughness : hint_range(0.0, 1.0) = 0.5;
uniform sampler2D main_tex : hint_default_white;

void fragment() {
    vec4 tex = texture(main_tex, UV);
    ALBEDO = albedo_color.rgb * tex.rgb;
    ROUGHNESS = roughness;
}
"#;
        let wgsl = compile_gdshader_to_wgsl(shader_src).expect("must compile valid wgsl");
        assert!(wgsl.contains("struct MaterialUniforms"));
        assert!(wgsl.contains("albedo_color: vec4<f32>"));
        assert!(wgsl.contains("roughness: f32"));
        assert!(wgsl.contains("var main_tex_texture: texture_2d<f32>"));
        assert!(wgsl.contains("@fragment"));
        assert!(wgsl.contains("textureSample(main_tex_texture, main_tex_sampler, UV)"));
    }

    #[test]
    fn visual_shader_graph_wgsl_compilation() {
        let mut graph = VisualShaderGraph::new(ShaderType::Spatial);
        let col_node = graph.add_node(VisualShaderNode::ColorConstant([1.0, 0.0, 0.0, 1.0]));
        // Connect color node to OutputSpatial albedo port (0)
        graph.connect_ports((col_node, 0), (0, 0));

        let wgsl = graph
            .compile_wgsl()
            .expect("visual shader compiles to wgsl");
        assert!(wgsl.contains("ALBEDO"));
        assert!(wgsl.contains("@fragment"));
    }

    #[test]
    fn frustum_extraction_and_aabb_culling() {
        let cam_pos = Vec3::new(0.0, 0.0, 10.0);
        let mut cam = PerspectiveCamera3D::new(cam_pos, 60.0, 1.0);
        cam.look_at(Vec3::ZERO, Vec3::Y);
        let frustum = Frustum::from_view_projection(&cam.view_projection_matrix());

        // Inside frustum: box centered at origin
        assert!(frustum.intersects_aabb(Vec3::splat(-1.0), Vec3::splat(1.0)));

        // Outside frustum: box behind camera
        assert!(!frustum.intersects_aabb(Vec3::new(-1.0, -1.0, 15.0), Vec3::new(1.0, 1.0, 20.0)));

        // Batch culling
        let aabbs_min = vec![Vec3::splat(-1.0), Vec3::new(-1.0, -1.0, 15.0)];
        let aabbs_max = vec![Vec3::splat(1.0), Vec3::new(1.0, 1.0, 20.0)];
        let mut visible = Vec::new();
        cull_aabbs_frustum(&frustum, &aabbs_min, &aabbs_max, &mut visible);
        assert_eq!(visible, vec![0]);
    }

    #[test]
    fn gpu_particles_3d_simulation() {
        let mut emitter = GpuParticles3DSim::new(100);
        emitter.emission_rate = 50.0;
        emitter.lifetime = 1.0;
        assert_eq!(emitter.active_count(), 0);

        emitter.step(0.1);
        assert!(emitter.active_count() > 0);

        // Advance past lifetime
        emitter.emission_rate = 0.0;
        emitter.step(1.5);
        assert_eq!(emitter.active_count(), 0);
    }

    #[test]
    fn phase_3_10k_entity_render_benchmark_exit_gate() {
        let receipt = run_10k_entity_render_benchmark(10_000);
        assert_eq!(receipt.total_entities, 10_000);
        assert!(receipt.visible_entities > 0);
        assert!(
            receipt.zero_alloc_steady_state,
            "must have zero heap allocations in steady-state loop"
        );
        assert!(
            receipt.meets_120_fps_gate,
            "frame time {}ms must be <8.33ms (>120 FPS)",
            receipt.frame_time_ms
        );
    }
}
