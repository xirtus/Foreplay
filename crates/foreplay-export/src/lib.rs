//! Phase 6 One-Click Export Pipeline (`foreplay-export`).
//!
//! Provides deterministic `.fpck` archive packing/unpacking and release bundle generation
//! for Linux/SteamDeck, Windows, macOS `.app` (with Game Mode), WebGPU HTML5, and SexOS.

pub mod aot_gdscript;
pub mod archive;
pub mod bundle;
pub mod causal_compiler;
pub mod cook_artifact;
pub mod impossible_port_transcoder;
pub mod khr_gaussian_spz;
pub mod pck_archive;
pub mod range_streamer;
pub mod rockforge;
pub mod sexpkg_zero;
pub mod universal_package;
pub mod wasm_webgpu;

pub use aot_gdscript::{AotGdscriptError, AotTranspileReceipt, GdscriptAotTranspiler};
pub use archive::{FpckArchive, FpckError, TocEntry, fnv1a_64};
pub use bundle::{
    ExportConfig, ExportError, ExportOutput, ExportTarget, ProjectExporter, RunnerSource,
    validate_runner_binary, verify_self_contained_export_binary,
    verify_self_contained_export_bytes,
};
pub use causal_compiler::{
    BeamSearchConfig, CapturedScan, CausalCompilerError, CausalOfflineCompiler,
    CompiledCausalScene, DepthScanInput, FNTC_V2_SSIM_GATE, FhdaInverseResult, FloraDnaRecovery,
    FntcV2BakeResult, FntcV2Baker, HeightScanInput, InverseRecipeFamily, MAX_FHDA_RECIPE_BYTES,
    PolyCopFitConfig, PolyCopFitResult, PolyCopMaterialFitter, ScanPointSample, ScanToFhdaCompiler,
    SpatialMaterialCluster, TensorTrainBtfDistiller, TtDistillConfig, TtDistillResult,
    VompClusterConfig, VompMaterialEstimate, VompPhysGsEstimator, decode_fntc_v2_blob,
    encode_fntc_v2_blob,
};
pub use impossible_port_transcoder::*;
pub use khr_gaussian_spz::{
    EXT_FP_CAUSAL_FIELD_MAGIC, ExtFpCausalFieldPayload, GLB_MAGIC, GLB_VERSION,
    GaussianSplatSource, ImportedGaussianGlb, KhrGaussianGlbExporter, KhrGaussianGlbReceipt,
    KhrSpzError, NanoGsLodLevel, NanoGsPruneConfig, NanoGsPruneReceipt, SPZ_MAGIC, SPZ_VERSION,
    SpzPositionEncoding, SpzQuantConfig, SpzScaleEncoding, TARGET_MAX_BYTES_PER_5M_SPLATS,
    WorldFieldChunkSidecar, build_nanogs_lod_hierarchy, compute_splat_significance, decode_spz,
    encode_spz, prune_and_simplify_nanogs,
};
pub use pck_archive::{
    ConfigFileError, ConfigVariant, EmbeddedTrailerMagic, ExportPresetRecord, GDPC_MAGIC,
    GodotConfigFile, MountedPackSummary, PACK_DIR_ENCRYPTED, PACK_FILE_ENCRYPTED,
    PACK_FILE_REMOVAL, PACK_FILE_SPARSE_DIR, PACK_REL_FILEBASE, PACK_SPARSE_BUNDLE,
    PCK_EMBEDDED_TRAILER_MAGIC_GDPC, PCK_EMBEDDED_TRAILER_MAGIC_PACK, PCK_EMBEDDED_TRAILER_SIZE,
    PCK_V2_HEADER_SIZE, PCK_V3_HEADER_SIZE, PackOverlayVfs, PckArchive, PckError, PckFileEntry,
    PckFormatVersion, PckHeader, PckPackOptions, PckPacker, VfsIntegrityReport,
    detect_embedded_pck_trailer, hex_encode, md5_digest, normalize_pck_path, sha256_digest,
};
pub use range_streamer::{
    BOOT_CRITICAL_MAX_BYTES, BrowserCacheBackend, BrowserStreamCache, ByteRangeSlice,
    CacheInsertOutcome, CacheResidentEntry, ChunkedRangeManifest, CoalescedRangeRequest,
    RangeCoalesceConfig, RangePartitionConfig, RangeStreamError, RangeStreamerTsConfig,
    StreamPriorityTier, coalesce_adjacent_ranges, format_http_byte_range,
    generate_webgpu_range_streamer_ts,
};
pub use sexpkg_zero::{BakeMeshInput, CWBVH8_NODE_BYTES, DEFAULT_BOBBIN_AOT_WGSL, SexPkgZeroBaker};
pub use universal_package::{
    ReleaseOptimizationProfile, UniversalPackageProfile, UniversalPackageReceipt, UniversalPackager,
};
pub use wasm_webgpu::{WasmWebGpuPackager, extract_and_verify_wasm_fpck_section};
