//! Phase 6 One-Click Export Pipeline (`foreplay-export`).
//!
//! Provides deterministic `.fpck` archive packing/unpacking and release bundle generation
//! for Linux/SteamDeck, Windows, macOS `.app` (with Game Mode), WebGPU HTML5, and SexOS.

pub mod aot_gdscript;
pub mod archive;
pub mod bundle;
pub mod impossible_port_transcoder;
pub mod range_streamer;
pub mod sexpkg_zero;
pub mod universal_package;
pub mod wasm_webgpu;

pub use aot_gdscript::{AotGdscriptError, AotTranspileReceipt, GdscriptAotTranspiler};
pub use archive::{FpckArchive, FpckError, TocEntry, fnv1a_64};
pub use bundle::{
    ExportConfig, ExportError, ExportOutput, ExportTarget, ProjectExporter,
    verify_self_contained_export_binary, verify_self_contained_export_bytes,
};
pub use impossible_port_transcoder::*;
pub use range_streamer::{
    BOOT_CRITICAL_MAX_BYTES, BrowserCacheBackend, BrowserStreamCache, ByteRangeSlice,
    CacheInsertOutcome, CacheResidentEntry, ChunkedRangeManifest, CoalescedRangeRequest,
    RangeCoalesceConfig, RangePartitionConfig, RangeStreamError, RangeStreamerTsConfig,
    StreamPriorityTier, coalesce_adjacent_ranges, format_http_byte_range,
    generate_webgpu_range_streamer_ts,
};
pub use sexpkg_zero::{BakeMeshInput, SexPkgZeroBaker, CWBVH8_NODE_BYTES, DEFAULT_BOBBIN_AOT_WGSL};
pub use universal_package::{
    ReleaseOptimizationProfile, UniversalPackageProfile, UniversalPackageReceipt, UniversalPackager,
};
pub use wasm_webgpu::{WasmWebGpuPackager, extract_and_verify_wasm_fpck_section};
