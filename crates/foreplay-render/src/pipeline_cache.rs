// SPDX-License-Identifier: MPL-2.0
//! Persistent `wgpu::PipelineCache`, Typed Permutation Deduplication & Background Pre-Warm Registry.
//!
//! `Mirrors PipelineCacheRD / PipelineHashMapRD (servers/rendering/renderer_rd/pipeline_cache_rd.h)`
//! while upgrading to a GPU-first pure-Rust `wgpu 30` architecture:
//! - **Adapter & Driver-UUID Keying ([`AdapterCacheIdentity`], [`DriverUuid`]):** Derives a
//!   deterministic 128-bit UUID and filename-safe key from `wgpu::AdapterInfo` (backend, PCI
//!   vendor/device, device type, PCI bus ID, adapter name, driver name & version, and schema ABI).
//!   Automatically bridges `wgpu::util::pipeline_cache_key` + `wgpu::Features::PIPELINE_CACHE` on
//!   Vulkan while providing uniform cross-backend manifest persistence on Metal, DX12, and WebGPU.
//! - **Checksummed Binary Persistence ([`PersistentPipelineCacheBlob`]):** Versioned `FPPC`
//!   container carrying the `DriverUuid`, native `wgpu::PipelineCache::get_data()` driver bytes,
//!   and an engine permutation manifest protected by a 64-bit FNV-1a integrity digest and atomic
//!   temp-file-plus-rename disk writes.
//! - **Typed Permutation Deduplication ([`RenderPipelineKey`], [`ComputePipelineKey`]):**
//!   Canonical `Eq + Hash` keys (including normalized WGSL `override` constants, primitive,
//!   depth-stencil, blend, multisample, color targets, vertex buffer layout digest, and engine
//!   permutation bitmasks) with deterministic 64-bit FNV-1a hashes, backed by a deduplicated
//!   `wgpu::ShaderModule` cache and in-flight coalescing so duplicate permutations never compile
//!   twice.
//! - **Zero-Hitch Background Pre-Warm Queue ([`PipelineCacheRegistry`]):** Priority-ordered worker
//!   pool (`Critical > High > Normal > Low`) compiling render and compute pipelines off the main
//!   thread via `wgpu::Device` (`Clone + Send + Sync`), with non-blocking `try_get_*` queries for
//!   hitch-free ubershader fallback and `ErrorFilter::Validation` error isolation.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::io;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use thiserror::Error;

use crate::bobbin_jit::fnv1a_64;

/// Binary magic header for Foreplay persistent pipeline cache files (`"FPPC"`).
pub const PIPELINE_CACHE_MAGIC: [u8; 4] = *b"FPPC";

/// Binary format version of [`PersistentPipelineCacheBlob`] (`v2`: IEEE CRC-32 + FNV-1a dual-verified trailer).
pub const PIPELINE_CACHE_FORMAT_VERSION: u32 = 2;

/// Legacy v1 format version still accepted on read for backward compatibility.
const PIPELINE_CACHE_LEGACY_V1_VERSION: u32 = 1;

/// Engine ABI tag folded into [`DriverUuid`] so incompatible engine builds invalidate stale caches.
pub const PIPELINE_CACHE_ENGINE_ABI_TAG: &str = "foreplay-render-wgpu30-v1";

#[cfg(not(target_arch = "wasm32"))]
static NEXT_TMP_SAVE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Monotonic compile-time stopwatch that avoids `std::time::Instant::now()` panics on `wasm32`.
struct CompileTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: Instant,
}

impl CompileTimer {
    #[inline]
    fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: Instant::now(),
        }
    }

    #[inline]
    fn elapsed_us(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_micros() as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }
}

/// Compute the standard IEEE 802.3 CRC-32 (`0xEDB8_8320`, reflected) over `bytes`.
///
/// Pure-Rust, zero-dependency, deterministic across all OSes/architectures (including `wasm32`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

use crate::gpu_scratch::{FNV1A_64_OFFSET, FNV1A_64_PRIME};

// ============================================================================
// 1. Error Types & Deterministic FNV-1a Hashing Helpers
// ============================================================================

/// Errors raised during persistent pipeline cache serialization, validation, or GPU compilation.
#[derive(Debug, Error)]
pub enum PipelineCacheError {
    #[error("Invalid pipeline cache magic bytes (expected FPPC)")]
    InvalidMagic,

    #[error("Unsupported pipeline cache format version {found} (supported: {expected})")]
    UnsupportedVersion { expected: u32, found: u32 },

    #[error("Truncated pipeline cache binary (expected at least {expected} bytes, got {actual})")]
    TruncatedData { expected: usize, actual: usize },

    #[error("Malformed pipeline cache binary: {0}")]
    MalformedData(String),

    #[error(
        "Pipeline cache integrity checksum mismatch (expected 0x{expected:016x}, computed 0x{actual:016x})"
    )]
    ChecksumMismatch { expected: u64, actual: u64 },

    #[error("Pipeline cache adapter/driver UUID mismatch (expected {expected}, found {found})")]
    AdapterMismatch {
        expected: DriverUuid,
        found: DriverUuid,
    },

    #[error("GPU pipeline validation failed: {0}")]
    GpuValidation(String),

    #[error("Pipeline cache I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Incremental deterministic 64-bit FNV-1a hasher (stable across runs, platforms, and rustc versions).
#[derive(Clone, Copy, Debug)]
struct StableHasher64 {
    state: u64,
}

impl StableHasher64 {
    #[inline]
    const fn new() -> Self {
        Self {
            state: FNV1A_64_OFFSET,
        }
    }

    #[inline]
    const fn with_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(FNV1A_64_PRIME);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    const fn finish(self) -> u64 {
        self.state
    }
}

/// Canonicalize `f64` into deterministic bits (`-0.0` -> `+0.0`, NaN -> canonical quiet NaN).
#[inline]
#[must_use]
pub fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Canonicalize `f32` into deterministic bits (`-0.0` -> `+0.0`, NaN -> canonical quiet NaN).
#[inline]
#[must_use]
pub fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

// ============================================================================
// 2. Adapter & Driver-UUID Identity
// ============================================================================

/// 128-bit deterministic adapter & driver fingerprint used to key persistent PSO caches.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DriverUuid(pub [u8; 16]);

impl DriverUuid {
    /// Construct from 16 raw bytes.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Access the raw 16 bytes.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Format as lowercase hyphenated UUID (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
    #[must_use]
    pub fn to_hex_string(&self) -> String {
        let b = &self.0;
        format!(
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
            b[6],
            b[7],
            b[8],
            b[9],
            b[10],
            b[11],
            b[12],
            b[13],
            b[14],
            b[15],
        )
    }
}

impl fmt::Debug for DriverUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DriverUuid({})", self.to_hex_string())
    }
}

impl fmt::Display for DriverUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex_string())
    }
}

/// Stable backend discriminant for binary cache serialization.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheBackendKind {
    Noop = 0,
    Vulkan = 1,
    Metal = 2,
    Dx12 = 3,
    Gl = 4,
    BrowserWebGpu = 5,
}

impl CacheBackendKind {
    #[must_use]
    pub const fn from_wgpu(backend: wgpu::Backend) -> Self {
        match backend {
            wgpu::Backend::Noop => Self::Noop,
            wgpu::Backend::Vulkan => Self::Vulkan,
            wgpu::Backend::Metal => Self::Metal,
            wgpu::Backend::Dx12 => Self::Dx12,
            wgpu::Backend::Gl => Self::Gl,
            wgpu::Backend::BrowserWebGpu => Self::BrowserWebGpu,
        }
    }

    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Noop),
            1 => Some(Self::Vulkan),
            2 => Some(Self::Metal),
            3 => Some(Self::Dx12),
            4 => Some(Self::Gl),
            5 => Some(Self::BrowserWebGpu),
            _ => None,
        }
    }

    #[must_use]
    pub const fn tag_str(self) -> &'static str {
        match self {
            Self::Noop => "noop",
            Self::Vulkan => "vulkan",
            Self::Metal => "metal",
            Self::Dx12 => "dx12",
            Self::Gl => "gl",
            Self::BrowserWebGpu => "webgpu",
        }
    }

    /// Resolve the cross-OS persistence strategy for this backend.
    ///
    /// Vulkan with `wgpu::Features::PIPELINE_CACHE` persists both native driver binary blobs and
    /// the CRC-32-verified permutation manifest; Metal, DX12, GL, and WebGPU cleanly fall back to
    /// manifest-only persistence (relying on OS/driver native shader caches without attempting
    /// unsupported `create_pipeline_cache`).
    #[must_use]
    pub const fn default_strategy(
        self,
        has_pipeline_cache_feature: bool,
    ) -> BackendCacheStrategy {
        match self {
            Self::Vulkan if has_pipeline_cache_feature => {
                BackendCacheStrategy::NativeDriverBinaryAndManifest
            }
            Self::Vulkan
            | Self::Metal
            | Self::Dx12
            | Self::Gl
            | Self::BrowserWebGpu
            | Self::Noop => BackendCacheStrategy::ManifestOnlyFallback,
        }
    }
}

/// Cross-OS backend caching strategy selected for a [`PipelineCacheRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendCacheStrategy {
    /// Native `wgpu::PipelineCache` binary blob + CRC-32-verified permutation manifest (Vulkan).
    NativeDriverBinaryAndManifest,
    /// Manifest-only fallback (Metal, DX12, WebGPU, GL, or Vulkan without `PIPELINE_CACHE`).
    ManifestOnlyFallback,
}

/// Explicit counters tracking why persisted disk cache files were rejected/invalidated on open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheInvalidationStats {
    pub corrupt_checksum: u64,
    pub truncated_or_malformed: u64,
    pub invalid_magic_or_version: u64,
    pub adapter_or_driver_mismatch: u64,
    pub io_errors: u64,
}

impl CacheInvalidationStats {
    /// Total rejected disk cache loads across all invalidation causes.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.corrupt_checksum
            + self.truncated_or_malformed
            + self.invalid_magic_or_version
            + self.adapter_or_driver_mismatch
            + self.io_errors
    }

    fn record_error(&mut self, err: &PipelineCacheError) {
        match err {
            PipelineCacheError::ChecksumMismatch { .. } => self.corrupt_checksum += 1,
            PipelineCacheError::TruncatedData { .. } | PipelineCacheError::MalformedData(_) => {
                self.truncated_or_malformed += 1;
            }
            PipelineCacheError::InvalidMagic | PipelineCacheError::UnsupportedVersion { .. } => {
                self.invalid_magic_or_version += 1;
            }
            PipelineCacheError::AdapterMismatch { .. } => self.adapter_or_driver_mismatch += 1,
            PipelineCacheError::Io(_) | PipelineCacheError::GpuValidation(_) => {
                self.io_errors += 1;
            }
        }
    }
}

/// Adapter + driver cache identity guaranteeing that binary pipeline caches are only ever
/// loaded onto the exact compatible hardware/driver/backend combination.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AdapterCacheIdentity {
    pub backend: CacheBackendKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub adapter_name: String,
    pub driver: String,
    pub driver_info: String,
    pub pci_bus_id: String,
    pub driver_uuid: DriverUuid,
    pub wgpu_native_key: Option<String>,
}

impl AdapterCacheIdentity {
    /// Derive a deterministic [`AdapterCacheIdentity`] from `wgpu::AdapterInfo`.
    #[must_use]
    pub fn from_adapter_info(info: &wgpu::AdapterInfo) -> Self {
        Self::from_adapter_info_with_explicit_uuid(info, None)
    }

    /// Derive an [`AdapterCacheIdentity`] from `wgpu::AdapterInfo` with an optional
    /// platform-supplied driver UUID (e.g., `VkPhysicalDeviceProperties::pipelineCacheUUID`).
    #[must_use]
    pub fn from_adapter_info_with_explicit_uuid(
        info: &wgpu::AdapterInfo,
        explicit_driver_uuid: Option<[u8; 16]>,
    ) -> Self {
        let backend = CacheBackendKind::from_wgpu(info.backend);
        let driver_uuid = match explicit_driver_uuid {
            Some(raw) => DriverUuid(raw),
            None => derive_driver_uuid(
                backend,
                info.vendor,
                info.device,
                info.device_type,
                &info.name,
                &info.driver,
                &info.driver_info,
                &info.device_pci_bus_id,
            ),
        };
        let wgpu_native_key = wgpu::util::pipeline_cache_key(info);

        Self {
            backend,
            vendor_id: info.vendor,
            device_id: info.device,
            adapter_name: info.name.clone(),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            pci_bus_id: info.device_pci_bus_id.clone(),
            driver_uuid,
            wgpu_native_key,
        }
    }

    /// Filename-safe persistent cache filename incorporating backend, vendor/device, and UUID.
    #[must_use]
    pub fn cache_filename(&self) -> String {
        format!(
            "foreplay_pso_{}_{:04x}_{:04x}_{}.fppc",
            self.backend.tag_str(),
            self.vendor_id,
            self.device_id,
            self.driver_uuid.to_hex_string()
        )
    }

    /// Resolve the full cache file path inside `cache_dir`.
    #[must_use]
    pub fn cache_path(&self, cache_dir: &Path) -> PathBuf {
        cache_dir.join(self.cache_filename())
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_driver_uuid(
    backend: CacheBackendKind,
    vendor_id: u32,
    device_id: u32,
    device_type: wgpu::DeviceType,
    adapter_name: &str,
    driver: &str,
    driver_info: &str,
    pci_bus_id: &str,
) -> DriverUuid {
    let device_type_byte = match device_type {
        wgpu::DeviceType::Other => 0u8,
        wgpu::DeviceType::IntegratedGpu => 1u8,
        wgpu::DeviceType::DiscreteGpu => 2u8,
        wgpu::DeviceType::VirtualGpu => 3u8,
        wgpu::DeviceType::Cpu => 4u8,
    };

    let mut hi = StableHasher64::new();
    hi.write_str(PIPELINE_CACHE_ENGINE_ABI_TAG);
    hi.write_u8(backend as u8);
    hi.write_u32(vendor_id);
    hi.write_u32(device_id);
    hi.write_u8(device_type_byte);
    hi.write_str(adapter_name);
    hi.write_str(driver);
    hi.write_str(driver_info);
    hi.write_str(pci_bus_id);

    // Second independent domain-separated 64-bit lane for full 128-bit collision resistance.
    let mut lo = StableHasher64::with_seed(0x8422_2325_cbf2_9ce4);
    lo.write_str("foreplay-driver-uuid-lane-2");
    lo.write_str(driver_info);
    lo.write_str(driver);
    lo.write_str(adapter_name);
    lo.write_u32(device_id.rotate_left(13));
    lo.write_u32(vendor_id.rotate_right(7));
    lo.write_u8(backend as u8);
    lo.write_u8(device_type_byte);
    lo.write_str(pci_bus_id);
    lo.write_str(PIPELINE_CACHE_ENGINE_ABI_TAG);

    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&hi.finish().to_le_bytes());
    bytes[8..16].copy_from_slice(&lo.finish().to_le_bytes());
    // Stamp RFC 4122 v8 (custom/deterministic) version & variant bits for clean UUID hygiene.
    bytes[6] = (bytes[6] & 0x0f) | 0x80;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    DriverUuid(bytes)
}

// ============================================================================
// 3. Persistent Binary Pipeline Cache Serializer / Deserializer
// ============================================================================

/// Kind of pipeline stored in a manifest record.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineEntryKind {
    Render = 0,
    Compute = 1,
}

impl PipelineEntryKind {
    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Render),
            1 => Some(Self::Compute),
            _ => None,
        }
    }
}

/// Engine-level metadata record describing a compiled pipeline permutation stored in the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineCacheEntryRecord {
    pub kind: PipelineEntryKind,
    pub key_hash: u64,
    pub primary_shader_hash: u64,
    pub secondary_shader_hash: u64,
    pub permutation_flags: u64,
    pub compile_time_us: u64,
    pub label: String,
}

/// Versioned, checksummed persistent pipeline cache container carrying both driver-native
/// `wgpu::PipelineCache` bytes and the engine permutation manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistentPipelineCacheBlob {
    pub format_version: u32,
    pub backend: CacheBackendKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_uuid: DriverUuid,
    /// Native driver binary captured from `wgpu::PipelineCache::get_data()` (empty on backends
    /// where `wgpu` does not expose application-managed binary PSO blobs, e.g., Metal/WebGPU).
    pub native_driver_blob: Vec<u8>,
    /// Deduplicated manifest of compiled render/compute permutation hashes for cold-start pre-warm.
    pub manifest: Vec<PipelineCacheEntryRecord>,
}

impl PersistentPipelineCacheBlob {
    /// Fixed binary header size in bytes (excluding trailing checksums).
    const HEADER_LEN: usize = 4 + 4 + 1 + 3 + 4 + 4 + 16 + 4 + 4; // 44 bytes
    /// Legacy v1 trailer: 8-byte FNV-1a digest.
    const TRAILER_V1_LEN: usize = 8;
    /// Current v2 trailer: 4-byte IEEE CRC-32 + 8-byte FNV-1a digest.
    const TRAILER_V2_LEN: usize = 4 + 8;

    /// Construct a new persistent cache blob bound to `identity`.
    #[must_use]
    pub fn new(
        identity: &AdapterCacheIdentity,
        native_driver_blob: Vec<u8>,
        manifest: Vec<PipelineCacheEntryRecord>,
    ) -> Self {
        Self {
            format_version: PIPELINE_CACHE_FORMAT_VERSION,
            backend: identity.backend,
            vendor_id: identity.vendor_id,
            device_id: identity.device_id,
            driver_uuid: identity.driver_uuid,
            native_driver_blob,
            manifest,
        }
    }

    /// Serialize to a deterministic little-endian v2 binary blob with a trailing
    /// IEEE CRC-32 + 64-bit FNV-1a integrity trailer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            Self::HEADER_LEN
                + self.native_driver_blob.len()
                + self.manifest.len() * 64
                + Self::TRAILER_V2_LEN,
        );

        out.extend_from_slice(&PIPELINE_CACHE_MAGIC);
        out.extend_from_slice(&PIPELINE_CACHE_FORMAT_VERSION.to_le_bytes());
        out.push(self.backend as u8);
        out.extend_from_slice(&[0u8; 3]); // reserved padding
        out.extend_from_slice(&self.vendor_id.to_le_bytes());
        out.extend_from_slice(&self.device_id.to_le_bytes());
        out.extend_from_slice(self.driver_uuid.as_bytes());
        out.extend_from_slice(&(self.native_driver_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.manifest.len() as u32).to_le_bytes());

        out.extend_from_slice(&self.native_driver_blob);

        for rec in &self.manifest {
            out.push(rec.kind as u8);
            out.extend_from_slice(&[0u8; 3]);
            out.extend_from_slice(&rec.key_hash.to_le_bytes());
            out.extend_from_slice(&rec.primary_shader_hash.to_le_bytes());
            out.extend_from_slice(&rec.secondary_shader_hash.to_le_bytes());
            out.extend_from_slice(&rec.permutation_flags.to_le_bytes());
            out.extend_from_slice(&rec.compile_time_us.to_le_bytes());
            let label_bytes = rec.label.as_bytes();
            let clamped_len = label_bytes.len().min(u32::MAX as usize) as u32;
            out.extend_from_slice(&clamped_len.to_le_bytes());
            out.extend_from_slice(&label_bytes[..clamped_len as usize]);
        }

        let crc = crc32_ieee(&out);
        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserialize and strictly verify magic, version (`v2` CRC-32 + FNV-1a, or legacy `v1` FNV-1a),
    /// integrity checksums, and optional adapter UUID. Never panics on corrupt/truncated input.
    pub fn from_bytes(
        bytes: &[u8],
        expected_identity: Option<&AdapterCacheIdentity>,
    ) -> Result<Self, PipelineCacheError> {
        let min_v1_len = Self::HEADER_LEN + Self::TRAILER_V1_LEN;
        if bytes.len() < min_v1_len {
            return Err(PipelineCacheError::TruncatedData {
                expected: min_v1_len,
                actual: bytes.len(),
            });
        }

        if bytes[0..4] != PIPELINE_CACHE_MAGIC {
            return Err(PipelineCacheError::InvalidMagic);
        }

        let format_version = u32::from_le_bytes(
            bytes[4..8]
                .try_into()
                .map_err(|_| PipelineCacheError::MalformedData("version slice".into()))?,
        );
        let payload_end = match format_version {
            PIPELINE_CACHE_FORMAT_VERSION => {
                let min_v2_len = Self::HEADER_LEN + Self::TRAILER_V2_LEN;
                if bytes.len() < min_v2_len {
                    return Err(PipelineCacheError::TruncatedData {
                        expected: min_v2_len,
                        actual: bytes.len(),
                    });
                }
                let p_end = bytes.len() - Self::TRAILER_V2_LEN;
                let expected_crc = u32::from_le_bytes(
                    bytes[p_end..p_end + 4]
                        .try_into()
                        .map_err(|_| PipelineCacheError::MalformedData("crc32 slice".into()))?,
                );
                let actual_crc = crc32_ieee(&bytes[..p_end]);
                if actual_crc != expected_crc {
                    return Err(PipelineCacheError::ChecksumMismatch {
                        expected: u64::from(expected_crc),
                        actual: u64::from(actual_crc),
                    });
                }
                let expected_checksum = u64::from_le_bytes(
                    bytes[p_end + 4..bytes.len()]
                        .try_into()
                        .map_err(|_| PipelineCacheError::MalformedData("checksum slice".into()))?,
                );
                let actual_checksum = fnv1a_64(&bytes[..p_end]);
                if actual_checksum != expected_checksum {
                    return Err(PipelineCacheError::ChecksumMismatch {
                        expected: expected_checksum,
                        actual: actual_checksum,
                    });
                }
                p_end
            }
            PIPELINE_CACHE_LEGACY_V1_VERSION => {
                let p_end = bytes.len() - Self::TRAILER_V1_LEN;
                let expected_checksum = u64::from_le_bytes(
                    bytes[p_end..bytes.len()]
                        .try_into()
                        .map_err(|_| PipelineCacheError::MalformedData("checksum slice".into()))?,
                );
                let actual_checksum = fnv1a_64(&bytes[..p_end]);
                if actual_checksum != expected_checksum {
                    return Err(PipelineCacheError::ChecksumMismatch {
                        expected: expected_checksum,
                        actual: actual_checksum,
                    });
                }
                p_end
            }
            other => {
                return Err(PipelineCacheError::UnsupportedVersion {
                    expected: PIPELINE_CACHE_FORMAT_VERSION,
                    found: other,
                });
            }
        };

        let mut cursor = BinaryCursor::new(&bytes[..payload_end]);
        cursor.skip(8)?; // magic + version already verified

        let backend_raw = cursor.read_u8()?;
        let backend = CacheBackendKind::from_u8(backend_raw).ok_or_else(|| {
            PipelineCacheError::MalformedData(format!("unknown backend discriminant {backend_raw}"))
        })?;
        cursor.skip(3)?; // reserved padding
        let vendor_id = cursor.read_u32()?;
        let device_id = cursor.read_u32()?;
        let uuid_slice = cursor.read_exact(16)?;
        let mut uuid_bytes = [0u8; 16];
        uuid_bytes.copy_from_slice(uuid_slice);
        let driver_uuid = DriverUuid(uuid_bytes);

        if let Some(expected) = expected_identity
            && (driver_uuid != expected.driver_uuid
                || backend != expected.backend
                || vendor_id != expected.vendor_id
                || device_id != expected.device_id)
        {
            return Err(PipelineCacheError::AdapterMismatch {
                expected: expected.driver_uuid,
                found: driver_uuid,
            });
        }

        let native_blob_len = cursor.read_u32()? as usize;
        let manifest_count = cursor.read_u32()? as usize;

        let native_driver_blob = cursor.read_exact(native_blob_len)?.to_vec();

        // Bound pre-allocation by remaining bytes so malformed headers cannot OOM.
        let max_possible_records = cursor.remaining() / 48;
        if manifest_count > max_possible_records {
            return Err(PipelineCacheError::MalformedData(format!(
                "manifest count {manifest_count} exceeds remaining payload capacity"
            )));
        }

        let mut manifest = Vec::with_capacity(manifest_count);
        for _ in 0..manifest_count {
            let kind_raw = cursor.read_u8()?;
            let kind = PipelineEntryKind::from_u8(kind_raw).ok_or_else(|| {
                PipelineCacheError::MalformedData(format!("unknown entry kind {kind_raw}"))
            })?;
            cursor.skip(3)?;
            let key_hash = cursor.read_u64()?;
            let primary_shader_hash = cursor.read_u64()?;
            let secondary_shader_hash = cursor.read_u64()?;
            let permutation_flags = cursor.read_u64()?;
            let compile_time_us = cursor.read_u64()?;
            let label_len = cursor.read_u32()? as usize;
            let label_raw = cursor.read_exact(label_len)?;
            let label = String::from_utf8(label_raw.to_vec()).map_err(|e| {
                PipelineCacheError::MalformedData(format!("invalid UTF-8 label: {e}"))
            })?;

            manifest.push(PipelineCacheEntryRecord {
                kind,
                key_hash,
                primary_shader_hash,
                secondary_shader_hash,
                permutation_flags,
                compile_time_us,
                label,
            });
        }

        if cursor.remaining() != 0 {
            return Err(PipelineCacheError::MalformedData(format!(
                "{} unexpected trailing bytes before checksum",
                cursor.remaining()
            )));
        }

        Ok(Self {
            format_version,
            backend,
            vendor_id,
            device_id,
            driver_uuid,
            native_driver_blob,
            manifest,
        })
    }

    /// Atomically persist this blob to `path` via a sibling temporary file + rename.
    pub fn save_to_path(&self, path: &Path) -> Result<usize, PipelineCacheError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = path;
            return Err(PipelineCacheError::Io(io::Error::new(
                io::ErrorKind::Unsupported,
                "disk pipeline cache persistence is unsupported on wasm32",
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.native_driver_blob.len() > u32::MAX as usize {
                return Err(PipelineCacheError::MalformedData(
                    "native driver blob exceeds u32::MAX bytes".into(),
                ));
            }
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let encoded = self.to_bytes();
            let pid = std::process::id();
            let seq = NEXT_TMP_SAVE_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("pipeline_cache.fppc");
            let tmp_path = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));
            fs::write(&tmp_path, &encoded)?;
            if let Err(err) = fs::rename(&tmp_path, path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(PipelineCacheError::Io(err));
            }
            Ok(encoded.len())
        }
    }

    /// Load and validate a persistent cache blob from `path`.
    pub fn load_from_path(
        path: &Path,
        expected_identity: Option<&AdapterCacheIdentity>,
    ) -> Result<Self, PipelineCacheError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (path, expected_identity);
            return Err(PipelineCacheError::Io(io::Error::new(
                io::ErrorKind::Unsupported,
                "disk pipeline cache loading is unsupported on wasm32",
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let bytes = fs::read(path)?;
            Self::from_bytes(&bytes, expected_identity)
        }
    }
}

struct BinaryCursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> BinaryCursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.offset)
    }

    fn skip(&mut self, n: usize) -> Result<(), PipelineCacheError> {
        let _ = self.read_exact(n)?;
        Ok(())
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], PipelineCacheError> {
        let end = self
            .offset
            .checked_add(n)
            .ok_or_else(|| PipelineCacheError::MalformedData("cursor overflow".into()))?;
        if end > self.data.len() {
            return Err(PipelineCacheError::TruncatedData {
                expected: end,
                actual: self.data.len(),
            });
        }
        let slice = &self.data[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, PipelineCacheError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, PipelineCacheError> {
        let bytes = self.read_exact(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, PipelineCacheError> {
        let bytes = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }
}

// ============================================================================
// 4. Typed Pipeline Permutation Keys & Owned Blueprints
// ============================================================================

/// Canonical WGSL pipeline-overridable constant entry (`override` name/id + canonical `f64` bits).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OverrideConstantKey {
    pub name: String,
    pub value_bits: u64,
}

impl OverrideConstantKey {
    /// Create a canonicalized override constant entry.
    #[must_use]
    pub fn new(name: impl Into<String>, value: f64) -> Self {
        Self {
            name: name.into(),
            value_bits: canonical_f64_bits(value),
        }
    }

    /// Decode back to `f64` for `wgpu::PipelineCompilationOptions`.
    #[inline]
    #[must_use]
    pub fn as_f64(&self) -> f64 {
        f64::from_bits(self.value_bits)
    }
}

/// Typed key identifying a shader stage (WGSL source digest, entry point, and normalized overrides).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderStageKey {
    pub wgsl_hash: u64,
    pub entry_point: String,
    /// Sorted by `name` with last-value-wins deduplication so insertion order never fragments cache.
    pub overrides: Vec<OverrideConstantKey>,
    pub zero_initialize_workgroup_memory: bool,
}

impl ShaderStageKey {
    /// Construct a shader stage key directly from WGSL source and entry point.
    #[must_use]
    pub fn from_wgsl(wgsl: &str, entry_point: impl Into<String>) -> Self {
        Self {
            wgsl_hash: fnv1a_64(wgsl.as_bytes()),
            entry_point: entry_point.into(),
            overrides: Vec::new(),
            zero_initialize_workgroup_memory: true,
        }
    }

    /// Add or replace an `override` constant, keeping the override list canonically sorted.
    #[must_use]
    pub fn with_override(mut self, name: impl Into<String>, value: f64) -> Self {
        let name = name.into();
        let entry = OverrideConstantKey::new(name.clone(), value);
        if let Some(existing) = self.overrides.iter_mut().find(|o| o.name == name) {
            existing.value_bits = entry.value_bits;
        } else {
            self.overrides.push(entry);
            self.overrides.sort_by(|a, b| a.name.cmp(&b.name));
        }
        self
    }

    /// Toggle WebGPU workgroup zero initialization in `PipelineCompilationOptions`.
    #[must_use]
    pub const fn with_zero_init_workgroup_memory(mut self, enabled: bool) -> Self {
        self.zero_initialize_workgroup_memory = enabled;
        self
    }

    fn hash_into(&self, hasher: &mut StableHasher64) {
        hasher.write_u64(self.wgsl_hash);
        hasher.write_str(&self.entry_point);
        hasher.write_bool(self.zero_initialize_workgroup_memory);
        hasher.write_u32(self.overrides.len() as u32);
        for ov in &self.overrides {
            hasher.write_str(&ov.name);
            hasher.write_u64(ov.value_bits);
        }
    }
}

/// Owned, `Send + Sync + 'static` representation of a `wgpu::VertexBufferLayout`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OwnedVertexBufferLayout {
    pub array_stride: wgpu::BufferAddress,
    pub step_mode: wgpu::VertexStepMode,
    pub attributes: Vec<wgpu::VertexAttribute>,
}

impl OwnedVertexBufferLayout {
    /// Convert into a borrowed `wgpu::VertexBufferLayout`.
    #[must_use]
    pub fn as_wgpu(&self) -> wgpu::VertexBufferLayout<'_> {
        wgpu::VertexBufferLayout {
            array_stride: self.array_stride,
            step_mode: self.step_mode,
            attributes: &self.attributes,
        }
    }

    fn hash_into(&self, hasher: &mut StableHasher64) {
        hasher.write_u64(self.array_stride);
        hasher.write_u8(match self.step_mode {
            wgpu::VertexStepMode::Vertex => 0,
            wgpu::VertexStepMode::Instance => 1,
        });
        hasher.write_u32(self.attributes.len() as u32);
        for attr in &self.attributes {
            hasher.write_u32(attr.format as u32);
            hasher.write_u64(attr.offset);
            hasher.write_u32(attr.shader_location);
        }
    }
}

/// Compute a deterministic 64-bit FNV-1a digest over a slice of optional vertex buffer layouts.
#[must_use]
pub fn hash_vertex_buffer_layouts(layouts: &[Option<OwnedVertexBufferLayout>]) -> u64 {
    let mut h = StableHasher64::new();
    h.write_u32(layouts.len() as u32);
    for slot in layouts {
        match slot {
            Some(layout) => {
                h.write_u8(1);
                layout.hash_into(&mut h);
            }
            None => h.write_u8(0),
        }
    }
    h.finish()
}

/// Canonical `Eq + Hash` mirror of `wgpu::PrimitiveState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrimitiveStateKey {
    pub topology: wgpu::PrimitiveTopology,
    pub strip_index_format: Option<wgpu::IndexFormat>,
    pub front_face: wgpu::FrontFace,
    pub cull_mode: Option<wgpu::Face>,
    pub unclipped_depth: bool,
    pub polygon_mode: wgpu::PolygonMode,
    pub conservative: bool,
}

impl Default for PrimitiveStateKey {
    fn default() -> Self {
        Self::from_wgpu(wgpu::PrimitiveState::default())
    }
}

impl PrimitiveStateKey {
    #[must_use]
    pub const fn from_wgpu(p: wgpu::PrimitiveState) -> Self {
        Self {
            topology: p.topology,
            strip_index_format: p.strip_index_format,
            front_face: p.front_face,
            cull_mode: p.cull_mode,
            unclipped_depth: p.unclipped_depth,
            polygon_mode: p.polygon_mode,
            conservative: p.conservative,
        }
    }

    #[must_use]
    pub const fn to_wgpu(self) -> wgpu::PrimitiveState {
        wgpu::PrimitiveState {
            topology: self.topology,
            strip_index_format: self.strip_index_format,
            front_face: self.front_face,
            cull_mode: self.cull_mode,
            unclipped_depth: self.unclipped_depth,
            polygon_mode: self.polygon_mode,
            conservative: self.conservative,
        }
    }

    fn hash_into(self, hasher: &mut StableHasher64) {
        hasher.write_u32(self.topology as u32);
        hasher.write_u8(match self.strip_index_format {
            None => 0,
            Some(wgpu::IndexFormat::Uint16) => 1,
            Some(wgpu::IndexFormat::Uint32) => 2,
        });
        hasher.write_u32(self.front_face as u32);
        hasher.write_u8(match self.cull_mode {
            None => 0,
            Some(wgpu::Face::Front) => 1,
            Some(wgpu::Face::Back) => 2,
        });
        hasher.write_bool(self.unclipped_depth);
        hasher.write_u32(self.polygon_mode as u32);
        hasher.write_bool(self.conservative);
    }
}

/// Canonical `Eq + Hash` mirror of `wgpu::DepthStencilState`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DepthStencilKey {
    pub format: wgpu::TextureFormat,
    pub depth_write_enabled: Option<bool>,
    pub depth_compare: Option<wgpu::CompareFunction>,
    pub stencil: wgpu::StencilState,
    pub bias_constant: i32,
    pub bias_slope_scale_bits: u32,
    pub bias_clamp_bits: u32,
}

impl DepthStencilKey {
    /// Standard reversed-Z or regular-Z depth state helper.
    #[must_use]
    pub fn standard_depth(
        format: wgpu::TextureFormat,
        depth_write_enabled: bool,
        depth_compare: wgpu::CompareFunction,
    ) -> Self {
        Self {
            format,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias_constant: 0,
            bias_slope_scale_bits: canonical_f32_bits(0.0),
            bias_clamp_bits: canonical_f32_bits(0.0),
        }
    }

    #[must_use]
    pub fn from_wgpu(ds: wgpu::DepthStencilState) -> Self {
        Self {
            format: ds.format,
            depth_write_enabled: ds.depth_write_enabled,
            depth_compare: ds.depth_compare,
            stencil: ds.stencil,
            bias_constant: ds.bias.constant,
            bias_slope_scale_bits: canonical_f32_bits(ds.bias.slope_scale),
            bias_clamp_bits: canonical_f32_bits(ds.bias.clamp),
        }
    }

    #[must_use]
    pub fn to_wgpu(&self) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: self.format,
            depth_write_enabled: self.depth_write_enabled,
            depth_compare: self.depth_compare,
            stencil: self.stencil.clone(),
            bias: wgpu::DepthBiasState {
                constant: self.bias_constant,
                slope_scale: f32::from_bits(self.bias_slope_scale_bits),
                clamp: f32::from_bits(self.bias_clamp_bits),
            },
        }
    }

    fn hash_into(&self, hasher: &mut StableHasher64) {
        hasher.write_str(&format!("{:?}", self.format));
        hasher.write_u8(match self.depth_write_enabled {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
        hasher.write_u32(self.depth_compare.map_or(0, |c| c as u32 + 1));
        hash_stencil_face(self.stencil.front, hasher);
        hash_stencil_face(self.stencil.back, hasher);
        hasher.write_u32(self.stencil.read_mask);
        hasher.write_u32(self.stencil.write_mask);
        hasher.write_i32(self.bias_constant);
        hasher.write_u32(self.bias_slope_scale_bits);
        hasher.write_u32(self.bias_clamp_bits);
    }
}

fn hash_stencil_face(face: wgpu::StencilFaceState, hasher: &mut StableHasher64) {
    hasher.write_u32(face.compare as u32);
    hasher.write_u32(face.fail_op as u32);
    hasher.write_u32(face.depth_fail_op as u32);
    hasher.write_u32(face.pass_op as u32);
}

/// Canonical `Eq + Hash` mirror of `wgpu::ColorTargetState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorTargetKey {
    pub format: wgpu::TextureFormat,
    pub blend: Option<wgpu::BlendState>,
    pub write_mask: wgpu::ColorWrites,
}

impl ColorTargetKey {
    /// Opaque color target with `ColorWrites::ALL` and no blending.
    #[must_use]
    pub const fn opaque(format: wgpu::TextureFormat) -> Self {
        Self {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }
    }

    /// Standard non-premultiplied alpha blending target.
    #[must_use]
    pub const fn alpha_blended(format: wgpu::TextureFormat) -> Self {
        Self {
            format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        }
    }

    #[must_use]
    pub const fn from_wgpu(ct: wgpu::ColorTargetState) -> Self {
        Self {
            format: ct.format,
            blend: ct.blend,
            write_mask: ct.write_mask,
        }
    }

    #[must_use]
    pub const fn to_wgpu(self) -> wgpu::ColorTargetState {
        wgpu::ColorTargetState {
            format: self.format,
            blend: self.blend,
            write_mask: self.write_mask,
        }
    }

    fn hash_into(self, hasher: &mut StableHasher64) {
        hasher.write_str(&format!("{:?}", self.format));
        match self.blend {
            None => hasher.write_u8(0),
            Some(b) => {
                hasher.write_u8(1);
                hasher.write_u32(b.color.src_factor as u32);
                hasher.write_u32(b.color.dst_factor as u32);
                hasher.write_u32(b.color.operation as u32);
                hasher.write_u32(b.alpha.src_factor as u32);
                hasher.write_u32(b.alpha.dst_factor as u32);
                hasher.write_u32(b.alpha.operation as u32);
            }
        }
        hasher.write_u32(self.write_mask.bits());
    }
}

/// Canonical `Eq + Hash` mirror of `wgpu::MultisampleState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MultisampleKey {
    pub count: u32,
    pub mask: u64,
    pub alpha_to_coverage_enabled: bool,
}

impl Default for MultisampleKey {
    fn default() -> Self {
        Self::from_wgpu(wgpu::MultisampleState::default())
    }
}

impl MultisampleKey {
    #[must_use]
    pub const fn from_wgpu(ms: wgpu::MultisampleState) -> Self {
        Self {
            count: ms.count,
            mask: ms.mask,
            alpha_to_coverage_enabled: ms.alpha_to_coverage_enabled,
        }
    }

    #[must_use]
    pub const fn to_wgpu(self) -> wgpu::MultisampleState {
        wgpu::MultisampleState {
            count: self.count,
            mask: self.mask,
            alpha_to_coverage_enabled: self.alpha_to_coverage_enabled,
        }
    }

    fn hash_into(self, hasher: &mut StableHasher64) {
        hasher.write_u32(self.count);
        hasher.write_u64(self.mask);
        hasher.write_bool(self.alpha_to_coverage_enabled);
    }
}

/// Strongly typed, deterministic permutation key for deduplicating `wgpu::RenderPipeline`s.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RenderPipelineKey {
    pub vertex: ShaderStageKey,
    pub fragment: Option<ShaderStageKey>,
    pub pipeline_layout_hash: u64,
    pub vertex_layout_hash: u64,
    pub primitive: PrimitiveStateKey,
    pub depth_stencil: Option<DepthStencilKey>,
    pub multisample: MultisampleKey,
    pub color_targets: Vec<Option<ColorTargetKey>>,
    pub multiview_mask: u32,
    pub permutation_flags: u64,
}

impl RenderPipelineKey {
    /// Construct a minimal single-target render pipeline key from vertex/fragment stage keys.
    #[must_use]
    pub fn new(
        vertex: ShaderStageKey,
        fragment: Option<ShaderStageKey>,
        color_targets: Vec<Option<ColorTargetKey>>,
    ) -> Self {
        Self {
            vertex,
            fragment,
            pipeline_layout_hash: 0,
            vertex_layout_hash: 0,
            primitive: PrimitiveStateKey::default(),
            depth_stencil: None,
            multisample: MultisampleKey::default(),
            color_targets,
            multiview_mask: 0,
            permutation_flags: 0,
        }
    }

    #[must_use]
    pub const fn with_pipeline_layout_hash(mut self, hash: u64) -> Self {
        self.pipeline_layout_hash = hash;
        self
    }

    #[must_use]
    pub const fn with_vertex_layout_hash(mut self, hash: u64) -> Self {
        self.vertex_layout_hash = hash;
        self
    }

    #[must_use]
    pub const fn with_primitive(mut self, primitive: PrimitiveStateKey) -> Self {
        self.primitive = primitive;
        self
    }

    #[must_use]
    pub fn with_depth_stencil(mut self, depth_stencil: Option<DepthStencilKey>) -> Self {
        self.depth_stencil = depth_stencil;
        self
    }

    #[must_use]
    pub const fn with_multisample(mut self, multisample: MultisampleKey) -> Self {
        self.multisample = multisample;
        self
    }

    #[must_use]
    pub const fn with_multiview_mask(mut self, mask: u32) -> Self {
        self.multiview_mask = mask;
        self
    }

    #[must_use]
    pub const fn with_permutation_flags(mut self, flags: u64) -> Self {
        self.permutation_flags = flags;
        self
    }

    /// Stable 64-bit FNV-1a digest of the entire render pipeline permutation state.
    #[must_use]
    pub fn deterministic_hash(&self) -> u64 {
        let mut h = StableHasher64::new();
        h.write_u8(PipelineEntryKind::Render as u8);
        self.vertex.hash_into(&mut h);
        match &self.fragment {
            Some(frag) => {
                h.write_u8(1);
                frag.hash_into(&mut h);
            }
            None => h.write_u8(0),
        }
        h.write_u64(self.pipeline_layout_hash);
        h.write_u64(self.vertex_layout_hash);
        self.primitive.hash_into(&mut h);
        match &self.depth_stencil {
            Some(ds) => {
                h.write_u8(1);
                ds.hash_into(&mut h);
            }
            None => h.write_u8(0),
        }
        self.multisample.hash_into(&mut h);
        h.write_u32(self.color_targets.len() as u32);
        for target in &self.color_targets {
            match target {
                Some(ct) => {
                    h.write_u8(1);
                    ct.hash_into(&mut h);
                }
                None => h.write_u8(0),
            }
        }
        h.write_u32(self.multiview_mask);
        h.write_u64(self.permutation_flags);
        h.finish()
    }
}

/// Strongly typed, deterministic permutation key for deduplicating `wgpu::ComputePipeline`s.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputePipelineKey {
    pub compute: ShaderStageKey,
    pub pipeline_layout_hash: u64,
    pub workgroup_size: [u32; 3],
    pub permutation_flags: u64,
}

impl ComputePipelineKey {
    /// Construct a compute pipeline permutation key from a compute stage key.
    #[must_use]
    pub fn new(compute: ShaderStageKey) -> Self {
        Self {
            compute,
            pipeline_layout_hash: 0,
            workgroup_size: [64, 1, 1],
            permutation_flags: 0,
        }
    }

    #[must_use]
    pub const fn with_pipeline_layout_hash(mut self, hash: u64) -> Self {
        self.pipeline_layout_hash = hash;
        self
    }

    #[must_use]
    pub const fn with_workgroup_size(mut self, workgroup_size: [u32; 3]) -> Self {
        self.workgroup_size = workgroup_size;
        self
    }

    #[must_use]
    pub const fn with_permutation_flags(mut self, flags: u64) -> Self {
        self.permutation_flags = flags;
        self
    }

    /// Stable 64-bit FNV-1a digest of the compute pipeline permutation state.
    #[must_use]
    pub fn deterministic_hash(&self) -> u64 {
        let mut h = StableHasher64::new();
        h.write_u8(PipelineEntryKind::Compute as u8);
        self.compute.hash_into(&mut h);
        h.write_u64(self.pipeline_layout_hash);
        h.write_u32(self.workgroup_size[0]);
        h.write_u32(self.workgroup_size[1]);
        h.write_u32(self.workgroup_size[2]);
        h.write_u64(self.permutation_flags);
        h.finish()
    }
}

/// Owned, thread-safe blueprint needed to compile a `wgpu::RenderPipeline` synchronously or in
/// a background pre-warm worker thread.
#[derive(Clone, Debug)]
pub struct RenderPipelineBlueprint {
    pub label: String,
    pub key: RenderPipelineKey,
    pub vertex_wgsl: Arc<str>,
    pub fragment_wgsl: Option<Arc<str>>,
    pub layout: Option<wgpu::PipelineLayout>,
    pub vertex_buffers: Vec<Option<OwnedVertexBufferLayout>>,
}

impl RenderPipelineBlueprint {
    /// Build a render pipeline blueprint using a single combined WGSL source for vertex & fragment.
    #[must_use]
    pub fn single_wgsl(
        label: impl Into<String>,
        wgsl: impl Into<Arc<str>>,
        vs_entry: impl Into<String>,
        fs_entry: Option<impl Into<String>>,
        color_targets: Vec<Option<ColorTargetKey>>,
    ) -> Self {
        let wgsl: Arc<str> = wgsl.into();
        let vertex = ShaderStageKey::from_wgsl(&wgsl, vs_entry);
        let (fragment, fragment_wgsl) = match fs_entry {
            Some(entry) => (
                Some(ShaderStageKey::from_wgsl(&wgsl, entry)),
                Some(Arc::clone(&wgsl)),
            ),
            None => (None, None),
        };
        let key = RenderPipelineKey::new(vertex, fragment, color_targets);
        Self {
            label: label.into(),
            key,
            vertex_wgsl: wgsl,
            fragment_wgsl,
            layout: None,
            vertex_buffers: Vec::new(),
        }
    }

    /// Attach vertex buffer layouts and automatically sync `key.vertex_layout_hash`.
    #[must_use]
    pub fn with_vertex_buffers(mut self, buffers: Vec<Option<OwnedVertexBufferLayout>>) -> Self {
        self.key.vertex_layout_hash = hash_vertex_buffer_layouts(&buffers);
        self.vertex_buffers = buffers;
        self
    }

    /// Attach an explicit `PipelineLayout` and its caller-defined layout signature hash.
    #[must_use]
    pub fn with_layout(mut self, layout: wgpu::PipelineLayout, layout_hash: u64) -> Self {
        self.layout = Some(layout);
        self.key.pipeline_layout_hash = layout_hash;
        self
    }

    /// Mutate the typed [`RenderPipelineKey`] in place (e.g., blend, cull, depth, overrides).
    #[must_use]
    pub fn map_key(mut self, f: impl FnOnce(RenderPipelineKey) -> RenderPipelineKey) -> Self {
        self.key = f(self.key);
        self
    }
}

/// Owned, thread-safe blueprint needed to compile a `wgpu::ComputePipeline` synchronously or in
/// a background pre-warm worker thread.
#[derive(Clone, Debug)]
pub struct ComputePipelineBlueprint {
    pub label: String,
    pub key: ComputePipelineKey,
    pub compute_wgsl: Arc<str>,
    pub layout: Option<wgpu::PipelineLayout>,
}

impl ComputePipelineBlueprint {
    /// Build a compute pipeline blueprint from WGSL source and compute entry point.
    #[must_use]
    pub fn new(
        label: impl Into<String>,
        wgsl: impl Into<Arc<str>>,
        entry_point: impl Into<String>,
    ) -> Self {
        let compute_wgsl: Arc<str> = wgsl.into();
        let stage = ShaderStageKey::from_wgsl(&compute_wgsl, entry_point);
        Self {
            label: label.into(),
            key: ComputePipelineKey::new(stage),
            compute_wgsl,
            layout: None,
        }
    }

    /// Attach an explicit `PipelineLayout` and its deterministic layout hash.
    #[must_use]
    pub fn with_layout(mut self, layout: wgpu::PipelineLayout, layout_hash: u64) -> Self {
        self.layout = Some(layout);
        self.key.pipeline_layout_hash = layout_hash;
        self
    }

    /// Mutate the typed [`ComputePipelineKey`] in place (e.g., overrides, workgroup size, flags).
    #[must_use]
    pub fn map_key(mut self, f: impl FnOnce(ComputePipelineKey) -> ComputePipelineKey) -> Self {
        self.key = f(self.key);
        self
    }
}

// ============================================================================
// 5. Background Pre-Warm Priority Queue & Registry State
// ============================================================================

/// Scheduling priority for asynchronous pipeline pre-warming.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrewarmPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

/// Snapshot of asynchronous pre-warm queue progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrewarmProgress {
    pub queued: usize,
    pub in_flight: usize,
    pub completed: u64,
    pub failed: u64,
}

impl PrewarmProgress {
    /// Returns `true` when no queued or in-flight pre-warm jobs remain.
    #[inline]
    #[must_use]
    pub const fn is_idle(self) -> bool {
        self.queued == 0 && self.in_flight == 0
    }
}

/// Runtime cache & hitch-avoidance telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCacheStats {
    pub render_pipeline_count: usize,
    pub compute_pipeline_count: usize,
    pub shader_module_count: usize,
    pub dedup_hits: u64,
    pub prewarmed_hits: u64,
    pub sync_misses: u64,
    pub in_flight_coalesced: u64,
    pub prewarm_completed: u64,
    pub failed_compilations: u64,
    pub total_compile_us: u64,
    pub restored_manifest_entries: usize,
    pub native_wgpu_cache_active: bool,
}

enum PrewarmTaskKind {
    Render(Box<RenderPipelineBlueprint>),
    Compute(Box<ComputePipelineBlueprint>),
}

struct PrewarmJob {
    priority: PrewarmPriority,
    sequence: u64,
    key_hash: u64,
    kind: PrewarmTaskKind,
}

impl PartialEq for PrewarmJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.sequence == other.sequence
    }
}

impl Eq for PrewarmJob {}

impl PartialOrd for PrewarmJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrewarmJob {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher priority pops first; FIFO (lower sequence) breaks ties.
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

struct PrewarmQueueState {
    heap: BinaryHeap<PrewarmJob>,
    queued_or_inflight: HashSet<u64>,
    in_flight: usize,
    shutdown: bool,
}

struct CachedRenderEntry {
    pipeline: Arc<wgpu::RenderPipeline>,
    was_prewarmed: bool,
}

struct CachedComputeEntry {
    pipeline: Arc<wgpu::ComputePipeline>,
    was_prewarmed: bool,
}

struct RegistryCounters {
    dedup_hits: AtomicU64,
    prewarmed_hits: AtomicU64,
    sync_misses: AtomicU64,
    in_flight_coalesced: AtomicU64,
    prewarm_completed: AtomicU64,
    failed_compilations: AtomicU64,
    total_compile_us: AtomicU64,
    next_seq: AtomicU64,
}

impl RegistryCounters {
    const fn new() -> Self {
        Self {
            dedup_hits: AtomicU64::new(0),
            prewarmed_hits: AtomicU64::new(0),
            sync_misses: AtomicU64::new(0),
            in_flight_coalesced: AtomicU64::new(0),
            prewarm_completed: AtomicU64::new(0),
            failed_compilations: AtomicU64::new(0),
            total_compile_us: AtomicU64::new(0),
            next_seq: AtomicU64::new(1),
        }
    }
}

struct SharedRegistry {
    device: wgpu::Device,
    identity: AdapterCacheIdentity,
    backend_strategy: BackendCacheStrategy,
    native_cache: Option<wgpu::PipelineCache>,
    invalidation_stats: Mutex<CacheInvalidationStats>,
    shaders: RwLock<HashMap<u64, Arc<wgpu::ShaderModule>>>,
    render_pipelines: RwLock<HashMap<RenderPipelineKey, CachedRenderEntry>>,
    compute_pipelines: RwLock<HashMap<ComputePipelineKey, CachedComputeEntry>>,
    manifest: Mutex<HashMap<u64, PipelineCacheEntryRecord>>,
    restored_manifest_hashes: HashSet<u64>,
    prewarm_lock: Mutex<PrewarmQueueState>,
    prewarm_wakeup: Condvar,
    prewarm_idle: Condvar,
    counters: RegistryCounters,
}

impl SharedRegistry {
    fn get_or_create_shader(
        &self,
        wgsl_hash: u64,
        wgsl_source: &str,
        label: &str,
    ) -> Result<Arc<wgpu::ShaderModule>, PipelineCacheError> {
        if let Ok(guard) = self.shaders.read()
            && let Some(existing) = guard.get(&wgsl_hash)
        {
            return Ok(Arc::clone(existing));
        }

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
            });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(PipelineCacheError::GpuValidation(format!(
                "shader '{label}': {err}"
            )));
        }

        let arc = Arc::new(module);
        if let Ok(mut guard) = self.shaders.write() {
            let entry = guard.entry(wgsl_hash).or_insert_with(|| Arc::clone(&arc));
            return Ok(Arc::clone(entry));
        }
        Ok(arc)
    }

    fn compile_render_now(
        &self,
        bp: &RenderPipelineBlueprint,
        from_prewarm: bool,
    ) -> Result<Arc<wgpu::RenderPipeline>, PipelineCacheError> {
        let timer = CompileTimer::start();
        let vs_hash = fnv1a_64(bp.vertex_wgsl.as_bytes());
        let vs_module =
            self.get_or_create_shader(vs_hash, &bp.vertex_wgsl, &format!("{}_vs", bp.label))?;

        let fs_module = match (&bp.key.fragment, &bp.fragment_wgsl) {
            (Some(_), Some(wgsl)) => {
                let fs_hash = fnv1a_64(wgsl.as_bytes());
                Some(self.get_or_create_shader(fs_hash, wgsl, &format!("{}_fs", bp.label))?)
            }
            (Some(_), None) => Some(Arc::clone(&vs_module)),
            (None, _) => None,
        };

        let vs_constants: Vec<(&str, f64)> = bp
            .key
            .vertex
            .overrides
            .iter()
            .map(|o| (o.name.as_str(), o.as_f64()))
            .collect();

        let fs_constants: Vec<(&str, f64)> = bp
            .key
            .fragment
            .as_ref()
            .map(|f| {
                f.overrides
                    .iter()
                    .map(|o| (o.name.as_str(), o.as_f64()))
                    .collect()
            })
            .unwrap_or_default();

        let vertex_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = bp
            .vertex_buffers
            .iter()
            .map(|slot| slot.as_ref().map(OwnedVertexBufferLayout::as_wgpu))
            .collect();

        let color_targets: Vec<Option<wgpu::ColorTargetState>> = bp
            .key
            .color_targets
            .iter()
            .map(|ct| ct.map(ColorTargetKey::to_wgpu))
            .collect();

        let fragment_state = match (&bp.key.fragment, &fs_module) {
            (Some(frag_key), Some(module)) => Some(wgpu::FragmentState {
                module,
                entry_point: Some(frag_key.entry_point.as_str()),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &fs_constants,
                    zero_initialize_workgroup_memory: frag_key.zero_initialize_workgroup_memory,
                },
                targets: &color_targets,
            }),
            _ => None,
        };

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&bp.label),
                layout: bp.layout.as_ref(),
                vertex: wgpu::VertexState {
                    module: &vs_module,
                    entry_point: Some(bp.key.vertex.entry_point.as_str()),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &vs_constants,
                        zero_initialize_workgroup_memory: bp
                            .key
                            .vertex
                            .zero_initialize_workgroup_memory,
                    },
                    buffers: &vertex_buffers,
                },
                primitive: bp.key.primitive.to_wgpu(),
                depth_stencil: bp.key.depth_stencil.as_ref().map(DepthStencilKey::to_wgpu),
                multisample: bp.key.multisample.to_wgpu(),
                fragment: fragment_state,
                multiview_mask: NonZeroU32::new(bp.key.multiview_mask),
                cache: self.native_cache.as_ref(),
            });
        if let Some(err) = pollster::block_on(scope.pop()) {
            self.counters
                .failed_compilations
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(PipelineCacheError::GpuValidation(format!(
                "render pipeline '{}': {err}",
                bp.label
            )));
        }

        let elapsed_us = timer.elapsed_us();
        self.counters
            .total_compile_us
            .fetch_add(elapsed_us, AtomicOrdering::Relaxed);

        let arc = Arc::new(pipeline);
        let key_hash = bp.key.deterministic_hash();
        let secondary_shader_hash = bp.key.fragment.as_ref().map_or(0, |f| f.wgsl_hash);

        if let Ok(mut map) = self.render_pipelines.write() {
            let entry = map
                .entry(bp.key.clone())
                .or_insert_with(|| CachedRenderEntry {
                    pipeline: Arc::clone(&arc),
                    was_prewarmed: from_prewarm,
                });
            let result = Arc::clone(&entry.pipeline);
            drop(map);

            if let Ok(mut manifest) = self.manifest.lock() {
                manifest
                    .entry(key_hash)
                    .or_insert(PipelineCacheEntryRecord {
                        kind: PipelineEntryKind::Render,
                        key_hash,
                        primary_shader_hash: bp.key.vertex.wgsl_hash,
                        secondary_shader_hash,
                        permutation_flags: bp.key.permutation_flags,
                        compile_time_us: elapsed_us,
                        label: bp.label.clone(),
                    });
            }
            return Ok(result);
        }

        Ok(arc)
    }

    fn compile_compute_now(
        &self,
        bp: &ComputePipelineBlueprint,
        from_prewarm: bool,
    ) -> Result<Arc<wgpu::ComputePipeline>, PipelineCacheError> {
        let timer = CompileTimer::start();
        let cs_hash = fnv1a_64(bp.compute_wgsl.as_bytes());
        let cs_module =
            self.get_or_create_shader(cs_hash, &bp.compute_wgsl, &format!("{}_cs", bp.label))?;

        let cs_constants: Vec<(&str, f64)> = bp
            .key
            .compute
            .overrides
            .iter()
            .map(|o| (o.name.as_str(), o.as_f64()))
            .collect();

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&bp.label),
                layout: bp.layout.as_ref(),
                module: &cs_module,
                entry_point: Some(bp.key.compute.entry_point.as_str()),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &cs_constants,
                    zero_initialize_workgroup_memory: bp
                        .key
                        .compute
                        .zero_initialize_workgroup_memory,
                },
                cache: self.native_cache.as_ref(),
            });
        if let Some(err) = pollster::block_on(scope.pop()) {
            self.counters
                .failed_compilations
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(PipelineCacheError::GpuValidation(format!(
                "compute pipeline '{}': {err}",
                bp.label
            )));
        }

        let elapsed_us = timer.elapsed_us();
        self.counters
            .total_compile_us
            .fetch_add(elapsed_us, AtomicOrdering::Relaxed);

        let arc = Arc::new(pipeline);
        let key_hash = bp.key.deterministic_hash();

        if let Ok(mut map) = self.compute_pipelines.write() {
            let entry = map
                .entry(bp.key.clone())
                .or_insert_with(|| CachedComputeEntry {
                    pipeline: Arc::clone(&arc),
                    was_prewarmed: from_prewarm,
                });
            let result = Arc::clone(&entry.pipeline);
            drop(map);

            if let Ok(mut manifest) = self.manifest.lock() {
                manifest
                    .entry(key_hash)
                    .or_insert(PipelineCacheEntryRecord {
                        kind: PipelineEntryKind::Compute,
                        key_hash,
                        primary_shader_hash: bp.key.compute.wgsl_hash,
                        secondary_shader_hash: 0,
                        permutation_flags: bp.key.permutation_flags,
                        compile_time_us: elapsed_us,
                        label: bp.label.clone(),
                    });
            }
            return Ok(result);
        }

        Ok(arc)
    }

    fn worker_loop(shared: Arc<Self>) {
        loop {
            let job = {
                let mut guard = match shared.prewarm_lock.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                while guard.heap.is_empty() && !guard.shutdown {
                    guard = match shared.prewarm_wakeup.wait(guard) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                if guard.shutdown && guard.heap.is_empty() {
                    return;
                }
                let next = match guard.heap.pop() {
                    Some(j) => j,
                    None => continue,
                };
                guard.in_flight += 1;
                next
            };

            let compile_ok = match &job.kind {
                PrewarmTaskKind::Render(bp) => {
                    let already = shared
                        .render_pipelines
                        .read()
                        .map(|m| m.contains_key(&bp.key))
                        .unwrap_or(false);
                    if already {
                        true
                    } else {
                        shared.compile_render_now(bp, true).is_ok()
                    }
                }
                PrewarmTaskKind::Compute(bp) => {
                    let already = shared
                        .compute_pipelines
                        .read()
                        .map(|m| m.contains_key(&bp.key))
                        .unwrap_or(false);
                    if already {
                        true
                    } else {
                        shared.compile_compute_now(bp, true).is_ok()
                    }
                }
            };

            if compile_ok {
                shared
                    .counters
                    .prewarm_completed
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }

            if let Ok(mut guard) = shared.prewarm_lock.lock() {
                guard.queued_or_inflight.remove(&job.key_hash);
                guard.in_flight = guard.in_flight.saturating_sub(1);
                shared.prewarm_idle.notify_all();
            }
        }
    }
}

/// Configuration for [`PipelineCacheRegistry`].
#[derive(Clone, Debug)]
pub struct PipelineCacheConfig {
    /// Number of background pre-warm worker threads (`0` disables worker threads).
    pub prewarm_worker_threads: usize,
    /// Optional explicit adapter identity override (defaults to `device.adapter_info()`).
    pub identity_override: Option<AdapterCacheIdentity>,
}

impl Default for PipelineCacheConfig {
    fn default() -> Self {
        Self {
            prewarm_worker_threads: 1,
            identity_override: None,
        }
    }
}

/// Thread-safe persistent `wgpu::PipelineCache` + typed permutation registry + async pre-warm pool.
pub struct PipelineCacheRegistry {
    shared: Arc<SharedRegistry>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for PipelineCacheRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineCacheRegistry")
            .field("identity", &self.shared.identity)
            .field(
                "native_wgpu_cache_active",
                &self.shared.native_cache.is_some(),
            )
            .field("worker_count", &self.workers.len())
            .field("stats", &self.stats())
            .finish()
    }
}

impl PipelineCacheRegistry {
    /// Create a fresh pipeline cache registry bound to `device` with default settings.
    #[must_use]
    pub fn new(device: wgpu::Device) -> Self {
        Self::with_initial_blob(device, PipelineCacheConfig::default(), None)
    }

    /// Create a registry seeded from an optional validated [`PersistentPipelineCacheBlob`].
    ///
    /// When `device.features().contains(wgpu::Features::PIPELINE_CACHE)` and the adapter supports
    /// application-managed caches (Vulkan), attaches a real hardware `wgpu::PipelineCache`
    /// initialized from `initial_blob.native_driver_blob` (if matching `identity`). On all backends
    /// (including Metal, DX12, and WebGPU), restores the permutation manifest so callers can
    /// immediately prioritize pre-warming known permutations.
    #[must_use]
    pub fn with_initial_blob(
        device: wgpu::Device,
        config: PipelineCacheConfig,
        initial_blob: Option<&PersistentPipelineCacheBlob>,
    ) -> Self {
        let identity = config
            .identity_override
            .unwrap_or_else(|| AdapterCacheIdentity::from_adapter_info(&device.adapter_info()));

        let matching_blob = initial_blob.filter(|blob| {
            blob.driver_uuid == identity.driver_uuid
                && blob.backend == identity.backend
                && blob.vendor_id == identity.vendor_id
                && blob.device_id == identity.device_id
        });

        let native_cache = create_native_wgpu_pipeline_cache(
            &device,
            &identity,
            matching_blob
                .map(|b| b.native_driver_blob.as_slice())
                .filter(|data| !data.is_empty()),
        );
        let backend_strategy = if native_cache.is_some() {
            BackendCacheStrategy::NativeDriverBinaryAndManifest
        } else {
            BackendCacheStrategy::ManifestOnlyFallback
        };

        let mut manifest_map = HashMap::new();
        let mut restored_hashes = HashSet::new();
        if let Some(blob) = matching_blob {
            for rec in &blob.manifest {
                restored_hashes.insert(rec.key_hash);
                manifest_map.insert(rec.key_hash, rec.clone());
            }
        }

        let shared = Arc::new(SharedRegistry {
            device,
            identity,
            backend_strategy,
            native_cache,
            invalidation_stats: Mutex::new(CacheInvalidationStats::default()),
            shaders: RwLock::new(HashMap::new()),
            render_pipelines: RwLock::new(HashMap::new()),
            compute_pipelines: RwLock::new(HashMap::new()),
            manifest: Mutex::new(manifest_map),
            restored_manifest_hashes: restored_hashes,
            prewarm_lock: Mutex::new(PrewarmQueueState {
                heap: BinaryHeap::new(),
                queued_or_inflight: HashSet::new(),
                in_flight: 0,
                shutdown: false,
            }),
            prewarm_wakeup: Condvar::new(),
            prewarm_idle: Condvar::new(),
            counters: RegistryCounters::new(),
        });

        let worker_count = if cfg!(target_arch = "wasm32") {
            0
        } else {
            config.prewarm_worker_threads
        };
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let shared_clone = Arc::clone(&shared);
            let builder = thread::Builder::new().name(format!("foreplay-pso-prewarm-{idx}"));
            if let Ok(handle) = builder.spawn(move || SharedRegistry::worker_loop(shared_clone)) {
                workers.push(handle);
            }
        }

        Self { shared, workers }
    }

    /// Create a registry by loading a persistent binary cache from `path` if present and valid.
    ///
    /// Missing, corrupted, truncated, or adapter-mismatched cache files gracefully fall back to a
    /// cold cache (recording explicit [`CacheInvalidationStats`] and returning the fallback reason
    /// in the second tuple element when an existing file was rejected).
    #[must_use]
    pub fn open_or_create(
        device: wgpu::Device,
        cache_path: &Path,
        config: PipelineCacheConfig,
    ) -> (Self, Option<PipelineCacheError>) {
        let identity = config
            .identity_override
            .clone()
            .unwrap_or_else(|| AdapterCacheIdentity::from_adapter_info(&device.adapter_info()));

        match PersistentPipelineCacheBlob::load_from_path(cache_path, Some(&identity)) {
            Ok(blob) => (Self::with_initial_blob(device, config, Some(&blob)), None),
            Err(PipelineCacheError::Io(e)) if e.kind() == io::ErrorKind::NotFound => {
                (Self::with_initial_blob(device, config, None), None)
            }
            Err(err) => {
                let registry = Self::with_initial_blob(device, config, None);
                if let Ok(mut inv) = registry.shared.invalidation_stats.lock() {
                    inv.record_error(&err);
                }
                (registry, Some(err))
            }
        }
    }

    /// Explicit cross-OS persistence strategy active on this device.
    #[inline]
    #[must_use]
    pub fn backend_strategy(&self) -> BackendCacheStrategy {
        self.shared.backend_strategy
    }

    /// Snapshot of disk cache invalidation counters recorded when opening persisted caches.
    #[must_use]
    pub fn invalidation_stats(&self) -> CacheInvalidationStats {
        self.shared
            .invalidation_stats
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Adapter & driver-UUID cache identity bound to this registry.
    #[inline]
    #[must_use]
    pub fn identity(&self) -> &AdapterCacheIdentity {
        &self.shared.identity
    }

    /// Whether a native hardware `wgpu::PipelineCache` is active on this device.
    #[inline]
    #[must_use]
    pub fn has_native_wgpu_pipeline_cache(&self) -> bool {
        self.shared.native_cache.is_some()
    }

    /// Access the underlying native `wgpu::PipelineCache`, if supported by the adapter/device.
    #[inline]
    #[must_use]
    pub fn native_wgpu_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.shared.native_cache.as_ref()
    }

    /// Check whether `key_hash` was restored from a persisted cache manifest (useful for
    /// automatically assigning [`PrewarmPriority::High`] to previously seen scene permutations).
    #[inline]
    #[must_use]
    pub fn was_in_restored_manifest(&self, key_hash: u64) -> bool {
        self.shared.restored_manifest_hashes.contains(&key_hash)
    }

    /// Non-blocking hitch-free lookup for a compiled `RenderPipeline`.
    ///
    /// Returns `None` if not yet compiled (allowing the renderer to draw with a fallback
    /// ubershader while background pre-warming completes).
    #[must_use]
    pub fn try_get_render(&self, key: &RenderPipelineKey) -> Option<Arc<wgpu::RenderPipeline>> {
        let guard = self.shared.render_pipelines.read().ok()?;
        let entry = guard.get(key)?;
        self.shared
            .counters
            .dedup_hits
            .fetch_add(1, AtomicOrdering::Relaxed);
        if entry.was_prewarmed {
            self.shared
                .counters
                .prewarmed_hits
                .fetch_add(1, AtomicOrdering::Relaxed);
        }
        Some(Arc::clone(&entry.pipeline))
    }

    /// Non-blocking hitch-free lookup for a compiled `ComputePipeline`.
    #[must_use]
    pub fn try_get_compute(&self, key: &ComputePipelineKey) -> Option<Arc<wgpu::ComputePipeline>> {
        let guard = self.shared.compute_pipelines.read().ok()?;
        let entry = guard.get(key)?;
        self.shared
            .counters
            .dedup_hits
            .fetch_add(1, AtomicOrdering::Relaxed);
        if entry.was_prewarmed {
            self.shared
                .counters
                .prewarmed_hits
                .fetch_add(1, AtomicOrdering::Relaxed);
        }
        Some(Arc::clone(&entry.pipeline))
    }

    /// Fetch a deduplicated `RenderPipeline` or compile it on demand.
    ///
    /// If the same permutation is currently compiling on a background pre-warm worker, waits for
    /// that compilation to complete rather than compiling a duplicate PSO.
    pub fn get_or_compile_render(
        &self,
        blueprint: &RenderPipelineBlueprint,
    ) -> Result<Arc<wgpu::RenderPipeline>, PipelineCacheError> {
        if let Some(hit) = self.try_get_render(&blueprint.key) {
            return Ok(hit);
        }

        let key_hash = blueprint.key.deterministic_hash();
        if self.wait_if_in_flight(key_hash)
            && let Some(hit) = self.try_get_render(&blueprint.key)
        {
            self.shared
                .counters
                .in_flight_coalesced
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Ok(hit);
        }

        self.shared
            .counters
            .sync_misses
            .fetch_add(1, AtomicOrdering::Relaxed);
        self.shared.compile_render_now(blueprint, false)
    }

    /// Fetch a deduplicated `ComputePipeline` or compile it on demand.
    pub fn get_or_compile_compute(
        &self,
        blueprint: &ComputePipelineBlueprint,
    ) -> Result<Arc<wgpu::ComputePipeline>, PipelineCacheError> {
        if let Some(hit) = self.try_get_compute(&blueprint.key) {
            return Ok(hit);
        }

        let key_hash = blueprint.key.deterministic_hash();
        if self.wait_if_in_flight(key_hash)
            && let Some(hit) = self.try_get_compute(&blueprint.key)
        {
            self.shared
                .counters
                .in_flight_coalesced
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Ok(hit);
        }

        self.shared
            .counters
            .sync_misses
            .fetch_add(1, AtomicOrdering::Relaxed);
        self.shared.compile_compute_now(blueprint, false)
    }

    fn enqueue_prewarm_job(
        &self,
        already_compiled: bool,
        key_hash: u64,
        priority: PrewarmPriority,
        kind: PrewarmTaskKind,
    ) -> bool {
        if already_compiled {
            return false;
        }
        let mut guard = match self.shared.prewarm_lock.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        if guard.shutdown || !guard.queued_or_inflight.insert(key_hash) {
            return false;
        }
        let seq = self
            .shared
            .counters
            .next_seq
            .fetch_add(1, AtomicOrdering::Relaxed);
        guard.heap.push(PrewarmJob {
            priority,
            sequence: seq,
            key_hash,
            kind,
        });
        self.shared.prewarm_wakeup.notify_one();
        true
    }

    /// Enqueue a `RenderPipeline` permutation for asynchronous background pre-warming.
    ///
    /// Returns `true` if newly enqueued, or `false` if already compiled or already queued/in-flight.
    pub fn enqueue_render_prewarm(
        &self,
        blueprint: RenderPipelineBlueprint,
        priority: PrewarmPriority,
    ) -> bool {
        let already = self
            .shared
            .render_pipelines
            .read()
            .is_ok_and(|m| m.contains_key(&blueprint.key));
        let key_hash = blueprint.key.deterministic_hash();
        self.enqueue_prewarm_job(
            already,
            key_hash,
            priority,
            PrewarmTaskKind::Render(Box::new(blueprint)),
        )
    }

    /// Enqueue a `ComputePipeline` permutation for asynchronous background pre-warming.
    ///
    /// Returns `true` if newly enqueued, or `false` if already compiled or already queued/in-flight.
    pub fn enqueue_compute_prewarm(
        &self,
        blueprint: ComputePipelineBlueprint,
        priority: PrewarmPriority,
    ) -> bool {
        let already = self
            .shared
            .compute_pipelines
            .read()
            .is_ok_and(|m| m.contains_key(&blueprint.key));
        let key_hash = blueprint.key.deterministic_hash();
        self.enqueue_prewarm_job(
            already,
            key_hash,
            priority,
            PrewarmTaskKind::Compute(Box::new(blueprint)),
        )
    }

    /// Snapshot current asynchronous pre-warm queue progress.
    #[must_use]
    pub fn prewarm_progress(&self) -> PrewarmProgress {
        let (queued, in_flight) = self
            .shared
            .prewarm_lock
            .lock()
            .map(|g| (g.heap.len(), g.in_flight))
            .unwrap_or((0, 0));
        PrewarmProgress {
            queued,
            in_flight,
            completed: self
                .shared
                .counters
                .prewarm_completed
                .load(AtomicOrdering::Relaxed),
            failed: self
                .shared
                .counters
                .failed_compilations
                .load(AtomicOrdering::Relaxed),
        }
    }

    /// Block until every queued and in-flight background pre-warm job finishes.
    ///
    /// If `prewarm_worker_threads == 0`, drains queued jobs inline on the calling thread.
    pub fn flush_prewarm(&self) {
        if self.workers.is_empty() {
            loop {
                let job = {
                    let mut guard = match self.shared.prewarm_lock.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    match guard.heap.pop() {
                        Some(j) => {
                            guard.in_flight += 1;
                            j
                        }
                        None => return,
                    }
                };
                let ok = match &job.kind {
                    PrewarmTaskKind::Render(bp) => self.shared.compile_render_now(bp, true).is_ok(),
                    PrewarmTaskKind::Compute(bp) => {
                        self.shared.compile_compute_now(bp, true).is_ok()
                    }
                };
                if ok {
                    self.shared
                        .counters
                        .prewarm_completed
                        .fetch_add(1, AtomicOrdering::Relaxed);
                }
                if let Ok(mut guard) = self.shared.prewarm_lock.lock() {
                    guard.queued_or_inflight.remove(&job.key_hash);
                    guard.in_flight = guard.in_flight.saturating_sub(1);
                }
            }
        }

        let mut guard = match self.shared.prewarm_lock.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        while !guard.heap.is_empty() || guard.in_flight > 0 {
            guard = match self.shared.prewarm_idle.wait(guard) {
                Ok(g) => g,
                Err(_) => return,
            };
        }
    }

    /// Capture the current native driver cache blob (if supported) + deterministic permutation
    /// manifest into a [`PersistentPipelineCacheBlob`].
    #[must_use]
    pub fn export_persistent_blob(&self) -> PersistentPipelineCacheBlob {
        let native_driver_blob = self
            .shared
            .native_cache
            .as_ref()
            .and_then(wgpu::PipelineCache::get_data)
            .unwrap_or_default();

        let mut manifest: Vec<PipelineCacheEntryRecord> = self
            .shared
            .manifest
            .lock()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default();
        // Sort deterministically by (kind, key_hash) so exported blobs are byte-for-byte reproducible.
        manifest.sort_by_key(|r| (r.kind as u8, r.key_hash));

        PersistentPipelineCacheBlob::new(&self.shared.identity, native_driver_blob, manifest)
    }

    /// Export and atomically write the persistent pipeline cache to `path`.
    pub fn save_to_path(&self, path: &Path) -> Result<usize, PipelineCacheError> {
        self.export_persistent_blob().save_to_path(path)
    }

    /// Snapshot runtime registry counters and deduplication telemetry.
    #[must_use]
    pub fn stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            render_pipeline_count: self
                .shared
                .render_pipelines
                .read()
                .map(|m| m.len())
                .unwrap_or(0),
            compute_pipeline_count: self
                .shared
                .compute_pipelines
                .read()
                .map(|m| m.len())
                .unwrap_or(0),
            shader_module_count: self.shared.shaders.read().map(|m| m.len()).unwrap_or(0),
            dedup_hits: self
                .shared
                .counters
                .dedup_hits
                .load(AtomicOrdering::Relaxed),
            prewarmed_hits: self
                .shared
                .counters
                .prewarmed_hits
                .load(AtomicOrdering::Relaxed),
            sync_misses: self
                .shared
                .counters
                .sync_misses
                .load(AtomicOrdering::Relaxed),
            in_flight_coalesced: self
                .shared
                .counters
                .in_flight_coalesced
                .load(AtomicOrdering::Relaxed),
            prewarm_completed: self
                .shared
                .counters
                .prewarm_completed
                .load(AtomicOrdering::Relaxed),
            failed_compilations: self
                .shared
                .counters
                .failed_compilations
                .load(AtomicOrdering::Relaxed),
            total_compile_us: self
                .shared
                .counters
                .total_compile_us
                .load(AtomicOrdering::Relaxed),
            restored_manifest_entries: self.shared.restored_manifest_hashes.len(),
            native_wgpu_cache_active: self.shared.native_cache.is_some(),
        }
    }

    fn wait_if_in_flight(&self, key_hash: u64) -> bool {
        if self.workers.is_empty() {
            return false;
        }
        let mut guard = match self.shared.prewarm_lock.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };
        if !guard.queued_or_inflight.contains(&key_hash) {
            return false;
        }
        while guard.queued_or_inflight.contains(&key_hash) && !guard.shutdown {
            guard = match self.shared.prewarm_idle.wait(guard) {
                Ok(g) => g,
                Err(_) => return false,
            };
        }
        true
    }
}

impl Drop for PipelineCacheRegistry {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.prewarm_lock.lock() {
            guard.shutdown = true;
            self.shared.prewarm_wakeup.notify_all();
            self.shared.prewarm_idle.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn create_native_wgpu_pipeline_cache(
    device: &wgpu::Device,
    identity: &AdapterCacheIdentity,
    initial_data: Option<&[u8]>,
) -> Option<wgpu::PipelineCache> {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return None;
    }
    identity.wgpu_native_key.as_ref()?;

    let desc = wgpu::PipelineCacheDescriptor {
        label: Some("foreplay_persistent_pipeline_cache"),
        data: initial_data,
        fallback: true,
    };

    // SAFETY:
    // 1. `device.features().contains(wgpu::Features::PIPELINE_CACHE)` and
    //    `wgpu::util::pipeline_cache_key(&adapter_info).is_some()` were verified above.
    // 2. When `initial_data` is `Some(bytes)`, those bytes originated from a
    //    `PersistentPipelineCacheBlob` whose magic header, format version, trailing 64-bit
    //    FNV-1a checksum, backend, vendor/device IDs, and 128-bit `DriverUuid` all matched this
    //    exact adapter identity.
    // 3. `fallback: true` guarantees `wgpu` safely creates an empty pipeline cache if the GPU
    //    driver rejects older binary data.
    Some(unsafe { device.create_pipeline_cache(&desc) })
}

// ============================================================================
// 6. Unit & Live Hardware wgpu 30 Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;

    const TEST_RENDER_WGSL: &str = r#"
override COLOR_GAIN: f32 = 1.0;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    let p = positions[vid];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.uv.x * COLOR_GAIN, in.uv.y * COLOR_GAIN, 0.25, 1.0);
}
"#;

    const TEST_COMPUTE_WGSL: &str = r#"
override SCALE_FACTOR: u32 = 2u;

@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn cs_scale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < arrayLength(&values)) {
        values[idx] = values[idx] * SCALE_FACTOR + 1u;
    }
}
"#;

    fn sample_adapter_info(
        backend: wgpu::Backend,
        vendor: u32,
        device: u32,
        driver_info: &str,
    ) -> wgpu::AdapterInfo {
        let mut info = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, backend);
        info.name = "Foreplay Test GPU".to_string();
        info.vendor = vendor;
        info.device = device;
        info.driver = "TestDriver".to_string();
        info.driver_info = driver_info.to_string();
        info.device_pci_bus_id = "0000:01:00.0".to_string();
        info
    }

    #[test]
    fn adapter_identity_and_driver_uuid_are_deterministic_and_sensitive() {
        let info_a1 = sample_adapter_info(wgpu::Backend::Vulkan, 0x10DE, 0x2684, "560.35.03");
        let info_a2 = sample_adapter_info(wgpu::Backend::Vulkan, 0x10DE, 0x2684, "560.35.03");
        let info_driver_update =
            sample_adapter_info(wgpu::Backend::Vulkan, 0x10DE, 0x2684, "565.57.01");
        let info_metal = sample_adapter_info(wgpu::Backend::Metal, 0x106B, 0x0001, "Apple Metal 3");

        let id_a1 = AdapterCacheIdentity::from_adapter_info(&info_a1);
        let id_a2 = AdapterCacheIdentity::from_adapter_info(&info_a2);
        let id_upd = AdapterCacheIdentity::from_adapter_info(&info_driver_update);
        let id_metal = AdapterCacheIdentity::from_adapter_info(&info_metal);

        assert_eq!(id_a1.driver_uuid, id_a2.driver_uuid);
        assert_eq!(id_a1.cache_filename(), id_a2.cache_filename());
        assert_ne!(id_a1.driver_uuid, id_upd.driver_uuid);
        assert_ne!(id_a1.driver_uuid, id_metal.driver_uuid);
        assert!(id_a1.wgpu_native_key.is_some());
        assert!(id_metal.wgpu_native_key.is_none());
        assert!(id_metal.cache_filename().starts_with("foreplay_pso_metal_"));
        assert!(id_metal.cache_filename().ends_with(".fppc"));
    }

    #[test]
    fn persistent_cache_binary_roundtrip_and_corruption_rejection() {
        let id_vk = AdapterCacheIdentity::from_adapter_info(&sample_adapter_info(
            wgpu::Backend::Vulkan,
            0x1002,
            0x744C,
            "Mesa 24.3.0",
        ));
        let id_other = AdapterCacheIdentity::from_adapter_info(&sample_adapter_info(
            wgpu::Backend::Vulkan,
            0x1002,
            0x744C,
            "Mesa 25.0.0",
        ));

        let blob = PersistentPipelineCacheBlob::new(
            &id_vk,
            vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04],
            vec![
                PipelineCacheEntryRecord {
                    kind: PipelineEntryKind::Render,
                    key_hash: 0x1122_3344_5566_7788,
                    primary_shader_hash: 0xAABB_CCDD,
                    secondary_shader_hash: 0xEEFF_0011,
                    permutation_flags: 0b1011,
                    compile_time_us: 420,
                    label: "pbr_forward_plus".into(),
                },
                PipelineCacheEntryRecord {
                    kind: PipelineEntryKind::Compute,
                    key_hash: 0x9988_7766_5544_3322,
                    primary_shader_hash: 0x1234_5678,
                    secondary_shader_hash: 0,
                    permutation_flags: 0x42,
                    compile_time_us: 135,
                    label: "multimesh_cull_cs".into(),
                },
            ],
        );

        let bytes = blob.to_bytes();
        let decoded = PersistentPipelineCacheBlob::from_bytes(&bytes, Some(&id_vk))
            .expect("valid blob must deserialize cleanly");
        assert_eq!(decoded, blob);

        // 1. Adapter/driver UUID mismatch must be rejected.
        let mismatch = PersistentPipelineCacheBlob::from_bytes(&bytes, Some(&id_other));
        assert!(matches!(
            mismatch,
            Err(PipelineCacheError::AdapterMismatch { .. })
        ));

        // 2. Single-bit payload flip must fail checksum verification.
        let mut flipped = bytes.clone();
        flipped[44] ^= 0x01;
        let bad_crc = PersistentPipelineCacheBlob::from_bytes(&flipped, Some(&id_vk));
        assert!(matches!(
            bad_crc,
            Err(PipelineCacheError::ChecksumMismatch { .. })
        ));

        // 3. Bad magic rejected.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            PersistentPipelineCacheBlob::from_bytes(&bad_magic, None),
            Err(PipelineCacheError::InvalidMagic)
        ));

        // 4. Truncated stream rejected.
        assert!(matches!(
            PersistentPipelineCacheBlob::from_bytes(&bytes[..12], None),
            Err(PipelineCacheError::TruncatedData { .. })
        ));
    }

    #[test]
    fn shader_stage_key_normalizes_override_order_and_negative_zero() {
        let a = ShaderStageKey::from_wgsl(TEST_RENDER_WGSL, "fs_main")
            .with_override("B_GAIN", -0.0)
            .with_override("A_MODE", 3.0);
        let b = ShaderStageKey::from_wgsl(TEST_RENDER_WGSL, "fs_main")
            .with_override("A_MODE", 3.0)
            .with_override("B_GAIN", 0.0);

        assert_eq!(a, b);
        assert_eq!(
            RenderPipelineKey::new(a.clone(), None, vec![]).deterministic_hash(),
            RenderPipelineKey::new(b, None, vec![]).deterministic_hash()
        );
    }

    #[test]
    fn live_wgpu_render_and_compute_deduplication_and_background_prewarm() {
        let hw = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (hw.device(), hw.queue()) else {
            // No hardware GPU on this runner; skip hardware execution cleanly.
            return;
        };

        let registry = PipelineCacheRegistry::with_initial_blob(
            device.clone(),
            PipelineCacheConfig {
                prewarm_worker_threads: 2,
                identity_override: None,
            },
            None,
        );

        // 1. Render pipeline permutation blueprints: opaque vs alpha-blended + override variants.
        let bp_opaque = RenderPipelineBlueprint::single_wgsl(
            "test_tri_opaque",
            TEST_RENDER_WGSL,
            "vs_main",
            Some("fs_main"),
            vec![Some(ColorTargetKey::opaque(
                wgpu::TextureFormat::Rgba8Unorm,
            ))],
        );
        let bp_opaque_dup = bp_opaque.clone();

        let bp_alpha = bp_opaque.clone().map_key(|mut k| {
            k.color_targets = vec![Some(ColorTargetKey::alpha_blended(
                wgpu::TextureFormat::Rgba8Unorm,
            ))];
            k.primitive.cull_mode = Some(wgpu::Face::Back);
            k.permutation_flags = 0x1;
            k
        });

        let bp_gain2 = bp_opaque.clone().map_key(|mut k| {
            if let Some(frag) = k.fragment.as_mut() {
                *frag = frag.clone().with_override("COLOR_GAIN", 2.0);
            }
            k.permutation_flags = 0x2;
            k
        });

        // 2. Compute pipeline blueprints with different WGSL override constants.
        let cs_scale2 = ComputePipelineBlueprint::new("cs_scale_x2", TEST_COMPUTE_WGSL, "cs_scale")
            .map_key(|mut k| {
                k.compute = k.compute.with_override("SCALE_FACTOR", 2.0);
                k
            });
        let cs_scale5 = ComputePipelineBlueprint::new("cs_scale_x5", TEST_COMPUTE_WGSL, "cs_scale")
            .map_key(|mut k| {
                k.compute = k.compute.with_override("SCALE_FACTOR", 5.0);
                k.permutation_flags = 5;
                k
            });

        // Enqueue asynchronous background pre-warm (including a duplicate that must coalesce).
        assert!(registry.enqueue_render_prewarm(bp_opaque.clone(), PrewarmPriority::Critical));
        assert!(!registry.enqueue_render_prewarm(bp_opaque_dup.clone(), PrewarmPriority::High));
        assert!(registry.enqueue_render_prewarm(bp_alpha.clone(), PrewarmPriority::High));
        assert!(registry.enqueue_render_prewarm(bp_gain2.clone(), PrewarmPriority::Normal));
        assert!(registry.enqueue_compute_prewarm(cs_scale2.clone(), PrewarmPriority::Critical));
        assert!(registry.enqueue_compute_prewarm(cs_scale5.clone(), PrewarmPriority::Low));

        registry.flush_prewarm();

        let progress = registry.prewarm_progress();
        assert!(progress.is_idle());
        assert_eq!(progress.completed, 5);
        assert_eq!(progress.failed, 0);

        // Non-blocking hitch-free hits must all resolve immediately without synchronous misses.
        let p_opaque_1 = registry
            .try_get_render(&bp_opaque.key)
            .expect("prewarmed opaque render pipeline must be immediately available");
        let p_opaque_2 = registry
            .get_or_compile_render(&bp_opaque_dup)
            .expect("duplicate lookup must deduplicate");
        assert!(Arc::ptr_eq(&p_opaque_1, &p_opaque_2));

        let p_alpha = registry
            .try_get_render(&bp_alpha.key)
            .expect("prewarmed alpha render pipeline must be ready");
        let p_gain2 = registry
            .try_get_render(&bp_gain2.key)
            .expect("prewarmed override render pipeline must be ready");
        assert!(!Arc::ptr_eq(&p_opaque_1, &p_alpha));
        assert!(!Arc::ptr_eq(&p_opaque_1, &p_gain2));

        let c_x2 = registry
            .try_get_compute(&cs_scale2.key)
            .expect("prewarmed compute x2 pipeline must be ready");
        let c_x5 = registry
            .try_get_compute(&cs_scale5.key)
            .expect("prewarmed compute x5 pipeline must be ready");
        assert!(!Arc::ptr_eq(&c_x2, &c_x5));

        let stats = registry.stats();
        assert_eq!(stats.render_pipeline_count, 3);
        assert_eq!(stats.compute_pipeline_count, 2);
        // Only 2 unique WGSL sources were compiled despite 5 pipelines!
        assert_eq!(stats.shader_module_count, 2);
        assert_eq!(stats.sync_misses, 0);
        assert!(stats.prewarmed_hits >= 6);

        // Execute the pre-warmed `SCALE_FACTOR = 5` compute pipeline on live GPU to verify correctness.
        let input_data: [u32; 4] = [1, 2, 3, 4];
        let storage_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("pso_test_storage"),
                contents: bytemuck::cast_slice(&input_data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pso_test_staging"),
            size: std::mem::size_of_val(&input_data) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pso_test_bg"),
            layout: &c_x5.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: storage_buf.as_entire_binding(),
            }],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pso_test_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pso_test_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&c_x5);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&storage_buf, 0, &staging_buf, 0, staging_buf.size());
        queue.submit(Some(enc.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll ok");
        rx.recv().expect("channel").expect("map ok");
        let mapped = slice.get_mapped_range().expect("mapped range");
        let out_vals: &[u32] = bytemuck::cast_slice(&mapped);
        assert_eq!(out_vals, &[6, 11, 16, 21]);
        drop(mapped);
        staging_buf.unmap();

        // 3. Atomic disk save & reload lifecycle on the same hardware device.
        let tmp_dir =
            std::env::temp_dir().join(format!("foreplay_pso_cache_test_{}", std::process::id()));
        let cache_path = registry.identity().cache_path(&tmp_dir);
        let written_bytes = registry
            .save_to_path(&cache_path)
            .expect("atomic cache save must succeed");
        assert!(written_bytes > PersistentPipelineCacheBlob::HEADER_LEN);

        let (reloaded, load_err) = PipelineCacheRegistry::open_or_create(
            device.clone(),
            &cache_path,
            PipelineCacheConfig::default(),
        );
        assert!(load_err.is_none());
        assert_eq!(reloaded.stats().restored_manifest_entries, 5);
        assert!(reloaded.was_in_restored_manifest(bp_opaque.key.deterministic_hash()));
        assert!(reloaded.was_in_restored_manifest(cs_scale5.key.deterministic_hash()));

        let _ = fs::remove_file(&cache_path);
        let _ = fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn live_wgpu_validation_error_is_isolated_without_panicking() {
        let hw = WgpuRenderDevice::new_or_fallback();
        let Some(device) = hw.device() else {
            return;
        };

        let registry = PipelineCacheRegistry::new(device.clone());
        let bad_bp = ComputePipelineBlueprint::new(
            "broken_wgsl",
            "@compute @workgroup_size(1) fn broken() { let x: u32 = not_defined; }",
            "broken",
        );

        let err = registry.get_or_compile_compute(&bad_bp);
        assert!(matches!(err, Err(PipelineCacheError::GpuValidation(_))));

        // Registry remains completely healthy for subsequent valid pipelines.
        let good_bp =
            ComputePipelineBlueprint::new("valid_after_err", TEST_COMPUTE_WGSL, "cs_scale");
        assert!(registry.get_or_compile_compute(&good_bp).is_ok());
    }

    #[test]
    fn inline_prewarm_priority_ordering_and_depth_vertex_layout_dedup() {
        let hw = WgpuRenderDevice::new_or_fallback();
        let Some(device) = hw.device() else {
            return;
        };

        let registry = PipelineCacheRegistry::with_initial_blob(
            device.clone(),
            PipelineCacheConfig {
                prewarm_worker_threads: 0,
                identity_override: None,
            },
            None,
        );

        let vbuf = OwnedVertexBufferLayout {
            array_stride: 24,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: vec![
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
            ],
        };

        let bp_depth = RenderPipelineBlueprint::single_wgsl(
            "depth_pass",
            TEST_RENDER_WGSL,
            "vs_main",
            Some("fs_main"),
            vec![Some(ColorTargetKey::opaque(
                wgpu::TextureFormat::Rgba8Unorm,
            ))],
        )
        .with_vertex_buffers(vec![Some(vbuf)])
        .map_key(|k| {
            k.with_depth_stencil(Some(DepthStencilKey::standard_depth(
                wgpu::TextureFormat::Depth32Float,
                true,
                wgpu::CompareFunction::LessEqual,
            )))
        });

        let bp_no_depth = RenderPipelineBlueprint::single_wgsl(
            "color_only",
            TEST_RENDER_WGSL,
            "vs_main",
            Some("fs_main"),
            vec![Some(ColorTargetKey::opaque(
                wgpu::TextureFormat::Rgba8Unorm,
            ))],
        );

        assert_ne!(
            bp_depth.key.deterministic_hash(),
            bp_no_depth.key.deterministic_hash()
        );
        assert!(registry.enqueue_render_prewarm(bp_no_depth.clone(), PrewarmPriority::Low));
        assert!(registry.enqueue_render_prewarm(bp_depth.clone(), PrewarmPriority::Critical));
        assert_eq!(registry.prewarm_progress().queued, 2);

        // Inline flush drains queued jobs deterministically when worker_threads == 0.
        registry.flush_prewarm();
        assert!(registry.prewarm_progress().is_idle());
        assert_eq!(registry.prewarm_progress().completed, 2);

        let p_depth = registry
            .try_get_render(&bp_depth.key)
            .expect("depth pipeline must be cached");
        let p_color = registry
            .try_get_render(&bp_no_depth.key)
            .expect("color-only pipeline must be cached");
        assert!(!Arc::ptr_eq(&p_depth, &p_color));
    }

    #[test]
    fn crc32_ieee_standard_vector_cross_os_strategies_and_invalidation_stats() {
        // 1. Standard IEEE 802.3 CRC-32 check vector ("123456789" -> 0xCBF43926).
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);

        // 2. Cross-OS backend strategy resolution (Metal / DX12 / Vulkan / WebGPU).
        assert_eq!(
            CacheBackendKind::Vulkan.default_strategy(true),
            BackendCacheStrategy::NativeDriverBinaryAndManifest
        );
        assert_eq!(
            CacheBackendKind::Vulkan.default_strategy(false),
            BackendCacheStrategy::ManifestOnlyFallback
        );
        for backend in [
            CacheBackendKind::Metal,
            CacheBackendKind::Dx12,
            CacheBackendKind::BrowserWebGpu,
            CacheBackendKind::Gl,
            CacheBackendKind::Noop,
        ] {
            assert_eq!(
                backend.default_strategy(true),
                BackendCacheStrategy::ManifestOnlyFallback
            );
        }

        // 3. v2 CRC-32 corruption detection (even if only CRC-32 trailer is flipped).
        let id = AdapterCacheIdentity::from_adapter_info(&sample_adapter_info(
            wgpu::Backend::Metal,
            0x106B,
            0x0001,
            "Apple Metal 3",
        ));
        let blob = PersistentPipelineCacheBlob::new(
            &id,
            Vec::new(),
            vec![PipelineCacheEntryRecord {
                kind: PipelineEntryKind::Compute,
                key_hash: 0xDEAD_BEEF_1234_5678,
                primary_shader_hash: 0x1111,
                secondary_shader_hash: 0,
                permutation_flags: 1,
                compile_time_us: 88,
                label: "metal_manifest_entry".into(),
            }],
        );
        let bytes = blob.to_bytes();
        let crc_offset = bytes.len() - PersistentPipelineCacheBlob::TRAILER_V2_LEN;
        let mut flipped_crc = bytes.clone();
        flipped_crc[crc_offset] ^= 0x80;
        assert!(matches!(
            PersistentPipelineCacheBlob::from_bytes(&flipped_crc, Some(&id)),
            Err(PipelineCacheError::ChecksumMismatch { .. })
        ));

        // 4. Live open_or_create invalidation stats on corrupt, truncated, bad-magic, and mismatched files.
        let hw = WgpuRenderDevice::new_or_fallback();
        let Some(device) = hw.device() else {
            return;
        };
        let tmp_dir = std::env::temp_dir().join(format!(
            "foreplay_pso_inv_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);

        // Corrupt checksum file
        let p_corrupt = tmp_dir.join("corrupt.fppc");
        fs::write(&p_corrupt, &flipped_crc).unwrap();
        let (reg_c, err_c) = PipelineCacheRegistry::open_or_create(
            device.clone(),
            &p_corrupt,
            PipelineCacheConfig {
                prewarm_worker_threads: 0,
                identity_override: Some(id.clone()),
            },
        );
        assert!(matches!(err_c, Some(PipelineCacheError::ChecksumMismatch { .. })));
        assert_eq!(reg_c.invalidation_stats().corrupt_checksum, 1);
        assert_eq!(reg_c.invalidation_stats().total(), 1);
        assert_eq!(
            reg_c.backend_strategy(),
            BackendCacheStrategy::ManifestOnlyFallback
        );

        // Truncated file
        let p_trunc = tmp_dir.join("trunc.fppc");
        fs::write(&p_trunc, &bytes[..10]).unwrap();
        let (reg_t, err_t) = PipelineCacheRegistry::open_or_create(
            device.clone(),
            &p_trunc,
            PipelineCacheConfig {
                prewarm_worker_threads: 0,
                identity_override: Some(id.clone()),
            },
        );
        assert!(matches!(err_t, Some(PipelineCacheError::TruncatedData { .. })));
        assert_eq!(reg_t.invalidation_stats().truncated_or_malformed, 1);

        // Bad magic file
        let p_magic = tmp_dir.join("bad_magic.fppc");
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'Z';
        fs::write(&p_magic, &bad_magic).unwrap();
        let (reg_m, err_m) = PipelineCacheRegistry::open_or_create(
            device.clone(),
            &p_magic,
            PipelineCacheConfig {
                prewarm_worker_threads: 0,
                identity_override: Some(id.clone()),
            },
        );
        assert!(matches!(err_m, Some(PipelineCacheError::InvalidMagic)));
        assert_eq!(reg_m.invalidation_stats().invalid_magic_or_version, 1);

        // Adapter mismatch file
        let other_id = AdapterCacheIdentity::from_adapter_info(&sample_adapter_info(
            wgpu::Backend::Dx12,
            0x10DE,
            0x2684,
            "DX12 560.0",
        ));
        let p_mis = tmp_dir.join("mismatch.fppc");
        fs::write(&p_mis, &bytes).unwrap();
        let (reg_a, err_a) = PipelineCacheRegistry::open_or_create(
            device.clone(),
            &p_mis,
            PipelineCacheConfig {
                prewarm_worker_threads: 0,
                identity_override: Some(other_id),
            },
        );
        assert!(matches!(err_a, Some(PipelineCacheError::AdapterMismatch { .. })));
        assert_eq!(reg_a.invalidation_stats().adapter_or_driver_mismatch, 1);

        let _ = fs::remove_file(&p_corrupt);
        let _ = fs::remove_file(&p_trunc);
        let _ = fs::remove_file(&p_magic);
        let _ = fs::remove_file(&p_mis);
        let _ = fs::remove_dir(&tmp_dir);
    }
}
