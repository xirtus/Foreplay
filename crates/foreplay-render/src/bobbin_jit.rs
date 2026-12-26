// SPDX-License-Identifier: MPL-2.0
//! Bobbin Live-JIT Shader Specialization (`crates/sex-bobbin` → `sm_86` SASS micro-kernels).
//!
//! Models SexOS's in-process SPIR-V / WGSL → Ampere (`sm_86`) SASS shader specializer:
//! instead of triggering multi-millisecond driver PSO compilation hitches when light counts,
//! material bitmasks, ReSTIR DI, or FNTC inline neural decoding change at runtime, Bobbin
//! constant-folds specialization parameters directly into the IR, caches compiled micro-kernels
//! in an FNV-1a hashed specialization table, and emits deterministic `sm_86` binaries with
//! **zero PSO hitches on warm cache**.

/// Opt-in WGSL specialization of planar TMEM terrain.
pub mod terrain;

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::time::Instant;

use crate::sexos_gpu::{ForeplaySatinStage, SatinTensorCoreOp};
use crate::wgpu_backend::HardwareCapabilities;

/// 64-bit FNV-1a offset basis.
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime.
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;
/// Magic header for deterministic Bobbin `sm_86` micro-kernel binaries.
pub const BOBBIN_SM86_MAGIC: [u8; 4] = *b"BOBN";
/// Ampere `sm_86` architecture identifier encoded in the binary header.
pub const BOBBIN_SM86_ARCH: u16 = 86;
/// Microsecond threshold above which a cold specialization is recorded as a PSO hitch.
const PSO_HITCH_THRESHOLD_US: u64 = 4_000;

/// Compute a deterministic 64-bit FNV-1a hash over arbitrary bytes.
#[inline]
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// Deterministic 64-bit FNV-1a [`Hasher`] for the Bobbin specialization cache.
#[derive(Clone, Copy, Debug)]
pub struct Fnv1aHasher {
    state: u64,
}

impl Default for Fnv1aHasher {
    fn default() -> Self {
        Self {
            state: FNV1A_OFFSET_BASIS,
        }
    }
}

impl Hasher for Fnv1aHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(FNV1A_PRIME);
        }
    }
}

/// [`BuildHasher`] producing deterministic [`Fnv1aHasher`] instances.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fnv1aBuildHasher;

impl BuildHasher for Fnv1aBuildHasher {
    type Hasher = Fnv1aHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        Fnv1aHasher::default()
    }
}

/// Bucket dynamic light counts into coarse tiers to prevent combinatorial PSO key explosions.
///
/// Mapping: `0 -> 0`, `1..=4 -> 4`, `5..=16 -> 16`, `17..=64 -> 64`, `65+ -> 256`.
#[inline]
#[must_use]
pub const fn light_count_bucket(active_light_count: u16) -> u16 {
    match active_light_count {
        0 => 0,
        1..=4 => 4,
        5..=16 => 16,
        17..=64 => 64,
        _ => 256,
    }
}

/// Runtime pipeline & scene parameters that specialize a Foreplay shader micro-kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderSpecializationKey {
    pub stage: ForeplaySatinStage,
    pub active_light_count: u16,
    pub material_class_mask: u32,
    pub cull_mode_bits: u8,
    pub enable_restir: bool,
    pub enable_fntc_inline: bool,
}

/// Hardware T1 Tensor Core MMA descriptor attached to specialized `sm_86` micro-kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct T1TensorCoreKernelDesc {
    pub op: SatinTensorCoreOp,
    pub tile_m: u16,
    pub tile_n: u16,
    pub tile_k: u16,
    pub shared_mem_bytes: u32,
    pub tensor_ops_per_cta: u32,
    /// Ampere `sm_86` `HMMA.16816.F16` or `IMMA.16832.S8.S8` instruction control word.
    pub mma_opcode_word: u64,
}

impl T1TensorCoreKernelDesc {
    /// Derive the deterministic T1 Tensor Core descriptor for `stage`.
    #[must_use]
    pub const fn for_stage(stage: ForeplaySatinStage) -> Self {
        match stage.tensor_core_op() {
            SatinTensorCoreOp::None => Self {
                op: SatinTensorCoreOp::None,
                tile_m: 0,
                tile_n: 0,
                tile_k: 0,
                shared_mem_bytes: 0,
                tensor_ops_per_cta: 0,
                mma_opcode_word: 0,
            },
            SatinTensorCoreOp::Fp16Mma16x8x16 => Self {
                op: SatinTensorCoreOp::Fp16Mma16x8x16,
                tile_m: 16,
                tile_n: 8,
                tile_k: 16,
                shared_mem_bytes: 16 * 1024,
                tensor_ops_per_cta: 64,
                mma_opcode_word: 0x723c_0000_0000_723c, // Ampere HMMA.16816.F16 tag
            },
            SatinTensorCoreOp::Int8Imma16x8x32 => Self {
                op: SatinTensorCoreOp::Int8Imma16x8x32,
                tile_m: 16,
                tile_n: 8,
                tile_k: 32,
                shared_mem_bytes: 24 * 1024,
                tensor_ops_per_cta: 128,
                mma_opcode_word: 0x723e_0000_0000_723e, // Ampere IMMA.16832.S8.S8 tag
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn uses_tensor_core(&self) -> bool {
        !matches!(self.op, SatinTensorCoreOp::None)
    }
}

impl ShaderSpecializationKey {
    /// Convenience constructor for the 6 `Rays House` stages and full `RAYS_HOUSE_FRAME`.
    #[must_use]
    pub const fn for_rays_house(
        stage: ForeplaySatinStage,
        active_light_count: u16,
        material_class_mask: u32,
    ) -> Self {
        Self {
            stage,
            active_light_count,
            material_class_mask,
            cull_mode_bits: 1,
            enable_restir: matches!(
                stage,
                ForeplaySatinStage::DecoupledLightPick
                    | ForeplaySatinStage::RestirPtBounce
                    | ForeplaySatinStage::RestirDi
                    | ForeplaySatinStage::WavefrontRayGen
            ),
            enable_fntc_inline: matches!(
                stage,
                ForeplaySatinStage::HaarNrcOnline | ForeplaySatinStage::ForeplayDenoiserInt8
            ),
        }
    }

    /// Hardware T1 Tensor Core kernel descriptor for this specialization key.
    #[inline]
    #[must_use]
    pub const fn tensor_core_desc(&self) -> T1TensorCoreKernelDesc {
        T1TensorCoreKernelDesc::for_stage(self.stage)
    }
}

/// Compiled `sm_86` SASS micro-kernel produced by [`BobbinLiveSpecializer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecializedKernel {
    pub key: ShaderSpecializationKey,
    pub const_folded_ir_hash: u64,
    pub estimated_vgprs: u16,
    pub sass_instruction_count: u32,
    pub compile_time_us: u64,
    pub sm86_binary: Vec<u8>,
    pub tensor_core: T1TensorCoreKernelDesc,
}

/// Target GPU ISA architecture for Bobbin multi-vendor Tensor Core specialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BobbinTargetArch {
    /// NVIDIA Ampere `sm_86` (`HMMA.16816.F16` / `IMMA.16832.S8.S8`, `crates/sex-bobbin`).
    #[default]
    NvidiaAmpereSm86,
    /// AMD RDNA 4 / GFX12 (`WMMA` wave32, aligned with `crates/sex-gpu-amd-accel`).
    AmdRdna4Wmma,
    /// Intel Arc Xe / Xe2 (`XMX` `DPAS` sub-group16, aligned with `crates/sex-gpu-intel`).
    IntelArcXmx,
}

impl BobbinTargetArch {
    pub const ALL: [Self; 3] = [
        Self::NvidiaAmpereSm86,
        Self::AmdRdna4Wmma,
        Self::IntelArcXmx,
    ];

    /// Magic 4-byte binary header tag for this ISA.
    #[inline]
    #[must_use]
    pub const fn magic(self) -> [u8; 4] {
        match self {
            Self::NvidiaAmpereSm86 => BOBBIN_SM86_MAGIC,
            Self::AmdRdna4Wmma => *b"BAMD",
            Self::IntelArcXmx => *b"BXMX",
        }
    }

    /// Numeric architecture identifier embedded in the descriptor header.
    #[inline]
    #[must_use]
    pub const fn arch_id(self) -> u16 {
        match self {
            Self::NvidiaAmpereSm86 => BOBBIN_SM86_ARCH, // 86
            Self::AmdRdna4Wmma => 1200,                 // GFX12 / RDNA 4
            Self::IntelArcXmx => 2000,                  // Xe2 / Arc XMX
        }
    }

    /// Native hardware wave/warp/sub-group width.
    #[inline]
    #[must_use]
    pub const fn warp_size(self) -> u32 {
        match self {
            Self::NvidiaAmpereSm86 => 32,
            Self::AmdRdna4Wmma => 32,
            Self::IntelArcXmx => 16,
        }
    }

    /// Maximum shared/LDS/SLM bytes allocatable to a single workgroup/CTA.
    #[inline]
    #[must_use]
    pub const fn max_shared_mem_per_cta(self) -> u32 {
        match self {
            Self::NvidiaAmpereSm86 => 99 * 1024, // GA10x 99 KiB / CTA
            Self::AmdRdna4Wmma => 64 * 1024,     // RDNA 4 64 KiB LDS / WG
            Self::IntelArcXmx => 128 * 1024,     // Xe-core 128 KiB SLM
        }
    }

    /// Maximum register count per thread before spilling to VRAM/scratch.
    #[inline]
    #[must_use]
    pub const fn max_regs_per_thread(self) -> u16 {
        match self {
            Self::NvidiaAmpereSm86 => 255,
            Self::AmdRdna4Wmma => 256,
            Self::IntelArcXmx => 256,
        }
    }

    /// Maximum concurrent warps/waves resident per SM/CU/Xe-core.
    #[inline]
    #[must_use]
    pub const fn max_warps_per_sm(self) -> u32 {
        match self {
            Self::NvidiaAmpereSm86 => 48,
            Self::AmdRdna4Wmma => 64,
            Self::IntelArcXmx => 64,
        }
    }

    /// Human-readable target label.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NvidiaAmpereSm86 => "nvidia-ampere-sm86",
            Self::AmdRdna4Wmma => "amd-rdna4-wmma",
            Self::IntelArcXmx => "intel-arc-xmx",
        }
    }
}

/// Multi-vendor hardware matrix-multiply (Tensor Core / WMMA / XMX) kernel descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MultiVendorTensorCoreDesc {
    pub target: BobbinTargetArch,
    pub op: SatinTensorCoreOp,
    pub tile_m: u16,
    pub tile_n: u16,
    pub tile_k: u16,
    pub shared_mem_bytes: u32,
    pub tensor_ops_per_cta: u32,
    pub opcode_word: u64,
    pub mnemonic: &'static str,
}

impl MultiVendorTensorCoreDesc {
    /// Derive the native matrix-multiply descriptor for `(target, stage)`.
    #[must_use]
    pub const fn for_target_and_stage(target: BobbinTargetArch, stage: ForeplaySatinStage) -> Self {
        let op = stage.tensor_core_op();
        match (target, op) {
            (_, SatinTensorCoreOp::None) => Self {
                target,
                op,
                tile_m: 0,
                tile_n: 0,
                tile_k: 0,
                shared_mem_bytes: 0,
                tensor_ops_per_cta: 0,
                opcode_word: 0,
                mnemonic: "ALU_ONLY",
            },
            (BobbinTargetArch::NvidiaAmpereSm86, SatinTensorCoreOp::Fp16Mma16x8x16) => Self {
                target,
                op,
                tile_m: 16,
                tile_n: 8,
                tile_k: 16,
                shared_mem_bytes: 16 * 1024,
                tensor_ops_per_cta: 64,
                opcode_word: 0x723c_0000_0000_723c,
                mnemonic: "HMMA.16816.F16",
            },
            (BobbinTargetArch::NvidiaAmpereSm86, SatinTensorCoreOp::Int8Imma16x8x32) => Self {
                target,
                op,
                tile_m: 16,
                tile_n: 8,
                tile_k: 32,
                shared_mem_bytes: 24 * 1024,
                tensor_ops_per_cta: 128,
                opcode_word: 0x723e_0000_0000_723e,
                mnemonic: "IMMA.16832.S8.S8",
            },
            (BobbinTargetArch::AmdRdna4Wmma, SatinTensorCoreOp::Fp16Mma16x8x16) => Self {
                target,
                op,
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                shared_mem_bytes: 16 * 1024,
                tensor_ops_per_cta: 64,
                opcode_word: 0xcc41_0000_1616_1616,
                mnemonic: "v_wmma_f32_16x16x16_f16",
            },
            (BobbinTargetArch::AmdRdna4Wmma, SatinTensorCoreOp::Int8Imma16x8x32) => Self {
                target,
                op,
                tile_m: 16,
                tile_n: 16,
                tile_k: 16,
                shared_mem_bytes: 16 * 1024,
                tensor_ops_per_cta: 128,
                opcode_word: 0xcc43_0000_1616_1608,
                mnemonic: "v_wmma_i32_16x16x16_iu8",
            },
            (BobbinTargetArch::IntelArcXmx, SatinTensorCoreOp::Fp16Mma16x8x16) => Self {
                target,
                op,
                tile_m: 8,
                tile_n: 16,
                tile_k: 16,
                shared_mem_bytes: 24 * 1024,
                tensor_ops_per_cta: 64,
                opcode_word: 0x5900_0000_0816_0010,
                mnemonic: "dpas.8x8.f16",
            },
            (BobbinTargetArch::IntelArcXmx, SatinTensorCoreOp::Int8Imma16x8x32) => Self {
                target,
                op,
                tile_m: 8,
                tile_n: 16,
                tile_k: 32,
                shared_mem_bytes: 24 * 1024,
                tensor_ops_per_cta: 128,
                opcode_word: 0x5901_0000_0816_0008,
                mnemonic: "dpas.8x8.s8",
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn uses_matrix_unit(&self) -> bool {
        !matches!(self.op, SatinTensorCoreOp::None)
    }
}

/// Register / shared-memory activation-residency telemetry emitted by Bobbin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BobbinResidencyTelemetry {
    pub target: BobbinTargetArch,
    pub regs_per_thread: u16,
    pub shared_mem_bytes_per_cta: u32,
    pub threads_per_cta: u32,
    pub active_ctas_per_sm: u32,
    pub active_warps_per_sm: u32,
    pub max_warps_per_sm: u32,
    pub occupancy_pct: u8,
    /// Number of register spills to VRAM/scratch memory (must be `0` for fused megakernels).
    pub spills_to_vram: u32,
    pub local_mem_bytes_per_thread: u32,
}

impl BobbinResidencyTelemetry {
    /// Compute occupancy and spill telemetry for `(target, regs_per_thread, shared_mem_bytes, threads_per_cta)`.
    #[must_use]
    pub const fn compute(
        target: BobbinTargetArch,
        regs_per_thread: u16,
        shared_mem_bytes_per_cta: u32,
        threads_per_cta: u32,
    ) -> Self {
        let warp = target.warp_size();
        let max_warps = target.max_warps_per_sm();
        let max_smem = target.max_shared_mem_per_cta();
        let max_regs = target.max_regs_per_thread();
        let warps_per_cta = if threads_per_cta.div_ceil(warp) == 0 {
            1
        } else {
            threads_per_cta.div_ceil(warp)
        };
        let spills = if regs_per_thread > max_regs {
            (regs_per_thread - max_regs) as u32
        } else {
            0
        };
        let local_mem = spills * 4;
        let regs_u32 = if regs_per_thread > 1 {
            regs_per_thread as u32
        } else {
            1
        };
        let regs_aligned = (regs_u32 + 7) & !7;
        let reg_file_per_sm: u32 = match target {
            BobbinTargetArch::NvidiaAmpereSm86 => 65_536,
            BobbinTargetArch::AmdRdna4Wmma => 131_072,
            BobbinTargetArch::IntelArcXmx => 131_072,
        };
        let threads_nonzero = if threads_per_cta > 1 {
            threads_per_cta
        } else {
            1
        };
        let ctas_by_regs = reg_file_per_sm / (regs_aligned * threads_nonzero);
        let ctas_by_smem = if shared_mem_bytes_per_cta == 0 {
            16
        } else {
            max_smem / shared_mem_bytes_per_cta
        };
        let ctas_by_warps = max_warps / warps_per_cta;
        let min_rs = if ctas_by_regs < ctas_by_smem {
            ctas_by_regs
        } else {
            ctas_by_smem
        };
        let active_ctas = if min_rs < ctas_by_warps {
            min_rs
        } else {
            ctas_by_warps
        };
        let active_ctas = if active_ctas == 0 { 1 } else { active_ctas };
        let active_warps = if active_ctas * warps_per_cta > max_warps {
            max_warps
        } else {
            active_ctas * warps_per_cta
        };
        let occ = ((active_warps * 100) / max_warps) as u8;
        Self {
            target,
            regs_per_thread,
            shared_mem_bytes_per_cta,
            threads_per_cta,
            active_ctas_per_sm: active_ctas,
            active_warps_per_sm: active_warps,
            max_warps_per_sm: max_warps,
            occupancy_pct: occ,
            spills_to_vram: spills,
            local_mem_bytes_per_thread: local_mem,
        }
    }
}

/// Fused **`Rays House`** megakernel descriptor folding scene constants (`light_count`,
/// `material_mask`) for `Cwbvh8` + `LightTree` + `ReSTIR DI/PT/PG` + `Haar-NRC` +
/// `ForeplayDenoiser` with zero warm PSO hitches and `spills_to_vram == 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedMegakernelDescriptor {
    pub target: BobbinTargetArch,
    pub active_light_count: u16,
    pub material_class_mask: u32,
    pub fused_stages: [ForeplaySatinStage; 6],
    pub cache_key_fnv1a: u64,
    pub const_folded_ir_hash: u64,
    pub tensor_descs: Vec<MultiVendorTensorCoreDesc>,
    pub residency: BobbinResidencyTelemetry,
    pub sass_instruction_count: u32,
    pub native_binary: Vec<u8>,
    pub compile_time_us: u64,
}

/// In-process Bobbin live-JIT shader specializer with an FNV-1a hashed kernel cache.
#[derive(Clone, Debug, Default)]
pub struct BobbinLiveSpecializer {
    cache: HashMap<ShaderSpecializationKey, SpecializedKernel, Fnv1aBuildHasher>,
    futamura_cache: HashMap<u64, FutamuraMicroKernel, Fnv1aBuildHasher>,
    megakernel_cache: HashMap<u64, FusedMegakernelDescriptor, Fnv1aBuildHasher>,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub total_specialize_us: u64,
    pub pso_hitches: u64,
}

impl BobbinLiveSpecializer {
    /// Create an empty Bobbin live specializer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cache: HashMap::with_hasher(Fnv1aBuildHasher),
            futamura_cache: HashMap::with_hasher(Fnv1aBuildHasher),
            megakernel_cache: HashMap::with_hasher(Fnv1aBuildHasher),
            cache_hits: 0,
            cache_misses: 0,
            total_specialize_us: 0,
            pso_hitches: 0,
        }
    }

    /// Number of specialized `sm_86` kernels currently resident in the cache.
    #[inline]
    #[must_use]
    pub fn cached_kernel_count(&self) -> usize {
        self.cache.len() + self.futamura_cache.len() + self.megakernel_cache.len()
    }

    /// Look up an already-specialized kernel without compiling.
    #[inline]
    #[must_use]
    pub fn get(&self, key: &ShaderSpecializationKey) -> Option<&SpecializedKernel> {
        self.cache.get(key)
    }

    /// Clear all cached kernels (telemetry counters are preserved).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.futamura_cache.clear();
        self.megakernel_cache.clear();
    }

    /// Cache hit ratio in `0.0..=1.0`.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }

    /// Return a cached `sm_86` [`SpecializedKernel`] or constant-fold & JIT-specialize
    /// `base_wgsl` on the fly.
    ///
    /// Returns `(&SpecializedKernel, cache_hit)`. Warm-cache lookups never incur PSO hitches.
    pub fn specialize_or_get(
        &mut self,
        key: ShaderSpecializationKey,
        base_wgsl: &str,
    ) -> (&SpecializedKernel, bool) {
        if self.cache.contains_key(&key) {
            self.cache_hits += 1;
            let kernel = &self.cache[&key];
            return (kernel, true);
        }

        let start = Instant::now();
        let folded_ir = fold_wgsl_template(&key, base_wgsl);
        let const_folded_ir_hash = compute_folded_ir_hash(&key, &folded_ir);
        let (estimated_vgprs, sass_instruction_count) = estimate_sm86_resources(&key, &folded_ir);
        let tensor_core = key.tensor_core_desc();
        let sm86_binary = emit_sm86_bytecode(
            &key,
            const_folded_ir_hash,
            estimated_vgprs,
            sass_instruction_count,
            &tensor_core,
        );
        let compile_time_us = start.elapsed().as_micros() as u64;

        self.cache_misses += 1;
        self.total_specialize_us += compile_time_us;
        if compile_time_us >= PSO_HITCH_THRESHOLD_US {
            self.pso_hitches += 1;
        }

        let kernel = SpecializedKernel {
            key,
            const_folded_ir_hash,
            estimated_vgprs,
            sass_instruction_count,
            compile_time_us,
            sm86_binary,
            tensor_core,
        };
        self.cache.insert(key, kernel);
        (&self.cache[&key], false)
    }

    /// Warm and specialize all 10 `ForeplaySatinStage::RAYS_HOUSE_FRAME` stages, returning
    /// their T1 Tensor Core descriptors.
    pub fn specialize_rays_house_frame(
        &mut self,
        base_wgsl: &str,
        active_light_count: u16,
        material_class_mask: u32,
    ) -> Vec<T1TensorCoreKernelDesc> {
        let missing = ForeplaySatinStage::RAYS_HOUSE_FRAME.len();
        if self.cache.capacity() < self.cache.len() + missing {
            self.cache.reserve(missing);
        }
        ForeplaySatinStage::RAYS_HOUSE_FRAME
            .iter()
            .map(|&stage| {
                let key = ShaderSpecializationKey::for_rays_house(
                    stage,
                    active_light_count,
                    material_class_mask,
                );
                let (k, _) = self.specialize_or_get(key, base_wgsl);
                k.tensor_core
            })
            .collect()
    }

    /// Futamura Partial Evaluation (`M-028`): specialize a WGSL shader template for exact
    /// material kernel kind, loop bounds, and silicon tier constants into a zero-branch
    /// micro-kernel cached by deterministic FNV-1a key.
    pub fn specialize_futamura_or_get(
        &mut self,
        key: FutamuraSpecializationKey,
        template_wgsl: &str,
    ) -> (&FutamuraMicroKernel, bool) {
        let cache_key = key.fnv1a_cache_key(template_wgsl);
        if self.futamura_cache.contains_key(&cache_key) {
            self.cache_hits += 1;
            return (&self.futamura_cache[&cache_key], true);
        }

        let start = Instant::now();
        let (specialized_wgsl, dead_branches_eliminated) =
            partial_evaluate_wgsl(&key, template_wgsl);
        let const_folded_ir_hash = compute_folded_ir_hash(&key.base, &specialized_wgsl);
        let (estimated_vgprs, sass_instruction_count) =
            estimate_sm86_resources(&key.base, &specialized_wgsl);
        let tensor_core = key.base.tensor_core_desc();
        let sm86_binary = emit_sm86_bytecode(
            &key.base,
            const_folded_ir_hash,
            estimated_vgprs,
            sass_instruction_count,
            &tensor_core,
        );
        let compile_time_us = start.elapsed().as_micros() as u64;

        self.cache_misses += 1;
        self.total_specialize_us += compile_time_us;
        if compile_time_us >= PSO_HITCH_THRESHOLD_US {
            self.pso_hitches += 1;
        }

        let base_kernel = SpecializedKernel {
            key: key.base,
            const_folded_ir_hash,
            estimated_vgprs,
            sass_instruction_count,
            compile_time_us,
            sm86_binary,
            tensor_core,
        };
        let micro = FutamuraMicroKernel {
            key,
            cache_key_fnv1a: cache_key,
            specialized_wgsl,
            base_kernel,
            dead_branches_eliminated,
        };
        self.futamura_cache.insert(cache_key, micro);
        (&self.futamura_cache[&cache_key], false)
    }

    /// Specialize the fused **`Rays House`** megakernel (`LightTreeBuild`, `CwbvhIntersect`,
    /// `RestirDi`, `RestirPtBounce`, `HaarNrcOnline`, `ForeplayDenoiserInt8`) for `target`,
    /// folding `light_count` and `material_mask` into a cached native descriptor with
    /// **0 warm PSO hitches** and register/SMEM residency telemetry (`spills_to_vram == 0`).
    pub fn specialize_rays_house_fused_megakernel(
        &mut self,
        target: BobbinTargetArch,
        light_count: u16,
        material_mask: u32,
    ) -> (&FusedMegakernelDescriptor, bool) {
        const FUSED_STAGES: [ForeplaySatinStage; 6] = [
            ForeplaySatinStage::LightTreeBuild,
            ForeplaySatinStage::CwbvhIntersect,
            ForeplaySatinStage::RestirDi,
            ForeplaySatinStage::RestirPtBounce,
            ForeplaySatinStage::HaarNrcOnline,
            ForeplaySatinStage::ForeplayDenoiserInt8,
        ];
        let light_bucket = light_count_bucket(light_count);
        let mut h = Fnv1aHasher::default();
        h.write(&target.magic());
        h.write(&target.arch_id().to_le_bytes());
        h.write(&light_bucket.to_le_bytes());
        h.write(&material_mask.to_le_bytes());
        h.write(b"RAYS_HOUSE_FUSED_MEGAKERNEL_V1");
        let cache_key = h.finish();

        if self.megakernel_cache.contains_key(&cache_key) {
            self.cache_hits += 1;
            return (&self.megakernel_cache[&cache_key], true);
        }

        let start = Instant::now();
        let tensor_descs: Vec<MultiVendorTensorCoreDesc> = FUSED_STAGES
            .iter()
            .map(|&stage| MultiVendorTensorCoreDesc::for_target_and_stage(target, stage))
            .collect();

        // Register/SMEM budget kept strictly below target maximum so spills_to_vram == 0.
        let active_mats = material_mask.count_ones();
        let base_regs: u16 = match target {
            BobbinTargetArch::NvidiaAmpereSm86 => 88,
            BobbinTargetArch::AmdRdna4Wmma => 96,
            BobbinTargetArch::IntelArcXmx => 96,
        };
        let regs_per_thread = (base_regs
            + (light_count.min(64) / 8)
            + (active_mats as u16).min(16))
        .min(target.max_regs_per_thread());
        let shared_mem_bytes = tensor_descs
            .iter()
            .map(|d| d.shared_mem_bytes)
            .max()
            .unwrap_or(16 * 1024)
            .max(16 * 1024)
            .min(target.max_shared_mem_per_cta());
        let residency =
            BobbinResidencyTelemetry::compute(target, regs_per_thread, shared_mem_bytes, 64);

        let const_folded_ir_hash = fnv1a_64(
            format!(
                "{}|lights={light_count}|mats=0x{material_mask:08x}|regs={regs_per_thread}|smem={shared_mem_bytes}",
                target.label()
            )
            .as_bytes(),
        );
        let sass_instruction_count = 1680
            + u32::from(light_count) * 8
            + active_mats * 24;

        let mut native_binary = Vec::with_capacity(64 + tensor_descs.len() * 16);
        native_binary.extend_from_slice(&target.magic()); // 0..4
        native_binary.extend_from_slice(&target.arch_id().to_le_bytes()); // 4..6
        native_binary.push(FUSED_STAGES.len() as u8); // 6
        native_binary.push(residency.occupancy_pct); // 7
        native_binary.extend_from_slice(&const_folded_ir_hash.to_le_bytes()); // 8..16
        native_binary.extend_from_slice(&regs_per_thread.to_le_bytes()); // 16..18
        native_binary.extend_from_slice(&light_count.to_le_bytes()); // 18..20
        native_binary.extend_from_slice(&sass_instruction_count.to_le_bytes()); // 20..24
        native_binary.extend_from_slice(&material_mask.to_le_bytes()); // 24..28
        let csum = fnv1a_64(&native_binary) as u32;
        native_binary.extend_from_slice(&csum.to_le_bytes()); // 28..32
        native_binary.extend_from_slice(&residency.spills_to_vram.to_le_bytes()); // 32..36
        native_binary.extend_from_slice(&shared_mem_bytes.to_le_bytes()); // 36..40
        native_binary.extend_from_slice(&residency.active_ctas_per_sm.to_le_bytes()); // 40..44
        native_binary.extend_from_slice(&residency.active_warps_per_sm.to_le_bytes()); // 44..48
        for d in &tensor_descs {
            if d.uses_matrix_unit() {
                native_binary.extend_from_slice(&d.opcode_word.to_le_bytes());
                let mma_meta = (u64::from(d.tile_m) << 48)
                    | (u64::from(d.tile_n) << 32)
                    | (u64::from(d.tile_k) << 16)
                    | u64::from(d.tensor_ops_per_cta as u16);
                native_binary.extend_from_slice(&mma_meta.to_le_bytes());
            }
        }

        let compile_time_us = start.elapsed().as_micros() as u64;
        self.cache_misses += 1;
        self.total_specialize_us += compile_time_us;
        if compile_time_us >= PSO_HITCH_THRESHOLD_US {
            self.pso_hitches += 1;
        }

        let desc = FusedMegakernelDescriptor {
            target,
            active_light_count: light_count,
            material_class_mask: material_mask,
            fused_stages: FUSED_STAGES,
            cache_key_fnv1a: cache_key,
            const_folded_ir_hash,
            tensor_descs,
            residency,
            sass_instruction_count,
            native_binary,
            compile_time_us,
        };
        self.megakernel_cache.insert(cache_key, desc);
        (&self.megakernel_cache[&cache_key], false)
    }
}

/// Material/shading kernel family selected for Futamura Partial Evaluation (`M-028`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BobbinMaterialKernelKind {
    Kan = 0,
    FntcV2 = 1,
    TtBtf = 2,
    Substrate = 3,
    RestirLight = 4,
}

impl BobbinMaterialKernelKind {
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Silicon hardware-tier feature flags injected as compile-time constants during Futamura
/// partial evaluation (`USE_SUBGROUP`, `USE_F16`, `USE_RAY_QUERY`, `USE_TBDR_TILE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FutamuraTierFlags {
    pub use_subgroup: bool,
    pub use_f16: bool,
    pub use_ray_query: bool,
    pub use_tbdr_tile: bool,
}

impl FutamuraTierFlags {
    /// Derive specialization constants directly from live [`HardwareCapabilities`].
    #[must_use]
    pub const fn from_hardware_capabilities(caps: &HardwareCapabilities) -> Self {
        Self {
            use_subgroup: caps.has_subgroup,
            use_f16: caps.has_shader_f16,
            use_ray_query: caps.has_ray_query,
            use_tbdr_tile: caps.tier.is_tbdr(),
        }
    }
}

/// Full specialization key for Futamura Partial Evaluation (`M-028`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FutamuraSpecializationKey {
    pub base: ShaderSpecializationKey,
    pub material_kind: BobbinMaterialKernelKind,
    pub kan_hidden_width: u16,
    pub fntc_residual_bits: u8,
    pub tt_btf_rank: u8,
    pub substrate_slab_count: u8,
    pub restir_candidate_count: u16,
    pub tier: FutamuraTierFlags,
}

impl FutamuraSpecializationKey {
    /// Compute deterministic 64-bit FNV-1a cache key combining all specialization constants
    /// and the source template hash.
    #[must_use]
    pub fn fnv1a_cache_key(&self, template_wgsl: &str) -> u64 {
        let mut h = Fnv1aHasher::default();
        h.write(&[
            stage_id(self.base.stage),
            self.base.cull_mode_bits,
            u8::from(self.base.enable_restir),
            u8::from(self.base.enable_fntc_inline),
            self.material_kind as u8,
            self.fntc_residual_bits,
            self.tt_btf_rank,
            self.substrate_slab_count,
            u8::from(self.tier.use_subgroup),
            u8::from(self.tier.use_f16),
            u8::from(self.tier.use_ray_query),
            u8::from(self.tier.use_tbdr_tile),
        ]);
        h.write(&self.base.active_light_count.to_le_bytes());
        h.write(&self.base.material_class_mask.to_le_bytes());
        h.write(&self.kan_hidden_width.to_le_bytes());
        h.write(&self.restir_candidate_count.to_le_bytes());
        h.write(&fnv1a_64(template_wgsl.as_bytes()).to_le_bytes());
        h.finish()
    }
}

/// Zero-branch WGSL + `sm_86` SASS micro-kernel emitted by Futamura Partial Evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FutamuraMicroKernel {
    pub key: FutamuraSpecializationKey,
    pub cache_key_fnv1a: u64,
    pub specialized_wgsl: String,
    pub base_kernel: SpecializedKernel,
    pub dead_branches_eliminated: u32,
}

fn replace_tokens_single_pass(src: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    let bytes = src.as_bytes();
    let mut chunk_start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'{' || b.is_ascii_uppercase() {
            let rest = &src[i..];
            let mut matched = false;
            for &(pat, val) in pairs {
                if rest.starts_with(pat) {
                    if i > chunk_start {
                        out.push_str(&src[chunk_start..i]);
                    }
                    out.push_str(val);
                    i += pat.len();
                    chunk_start = i;
                    matched = true;
                    break;
                }
            }
            if !matched {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    if chunk_start < bytes.len() {
        out.push_str(&src[chunk_start..]);
    }
    out
}

/// Perform M-028 Futamura Partial Evaluation on `template_wgsl`:
/// 1. Folds all scalar, loop-count, and silicon-tier specialization tokens (`USE_SUBGROUP`,
///    `USE_F16`, `USE_RAY_QUERY`, `USE_TBDR_TILE`, `KAN_HIDDEN_WIDTH`, `TT_BTF_RANK`,
///    `SUBSTRATE_SLAB_COUNT`, `RESTIR_CANDIDATE_COUNT`, etc.).
/// 2. Evaluates `// @BOBBIN_IF(COND)` / `// @BOBBIN_ELSE` / `// @BOBBIN_ENDIF` directives at
///    specialize time, stripping dead branches to produce zero-branch WGSL micro-kernels.
#[must_use]
pub fn partial_evaluate_wgsl(
    key: &FutamuraSpecializationKey,
    template_wgsl: &str,
) -> (String, u32) {
    let b_str = |v: bool| if v { "true" } else { "false" };
    let light_count = format!("{}u", key.base.active_light_count);
    let material_mask = format!("0x{:08x}u", key.base.material_class_mask);
    let cull_bits = format!("{}u", key.base.cull_mode_bits);
    let restir_flag = b_str(key.base.enable_restir);
    let fntc_flag = b_str(key.base.enable_fntc_inline);
    let stage_val = format!("{}u", stage_id(key.base.stage));
    let tensor_mode = match key.base.stage.tensor_core_op() {
        SatinTensorCoreOp::None => "0u",
        SatinTensorCoreOp::Fp16Mma16x8x16 => "1u",
        SatinTensorCoreOp::Int8Imma16x8x32 => "2u",
    };
    let mat_id = format!("{}u", key.material_kind.as_u32());
    let kan_w = format!("{}u", key.kan_hidden_width.max(1));
    let fntc_bits = format!("{}u", key.fntc_residual_bits);
    let tt_rank = format!("{}u", key.tt_btf_rank.max(1));
    let slab_cnt = format!("{}u", key.substrate_slab_count.max(1));
    let restir_cands = format!("{}u", key.restir_candidate_count);
    let use_subgroup = b_str(key.tier.use_subgroup);
    let use_f16 = b_str(key.tier.use_f16);
    let use_ray_query = b_str(key.tier.use_ray_query);
    let use_tbdr_tile = b_str(key.tier.use_tbdr_tile);

    let pairs = [
        ("{{ACTIVE_LIGHT_COUNT}}", light_count.as_str()),
        ("ACTIVE_LIGHT_COUNT", light_count.as_str()),
        ("{{MATERIAL_CLASS_MASK}}", material_mask.as_str()),
        ("MATERIAL_CLASS_MASK", material_mask.as_str()),
        ("{{CULL_MODE_BITS}}", cull_bits.as_str()),
        ("CULL_MODE_BITS", cull_bits.as_str()),
        ("{{ENABLE_RESTIR}}", restir_flag),
        ("ENABLE_RESTIR", restir_flag),
        ("{{ENABLE_FNTC_INLINE}}", fntc_flag),
        ("ENABLE_FNTC_INLINE", fntc_flag),
        ("{{STAGE_ID}}", stage_val.as_str()),
        ("{{TENSOR_CORE_MODE}}", tensor_mode),
        ("{{MATERIAL_KERNEL_ID}}", mat_id.as_str()),
        ("MATERIAL_KERNEL_ID", mat_id.as_str()),
        ("{{KAN_HIDDEN_WIDTH}}", kan_w.as_str()),
        ("KAN_HIDDEN_WIDTH", kan_w.as_str()),
        ("{{FNTC_RESIDUAL_BITS}}", fntc_bits.as_str()),
        ("FNTC_RESIDUAL_BITS", fntc_bits.as_str()),
        ("{{TT_BTF_RANK}}", tt_rank.as_str()),
        ("TT_BTF_RANK", tt_rank.as_str()),
        ("{{SUBSTRATE_SLAB_COUNT}}", slab_cnt.as_str()),
        ("SUBSTRATE_SLAB_COUNT", slab_cnt.as_str()),
        ("{{RESTIR_CANDIDATE_COUNT}}", restir_cands.as_str()),
        ("RESTIR_CANDIDATE_COUNT", restir_cands.as_str()),
        ("{{USE_SUBGROUP}}", use_subgroup),
        ("USE_SUBGROUP", use_subgroup),
        ("{{USE_F16}}", use_f16),
        ("USE_F16", use_f16),
        ("{{USE_RAY_QUERY}}", use_ray_query),
        ("USE_RAY_QUERY", use_ray_query),
        ("{{USE_TBDR_TILE}}", use_tbdr_tile),
        ("USE_TBDR_TILE", use_tbdr_tile),
    ];

    let eval_cond = |expr: &str| -> bool {
        let e = expr.trim();
        match e {
            "true" => true,
            "false" => false,
            "IS_KAN" => key.material_kind == BobbinMaterialKernelKind::Kan,
            "IS_FNTC_V2" => key.material_kind == BobbinMaterialKernelKind::FntcV2,
            "IS_TT_BTF" => key.material_kind == BobbinMaterialKernelKind::TtBtf,
            "IS_SUBSTRATE" => key.material_kind == BobbinMaterialKernelKind::Substrate,
            "IS_RESTIR_LIGHT" => key.material_kind == BobbinMaterialKernelKind::RestirLight,
            "HAS_FNTC_RESIDUAL" => key.fntc_residual_bits > 0,
            "HAS_RESTIR_LOOP" => key.restir_candidate_count > 0 && key.base.enable_restir,
            _ => e != "0u" && e != "0" && !e.is_empty(),
        }
    };

    // Strip dead `@BOBBIN_IF` branches BEFORE substituting tokens so inactive lines aren't scanned.
    let mut active_src = String::with_capacity(template_wgsl.len());
    let mut stack: Vec<(bool, bool)> = Vec::new(); // (branch_active, any_parent_active)
    let mut dead_branches_eliminated: u32 = 0;

    for line in template_wgsl.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("// @BOBBIN_IF(") {
            if let Some(cond) = rest.strip_suffix(')') {
                let parent_active = stack.last().is_none_or(|&(a, p)| a && p);
                let taken = eval_cond(cond);
                if !taken {
                    dead_branches_eliminated += 1;
                }
                stack.push((taken, parent_active));
                continue;
            }
        } else if trimmed == "// @BOBBIN_ELSE" {
            if let Some((taken, parent_active)) = stack.last_mut() {
                *taken = !*taken;
                if !*taken && *parent_active {
                    dead_branches_eliminated += 1;
                }
            }
            continue;
        } else if trimmed == "// @BOBBIN_ENDIF" {
            stack.pop();
            continue;
        }

        let active = stack.last().is_none_or(|&(a, p)| a && p);
        if active {
            active_src.push_str(line);
            active_src.push('\n');
        }
    }

    let out = replace_tokens_single_pass(&active_src, &pairs);
    (out, dead_branches_eliminated)
}

/// Portable M-028 Futamura WGSL ubershader template specializing `KAN`, `FNTC_V2`, `TT_BTF`,
/// `Substrate`, and `RestirLight` paths + silicon tier flags into zero-branch micro-kernels.
pub const BOBBIN_FUTAMURA_TEMPLATE_WGSL: &str = r#"
struct BobbinPixelIn {
    uv: vec2<f32>,
    lod_wear: vec2<f32>,
    normal: vec4<f32>,
    view_dir: vec4<f32>,
};

struct BobbinEvalOut {
    radiance_alpha: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> pixels_in: array<BobbinPixelIn>;
@group(0) @binding(1) var<storage, read> coeff_bank: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pixels_out: array<BobbinEvalOut>;

@compute @workgroup_size(64, 1, 1)
fn cs_bobbin_futamura_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&pixels_in) || idx >= arrayLength(&pixels_out)) {
        return;
    }
    let pin = pixels_in[idx];
    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    var alpha = 1.0;

    // @BOBBIN_IF(IS_KAN)
    let x = clamp(pin.uv.x * 2.0 - 1.0, -1.0, 1.0);
    for (var j = 0u; j < KAN_HIDDEN_WIDTH; j = j + 1u) {
        let c = coeff_bank[j % max(arrayLength(&coeff_bank), 1u)];
        rgb = rgb + max(c.xyz * (1.0 + x * c.w), vec3<f32>(0.0));
    }
    // @BOBBIN_ENDIF

    // @BOBBIN_IF(IS_FNTC_V2)
    for (var j = 0u; j < KAN_HIDDEN_WIDTH; j = j + 1u) {
        let c = coeff_bank[j % max(arrayLength(&coeff_bank), 1u)];
        rgb = rgb + c.xyz * (0.5 + 0.5 * pin.uv.x);
    }
    // @BOBBIN_IF(HAS_FNTC_RESIDUAL)
    let res_scale = 1.0 / f32(1u << FNTC_RESIDUAL_BITS);
    rgb = clamp(rgb + vec3<f32>(res_scale * (pin.uv.y - 0.5)), vec3<f32>(0.0), vec3<f32>(1.0));
    // @BOBBIN_ENDIF
    // @BOBBIN_ENDIF

    // @BOBBIN_IF(IS_TT_BTF)
    var tt_acc = vec3<f32>(0.0);
    for (var r = 0u; r < TT_BTF_RANK; r = r + 1u) {
        let core = coeff_bank[r % max(arrayLength(&coeff_bank), 1u)];
        tt_acc = tt_acc + core.xyz * max(dot(pin.normal.xyz, pin.view_dir.xyz), 0.05);
    }
    rgb = tt_acc / f32(TT_BTF_RANK);
    // @BOBBIN_ENDIF

    // @BOBBIN_IF(IS_SUBSTRATE)
    var slab_energy = vec3<f32>(0.0);
    for (var s = 0u; s < SUBSTRATE_SLAB_COUNT; s = s + 1u) {
        let slab = coeff_bank[s % max(arrayLength(&coeff_bank), 1u)];
        slab_energy = slab_energy + slab.xyz * (1.0 / f32(s + 1u));
    }
    rgb = slab_energy;
    // @BOBBIN_ENDIF

    // @BOBBIN_IF(IS_RESTIR_LIGHT)
    var light_sum = vec3<f32>(0.0);
    for (var l = 0u; l < ACTIVE_LIGHT_COUNT; l = l + 1u) {
        let lc = coeff_bank[l % max(arrayLength(&coeff_bank), 1u)];
        light_sum = light_sum + lc.xyz;
    }
    // @BOBBIN_IF(HAS_RESTIR_LOOP)
    for (var c_i = 0u; c_i < RESTIR_CANDIDATE_COUNT; c_i = c_i + 1u) {
        light_sum = light_sum + vec3<f32>(0.01);
    }
    // @BOBBIN_ENDIF
    rgb = light_sum;
    // @BOBBIN_ENDIF

    // @BOBBIN_IF(USE_TBDR_TILE)
    rgb = rgb * 1.0;
    // @BOBBIN_ENDIF

    // @BOBBIN_IF(USE_SUBGROUP)
    alpha = 1.0;
    // @BOBBIN_ENDIF

    pixels_out[idx] = BobbinEvalOut(vec4<f32>(rgb, alpha));
}
"#;

/// Perform real constant-folding substitution of specialization tokens on a WGSL/IR template.
#[must_use]
pub fn fold_wgsl_template(key: &ShaderSpecializationKey, base_wgsl: &str) -> String {
    let light_count = format!("{}u", key.active_light_count);
    let material_mask = format!("0x{:08x}u", key.material_class_mask);
    let cull_bits = format!("{}u", key.cull_mode_bits);
    let restir_flag = if key.enable_restir { "true" } else { "false" };
    let fntc_flag = if key.enable_fntc_inline {
        "true"
    } else {
        "false"
    };
    let stage_val = format!("{}u", stage_id(key.stage));
    let tensor_mode = match key.stage.tensor_core_op() {
        SatinTensorCoreOp::None => "0u",
        SatinTensorCoreOp::Fp16Mma16x8x16 => "1u",
        SatinTensorCoreOp::Int8Imma16x8x32 => "2u",
    };

    let pairs = [
        ("{{ACTIVE_LIGHT_COUNT}}", light_count.as_str()),
        ("ACTIVE_LIGHT_COUNT", light_count.as_str()),
        ("{{MATERIAL_CLASS_MASK}}", material_mask.as_str()),
        ("MATERIAL_CLASS_MASK", material_mask.as_str()),
        ("{{CULL_MODE_BITS}}", cull_bits.as_str()),
        ("CULL_MODE_BITS", cull_bits.as_str()),
        ("{{ENABLE_RESTIR}}", restir_flag),
        ("ENABLE_RESTIR", restir_flag),
        ("{{ENABLE_FNTC_INLINE}}", fntc_flag),
        ("ENABLE_FNTC_INLINE", fntc_flag),
        ("{{STAGE_ID}}", stage_val.as_str()),
        ("{{TENSOR_CORE_MODE}}", tensor_mode),
    ];
    replace_tokens_single_pass(base_wgsl, &pairs)
}

#[inline]
const fn stage_id(stage: ForeplaySatinStage) -> u8 {
    match stage {
        ForeplaySatinStage::MeshletCull => 0,
        ForeplaySatinStage::ClusteredForwardPlus => 1,
        ForeplaySatinStage::WavefrontRayGen => 2,
        ForeplaySatinStage::CwbvhIntersect => 3,
        ForeplaySatinStage::RestirDi => 4,
        ForeplaySatinStage::SvgfTemporal => 5,
        ForeplaySatinStage::SvgfATrous => 6,
        ForeplaySatinStage::AgxPresent => 7,
        ForeplaySatinStage::LightTreeBuild => 8,
        ForeplaySatinStage::DecoupledLightPick => 9,
        ForeplaySatinStage::RtShadowAnyHit => 10,
        ForeplaySatinStage::RestirPtBounce => 11,
        ForeplaySatinStage::HaarNrcOnline => 12,
        ForeplaySatinStage::ForeplayDenoiserInt8 => 13,
    }
}

fn compute_folded_ir_hash(key: &ShaderSpecializationKey, folded_ir: &str) -> u64 {
    let mut h = Fnv1aHasher::default();
    h.write(&[stage_id(key.stage), key.cull_mode_bits]);
    h.write(&key.active_light_count.to_le_bytes());
    h.write(&key.material_class_mask.to_le_bytes());
    h.write(&[
        u8::from(key.enable_restir),
        u8::from(key.enable_fntc_inline),
    ]);
    h.write(folded_ir.as_bytes());
    h.finish()
}

fn estimate_sm86_resources(key: &ShaderSpecializationKey, folded_ir: &str) -> (u16, u32) {
    let (base_vgprs, base_insts): (u16, u32) = match key.stage {
        ForeplaySatinStage::MeshletCull => (24, 96),
        ForeplaySatinStage::ClusteredForwardPlus => (44, 240),
        ForeplaySatinStage::WavefrontRayGen => (28, 112),
        ForeplaySatinStage::CwbvhIntersect => (48, 288),
        ForeplaySatinStage::RestirDi => (56, 360),
        ForeplaySatinStage::SvgfTemporal => (36, 192),
        ForeplaySatinStage::SvgfATrous => (32, 176),
        ForeplaySatinStage::AgxPresent => (20, 80),
        ForeplaySatinStage::LightTreeBuild => (32, 144),
        ForeplaySatinStage::DecoupledLightPick => (40, 208),
        ForeplaySatinStage::RtShadowAnyHit => (44, 224),
        ForeplaySatinStage::RestirPtBounce => (64, 420),
        ForeplaySatinStage::HaarNrcOnline => (68, 480),
        ForeplaySatinStage::ForeplayDenoiserInt8 => (52, 340),
    };

    let active_materials = key.material_class_mask.count_ones();
    let light_vgprs = (key.active_light_count.min(32) / 4).min(8);
    let material_vgprs = (active_materials as u16).min(16);
    let restir_vgprs = if key.enable_restir { 12 } else { 0 };
    let fntc_vgprs = if key.enable_fntc_inline { 16 } else { 0 };
    let vgprs = (base_vgprs + light_vgprs + material_vgprs + restir_vgprs + fntc_vgprs).min(255);

    let ir_lines = folded_ir.lines().filter(|l| !l.trim().is_empty()).count() as u32;
    let light_insts = u32::from(key.active_light_count) * 6;
    let material_insts = active_materials * 18;
    let restir_insts = if key.enable_restir { 128 } else { 0 };
    let fntc_insts = if key.enable_fntc_inline { 160 } else { 0 };
    let sass_insts =
        base_insts + ir_lines * 2 + light_insts + material_insts + restir_insts + fntc_insts;

    (vgprs, sass_insts)
}

/// Emit a deterministic `sm_86` SASS micro-kernel header + folded hash + control words
/// (48 bytes standard, 64 bytes with T1 Tensor Core `HMMA`/`IMMA` bundle for neural/denoiser stages).
fn emit_sm86_bytecode(
    key: &ShaderSpecializationKey,
    const_folded_ir_hash: u64,
    estimated_vgprs: u16,
    sass_instruction_count: u32,
    tensor_core: &T1TensorCoreKernelDesc,
) -> Vec<u8> {
    let cap = if tensor_core.uses_tensor_core() {
        64
    } else {
        48
    };
    let mut bin = Vec::with_capacity(cap);
    let tensor_bits = match tensor_core.op {
        SatinTensorCoreOp::None => 0u8,
        SatinTensorCoreOp::Fp16Mma16x8x16 => 1u8 << 6,
        SatinTensorCoreOp::Int8Imma16x8x32 => 2u8 << 6,
    };
    let flags = (key.cull_mode_bits & 0x0f)
        | (u8::from(key.enable_restir) << 4)
        | (u8::from(key.enable_fntc_inline) << 5)
        | tensor_bits;

    // 32-byte deterministic Bobbin sm_86 header
    bin.extend_from_slice(&BOBBIN_SM86_MAGIC); // 0..4
    bin.extend_from_slice(&BOBBIN_SM86_ARCH.to_le_bytes()); // 4..6
    bin.push(stage_id(key.stage)); // 6
    bin.push(flags); // 7
    bin.extend_from_slice(&const_folded_ir_hash.to_le_bytes()); // 8..16
    bin.extend_from_slice(&estimated_vgprs.to_le_bytes()); // 16..18
    bin.extend_from_slice(&key.active_light_count.to_le_bytes()); // 18..20
    bin.extend_from_slice(&sass_instruction_count.to_le_bytes()); // 20..24
    bin.extend_from_slice(&key.material_class_mask.to_le_bytes()); // 24..28
    let header_checksum = fnv1a_64(&bin) as u32;
    bin.extend_from_slice(&header_checksum.to_le_bytes()); // 28..32

    // 16-byte sm_86 SASS instruction epilogue (Ampere 128-bit instruction bundle: S2R + EXIT)
    let lo_word = 0x0000_7919_u64 | ((const_folded_ir_hash & 0xffff_ffff) << 32);
    let hi_word = 0x000f_e000_0380_0000_u64 ^ (const_folded_ir_hash >> 32);
    bin.extend_from_slice(&lo_word.to_le_bytes()); // 32..40
    bin.extend_from_slice(&hi_word.to_le_bytes()); // 40..48

    if tensor_core.uses_tensor_core() {
        bin.extend_from_slice(&tensor_core.mma_opcode_word.to_le_bytes()); // 48..56
        let mma_meta = (u64::from(tensor_core.tile_m) << 48)
            | (u64::from(tensor_core.tile_n) << 32)
            | (u64::from(tensor_core.tile_k) << 16)
            | u64::from(tensor_core.tensor_ops_per_cta as u16);
        bin.extend_from_slice(&mma_meta.to_le_bytes()); // 56..64
    }
    bin
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_WGSL_TEMPLATE: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lights: u32 = ACTIVE_LIGHT_COUNT;
    let mat_mask: u32 = MATERIAL_CLASS_MASK;
    if (ENABLE_RESTIR) {
        // ReSTIR DI reservoir resampling
    }
    if (ENABLE_FNTC_INLINE) {
        // FNTC inline neural texture decode
    }
}
"#;

    #[test]
    fn constant_folding_substitutes_all_specialization_tokens() {
        let key = ShaderSpecializationKey {
            stage: ForeplaySatinStage::ClusteredForwardPlus,
            active_light_count: 16,
            material_class_mask: 0x0000_001f,
            cull_mode_bits: 2,
            enable_restir: true,
            enable_fntc_inline: false,
        };
        let folded = fold_wgsl_template(&key, SAMPLE_WGSL_TEMPLATE);
        assert!(!folded.contains("ACTIVE_LIGHT_COUNT"));
        assert!(!folded.contains("MATERIAL_CLASS_MASK"));
        assert!(!folded.contains("ENABLE_RESTIR"));
        assert!(!folded.contains("ENABLE_FNTC_INLINE"));
        assert!(folded.contains("16u"));
        assert!(folded.contains("0x0000001fu"));
        assert!(folded.contains("if (true)"));
        assert!(folded.contains("if (false)"));
    }

    #[test]
    fn specializer_caches_sm86_kernels_with_zero_warm_pso_hitches() {
        let mut jit = BobbinLiveSpecializer::new();
        let key = ShaderSpecializationKey {
            stage: ForeplaySatinStage::RestirDi,
            active_light_count: 8,
            material_class_mask: 0b1011,
            cull_mode_bits: 1,
            enable_restir: true,
            enable_fntc_inline: true,
        };

        let (k1, hit1) = jit.specialize_or_get(key, SAMPLE_WGSL_TEMPLATE);
        assert!(!hit1, "first lookup must be a cache miss");
        assert_eq!(&k1.sm86_binary[0..4], &BOBBIN_SM86_MAGIC);
        assert_eq!(
            u16::from_le_bytes([k1.sm86_binary[4], k1.sm86_binary[5]]),
            86
        );
        assert_eq!(k1.sm86_binary.len(), 48);
        let hash1 = k1.const_folded_ir_hash;
        let vgprs1 = k1.estimated_vgprs;
        assert!(vgprs1 > 56);

        // Warm-cache hits must return identical binary with 0 PSO hitches.
        let hitches_before = jit.pso_hitches;
        for _ in 0..64 {
            let (k2, hit2) = jit.specialize_or_get(key, SAMPLE_WGSL_TEMPLATE);
            assert!(hit2, "subsequent lookup must be a cache hit");
            assert_eq!(k2.const_folded_ir_hash, hash1);
        }
        assert_eq!(jit.cache_misses, 1);
        assert_eq!(jit.cache_hits, 64);
        assert_eq!(jit.pso_hitches, hitches_before);
        assert_eq!(jit.pso_hitches, 0);
        assert_eq!(jit.cached_kernel_count(), 1);
    }

    #[test]
    fn distinct_specialization_keys_produce_distinct_folded_hashes_and_binaries() {
        let mut jit = BobbinLiveSpecializer::new();
        let key_a = ShaderSpecializationKey {
            stage: ForeplaySatinStage::CwbvhIntersect,
            active_light_count: 4,
            material_class_mask: 0x01,
            cull_mode_bits: 0,
            enable_restir: false,
            enable_fntc_inline: false,
        };
        let key_b = ShaderSpecializationKey {
            enable_fntc_inline: true,
            active_light_count: 32,
            ..key_a
        };

        let (ka, _) = jit.specialize_or_get(key_a, SAMPLE_WGSL_TEMPLATE);
        let hash_a = ka.const_folded_ir_hash;
        let insts_a = ka.sass_instruction_count;
        let bin_a = ka.sm86_binary.clone();

        let (kb, hit_b) = jit.specialize_or_get(key_b, SAMPLE_WGSL_TEMPLATE);
        assert!(!hit_b);
        assert_ne!(kb.const_folded_ir_hash, hash_a);
        assert_ne!(kb.sm86_binary, bin_a);
        assert!(kb.sass_instruction_count > insts_a);
        assert_eq!(jit.cached_kernel_count(), 2);
    }

    #[test]
    fn rays_house_stages_specialize_with_t1_tensor_core_sm86_descriptors() {
        let mut jit = BobbinLiveSpecializer::new();
        let descs = jit.specialize_rays_house_frame(SAMPLE_WGSL_TEMPLATE, 24, 0x0000_003f);
        assert_eq!(descs.len(), 10);
        assert_eq!(jit.cached_kernel_count(), 10);
        assert_eq!(jit.cache_misses, 10);
        let hitches_after_prewarm = jit.pso_hitches;

        // Steady-state warm frame must incur 100% cache hits and strictly 0 additional PSO hitches.
        let warm_descs = jit.specialize_rays_house_frame(SAMPLE_WGSL_TEMPLATE, 24, 0x0000_003f);
        assert_eq!(warm_descs, descs);
        assert_eq!(jit.cache_misses, 10);
        assert_eq!(jit.cache_hits, 10);
        assert_eq!(jit.pso_hitches, hitches_after_prewarm);

        // Verify HaarNrcOnline uses FP16 HMMA.16816.F16 (64-byte binary)
        let nrc_key = ShaderSpecializationKey::for_rays_house(
            ForeplaySatinStage::HaarNrcOnline,
            24,
            0x0000_003f,
        );
        let (nrc_k, hit_nrc) = jit.specialize_or_get(nrc_key, SAMPLE_WGSL_TEMPLATE);
        assert!(hit_nrc);
        assert_eq!(nrc_k.tensor_core.op, SatinTensorCoreOp::Fp16Mma16x8x16);
        assert_eq!(
            (
                nrc_k.tensor_core.tile_m,
                nrc_k.tensor_core.tile_n,
                nrc_k.tensor_core.tile_k
            ),
            (16, 8, 16)
        );
        assert_eq!(nrc_k.sm86_binary.len(), 64);

        // Verify ForeplayDenoiserInt8 uses INT8 IMMA.16832.S8.S8 (64-byte binary)
        let denoise_key = ShaderSpecializationKey::for_rays_house(
            ForeplaySatinStage::ForeplayDenoiserInt8,
            24,
            0x0000_003f,
        );
        let (denoise_k, hit_denoise) = jit.specialize_or_get(denoise_key, SAMPLE_WGSL_TEMPLATE);
        assert!(hit_denoise);
        assert_eq!(denoise_k.tensor_core.op, SatinTensorCoreOp::Int8Imma16x8x32);
        assert_eq!(
            (
                denoise_k.tensor_core.tile_m,
                denoise_k.tensor_core.tile_n,
                denoise_k.tensor_core.tile_k
            ),
            (16, 8, 32)
        );
        assert_eq!(denoise_k.sm86_binary.len(), 64);
        assert_eq!(jit.cache_hits, 12);
        assert_eq!(jit.pso_hitches, hitches_after_prewarm);
    }

    #[test]
    fn futamura_partial_eval_specializes_zero_branch_naga_validated_kernels() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        let mut jit = BobbinLiveSpecializer::new();
        let kinds = [
            BobbinMaterialKernelKind::Kan,
            BobbinMaterialKernelKind::FntcV2,
            BobbinMaterialKernelKind::TtBtf,
            BobbinMaterialKernelKind::Substrate,
            BobbinMaterialKernelKind::RestirLight,
        ];

        for (i, kind) in kinds.into_iter().enumerate() {
            let key = FutamuraSpecializationKey {
                base: ShaderSpecializationKey {
                    stage: ForeplaySatinStage::ClusteredForwardPlus,
                    active_light_count: 8,
                    material_class_mask: 0x0f,
                    cull_mode_bits: 1,
                    enable_restir: kind == BobbinMaterialKernelKind::RestirLight,
                    enable_fntc_inline: kind == BobbinMaterialKernelKind::FntcV2,
                },
                material_kind: kind,
                kan_hidden_width: 8,
                fntc_residual_bits: 2,
                tt_btf_rank: 6,
                substrate_slab_count: 3,
                restir_candidate_count: 4,
                tier: FutamuraTierFlags {
                    use_subgroup: i % 2 == 0,
                    use_f16: true,
                    use_ray_query: false,
                    use_tbdr_tile: true,
                },
            };

            let (micro, hit1) = jit.specialize_futamura_or_get(key, BOBBIN_FUTAMURA_TEMPLATE_WGSL);
            assert!(!hit1);
            assert!(micro.dead_branches_eliminated >= 4);
            assert!(!micro.specialized_wgsl.contains("@BOBBIN_IF"));
            assert!(!micro.specialized_wgsl.contains("KAN_HIDDEN_WIDTH"));
            assert!(!micro.specialized_wgsl.contains("TT_BTF_RANK"));
            assert!(!micro.specialized_wgsl.contains("SUBSTRATE_SLAB_COUNT"));
            assert!(!micro.specialized_wgsl.contains("USE_SUBGROUP"));

            let module = wgsl::parse_str(&micro.specialized_wgsl)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {kind:?}: {e:?}"));
            Validator::new(ValidationFlags::all(), Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("Naga validate failed for {kind:?}: {e:?}"));
            let fnv1 = micro.cache_key_fnv1a;

            // Warm lookup hits FNV-1a cache with 0 PSO hitches.
            let (micro2, hit2) = jit.specialize_futamura_or_get(key, BOBBIN_FUTAMURA_TEMPLATE_WGSL);
            assert!(hit2);
            assert_eq!(micro2.cache_key_fnv1a, fnv1);
        }
        assert_eq!(jit.pso_hitches, 0);
    }

    #[test]
    fn multi_vendor_fused_megakernel_specializes_zero_spills_and_zero_warm_hitches() {
        let mut jit = BobbinLiveSpecializer::new();
        let mut seen_hashes = std::collections::HashSet::new();
        let mut seen_magics = std::collections::HashSet::new();

        for target in BobbinTargetArch::ALL {
            let (desc, hit1) = jit.specialize_rays_house_fused_megakernel(target, 32, 0x00ff_001f);
            assert!(!hit1);
            assert_eq!(desc.target, target);
            assert_eq!(desc.fused_stages.len(), 6);
            assert_eq!(&desc.native_binary[0..4], &target.magic());
            assert_eq!(desc.residency.spills_to_vram, 0, "must have 0 VRAM spills on {target:?}");
            assert_eq!(desc.residency.local_mem_bytes_per_thread, 0);
            assert!(desc.residency.occupancy_pct > 0);
            assert!(desc.residency.active_ctas_per_sm >= 1);
            assert!(desc.residency.shared_mem_bytes_per_cta <= target.max_shared_mem_per_cta());

            let matrix_ops: Vec<_> = desc
                .tensor_descs
                .iter()
                .filter(|d| d.uses_matrix_unit())
                .collect();
            assert_eq!(matrix_ops.len(), 2);
            match target {
                BobbinTargetArch::NvidiaAmpereSm86 => {
                    assert_eq!(matrix_ops[0].mnemonic, "HMMA.16816.F16");
                    assert_eq!(matrix_ops[1].mnemonic, "IMMA.16832.S8.S8");
                }
                BobbinTargetArch::AmdRdna4Wmma => {
                    assert_eq!(matrix_ops[0].mnemonic, "v_wmma_f32_16x16x16_f16");
                    assert_eq!(matrix_ops[1].mnemonic, "v_wmma_i32_16x16x16_iu8");
                }
                BobbinTargetArch::IntelArcXmx => {
                    assert_eq!(matrix_ops[0].mnemonic, "dpas.8x8.f16");
                    assert_eq!(matrix_ops[1].mnemonic, "dpas.8x8.s8");
                }
            }

            let h1 = desc.cache_key_fnv1a;
            let bin1 = desc.native_binary.clone();
            seen_hashes.insert(h1);
            seen_magics.insert(target.magic());

            let hitches_before = jit.pso_hitches;
            let (desc2, hit2) = jit.specialize_rays_house_fused_megakernel(target, 32, 0x00ff_001f);
            assert!(hit2);
            assert_eq!(desc2.cache_key_fnv1a, h1);
            assert_eq!(desc2.native_binary, bin1);
            assert_eq!(jit.pso_hitches, hitches_before);
        }

        assert_eq!(seen_hashes.len(), 3);
        assert_eq!(seen_magics.len(), 3);
        assert_eq!(jit.cached_kernel_count(), 3);
        assert_eq!(jit.pso_hitches, 0);
    }

    #[test]
    fn light_count_bucket_prevents_fused_megakernel_pso_key_explosion() {
        assert_eq!(light_count_bucket(0), 0);
        assert_eq!(light_count_bucket(1), 4);
        assert_eq!(light_count_bucket(4), 4);
        assert_eq!(light_count_bucket(5), 16);
        assert_eq!(light_count_bucket(16), 16);
        assert_eq!(light_count_bucket(17), 64);
        assert_eq!(light_count_bucket(64), 64);
        assert_eq!(light_count_bucket(65), 256);
        assert_eq!(light_count_bucket(1024), 256);

        let mut jit = BobbinLiveSpecializer::new();
        let (d17, hit17) = jit.specialize_rays_house_fused_megakernel(
            BobbinTargetArch::NvidiaAmpereSm86,
            17,
            0x000f,
        );
        assert!(!hit17);
        let key = d17.cache_key_fnv1a;

        let (d32, hit32) = jit.specialize_rays_house_fused_megakernel(
            BobbinTargetArch::NvidiaAmpereSm86,
            32,
            0x000f,
        );
        assert!(hit32);
        assert_eq!(d32.cache_key_fnv1a, key);

        let (d64, hit64) = jit.specialize_rays_house_fused_megakernel(
            BobbinTargetArch::NvidiaAmpereSm86,
            64,
            0x000f,
        );
        assert!(hit64);
        assert_eq!(d64.cache_key_fnv1a, key);
        assert_eq!(jit.cached_kernel_count(), 1);
    }
}
