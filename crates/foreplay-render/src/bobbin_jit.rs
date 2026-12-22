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

/// In-process Bobbin live-JIT shader specializer with an FNV-1a hashed kernel cache.
#[derive(Clone, Debug, Default)]
pub struct BobbinLiveSpecializer {
    cache: HashMap<ShaderSpecializationKey, SpecializedKernel, Fnv1aBuildHasher>,
    futamura_cache: HashMap<u64, FutamuraMicroKernel, Fnv1aBuildHasher>,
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
        self.cache.len() + self.futamura_cache.len()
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
}
