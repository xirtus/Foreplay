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

use crate::sexos_gpu::ForeplaySatinStage;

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

/// Compiled `sm_86` SASS micro-kernel produced by [`BobbinLiveSpecializer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecializedKernel {
    pub key: ShaderSpecializationKey,
    pub const_folded_ir_hash: u64,
    pub estimated_vgprs: u16,
    pub sass_instruction_count: u32,
    pub compile_time_us: u64,
    pub sm86_binary: Vec<u8>,
}

/// In-process Bobbin live-JIT shader specializer with an FNV-1a hashed kernel cache.
#[derive(Clone, Debug, Default)]
pub struct BobbinLiveSpecializer {
    cache: HashMap<ShaderSpecializationKey, SpecializedKernel, Fnv1aBuildHasher>,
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
        self.cache.len()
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
        let sm86_binary = emit_sm86_bytecode(
            &key,
            const_folded_ir_hash,
            estimated_vgprs,
            sass_instruction_count,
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
        };
        self.cache.insert(key, kernel);
        (&self.cache[&key], false)
    }
}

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

    base_wgsl
        .replace("{{ACTIVE_LIGHT_COUNT}}", &light_count)
        .replace("ACTIVE_LIGHT_COUNT", &light_count)
        .replace("{{MATERIAL_CLASS_MASK}}", &material_mask)
        .replace("MATERIAL_CLASS_MASK", &material_mask)
        .replace("{{CULL_MODE_BITS}}", &cull_bits)
        .replace("CULL_MODE_BITS", &cull_bits)
        .replace("{{ENABLE_RESTIR}}", restir_flag)
        .replace("ENABLE_RESTIR", restir_flag)
        .replace("{{ENABLE_FNTC_INLINE}}", fntc_flag)
        .replace("ENABLE_FNTC_INLINE", fntc_flag)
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
    }
}

fn compute_folded_ir_hash(key: &ShaderSpecializationKey, folded_ir: &str) -> u64 {
    let mut h = Fnv1aHasher::default();
    h.write(&[stage_id(key.stage), key.cull_mode_bits]);
    h.write(&key.active_light_count.to_le_bytes());
    h.write(&key.material_class_mask.to_le_bytes());
    h.write(&[u8::from(key.enable_restir), u8::from(key.enable_fntc_inline)]);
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
    let sass_insts = base_insts + ir_lines * 2 + light_insts + material_insts + restir_insts + fntc_insts;

    (vgprs, sass_insts)
}

/// Emit a deterministic 48-byte `sm_86` SASS micro-kernel header + folded hash + control words.
fn emit_sm86_bytecode(
    key: &ShaderSpecializationKey,
    const_folded_ir_hash: u64,
    estimated_vgprs: u16,
    sass_instruction_count: u32,
) -> Vec<u8> {
    let mut bin = Vec::with_capacity(48);
    let flags = (key.cull_mode_bits & 0x0f)
        | (u8::from(key.enable_restir) << 4)
        | (u8::from(key.enable_fntc_inline) << 5);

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
        assert_eq!(u16::from_le_bytes([k1.sm86_binary[4], k1.sm86_binary[5]]), 86);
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
}
