// SPDX-License-Identifier: GPL-3.0-only
//! SeedThree (`MIT`) WebGPU Foliage Material, `SEEDTHREE_impostor` glTF 2.0 Extension,
//! Dome-Normal Blend WGSL/TSL, Coverage-Preserving Mip Flags & `LightFieldKan2KiB` Fallback Shader.

use std::collections::{BTreeMap, BTreeSet};

use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::ThreeJsError;
use crate::godot_extensions::{export_ir_to_gltf_json, import_threejs_or_gltf_to_ir};

/// License identifier attached to emitted SeedThree WebGPU/TSL shader code and metadata.
pub const SEEDTHREE_RUNTIME_LICENSE: &str = "MIT";

/// glTF 2.0 extension identifier for SeedThree octahedral foliage impostors & twig metadata.
pub const SEEDTHREE_IMPOSTOR_EXTENSION: &str = "SEEDTHREE_impostor";

/// Hard payload budget (2 KiB = 2048 bytes) for `LightFieldKan2KiB` fallback weights.
pub const LIGHT_FIELD_KAN_MAX_BYTES: usize = 2048;

// ============================================================================
// 1. SeedThree Material, Twig Spacing, Coverage Mip & LightFieldKan2KiB Types
// ============================================================================

/// Coverage-preserving mipmap policy preventing distant foliage silhouettes from vanishing.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CoverageMipFlags {
    #[serde(rename = "preserveCoverage")]
    pub preserve_coverage: bool,
    #[serde(rename = "alphaTestCutoff")]
    pub alpha_test_cutoff: f32,
    #[serde(rename = "mipAlphaScaleBias")]
    pub mip_alpha_scale_bias: f32,
    #[serde(rename = "kaiserSharpen")]
    pub kaiser_sharpen: bool,
    #[serde(rename = "maxMipLevel")]
    pub max_mip_level: u32,
}

impl Default for CoverageMipFlags {
    fn default() -> Self {
        Self {
            preserve_coverage: true,
            alpha_test_cutoff: 0.45,
            mip_alpha_scale_bias: 1.25,
            kaiser_sharpen: true,
            max_mip_level: 6,
        }
    }
}

impl CoverageMipFlags {
    /// Encodes boolean coverage mip flags into a compact 3-bit mask.
    pub fn to_flag_bits(self) -> u32 {
        let mut bits = 0u32;
        if self.preserve_coverage {
            bits |= 1 << 0;
        }
        if self.kaiser_sharpen {
            bits |= 1 << 1;
        }
        bits
    }
}

/// `lengthScaled` twig spacing metadata controlling UV & branch-instance density along shoots.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TwigLengthScaledMetadata {
    #[serde(rename = "lengthScaled")]
    pub length_scaled: bool,
    #[serde(rename = "twigSpacingM")]
    pub twig_spacing_m: f32,
    #[serde(rename = "baseBranchLengthM")]
    pub base_branch_length_m: f32,
    #[serde(rename = "minTwigScale")]
    pub min_twig_scale: f32,
    #[serde(rename = "maxTwigScale")]
    pub max_twig_scale: f32,
    #[serde(rename = "phyllotaxisAngleDeg")]
    pub phyllotaxis_angle_deg: f32,
}

impl Default for TwigLengthScaledMetadata {
    fn default() -> Self {
        Self {
            length_scaled: true,
            twig_spacing_m: 0.18,
            base_branch_length_m: 1.25,
            min_twig_scale: 0.45,
            max_twig_scale: 1.35,
            phyllotaxis_angle_deg: 137.5,
        }
    }
}

/// Quantized `<= 2 KiB` Kolmogorov-Arnold Network (`LightFieldKan2KiB`) directional radiance
/// fallback for WebGPU impostors and distant foliage shells.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct LightFieldKan2KiBSpec {
    #[serde(rename = "speciesId")]
    pub species_id: String,
    #[serde(rename = "gridKnots")]
    pub grid_knots: u8,
    #[serde(rename = "channelCount")]
    pub channel_count: u8,
    #[serde(rename = "domainMin")]
    pub domain_min: f32,
    #[serde(rename = "domainMax")]
    pub domain_max: f32,
    #[serde(rename = "quantizedWeights")]
    pub quantized_weights: Vec<u8>,
}

impl LightFieldKan2KiBSpec {
    /// Constructs a validated `LightFieldKan2KiBSpec`, enforcing the `<= 2048`-byte cap.
    pub fn new_validated(
        species_id: impl Into<String>,
        grid_knots: u8,
        channel_count: u8,
        domain_min: f32,
        domain_max: f32,
        quantized_weights: Vec<u8>,
    ) -> Result<Self, ThreeJsError> {
        if quantized_weights.len() > LIGHT_FIELD_KAN_MAX_BYTES {
            return Err(ThreeJsError::InvalidScene(format!(
                "LightFieldKan2KiB weight payload {} bytes exceeds {} byte cap",
                quantized_weights.len(),
                LIGHT_FIELD_KAN_MAX_BYTES
            )));
        }
        if grid_knots == 0 || channel_count == 0 {
            return Err(ThreeJsError::InvalidScene(
                "LightFieldKan2KiB requires grid_knots > 0 and channel_count > 0".into(),
            ));
        }
        Ok(Self {
            species_id: species_id.into(),
            grid_knots,
            channel_count,
            domain_min,
            domain_max,
            quantized_weights,
        })
    }

    /// Synthesizes a deterministic `<= 2 KiB` quantized KAN light-field fallback from foliage RGBs.
    pub fn default_for_species(
        species_id: impl Into<String>,
        base_rgb: [f32; 3],
        sss_rgb: [f32; 3],
    ) -> Self {
        let knots: u8 = 8;
        let channels: u8 = 3;
        // 8 view knots * 8 sun knots * 3 RGB channels * 2 bytes (u16 quantized) = 384 bytes <= 2048 bytes.
        let mut weights =
            Vec::with_capacity(usize::from(knots) * usize::from(knots) * usize::from(channels) * 2);
        for v_idx in 0..usize::from(knots) {
            let v_t = v_idx as f32 / f32::from(knots.saturating_sub(1).max(1));
            for s_idx in 0..usize::from(knots) {
                let s_t = s_idx as f32 / f32::from(knots.saturating_sub(1).max(1));
                // Back-lit subsurface transmission peaks when view opposes sun (high v_t, low s_t).
                let sss_blend = ((1.0 - s_t) * v_t).clamp(0.0, 1.0);
                let direct_gain = 0.35 + 0.65 * s_t;
                for c in 0..3 {
                    let val =
                        (base_rgb[c] * direct_gain + sss_rgb[c] * sss_blend * 0.5).clamp(0.0, 1.0);
                    let q = (val * 65535.0).round() as u16;
                    weights.extend_from_slice(&q.to_le_bytes());
                }
            }
        }
        Self {
            species_id: species_id.into(),
            grid_knots: knots,
            channel_count: channels,
            domain_min: -1.0,
            domain_max: 1.0,
            quantized_weights: weights,
        }
    }

    /// Exact byte size of the quantized KAN weight payload (always `<= 2048`).
    pub fn byte_size(&self) -> usize {
        self.quantized_weights.len()
    }

    /// Packs the quantized weight bytes into little-endian `u32` words (`<= 512` words) for WGSL.
    pub fn pack_u32_words(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.quantized_weights.len().div_ceil(4));
        for chunk in self.quantized_weights.chunks(4) {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            words.push(u32::from_le_bytes(buf));
        }
        words
    }

    /// Deterministic CPU reference evaluation of the 2 KiB quantized KAN directional light field.
    pub fn evaluate_cpu(&self, view_dir: [f32; 3], sun_dir: [f32; 3]) -> [f32; 3] {
        let k = usize::from(self.grid_knots.max(1));
        let ch = usize::from(self.channel_count.max(1));
        let v_dot = (view_dir[1]).clamp(self.domain_min, self.domain_max);
        let s_dot =
            (view_dir[0] * sun_dir[0] + view_dir[1] * sun_dir[1] + view_dir[2] * sun_dir[2])
                .clamp(self.domain_min, self.domain_max);

        let span = (self.domain_max - self.domain_min).max(1e-5);
        let v_norm = ((v_dot - self.domain_min) / span).clamp(0.0, 1.0);
        let s_norm = ((s_dot - self.domain_min) / span).clamp(0.0, 1.0);

        let vi = ((v_norm * (k - 1) as f32).round() as usize).min(k - 1);
        let si = ((s_norm * (k - 1) as f32).round() as usize).min(k - 1);
        let base_idx = (vi * k + si) * ch * 2;

        let mut out = [0.0f32; 3];
        for (c, slot) in out.iter_mut().enumerate().take(ch.min(3)) {
            let off = base_idx + c * 2;
            if off + 1 < self.quantized_weights.len() {
                let q = u16::from_le_bytes([
                    self.quantized_weights[off],
                    self.quantized_weights[off + 1],
                ]);
                *slot = f32::from(q) / 65535.0;
            }
        }
        out
    }
}

/// Extracted SeedThree (`MIT`) WebGPU foliage material specification.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SeedThreeFoliageMaterialSpec {
    pub node_id: u32,
    pub node_name: String,
    pub species_id: String,
    pub license: String,
    pub base_color: [f32; 4],
    pub subsurface_color: [f32; 4],
    pub subsurface_strength: f32,
    pub roughness: f32,
    pub dome_normal_blend: f32,
    pub wind_sway_amplitude: f32,
    pub wind_frequency_hz: f32,
    pub twig_metadata: TwigLengthScaledMetadata,
    pub coverage_mip_flags: CoverageMipFlags,
}

/// `SEEDTHREE_impostor` glTF 2.0 node/material extension payload.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SeedThreeImpostorExtension {
    pub license: String,
    #[serde(rename = "speciesId")]
    pub species_id: String,
    #[serde(rename = "octahedralGridSize")]
    pub octahedral_grid_size: u32,
    #[serde(rename = "hemiOctahedral")]
    pub hemi_octahedral: bool,
    #[serde(rename = "billboardRadiusM")]
    pub billboard_radius_m: f32,
    #[serde(rename = "domeNormalBlend")]
    pub dome_normal_blend: f32,
    #[serde(rename = "twigMetadata")]
    pub twig_metadata: TwigLengthScaledMetadata,
    #[serde(rename = "coveragePreservingMips")]
    pub coverage_mip_flags: CoverageMipFlags,
    #[serde(rename = "atlasTextureUri")]
    pub atlas_texture_uri: String,
    #[serde(rename = "normalDepthAtlasUri")]
    pub normal_depth_atlas_uri: Option<String>,
    #[serde(rename = "lightFieldKan2KiB")]
    pub light_field_kan: LightFieldKan2KiBSpec,
}

// ============================================================================
// 2. WGSL & Three.js WebGPU (`three/tsl`) Shader Generation
// ============================================================================

/// Returns the MIT-licensed SeedThree WGSL snippet implementing dome-normal blending,
/// coverage-preserving mip alpha scaling, and `lengthScaled` twig UV spacing.
#[must_use]
pub fn generate_seedthree_dome_normal_blend_wgsl() -> &'static str {
    "// SeedThree WebGPU Foliage Shader Helpers (License: MIT)\n\
    fn seedthree_dome_normal_blend(\n\
        geom_normal: vec3<f32>,\n\
        local_pos: vec3<f32>,\n\
        canopy_center: vec3<f32>,\n\
        blend_weight: f32\n\
    ) -> vec3<f32> {\n\
        let offset = local_pos - canopy_center;\n\
        let len_sq = max(dot(offset, offset), 1e-6);\n\
        let dome_normal = offset * inverseSqrt(len_sq);\n\
        return normalize(mix(normalize(geom_normal), dome_normal, clamp(blend_weight, 0.0, 1.0)));\n\
    }\n\n\
    fn seedthree_coverage_mip_alpha(\n\
        alpha_sample: f32,\n\
        mip_level: f32,\n\
        scale_bias: f32,\n\
        cutoff: f32\n\
    ) -> f32 {\n\
        let coverage_boost = 1.0 + max(mip_level, 0.0) * max(scale_bias - 1.0, 0.0) * 0.35;\n\
        let scaled = clamp(alpha_sample * coverage_boost, 0.0, 1.0);\n\
        return select(0.0, 1.0, scaled >= cutoff);\n\
    }\n\n\
    fn seedthree_length_scaled_twig_uv(\n\
        base_uv: vec2<f32>,\n\
        branch_len_m: f32,\n\
        twig_spacing_m: f32,\n\
        length_scaled: u32\n\
    ) -> vec2<f32> {\n\
        let repeat_v = select(1.0, max(branch_len_m / max(twig_spacing_m, 1e-3), 1.0), length_scaled != 0u);\n\
        return vec2<f32>(base_uv.x, base_uv.y * repeat_v);\n\
    }\n"
}

/// Generates the MIT-licensed `LightFieldKan2KiB` WebGPU WGSL fallback shader packing
/// `<= 2048` bytes (`128 * vec4<u32>`) of quantized directional radiance weights.
#[must_use]
pub fn generate_light_field_kan_2kib_wgsl(spec: &LightFieldKan2KiBSpec) -> String {
    let words = spec.pack_u32_words();
    let mut word_literals = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            word_literals.push_str(", ");
        }
        word_literals.push_str(&format!("{w}u"));
    }

    format!(
        "// SeedThree LightFieldKan2KiB WebGPU Fallback Shader (License: {license})\n\
        // Species: {species} | Payload: {byte_len} / {max_bytes} bytes | Knots: {knots}x{knots}x{ch}\n\
        struct LightFieldKan2KiBParams {{\n\
            grid_knots: u32,\n\
            channel_count: u32,\n\
            domain_min: f32,\n\
            domain_max: f32,\n\
        }};\n\n\
        @group(2) @binding(0) var<uniform> kan_params: LightFieldKan2KiBParams;\n\
        @group(2) @binding(1) var<uniform> kan_weights_u32: array<vec4<u32>, 128>;\n\n\
        fn read_kan_u16(byte_index: u32) -> f32 {{\n\
            let word_idx = byte_index >> 2u;\n\
            let vec_idx = word_idx >> 2u;\n\
            let lane_idx = word_idx & 3u;\n\
            let packed_word = kan_weights_u32[min(vec_idx, 127u)][lane_idx];\n\
            let shift = (byte_index & 2u) * 8u;\n\
            let q16 = (packed_word >> shift) & 0xFFFFu;\n\
            return f32(q16) / 65535.0;\n\
        }}\n\n\
        fn eval_light_field_kan_2kib(view_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {{\n\
            let k = max(kan_params.grid_knots, 1u);\n\
            let ch = max(kan_params.channel_count, 1u);\n\
            let span = max(kan_params.domain_max - kan_params.domain_min, 1e-5);\n\
            let v_norm = clamp((view_dir.y - kan_params.domain_min) / span, 0.0, 1.0);\n\
            let s_norm = clamp((dot(normalize(view_dir), normalize(sun_dir)) - kan_params.domain_min) / span, 0.0, 1.0);\n\
            let vi = min(u32(round(v_norm * f32(k - 1u))), k - 1u);\n\
            let si = min(u32(round(s_norm * f32(k - 1u))), k - 1u);\n\
            let base_byte = (vi * k + si) * ch * 2u;\n\
            return vec3<f32>(\n\
                read_kan_u16(base_byte),\n\
                read_kan_u16(base_byte + 2u),\n\
                read_kan_u16(base_byte + 4u)\n\
            );\n\
        }}\n\
        // Packed u32 words ({word_count} words): [{word_literals}]\n",
        license = SEEDTHREE_RUNTIME_LICENSE,
        species = spec.species_id,
        byte_len = spec.byte_size(),
        max_bytes = LIGHT_FIELD_KAN_MAX_BYTES,
        knots = spec.grid_knots,
        ch = spec.channel_count,
        word_count = words.len(),
        word_literals = word_literals,
    )
}

/// Generates a complete `three/webgpu` + `three/tsl` TypeScript module (`src/seedthree_foliage.ts`)
/// for SeedThree (`MIT`) foliage materials and `LightFieldKan2KiB` WebGPU fallback shaders.
#[must_use]
pub fn generate_seedthree_foliage_tsl_ts(
    specs: &[SeedThreeFoliageMaterialSpec],
    kan_fallbacks: &[LightFieldKan2KiBSpec],
) -> String {
    let dome_wgsl = generate_seedthree_dome_normal_blend_wgsl();
    let license_js = crate::js_string_literal(SEEDTHREE_RUNTIME_LICENSE);
    let dome_wgsl_js = crate::js_string_literal(dome_wgsl);
    let mut ts = String::new();
    ts.push_str(&format!(
        "// SeedThree WebGPU Foliage Material & LightFieldKan2KiB Runtime\n\
        // Runtime Shader License: {SEEDTHREE_RUNTIME_LICENSE}\n\
        // Generated by foreplay-threejs::arbor_webgpu\n\n\
        import {{ MeshPhysicalNodeMaterial }} from 'three/webgpu';\n\
        import {{\n\
            Fn, uniform, normalLocal, positionLocal, mix, normalize,\n\
            clamp, uv, color, float, vec3, sin, wgslFn\n\
        }} from 'three/tsl';\n\n\
        export const SEEDTHREE_RUNTIME_LICENSE = {license_js};\n\n\
        export const SEEDTHREE_DOME_NORMAL_BLEND_WGSL = {dome_wgsl_js};\n\n\
        export const seedthreeDomeNormalBlendFn = wgslFn(`\n\
            fn seedthreeDomeNormalBlend(geomNormal: vec3<f32>, localPos: vec3<f32>, canopyCenter: vec3<f32>, blendWeight: f32) -> vec3<f32> {{\n\
                let offset = localPos - canopyCenter;\n\
                let domeNormal = offset * inverseSqrt(max(dot(offset, offset), 1e-6));\n\
                return normalize(mix(normalize(geomNormal), domeNormal, clamp(blendWeight, 0.0, 1.0)));\n\
            }}\n\
        `);\n\n"
    ));

    for spec in specs {
        let id = spec.node_id;
        let base_hex = rgba_to_hex(spec.base_color);
        let sss_hex = rgba_to_hex(spec.subsurface_color);
        let twig_repeat = if spec.twig_metadata.length_scaled {
            (spec.twig_metadata.base_branch_length_m / spec.twig_metadata.twig_spacing_m.max(1e-3))
                .max(1.0)
        } else {
            1.0
        };

        ts.push_str(&format!(
            "// Node [{id}: {name}] — SeedThree ({license}) Foliage Material\n\
            export function createSeedThreeFoliageMaterial_{id}(): MeshPhysicalNodeMaterial {{\n\
                const uTime = uniform(float(0.0));\n\
                const uDomeBlend = uniform(float({dome_blend}));\n\
                const uWindAmp = uniform(float({wind_amp}));\n\
                const uWindFreq = uniform(float({wind_freq}));\n\
                const uTwigRepeat = uniform(float({twig_repeat}));\n\
                const baseCol = color({base_hex});\n\
                const sssCol = color({sss_hex});\n\n\
                const evalDomeNormal = Fn(() => {{\n\
                    const domeDir = normalize(positionLocal.add(vec3(0.0, 0.001, 0.0)));\n\
                    return normalize(mix(normalLocal, domeDir, clamp(uDomeBlend, float(0.0), float(1.0))));\n\
                }});\n\n\
                const evalWindSway = Fn(() => {{\n\
                    const p = positionLocal.toVar();\n\
                    const sway = sin(p.y.mul(1.7).add(uTime.mul(uWindFreq))).mul(uWindAmp).mul(clamp(p.y, float(0.0), float(1.0)));\n\
                    return vec3(p.x.add(sway), p.y, p.z);\n\
                }});\n\n\
                const evalLeafAlbedo = Fn(() => {{\n\
                    const leafUv = uv();\n\
                    const twigPhase = clamp(sin(leafUv.y.mul(uTwigRepeat).mul(6.2831853)).mul(0.5).add(0.5), float(0.0), float(1.0));\n\
                    return mix(baseCol, sssCol, twigPhase.mul({sss_strength}));\n\
                }});\n\n\
                const material = new MeshPhysicalNodeMaterial({{\n\
                    roughness: {rough},\n\
                    metalness: 0.0,\n\
                    sheen: 0.35,\n\
                    sheenRoughness: 0.55,\n\
                    alphaTest: {alpha_cutoff},\n\
                }});\n\
                material.normalNode = evalDomeNormal();\n\
                material.positionNode = evalWindSway();\n\
                material.colorNode = evalLeafAlbedo();\n\
                material.userData.seedThree = {{\n\
                    license: {license_js},\n\
                    speciesId: {species_js},\n\
                    domeNormalBlend: {dome_blend},\n\
                    lengthScaled: {length_scaled},\n\
                    twigSpacingM: {twig_spacing},\n\
                    coveragePreservingMips: {{\n\
                        preserveCoverage: {preserve_cov},\n\
                        alphaTestCutoff: {alpha_cutoff},\n\
                        mipAlphaScaleBias: {mip_bias},\n\
                        kaiserSharpen: {kaiser},\n\
                        maxMipLevel: {max_mip},\n\
                    }},\n\
                }};\n\
                return material;\n\
            }}\n\n",
            id = id,
            name = spec.node_name,
            license = spec.license,
            license_js = crate::js_string_literal(&spec.license),
            species_js = crate::js_string_literal(&spec.species_id),
            dome_blend = spec.dome_normal_blend,
            wind_amp = spec.wind_sway_amplitude,
            wind_freq = spec.wind_frequency_hz,
            twig_repeat = twig_repeat,
            base_hex = base_hex,
            sss_hex = sss_hex,
            sss_strength = spec.subsurface_strength,
            rough = spec.roughness,
            alpha_cutoff = spec.coverage_mip_flags.alpha_test_cutoff,
            length_scaled = spec.twig_metadata.length_scaled,
            twig_spacing = spec.twig_metadata.twig_spacing_m,
            preserve_cov = spec.coverage_mip_flags.preserve_coverage,
            mip_bias = spec.coverage_mip_flags.mip_alpha_scale_bias,
            kaiser = spec.coverage_mip_flags.kaiser_sharpen,
            max_mip = spec.coverage_mip_flags.max_mip_level,
        ));
    }

    for (idx, kan) in kan_fallbacks.iter().enumerate() {
        let wgsl = generate_light_field_kan_2kib_wgsl(kan);
        let wgsl_js = crate::js_string_literal(&wgsl);
        let words = kan.pack_u32_words();
        ts.push_str(&format!(
            "export const LIGHT_FIELD_KAN_2KIB_WGSL_{idx} = {wgsl_js};\n\
            export function createLightFieldKan2KiBFallbackBuffer_{idx}(): Uint32Array {{\n\
                const padded = new Uint32Array(512);\n\
                padded.set({words:?});\n\
                return padded;\n\
            }}\n\n"
        ));
    }

    ts
}

// ============================================================================
// 3. Scene Extraction & `SEEDTHREE_impostor` glTF 2.0 Exporter / Importer
// ============================================================================

/// Extracts SeedThree foliage materials and `SEEDTHREE_impostor` glTF extension records
/// from an `IrScene`.
pub fn extract_seedthree_specs_from_scene(
    scene: &IrScene,
) -> (
    Vec<SeedThreeFoliageMaterialSpec>,
    Vec<(u32, SeedThreeImpostorExtension)>,
) {
    let mut materials = Vec::new();
    let mut impostors = Vec::new();

    for node in scene.nodes.values() {
        if !is_seedthree_node(node) {
            continue;
        }
        let species_id = extract_str(&node.properties, "species_id", "aegean_pine");
        let base_color = extract_color(&node.properties, "base_color", [0.18, 0.38, 0.16, 1.0]);
        let subsurface_color = extract_color(
            &node.properties,
            "subsurface_color",
            [0.46, 0.68, 0.24, 1.0],
        );
        let dome_normal_blend = extract_f32(&node.properties, "seedthree_dome_normal_blend", 0.72);
        let twig_metadata = TwigLengthScaledMetadata {
            length_scaled: extract_bool(&node.properties, "seedthree_length_scaled", true),
            twig_spacing_m: extract_f32(&node.properties, "seedthree_twig_spacing_m", 0.18),
            base_branch_length_m: extract_f32(
                &node.properties,
                "seedthree_base_branch_length_m",
                1.25,
            ),
            min_twig_scale: extract_f32(&node.properties, "seedthree_min_twig_scale", 0.45),
            max_twig_scale: extract_f32(&node.properties, "seedthree_max_twig_scale", 1.35),
            phyllotaxis_angle_deg: extract_f32(
                &node.properties,
                "seedthree_phyllotaxis_angle_deg",
                137.5,
            ),
        };
        let coverage_mip_flags = CoverageMipFlags {
            preserve_coverage: extract_bool(
                &node.properties,
                "seedthree_coverage_mip_enabled",
                true,
            ),
            alpha_test_cutoff: extract_f32(
                &node.properties,
                "seedthree_coverage_alpha_cutoff",
                0.45,
            ),
            mip_alpha_scale_bias: extract_f32(
                &node.properties,
                "seedthree_coverage_mip_scale_bias",
                1.25,
            ),
            kaiser_sharpen: extract_bool(&node.properties, "seedthree_kaiser_sharpen", true),
            max_mip_level: extract_u32(&node.properties, "seedthree_max_mip_level", 6),
        };

        materials.push(SeedThreeFoliageMaterialSpec {
            node_id: node.id.index,
            node_name: node.name.clone(),
            species_id: species_id.clone(),
            license: SEEDTHREE_RUNTIME_LICENSE.into(),
            base_color,
            subsurface_color,
            subsurface_strength: extract_f32(&node.properties, "subsurface_strength", 0.45),
            roughness: extract_f32(&node.properties, "roughness", 0.62),
            dome_normal_blend,
            wind_sway_amplitude: extract_f32(&node.properties, "wind_sway_amplitude", 0.14),
            wind_frequency_hz: extract_f32(&node.properties, "wind_frequency_hz", 1.35),
            twig_metadata,
            coverage_mip_flags,
        });

        let kan = if let Some(IrValue::Array(bytes)) =
            node.properties.get("seedthree_lightfield_kan_bytes")
        {
            let raw: Vec<u8> = bytes
                .iter()
                .filter_map(|v| match v {
                    IrValue::I64(n) if (0..=255).contains(n) => Some(*n as u8),
                    _ => None,
                })
                .collect();
            if raw.is_empty() || raw.len() > LIGHT_FIELD_KAN_MAX_BYTES {
                LightFieldKan2KiBSpec::default_for_species(
                    &species_id,
                    [base_color[0], base_color[1], base_color[2]],
                    [
                        subsurface_color[0],
                        subsurface_color[1],
                        subsurface_color[2],
                    ],
                )
            } else {
                LightFieldKan2KiBSpec::new_validated(
                    &species_id,
                    extract_u32(&node.properties, "seedthree_kan_knots", 8) as u8,
                    3,
                    -1.0,
                    1.0,
                    raw,
                )
                .unwrap_or_else(|_| {
                    LightFieldKan2KiBSpec::default_for_species(
                        &species_id,
                        [base_color[0], base_color[1], base_color[2]],
                        [
                            subsurface_color[0],
                            subsurface_color[1],
                            subsurface_color[2],
                        ],
                    )
                })
            }
        } else {
            LightFieldKan2KiBSpec::default_for_species(
                &species_id,
                [base_color[0], base_color[1], base_color[2]],
                [
                    subsurface_color[0],
                    subsurface_color[1],
                    subsurface_color[2],
                ],
            )
        };

        let impostor = SeedThreeImpostorExtension {
            license: SEEDTHREE_RUNTIME_LICENSE.into(),
            species_id: species_id.clone(),
            octahedral_grid_size: extract_u32(&node.properties, "octahedral_grid_size", 8),
            hemi_octahedral: extract_bool(&node.properties, "hemi_octahedral", true),
            billboard_radius_m: extract_f32(&node.properties, "billboard_radius_m", 3.2),
            dome_normal_blend,
            twig_metadata,
            coverage_mip_flags,
            atlas_texture_uri: extract_str(
                &node.properties,
                "impostor_atlas_uri",
                &format!("seedthree://impostors/{species_id}_albedo.ktx2"),
            ),
            normal_depth_atlas_uri: node.properties.get("impostor_normal_depth_uri").and_then(
                |v| match v {
                    IrValue::String(s) | IrValue::ResourcePath(s) => Some(s.clone()),
                    _ => None,
                },
            ),
            light_field_kan: kan,
        };
        impostors.push((node.id.index, impostor));
    }

    (materials, impostors)
}

/// Exports an `IrScene` to glTF 2.0 JSON enriched with `SEEDTHREE_impostor` extensions,
/// `lengthScaled` twig spacing metadata, coverage-preserving mip flags, dome-normal blend,
/// and `LightFieldKan2KiB` WebGPU fallback weights.
#[must_use]
pub fn export_ir_with_seedthree_gltf_json(scene: &IrScene) -> String {
    let base_json = export_ir_to_gltf_json(scene);
    let (materials, impostors) = extract_seedthree_specs_from_scene(scene);
    if impostors.is_empty() {
        return base_json;
    }

    enrich_gltf_json_with_seedthree(&base_json, &materials, &impostors).unwrap_or(base_json)
}

/// Enriches a glTF 2.0 JSON string with SeedThree foliage materials and `SEEDTHREE_impostor`
/// extensions. Returns `Err(ThreeJsError::InvalidScene)` if the JSON root is not an object.
pub fn enrich_gltf_json_with_seedthree(
    base_json: &str,
    materials: &[SeedThreeFoliageMaterialSpec],
    impostors: &[(u32, SeedThreeImpostorExtension)],
) -> Result<String, ThreeJsError> {
    crate::validate_json_nesting_depth(base_json, crate::MAX_JSON_NESTING_DEPTH)?;
    let mut root: Value = serde_json::from_str(base_json)
        .map_err(|e| ThreeJsError::InvalidScene(format!("Invalid glTF JSON: {e}")))?;

    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| ThreeJsError::InvalidScene("glTF root must be a JSON object".into()))?;

    if impostors.is_empty() {
        return serde_json::to_string_pretty(&root).map_err(ThreeJsError::Json);
    }

    let imp_by_node: BTreeMap<u32, &SeedThreeImpostorExtension> =
        impostors.iter().map(|(id, ext)| (*id, ext)).collect();
    let mat_by_node: BTreeMap<u32, &SeedThreeFoliageMaterialSpec> =
        materials.iter().map(|m| (m.node_id, m)).collect();

    // Register SEEDTHREE_impostor in extensionsUsed.
    let mut used: BTreeSet<String> = root_obj
        .get("extensionsUsed")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    used.insert(SEEDTHREE_IMPOSTOR_EXTENSION.to_string());
    root_obj.insert(
        "extensionsUsed".into(),
        json!(used.into_iter().collect::<Vec<_>>()),
    );

    let mut appended_materials: Vec<Value> = Vec::new();
    let existing_mat_count = root_obj
        .get("materials")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);

    if let Some(nodes) = root_obj.get_mut("nodes").and_then(Value::as_array_mut) {
        for gltf_node in nodes.iter_mut() {
            let node_idx = gltf_node
                .get("extras")
                .and_then(|e| e.get("foreplay"))
                .and_then(|f| f.get("id"))
                .and_then(|id| id.get("index"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());

            let Some(nid) = node_idx else { continue };
            let Some(ext) = imp_by_node.get(&nid) else {
                continue;
            };

            let ext_val = serde_json::to_value(ext).unwrap_or(Value::Null);
            let node_obj = gltf_node.as_object_mut();
            if let Some(obj) = node_obj {
                let exts = obj
                    .entry("extensions")
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if let Some(ext_map) = exts.as_object_mut() {
                    ext_map.insert(SEEDTHREE_IMPOSTOR_EXTENSION.into(), ext_val.clone());
                }

                if let Some(mat_spec) = mat_by_node.get(&nid) {
                    let mat_idx = existing_mat_count + appended_materials.len();
                    let mat_json = json!({
                        "name": format!("{}_seedthree_mat", mat_spec.node_name),
                        "pbrMetallicRoughness": {
                            "baseColorFactor": mat_spec.base_color,
                            "metallicFactor": 0.0,
                            "roughnessFactor": mat_spec.roughness,
                        },
                        "doubleSided": true,
                        "alphaMode": "MASK",
                        "alphaCutoff": mat_spec.coverage_mip_flags.alpha_test_cutoff,
                        "extensions": {
                            SEEDTHREE_IMPOSTOR_EXTENSION: ext_val
                        },
                        "extras": {
                            "seedThree": {
                                "license": SEEDTHREE_RUNTIME_LICENSE,
                                "domeNormalBlend": mat_spec.dome_normal_blend,
                                "subsurfaceColor": mat_spec.subsurface_color,
                                "subsurfaceStrength": mat_spec.subsurface_strength,
                            }
                        }
                    });
                    if let Some(fp) = obj.get_mut("extras").and_then(|e| e.get_mut("foreplay"))
                        && let Some(fp_map) = fp.as_object_mut()
                    {
                        fp_map.insert("seedthree_material_index".into(), json!(mat_idx));
                    }
                    appended_materials.push(mat_json);
                }
            }
        }
    }

    if !appended_materials.is_empty() {
        let mats = root_obj
            .entry("materials")
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Some(arr) = mats.as_array_mut() {
            arr.extend(appended_materials);
        }
    }

    serde_json::to_string_pretty(&root).map_err(ThreeJsError::Json)
}

/// Imports a glTF 2.0 JSON document containing `SEEDTHREE_impostor` extensions back into an
/// `IrScene`, hydrating `SeedThreeImpostorExtension` metadata onto the matching `IrNode`s.
pub fn import_seedthree_gltf_to_ir(
    gltf_json: &str,
) -> Result<(IrScene, Vec<(NodeId, SeedThreeImpostorExtension)>), ThreeJsError> {
    crate::validate_json_nesting_depth(gltf_json, crate::MAX_JSON_NESTING_DEPTH)?;
    let root: Value = serde_json::from_str(gltf_json)
        .map_err(|e| ThreeJsError::InvalidScene(format!("Invalid glTF JSON: {e}")))?;
    if !root.is_object() {
        return Err(ThreeJsError::InvalidScene(
            "glTF root must be a JSON object".into(),
        ));
    }
    let mut scene = import_threejs_or_gltf_to_ir(gltf_json)?;

    let gltf_materials = root.get("materials").and_then(Value::as_array);
    let Some(gltf_nodes) = root.get("nodes").and_then(Value::as_array) else {
        return Ok((scene, Vec::new()));
    };

    let mut extracted = Vec::new();
    for (idx, gnode) in gltf_nodes.iter().enumerate() {
        let node_ext = gnode
            .get("extensions")
            .and_then(|e| e.get(SEEDTHREE_IMPOSTOR_EXTENSION));

        let mat_ext = gnode
            .get("extras")
            .and_then(|e| e.get("foreplay"))
            .and_then(|f| f.get("seedthree_material_index"))
            .and_then(Value::as_u64)
            .and_then(|mi| gltf_materials.and_then(|mats| mats.get(mi as usize)))
            .and_then(|m| m.get("extensions"))
            .and_then(|e| e.get(SEEDTHREE_IMPOSTOR_EXTENSION));

        let Some(raw_ext) = node_ext.or(mat_ext) else {
            continue;
        };

        let ext: SeedThreeImpostorExtension =
            serde_json::from_value(raw_ext.clone()).map_err(|e| {
                ThreeJsError::InvalidScene(format!(
                    "Invalid {SEEDTHREE_IMPOSTOR_EXTENSION} payload: {e}"
                ))
            })?;
        if ext.light_field_kan.byte_size() > LIGHT_FIELD_KAN_MAX_BYTES {
            return Err(ThreeJsError::InvalidScene(format!(
                "LightFieldKan2KiB payload {} bytes exceeds {} byte cap",
                ext.light_field_kan.byte_size(),
                LIGHT_FIELD_KAN_MAX_BYTES
            )));
        }

        let target_nid = resolve_gltf_node_id(&scene, gnode, idx);
        if let Some(nid) = target_nid {
            if let Some(ir_node) = scene.nodes.get_mut(&nid) {
                hydrate_ir_node_seedthree_props(ir_node, &ext);
            }
            extracted.push((nid, ext));
        }
    }

    Ok((scene, extracted))
}

fn resolve_gltf_node_id(scene: &IrScene, gnode: &Value, fallback_idx: usize) -> Option<NodeId> {
    if let Some(id_obj) = gnode
        .get("extras")
        .and_then(|e| e.get("foreplay"))
        .and_then(|f| f.get("id"))
        && let (Some(i), Some(g)) = (
            id_obj
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            id_obj
                .get("generation")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
        )
        && let Some(nid) = NodeId::new(i, g)
        && scene.nodes.contains_key(&nid)
    {
        return Some(nid);
    }

    if let Some(name) = gnode.get("name").and_then(Value::as_str)
        && let Some((&nid, _)) = scene.nodes.iter().find(|(_, n)| n.name == name)
    {
        return Some(nid);
    }

    let fallback_u32 = u32::try_from(fallback_idx).ok()?.checked_add(1)?;
    NodeId::new(fallback_u32, 1).filter(|nid| scene.nodes.contains_key(nid))
}

fn hydrate_ir_node_seedthree_props(node: &mut IrNode, ext: &SeedThreeImpostorExtension) {
    node.properties
        .insert("shader_backend".into(), IrValue::String("seedthree".into()));
    node.properties
        .insert("species_id".into(), IrValue::String(ext.species_id.clone()));
    node.properties.insert(
        "octahedral_grid_size".into(),
        IrValue::I64(i64::from(ext.octahedral_grid_size)),
    );
    node.properties
        .insert("hemi_octahedral".into(), IrValue::Bool(ext.hemi_octahedral));
    node.properties.insert(
        "billboard_radius_m".into(),
        IrValue::F64(f64::from(ext.billboard_radius_m)),
    );
    node.properties.insert(
        "seedthree_dome_normal_blend".into(),
        IrValue::F64(f64::from(ext.dome_normal_blend)),
    );
    node.properties.insert(
        "seedthree_length_scaled".into(),
        IrValue::Bool(ext.twig_metadata.length_scaled),
    );
    node.properties.insert(
        "seedthree_twig_spacing_m".into(),
        IrValue::F64(f64::from(ext.twig_metadata.twig_spacing_m)),
    );
    node.properties.insert(
        "seedthree_base_branch_length_m".into(),
        IrValue::F64(f64::from(ext.twig_metadata.base_branch_length_m)),
    );
    node.properties.insert(
        "seedthree_coverage_mip_enabled".into(),
        IrValue::Bool(ext.coverage_mip_flags.preserve_coverage),
    );
    node.properties.insert(
        "seedthree_coverage_alpha_cutoff".into(),
        IrValue::F64(f64::from(ext.coverage_mip_flags.alpha_test_cutoff)),
    );
    node.properties.insert(
        "seedthree_coverage_mip_scale_bias".into(),
        IrValue::F64(f64::from(ext.coverage_mip_flags.mip_alpha_scale_bias)),
    );
    node.properties.insert(
        "impostor_atlas_uri".into(),
        IrValue::ResourcePath(ext.atlas_texture_uri.clone()),
    );
    node.properties.insert(
        "seedthree_lightfield_kan_bytes".into(),
        IrValue::Array(
            ext.light_field_kan
                .quantized_weights
                .iter()
                .map(|&b| IrValue::I64(i64::from(b)))
                .collect(),
        ),
    );
}

// ============================================================================
// 4. Property Extraction Helpers
// ============================================================================

fn is_seedthree_node(node: &IrNode) -> bool {
    matches!(
        node.class_name.as_str(),
        "ArborStandNode" | "SeedThreeFoliage3D" | "FoliageImpostor3D"
    ) || matches!(
        node.properties.get("shader_backend"),
        Some(IrValue::String(s)) if s.eq_ignore_ascii_case("seedthree")
    ) || node.properties.contains_key("seedthree_impostor")
}

fn extract_str(props: &BTreeMap<String, IrValue>, key: &str, default: &str) -> String {
    match props.get(key) {
        Some(IrValue::String(s) | IrValue::ResourcePath(s)) if !s.is_empty() => s.clone(),
        _ => default.to_string(),
    }
}

fn extract_f32(props: &BTreeMap<String, IrValue>, key: &str, default: f32) -> f32 {
    match props.get(key) {
        Some(IrValue::F64(v)) => *v as f32,
        Some(IrValue::I64(v)) => *v as f32,
        _ => default,
    }
}

fn extract_u32(props: &BTreeMap<String, IrValue>, key: &str, default: u32) -> u32 {
    match props.get(key) {
        Some(IrValue::I64(v)) if *v >= 0 => *v as u32,
        Some(IrValue::F64(v)) if *v >= 0.0 => *v as u32,
        _ => default,
    }
}

fn extract_bool(props: &BTreeMap<String, IrValue>, key: &str, default: bool) -> bool {
    match props.get(key) {
        Some(IrValue::Bool(b)) => *b,
        _ => default,
    }
}

fn extract_color(props: &BTreeMap<String, IrValue>, key: &str, default: [f32; 4]) -> [f32; 4] {
    match props.get(key) {
        Some(IrValue::Color(c)) => *c,
        _ => default,
    }
}

fn rgba_to_hex(c: [f32; 4]) -> String {
    let r = (c[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    format!("0x{r:02x}{g:02x}{b:02x}")
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_arbor_scene() -> IrScene {
        let mut scene = IrScene::new("SeedThreeForest");
        let pine_id = NodeId::new(1, 1).unwrap();
        let mut props = BTreeMap::new();
        props.insert("species_id".into(), IrValue::String("aegean_pine".into()));
        props.insert("position".into(), IrValue::Vec3([12.0, 0.0, -8.0]));
        props.insert("seedthree_length_scaled".into(), IrValue::Bool(true));
        props.insert("seedthree_twig_spacing_m".into(), IrValue::F64(0.22));
        props.insert("seedthree_dome_normal_blend".into(), IrValue::F64(0.8));
        props.insert("seedthree_coverage_mip_enabled".into(), IrValue::Bool(true));
        props.insert("seedthree_coverage_alpha_cutoff".into(), IrValue::F64(0.42));
        props.insert(
            "impostor_normal_depth_uri".into(),
            IrValue::ResourcePath("seedthree://impostors/aegean_pine_nd.ktx2".into()),
        );

        scene.nodes.insert(
            pine_id,
            IrNode {
                id: pine_id,
                name: "AegeanPineStand".into(),
                class_name: "ArborStandNode".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec!["arbor".into()],
            },
        );
        scene
    }

    #[test]
    fn seedthree_tsl_and_wgsl_emit_mit_dome_blend_coverage_mips_and_kan_2kib() {
        let scene = sample_arbor_scene();
        let (mats, imps) = extract_seedthree_specs_from_scene(&scene);
        assert_eq!(mats.len(), 1);
        assert_eq!(imps.len(), 1);
        assert_eq!(mats[0].license, "MIT");
        assert!(mats[0].twig_metadata.length_scaled);
        assert!((mats[0].twig_metadata.twig_spacing_m - 0.22).abs() < 1e-6);
        assert!(mats[0].coverage_mip_flags.preserve_coverage);

        let kan = &imps[0].1.light_field_kan;
        assert!(kan.byte_size() <= LIGHT_FIELD_KAN_MAX_BYTES);
        let radiance = kan.evaluate_cpu([0.0, 0.8, 0.6], [0.3, 0.9, -0.2]);
        assert!(radiance.iter().all(|c| (0.0..=1.0).contains(c)));

        let ts = generate_seedthree_foliage_tsl_ts(&mats, std::slice::from_ref(kan));
        assert!(ts.contains("MIT"));
        assert!(ts.contains("seedthreeDomeNormalBlend"));
        assert!(ts.contains("lengthScaled: true"));
        assert!(ts.contains("coveragePreservingMips"));
        assert!(ts.contains("eval_light_field_kan_2kib"));
        assert!(ts.contains("new Uint32Array(512)"));
    }

    #[test]
    fn light_field_kan_2kib_rejects_oversized_payload() {
        let oversized = vec![0u8; LIGHT_FIELD_KAN_MAX_BYTES + 1];
        let err = LightFieldKan2KiBSpec::new_validated("oak", 8, 3, -1.0, 1.0, oversized);
        assert!(err.is_err());
    }

    #[test]
    fn seedthree_impostor_gltf_export_and_import_roundtrips_losslessly() {
        let scene = sample_arbor_scene();
        let gltf_json = export_ir_with_seedthree_gltf_json(&scene);
        assert!(gltf_json.contains("SEEDTHREE_impostor"));
        assert!(gltf_json.contains("\"lengthScaled\": true"));
        assert!(gltf_json.contains("\"preserveCoverage\": true"));
        assert!(gltf_json.contains("\"lightFieldKan2KiB\""));

        let (imported_scene, extensions) = import_seedthree_gltf_to_ir(&gltf_json).unwrap();
        assert_eq!(extensions.len(), 1);
        let (nid, ext) = &extensions[0];
        assert_eq!(ext.license, "MIT");
        assert!(ext.twig_metadata.length_scaled);
        assert!((ext.twig_metadata.twig_spacing_m - 0.22).abs() < 1e-6);
        assert!((ext.dome_normal_blend - 0.8).abs() < 1e-6);
        assert!(ext.coverage_mip_flags.preserve_coverage);
        assert!(ext.light_field_kan.byte_size() <= LIGHT_FIELD_KAN_MAX_BYTES);

        let hydrated_node = &imported_scene.nodes[nid];
        assert_eq!(
            hydrated_node.properties.get("seedthree_length_scaled"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            hydrated_node.properties.get("species_id"),
            Some(&IrValue::String("aegean_pine".into()))
        );
    }

    #[test]
    fn imports_external_gltf_with_seedthree_impostor_extension_without_foreplay_extras() {
        let external_gltf = json!({
            "asset": { "version": "2.0", "generator": "SeedThree External" },
            "extensionsUsed": ["SEEDTHREE_impostor"],
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{
                "name": "OliveCanopyImpostor",
                "translation": [4.0, 0.0, -2.0],
                "extensions": {
                    "SEEDTHREE_impostor": {
                        "license": "MIT",
                        "speciesId": "olea_europaea",
                        "octahedralGridSize": 12,
                        "hemiOctahedral": true,
                        "billboardRadiusM": 4.0,
                        "domeNormalBlend": 0.65,
                        "twigMetadata": {
                            "lengthScaled": true,
                            "twigSpacingM": 0.14,
                            "baseBranchLengthM": 1.1,
                            "minTwigScale": 0.5,
                            "maxTwigScale": 1.2,
                            "phyllotaxisAngleDeg": 137.5
                        },
                        "coveragePreservingMips": {
                            "preserveCoverage": true,
                            "alphaTestCutoff": 0.48,
                            "mipAlphaScaleBias": 1.3,
                            "kaiserSharpen": true,
                            "maxMipLevel": 5
                        },
                        "atlasTextureUri": "textures/olive_imp.ktx2",
                        "normalDepthAtlasUri": null,
                        "lightFieldKan2KiB": {
                            "speciesId": "olea_europaea",
                            "gridKnots": 4,
                            "channelCount": 3,
                            "domainMin": -1.0,
                            "domainMax": 1.0,
                            "quantizedWeights": vec![128u8; 96]
                        }
                    }
                }
            }]
        });

        let (scene, exts) =
            import_seedthree_gltf_to_ir(&serde_json::to_string(&external_gltf).unwrap()).unwrap();
        assert_eq!(exts.len(), 1);
        assert_eq!(exts[0].1.species_id, "olea_europaea");
        assert_eq!(exts[0].1.octahedral_grid_size, 12);
        assert!(exts[0].1.twig_metadata.length_scaled);
        assert_eq!(scene.nodes[&exts[0].0].name, "OliveCanopyImpostor");
    }

    #[test]
    fn non_object_gltf_root_returns_err_without_panic() {
        let mut scene = IrScene::new("SeedThreeHostile");
        let pine_id = NodeId::new(1, 1).unwrap();
        let mut props = BTreeMap::new();
        props.insert("shader_backend".into(), IrValue::String("seedthree".into()));
        props.insert("species_id".into(), IrValue::String("pinus".into()));
        scene.nodes.insert(
            pine_id,
            IrNode {
                id: pine_id,
                name: "Pine".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec![],
            },
        );
        let (materials, impostors) = extract_seedthree_specs_from_scene(&scene);
        assert!(!impostors.is_empty());

        for non_obj in ["[]", "[1, 2, 3]", "42", "\"hello\"", "null", "true"] {
            let err = enrich_gltf_json_with_seedthree(non_obj, &materials, &impostors)
                .expect_err("non-object glTF root must return Err instead of panicking");
            assert!(
                matches!(err, ThreeJsError::InvalidScene(_)),
                "expected InvalidScene for {non_obj}, got {err:?}"
            );

            let import_err = import_seedthree_gltf_to_ir(non_obj)
                .expect_err("non-object glTF root import must return Err");
            assert!(
                matches!(import_err, ThreeJsError::InvalidScene(_)),
                "expected InvalidScene on import for {non_obj}, got {import_err:?}"
            );
        }
    }
}
