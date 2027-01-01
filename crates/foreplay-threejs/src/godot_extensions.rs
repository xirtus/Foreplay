// SPDX-License-Identifier: GPL-3.0-only
//! Dual-Engine Godot 4 <-> Three.js (`^0.186.0` WebGPU/TSL + WebGL) & glTF 2.0 Extensions.
//!
//! Provides clean, lossless bidirectional IR <-> Three.js TypeScript/WebGPU codegen and
//! Three.js JSON / glTF 2.0 (`.gltf`) import/export for advanced Godot 4 3D scene systems:
//! - **Lighting & Shadows:** `DirectionalLight3D` with PSSM/CSM cascades, `SpotLight3D`, `OmniLight3D`
//!   (`KHR_lights_punctual` + Three.js CSM rig).
//! - **IBL, Volumetrics & Decals:** `ReflectionProbe` (`PMREMGenerator` + box projection),
//!   `FogVolume` / `FogExp2`, and projected `Decal` (`DecalGeometry`).
//! - **GPU Instancing & Particles:** `MultiMeshInstance3D` / `MultiMesh3D` (`THREE.InstancedMesh`
//!   with packed `3x4` transforms, per-instance `COLOR`/`INSTANCE_CUSTOM`, optional WebGPU indirect
//!   cull/compaction + `EXT_mesh_gpu_instancing`) and `GPUParticles3D`.
//! - **Paths, Shaders & Tweens:** `Path3D`/`Curve3D` (`THREE.CatmullRomCurve3`) + `PathFollow3D`,
//!   `.gdshader` uniform/render-mode parser -> `THREE.MeshPhysicalMaterial` / `THREE.ShaderMaterial`,
//!   and deterministic 12-transition × 4-ease `Tween` timeline runtime codegen.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::compiler::{
    ThreeJsExportOptions, ThreeJsProjectBundle, ThreeJsRenderBackend, compile_ir_to_threejs_project,
};
use crate::error::ThreeJsError;
use crate::importer::{
    decompose_cols_matrix, export_ir_to_threejs_json, import_threejs_json_to_ir,
};

// ============================================================================
// 1. Typed Extension Descriptors (Lighting, Probes, Fog, Decals, Instancing,
//    Particles, Curves/Paths, .gdshader Materials, Tweens)
// ============================================================================

/// Kind of 3D punctual/directional light extracted for Three.js and glTF `KHR_lights_punctual`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GodotLightKind {
    DirectionalCsm {
        csm_cascades: u32,
        shadow_max_distance: f64,
        cascade_lambda: f64,
        split_ratios: Vec<f64>,
        shadow_bias: f64,
        shadow_normal_bias: f64,
    },
    Spot {
        range: f64,
        angle_deg: f64,
        penumbra: f64,
        decay: f64,
    },
    Point {
        range: f64,
        decay: f64,
    },
}

/// Extracted 3D light specification (Directional CSM, Spot, or Point/Omni).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GodotLightExtensionSpec {
    pub node_id: u32,
    pub node_name: String,
    pub position: [f32; 3],
    pub rotation: [f32; 3],
    pub color: [f32; 4],
    pub intensity: f64,
    pub cast_shadow: bool,
    pub shadow_map_size: u32,
    pub kind: GodotLightKind,
}

/// Extracted `ReflectionProbe` specification for Three.js `PMREMGenerator` + box projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReflectionProbeSpec {
    pub node_id: u32,
    pub node_name: String,
    pub position: [f32; 3],
    pub size: [f32; 3],
    pub origin_offset: [f32; 3],
    pub intensity: f64,
    pub max_distance: f64,
    pub box_projection: bool,
    pub interior: bool,
    pub ambient_color: [f32; 4],
    pub ambient_energy: f64,
    pub resolution: u32,
}

/// Volumetric fog mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FogExtensionMode {
    Volume,
    FogExp2,
    FogLinear,
}

/// Local fog volume primitive shape (`Mirrors RenderingServer::FogVolumeShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FogVolumeShapeKind {
    Box,
    Ellipsoid,
    Cone,
    World,
}

/// Extracted `FogVolume` or global `FogExp2` / `FogLinear` specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FogExtensionSpec {
    pub node_id: u32,
    pub node_name: String,
    pub mode: FogExtensionMode,
    pub shape: FogVolumeShapeKind,
    pub position: [f32; 3],
    pub size: [f32; 3],
    pub albedo: [f32; 4],
    pub emission: [f32; 4],
    pub density: f64,
    pub edge_fade: f64,
    pub anisotropy: f64,
    pub near: f64,
    pub far: f64,
}

/// Extracted projected `Decal` specification (`THREE.DecalGeometry`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecalExtensionSpec {
    pub node_id: u32,
    pub node_name: String,
    pub position: [f32; 3],
    pub rotation: [f32; 3],
    pub size: [f32; 3],
    pub albedo_texture: Option<String>,
    pub normal_texture: Option<String>,
    pub orm_texture: Option<String>,
    pub modulate: [f32; 4],
    pub emission_energy: f64,
    pub upper_fade: f64,
    pub lower_fade: f64,
    pub normal_fade: f64,
    pub distance_fade_begin: f64,
    pub distance_fade_length: f64,
    pub cull_mask: u32,
}

/// One packed `3x4` affine instance record inside a [`MultiMesh3DSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiMeshInstanceRecord {
    /// Packed row-major `3x4` affine transform (`[m00, m01, m02, tx, m10, ..., tz]`).
    pub transform_3x4: [f32; 12],
    /// Per-instance linear RGBA `COLOR`.
    pub color: [f32; 4],
    /// Per-instance `INSTANCE_CUSTOM` payload.
    pub custom_data: [f32; 4],
}

impl Default for MultiMeshInstanceRecord {
    fn default() -> Self {
        Self {
            transform_3x4: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ],
            color: [1.0, 1.0, 1.0, 1.0],
            custom_data: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Extracted `MultiMeshInstance3D` / `MultiMesh3D` specification (`THREE.InstancedMesh` +
/// optional WebGPU compute indirect compaction).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiMesh3DSpec {
    pub node_id: u32,
    pub node_name: String,
    pub position: [f32; 3],
    pub mesh_primitive: String,
    pub mesh_size: [f32; 3],
    pub instance_count: usize,
    pub visible_instance_count: Option<usize>,
    pub use_colors: bool,
    pub use_custom_data: bool,
    pub use_webgpu_indirect: bool,
    pub lod_distances: Vec<f64>,
    pub instances: Vec<MultiMeshInstanceRecord>,
}

/// Emission shape for `GPUParticles3D`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ParticleEmissionShapeSpec {
    Point,
    Sphere { radius: f64 },
    Box { half_extents: [f32; 3] },
    Ring { radius: f64, inner_radius: f64 },
}

/// Extracted `GPUParticles3D` specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuParticles3DSpec {
    pub node_id: u32,
    pub node_name: String,
    pub position: [f32; 3],
    pub amount: u32,
    pub lifetime: f64,
    pub explosiveness: f64,
    pub randomness: f64,
    pub one_shot: bool,
    pub emitting: bool,
    pub local_coords: bool,
    pub emission_shape: ParticleEmissionShapeSpec,
    pub direction: [f32; 3],
    pub spread_deg: f64,
    pub initial_velocity_min: f64,
    pub initial_velocity_max: f64,
    pub gravity: [f32; 3],
    pub damping: f64,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub scale_min: f64,
    pub scale_max: f64,
    pub sub_emitter_node: Option<u32>,
}

/// One control point of a `Curve3D` (`Path3D`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Curve3DPointSpec {
    pub position: [f32; 3],
    pub in_tangent: [f32; 3],
    pub out_tangent: [f32; 3],
    pub tilt: f64,
}

/// Extracted `Path3D` / `Curve3D` specification (`THREE.CatmullRomCurve3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Curve3DSpec {
    pub node_id: u32,
    pub node_name: String,
    pub points: Vec<Curve3DPointSpec>,
    pub closed: bool,
    pub bake_interval: f64,
    pub up_vector_enabled: bool,
    pub curve_type: String,
}

/// Orientation mode for `PathFollow3D`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PathFollowRotationMode {
    None,
    Y,
    XY,
    XYZ,
    Oriented,
}

/// Extracted `PathFollow3D` specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathFollow3DSpec {
    pub node_id: u32,
    pub node_name: String,
    pub path_node_id: Option<u32>,
    pub progress: f64,
    pub progress_ratio: f64,
    pub h_offset: f64,
    pub v_offset: f64,
    pub rotation_mode: PathFollowRotationMode,
    pub cubic_interp: bool,
    pub loop_path: bool,
    pub tilt_enabled: bool,
    pub speed: f64,
}

/// Uniform type extracted from a `.gdshader` declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GdShaderUniformKind {
    Float,
    Int,
    Uint,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Mat3,
    Mat4,
    Sampler2D,
    SamplerCube,
}

/// Parsed `.gdshader` uniform declaration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdShaderUniformSpec {
    pub name: String,
    pub kind: GdShaderUniformKind,
    pub hints: Vec<String>,
    pub default_expr: Option<String>,
    pub is_source_color: bool,
    pub hint_range: Option<[f64; 3]>,
}

/// Target Three.js material class chosen for a `.gdshader` material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreeMaterialTarget {
    MeshPhysicalMaterial,
    ShaderMaterial,
}

/// Mapped `.gdshader` -> Three.js `MeshPhysicalMaterial` / `ShaderMaterial` specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdShaderMaterialSpec {
    pub node_id: u32,
    pub node_name: String,
    pub shader_type: String,
    pub render_modes: Vec<String>,
    pub uniforms: Vec<GdShaderUniformSpec>,
    pub target_material: ThreeMaterialTarget,
    pub base_color: [f32; 4],
    pub roughness: f64,
    pub metalness: f64,
    pub clearcoat: f64,
    pub transmission: f64,
    pub ior: f64,
    pub emissive: [f32; 3],
    pub emissive_intensity: f64,
    pub alpha_scissor: Option<f64>,
    pub transparent: bool,
    pub double_sided: bool,
    pub wireframe: bool,
    pub unshaded: bool,
    pub blending: String,
    pub source_gdshader: String,
}

/// Godot 4 `Tween::TransitionType` (all 12 transitions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TweenTransitionKind {
    Linear,
    Sine,
    Quint,
    Quart,
    Quad,
    Expo,
    Elastic,
    Cubic,
    Circ,
    Bounce,
    Back,
    Spring,
}

/// Godot 4 `Tween::EaseType` (all 4 ease directions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TweenEaseKind {
    In,
    Out,
    InOut,
    OutIn,
}

/// One step inside a [`TweenTimelineSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TweenStepSpec {
    Property {
        target_node_id: u32,
        property_path: String,
        from: Option<f64>,
        to: f64,
        duration: f64,
        delay: f64,
        transition: TweenTransitionKind,
        ease: TweenEaseKind,
        parallel: bool,
    },
    Interval {
        duration: f64,
        parallel: bool,
    },
    Callback {
        target_node_id: u32,
        method_name: String,
        parallel: bool,
    },
}

/// Extracted `Tween` timeline specification for Three.js TypeScript runtime codegen.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TweenTimelineSpec {
    pub node_id: u32,
    pub node_name: String,
    /// `0` = play once, `-1` = loop forever, `> 0` = finite loop count.
    pub loops: i32,
    pub speed_scale: f64,
    pub autostart: bool,
    pub steps: Vec<TweenStepSpec>,
}

/// Aggregated bundle of all Godot 4 3D extensions extracted from an `IrScene`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GodotThreeExtensionBundle {
    pub scene_name: String,
    pub lights: Vec<GodotLightExtensionSpec>,
    pub reflection_probes: Vec<ReflectionProbeSpec>,
    pub fogs: Vec<FogExtensionSpec>,
    pub decals: Vec<DecalExtensionSpec>,
    pub multimeshes: Vec<MultiMesh3DSpec>,
    pub particles: Vec<GpuParticles3DSpec>,
    pub curves: Vec<Curve3DSpec>,
    pub path_followers: Vec<PathFollow3DSpec>,
    pub shader_materials: Vec<GdShaderMaterialSpec>,
    pub tweens: Vec<TweenTimelineSpec>,
}

impl GodotThreeExtensionBundle {
    /// Returns `true` when the scene contains no Godot extension nodes/materials/tweens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lights.is_empty()
            && self.reflection_probes.is_empty()
            && self.fogs.is_empty()
            && self.decals.is_empty()
            && self.multimeshes.is_empty()
            && self.particles.is_empty()
            && self.curves.is_empty()
            && self.path_followers.is_empty()
            && self.shader_materials.is_empty()
            && self.tweens.is_empty()
    }
}

// ============================================================================
// 2. PSSM Split Helper & .gdshader -> Three.js Material Mapper
// ============================================================================

/// Compute practical PSSM cascade split ratios in `(0, 1]` using Zhang et al. log/linear blend.
#[must_use]
pub fn compute_csm_split_ratios(cascade_count: u32, near: f64, far: f64, lambda: f64) -> Vec<f64> {
    let count = cascade_count.clamp(1, 8);
    let n = near.max(0.01);
    let f = far.max(n + 1.0);
    let l = lambda.clamp(0.0, 1.0);
    let mut splits = Vec::with_capacity(count as usize);
    for i in 1..=count {
        let p = f64::from(i) / f64::from(count);
        let log_split = n * (f / n).powf(p);
        let lin_split = n + (f - n) * p;
        let d = l * log_split + (1.0 - l) * lin_split;
        splits.push(((d - n) / (f - n)).clamp(0.01, 1.0));
    }
    if let Some(last) = splits.last_mut() {
        *last = 1.0;
    }
    splits
}

/// Parse a `.gdshader` source string into a Three.js `MeshPhysicalMaterial` or `ShaderMaterial` spec.
#[must_use]
pub fn map_gdshader_to_threejs_material(
    node_id: u32,
    node_name: &str,
    source: &str,
) -> GdShaderMaterialSpec {
    let mut shader_type = "spatial".to_string();
    let mut render_modes = Vec::new();
    let mut uniforms = Vec::new();

    for raw_line in source.lines() {
        let line = strip_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("shader_type") {
            let ty = rest.trim().trim_end_matches(';').trim();
            if !ty.is_empty() {
                shader_type = ty.to_string();
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("render_mode") {
            let modes_str = rest.trim().trim_end_matches(';');
            for m in modes_str.split(',') {
                let m = m.trim();
                if !m.is_empty() {
                    render_modes.push(m.to_string());
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("uniform")
            && let Some(u) = parse_gdshader_uniform_decl(rest)
        {
            uniforms.push(u);
        }
    }

    let has_custom_vertex = source.contains("void vertex(") || source.contains("void vertex (");
    let has_custom_light = source.contains("void light(") || source.contains("void light (");
    let has_screen_or_depth = uniforms.iter().any(|u| {
        u.hints
            .iter()
            .any(|h| h.contains("hint_screen_texture") || h.contains("hint_depth_texture"))
    });
    let has_discard = source.contains("discard;");
    let is_spatial = shader_type == "spatial";

    let target_material = if is_spatial
        && !has_custom_vertex
        && !has_custom_light
        && !has_screen_or_depth
        && !has_discard
    {
        ThreeMaterialTarget::MeshPhysicalMaterial
    } else {
        ThreeMaterialTarget::ShaderMaterial
    };

    let mut base_color = [1.0_f32, 1.0, 1.0, 1.0];
    let mut roughness = 0.5_f64;
    let mut metalness = 0.0_f64;
    let mut clearcoat = 0.0_f64;
    let mut transmission = 0.0_f64;
    let mut ior = 1.5_f64;
    let mut emissive = [0.0_f32; 3];
    let mut emissive_intensity = 0.0_f64;
    let mut alpha_scissor = None;

    for u in &uniforms {
        let lower = u.name.to_ascii_lowercase();
        if let Some(default) = &u.default_expr {
            if u.is_source_color
                && (lower.contains("albedo") || lower.contains("color") || lower.contains("tint"))
            {
                if let Some(rgba) = parse_vec4_or_vec3_literal(default) {
                    base_color = rgba;
                }
            } else if u.is_source_color && lower.contains("emiss") {
                if let Some(rgba) = parse_vec4_or_vec3_literal(default) {
                    emissive = [rgba[0], rgba[1], rgba[2]];
                    if emissive_intensity == 0.0 {
                        emissive_intensity = 1.0;
                    }
                }
            } else if let Some(num) = parse_scalar_literal(default) {
                if lower.contains("rough") {
                    roughness = num.clamp(0.0, 1.0);
                } else if lower.contains("metal") {
                    metalness = num.clamp(0.0, 1.0);
                } else if lower.contains("clearcoat") && !lower.contains("rough") {
                    clearcoat = num.clamp(0.0, 1.0);
                } else if lower.contains("transmis") {
                    transmission = num.clamp(0.0, 1.0);
                } else if lower == "ior" || lower.ends_with("_ior") {
                    ior = num.clamp(1.0, 2.5);
                } else if lower.contains("emiss") && lower.contains("energy") {
                    emissive_intensity = num.max(0.0);
                } else if lower.contains("alpha_scissor") {
                    alpha_scissor = Some(num.clamp(0.0, 1.0));
                }
            }
        }
    }

    let double_sided = render_modes.iter().any(|m| m == "cull_disabled");
    let wireframe = render_modes.iter().any(|m| m == "wireframe");
    let unshaded = render_modes.iter().any(|m| m == "unshaded");
    let blending = if render_modes.iter().any(|m| m == "blend_add") {
        "THREE.AdditiveBlending".to_string()
    } else if render_modes.iter().any(|m| m == "blend_sub") {
        "THREE.SubtractiveBlending".to_string()
    } else if render_modes.iter().any(|m| m == "blend_mul") {
        "THREE.MultiplyBlending".to_string()
    } else {
        "THREE.NormalBlending".to_string()
    };
    let transparent = base_color[3] < 0.999
        || transmission > 0.0
        || blending != "THREE.NormalBlending"
        || source.contains("ALPHA =");

    GdShaderMaterialSpec {
        node_id,
        node_name: node_name.to_string(),
        shader_type,
        render_modes,
        uniforms,
        target_material,
        base_color,
        roughness,
        metalness,
        clearcoat,
        transmission,
        ior,
        emissive,
        emissive_intensity,
        alpha_scissor,
        transparent,
        double_sided,
        wireframe,
        unshaded,
        blending,
        source_gdshader: source.to_string(),
    }
}

fn strip_line_comment(line: &str) -> &str {
    line.split("//").next().unwrap_or(line)
}

fn parse_gdshader_uniform_decl(rest: &str) -> Option<GdShaderUniformSpec> {
    let stmt = rest.trim().trim_end_matches(';').trim();
    if stmt.is_empty() {
        return None;
    }

    // Split optional `= default_expr` first.
    let (lhs, default_expr) = match stmt.split_once('=') {
        Some((left, right)) => (left.trim(), Some(right.trim().to_string())),
        None => (stmt, None),
    };

    // Split optional `: hint1, hint2(...)`.
    let (decl_part, hints_part) = match lhs.split_once(':') {
        Some((d, h)) => (d.trim(), Some(h.trim())),
        None => (lhs, None),
    };

    let mut tokens = decl_part.split_whitespace();
    let first = tokens.next()?;
    // Skip optional precision qualifiers (`lowp`, `mediump`, `highp`).
    let (ty_str, name_str) = if matches!(first, "lowp" | "mediump" | "highp") {
        (tokens.next()?, tokens.next()?)
    } else {
        (first, tokens.next()?)
    };

    let kind = match ty_str {
        "float" => GdShaderUniformKind::Float,
        "int" => GdShaderUniformKind::Int,
        "uint" => GdShaderUniformKind::Uint,
        "bool" => GdShaderUniformKind::Bool,
        "vec2" | "ivec2" | "uvec2" => GdShaderUniformKind::Vec2,
        "vec3" | "ivec3" | "uvec3" => GdShaderUniformKind::Vec3,
        "vec4" | "ivec4" | "uvec4" => GdShaderUniformKind::Vec4,
        "mat3" => GdShaderUniformKind::Mat3,
        "mat4" => GdShaderUniformKind::Mat4,
        "sampler2D" | "isampler2D" | "usampler2D" | "sampler2DArray" => {
            GdShaderUniformKind::Sampler2D
        }
        "samplerCube" => GdShaderUniformKind::SamplerCube,
        _ => return None,
    };

    let mut hints = Vec::new();
    let mut is_source_color = false;
    let mut hint_range = None;

    if let Some(h_str) = hints_part {
        for piece in split_top_level_commas(h_str) {
            let trimmed = piece.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "source_color" {
                is_source_color = true;
            }
            if let Some(inner) = trimmed
                .strip_prefix("hint_range(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let nums: Vec<f64> = inner
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f64>().ok())
                    .collect();
                if nums.len() >= 2 {
                    let step = nums.get(2).copied().unwrap_or(0.01);
                    hint_range = Some([nums[0], nums[1], step]);
                }
            }
            hints.push(trimmed.to_string());
        }
    }

    Some(GdShaderUniformSpec {
        name: name_str.trim().to_string(),
        kind,
        hints,
        default_expr,
        is_source_color,
        hint_range,
    })
}

fn split_top_level_commas(input: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in input.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(&input[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= input.len() {
        parts.push(&input[start..]);
    }
    parts
}

fn parse_scalar_literal(expr: &str) -> Option<f64> {
    expr.trim().trim_end_matches('u').parse::<f64>().ok()
}

fn parse_vec4_or_vec3_literal(expr: &str) -> Option<[f32; 4]> {
    let trimmed = expr.trim();
    let inner = trimmed
        .strip_prefix("vec4(")
        .or_else(|| trimmed.strip_prefix("vec3("))
        .and_then(|s| s.strip_suffix(')'))?;
    let nums: Vec<f32> = inner
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok())
        .collect();
    match nums.as_slice() {
        [r, g, b] => Some([*r, *g, *b, 1.0]),
        [r, g, b, a] => Some([*r, *g, *b, *a]),
        [v] => Some([*v, *v, *v, 1.0]),
        _ => None,
    }
}

// ============================================================================
// 3. Scene Extraction (IrScene -> GodotThreeExtensionBundle)
// ============================================================================

/// Extract all Godot 4 3D extension descriptors from an `IrScene`.
#[must_use]
pub fn extract_godot_extensions_from_scene(scene: &IrScene) -> GodotThreeExtensionBundle {
    let mut bundle = GodotThreeExtensionBundle {
        scene_name: scene.name.clone(),
        ..GodotThreeExtensionBundle::default()
    };

    for node in sort_nodes_parent_first(scene) {
        let id = node.id.index;
        let pos = get_vec3(&node.properties, "position", [0.0, 0.0, 0.0]);
        let rot = get_vec3(&node.properties, "rotation", [0.0, 0.0, 0.0]);

        match node.class_name.as_str() {
            "DirectionalLight3D" | "DirectionalLight" => {
                let cascades = get_u32(&node.properties, "shadow_csm_cascades", 4).clamp(1, 8);
                let max_dist = get_f64(&node.properties, "directional_shadow_max_distance", 150.0);
                let lambda = get_f64(&node.properties, "csm_lambda", 0.75);
                let split_ratios = get_f64_vec(&node.properties, "csm_split_ratios")
                    .filter(|v| v.len() == cascades as usize)
                    .unwrap_or_else(|| compute_csm_split_ratios(cascades, 0.1, max_dist, lambda));
                bundle.lights.push(GodotLightExtensionSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    rotation: rot,
                    color: get_color(&node.properties, "light_color", [1.0, 1.0, 1.0, 1.0]),
                    intensity: get_f64(&node.properties, "light_energy", 1.0),
                    cast_shadow: get_bool(&node.properties, "shadow_enabled", true),
                    shadow_map_size: get_u32(&node.properties, "shadow_map_size", 2048),
                    kind: GodotLightKind::DirectionalCsm {
                        csm_cascades: cascades,
                        shadow_max_distance: max_dist,
                        cascade_lambda: lambda,
                        split_ratios,
                        shadow_bias: get_f64(&node.properties, "shadow_bias", 0.0005),
                        shadow_normal_bias: get_f64(&node.properties, "shadow_normal_bias", 0.02),
                    },
                });
            }
            "SpotLight3D" | "SpotLight" => {
                bundle.lights.push(GodotLightExtensionSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    rotation: rot,
                    color: get_color(&node.properties, "light_color", [1.0, 1.0, 1.0, 1.0]),
                    intensity: get_f64(&node.properties, "light_energy", 1.0),
                    cast_shadow: get_bool(&node.properties, "shadow_enabled", true),
                    shadow_map_size: get_u32(&node.properties, "shadow_map_size", 1024),
                    kind: GodotLightKind::Spot {
                        range: get_f64(&node.properties, "spot_range", 15.0),
                        angle_deg: get_f64(&node.properties, "spot_angle", 45.0),
                        penumbra: get_f64(&node.properties, "spot_penumbra", 0.25),
                        decay: get_f64(&node.properties, "spot_attenuation", 2.0),
                    },
                });
            }
            "OmniLight3D" | "PointLight" => {
                bundle.lights.push(GodotLightExtensionSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    rotation: rot,
                    color: get_color(&node.properties, "light_color", [1.0, 1.0, 1.0, 1.0]),
                    intensity: get_f64(&node.properties, "light_energy", 1.0),
                    cast_shadow: get_bool(&node.properties, "shadow_enabled", true),
                    shadow_map_size: get_u32(&node.properties, "shadow_map_size", 512),
                    kind: GodotLightKind::Point {
                        range: get_f64(&node.properties, "omni_range", 10.0),
                        decay: get_f64(&node.properties, "omni_attenuation", 2.0),
                    },
                });
            }
            "ReflectionProbe" | "ReflectionProbe3D" => {
                bundle.reflection_probes.push(ReflectionProbeSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    size: get_vec3(&node.properties, "size", [20.0, 20.0, 20.0]),
                    origin_offset: get_vec3(&node.properties, "origin_offset", [0.0, 0.0, 0.0]),
                    intensity: get_f64(&node.properties, "intensity", 1.0),
                    max_distance: get_f64(&node.properties, "max_distance", 0.0),
                    box_projection: get_bool(&node.properties, "box_projection", true),
                    interior: get_bool(&node.properties, "interior", false),
                    ambient_color: get_color(
                        &node.properties,
                        "ambient_color",
                        [0.0, 0.0, 0.0, 1.0],
                    ),
                    ambient_energy: get_f64(&node.properties, "ambient_color_energy", 1.0),
                    resolution: get_u32(&node.properties, "resolution", 256),
                });
            }
            "FogVolume" | "WorldEnvironment" => {
                let is_world_env = node.class_name == "WorldEnvironment";
                let fog_enabled = if is_world_env {
                    get_bool(&node.properties, "fog_enabled", false)
                        || get_bool(&node.properties, "volumetric_fog_enabled", false)
                } else {
                    true
                };
                if fog_enabled {
                    let mode_str = get_str(&node.properties, "fog_mode", "");
                    let mode = if mode_str.eq_ignore_ascii_case("linear") {
                        FogExtensionMode::FogLinear
                    } else if mode_str.eq_ignore_ascii_case("exp2") || is_world_env {
                        FogExtensionMode::FogExp2
                    } else {
                        FogExtensionMode::Volume
                    };
                    let shape = match get_str(&node.properties, "shape", "box")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "ellipsoid" | "sphere" => FogVolumeShapeKind::Ellipsoid,
                        "cone" => FogVolumeShapeKind::Cone,
                        "world" => FogVolumeShapeKind::World,
                        _ => FogVolumeShapeKind::Box,
                    };
                    bundle.fogs.push(FogExtensionSpec {
                        node_id: id,
                        node_name: node.name.clone(),
                        mode,
                        shape,
                        position: pos,
                        size: get_vec3(&node.properties, "size", [10.0, 6.0, 10.0]),
                        albedo: get_color(&node.properties, "albedo", [0.75, 0.82, 0.9, 1.0]),
                        emission: get_color(&node.properties, "emission", [0.0, 0.0, 0.0, 1.0]),
                        density: get_f64(&node.properties, "density", 0.03),
                        edge_fade: get_f64(&node.properties, "edge_fade", 0.25),
                        anisotropy: get_f64(&node.properties, "anisotropy", 0.35),
                        near: get_f64(&node.properties, "fog_near", 10.0),
                        far: get_f64(&node.properties, "fog_far", 250.0),
                    });
                }
            }
            "Decal" | "Decal3D" => {
                bundle.decals.push(DecalExtensionSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    rotation: rot,
                    size: get_vec3(&node.properties, "size", [2.0, 2.0, 2.0]),
                    albedo_texture: get_opt_str(&node.properties, "texture_albedo"),
                    normal_texture: get_opt_str(&node.properties, "texture_normal"),
                    orm_texture: get_opt_str(&node.properties, "texture_orm"),
                    modulate: get_color(&node.properties, "modulate", [1.0, 1.0, 1.0, 1.0]),
                    emission_energy: get_f64(&node.properties, "emission_energy", 0.0),
                    upper_fade: get_f64(&node.properties, "upper_fade", 0.3),
                    lower_fade: get_f64(&node.properties, "lower_fade", 0.3),
                    normal_fade: get_f64(&node.properties, "normal_fade", 0.0),
                    distance_fade_begin: get_f64(&node.properties, "distance_fade_begin", 40.0),
                    distance_fade_length: get_f64(&node.properties, "distance_fade_length", 10.0),
                    cull_mask: get_u32(&node.properties, "cull_mask", 0x000F_FFFF),
                });
            }
            "MultiMeshInstance3D" | "MultiMesh3D" => {
                let instances = extract_multimesh_instances(&node.properties);
                let declared_count =
                    get_u32(&node.properties, "instance_count", instances.len() as u32) as usize;
                let instance_count = declared_count.max(instances.len());
                let visible_instance_count = match node.properties.get("visible_instance_count") {
                    Some(IrValue::I64(v)) if *v >= 0 => Some(*v as usize),
                    _ => None,
                };
                let lod_distances = get_f64_vec(&node.properties, "lod_distances")
                    .unwrap_or_else(|| vec![45.0, 140.0, 400.0]);
                bundle.multimeshes.push(MultiMesh3DSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    mesh_primitive: get_str(&node.properties, "mesh_primitive", "box").to_string(),
                    mesh_size: get_vec3(&node.properties, "mesh_size", [1.0, 1.0, 1.0]),
                    instance_count,
                    visible_instance_count,
                    use_colors: get_bool(&node.properties, "use_colors", true),
                    use_custom_data: get_bool(&node.properties, "use_custom_data", true),
                    use_webgpu_indirect: get_bool(&node.properties, "use_webgpu_indirect", true),
                    lod_distances,
                    instances,
                });
            }
            "GPUParticles3D" => {
                let shape = match get_str(&node.properties, "emission_shape", "point")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "sphere" => ParticleEmissionShapeSpec::Sphere {
                        radius: get_f64(&node.properties, "emission_sphere_radius", 1.5),
                    },
                    "box" => ParticleEmissionShapeSpec::Box {
                        half_extents: get_vec3(
                            &node.properties,
                            "emission_box_extents",
                            [1.0, 1.0, 1.0],
                        ),
                    },
                    "ring" => ParticleEmissionShapeSpec::Ring {
                        radius: get_f64(&node.properties, "emission_ring_radius", 2.0),
                        inner_radius: get_f64(&node.properties, "emission_ring_inner_radius", 0.5),
                    },
                    _ => ParticleEmissionShapeSpec::Point,
                };
                let sub_emitter_node = match node.properties.get("sub_emitter_node") {
                    Some(IrValue::I64(v)) if *v > 0 => Some(*v as u32),
                    _ => None,
                };
                bundle.particles.push(GpuParticles3DSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    position: pos,
                    amount: get_u32(&node.properties, "amount", 128).max(1),
                    lifetime: get_f64(&node.properties, "lifetime", 2.0).max(0.05),
                    explosiveness: get_f64(&node.properties, "explosiveness", 0.0).clamp(0.0, 1.0),
                    randomness: get_f64(&node.properties, "randomness", 0.25).clamp(0.0, 1.0),
                    one_shot: get_bool(&node.properties, "one_shot", false),
                    emitting: get_bool(&node.properties, "emitting", true),
                    local_coords: get_bool(&node.properties, "local_coords", false),
                    emission_shape: shape,
                    direction: get_vec3(&node.properties, "direction", [0.0, 1.0, 0.0]),
                    spread_deg: get_f64(&node.properties, "spread", 35.0),
                    initial_velocity_min: get_f64(&node.properties, "initial_velocity_min", 2.0),
                    initial_velocity_max: get_f64(&node.properties, "initial_velocity_max", 5.0),
                    gravity: get_vec3(&node.properties, "gravity", [0.0, -9.81, 0.0]),
                    damping: get_f64(&node.properties, "damping", 0.05),
                    color_start: get_color(&node.properties, "color", [1.0, 0.85, 0.35, 1.0]),
                    color_end: get_color(&node.properties, "color_end", [0.9, 0.2, 0.05, 0.0]),
                    scale_min: get_f64(&node.properties, "scale_min", 0.1),
                    scale_max: get_f64(&node.properties, "scale_max", 0.25),
                    sub_emitter_node,
                });
            }
            "Path3D" | "Curve3D" => {
                let points = extract_curve_points(&node.properties);
                bundle.curves.push(Curve3DSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    points,
                    closed: get_bool(&node.properties, "closed", false),
                    bake_interval: get_f64(&node.properties, "bake_interval", 0.2).max(0.01),
                    up_vector_enabled: get_bool(&node.properties, "up_vector_enabled", true),
                    curve_type: get_str(&node.properties, "curve_type", "centripetal").to_string(),
                });
            }
            "PathFollow3D" => {
                let path_node_id = match node.properties.get("path_node_id") {
                    Some(IrValue::I64(v)) if *v > 0 => Some(*v as u32),
                    _ => node.parent.map(|p| p.index),
                };
                let rotation_mode = match get_str(&node.properties, "rotation_mode", "oriented")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "none" => PathFollowRotationMode::None,
                    "y" => PathFollowRotationMode::Y,
                    "xy" => PathFollowRotationMode::XY,
                    "xyz" => PathFollowRotationMode::XYZ,
                    _ => PathFollowRotationMode::Oriented,
                };
                bundle.path_followers.push(PathFollow3DSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    path_node_id,
                    progress: get_f64(&node.properties, "progress", 0.0),
                    progress_ratio: get_f64(&node.properties, "progress_ratio", 0.0),
                    h_offset: get_f64(&node.properties, "h_offset", 0.0),
                    v_offset: get_f64(&node.properties, "v_offset", 0.0),
                    rotation_mode,
                    cubic_interp: get_bool(&node.properties, "cubic_interp", true),
                    loop_path: get_bool(&node.properties, "loop", true),
                    tilt_enabled: get_bool(&node.properties, "tilt_enabled", true),
                    speed: get_f64(&node.properties, "speed", 4.0),
                });
            }
            "Tween" | "TweenTimeline" => {
                let steps = extract_tween_steps(&node.properties);
                bundle.tweens.push(TweenTimelineSpec {
                    node_id: id,
                    node_name: node.name.clone(),
                    loops: get_i64(&node.properties, "loops", 0) as i32,
                    speed_scale: get_f64(&node.properties, "speed_scale", 1.0).max(0.0),
                    autostart: get_bool(&node.properties, "autostart", true),
                    steps,
                });
            }
            _ => {}
        }

        // Any node carrying a `.gdshader` property maps to MeshPhysicalMaterial / ShaderMaterial.
        if let Some(src) = get_opt_str(&node.properties, "gdshader_source")
            .or_else(|| get_opt_str(&node.properties, "shader_code"))
            && !src.trim().is_empty()
        {
            bundle
                .shader_materials
                .push(map_gdshader_to_threejs_material(id, &node.name, &src));
        }
    }

    bundle
}

// ============================================================================
// 4. Three.js TypeScript / WebGPU Runtime Codegen (`src/godot_extensions.ts`)
// ============================================================================

/// Generate a complete, strictly-typed Three.js `^0.186.0` TypeScript module (`src/godot_extensions.ts`)
/// implementing CSM cascades, `PMREMGenerator` box-projected reflection probes, `FogVolume`/`FogExp2`,
/// `DecalGeometry`, GPU-instanced `MultiMesh3D` (with WebGPU indirect compaction), `GPUParticles3D`,
/// `CatmullRomCurve3` + `PathFollow3D`, `.gdshader` material factories, and `Tween` timelines.
#[must_use]
pub fn generate_godot_extensions_ts(
    bundle: &GodotThreeExtensionBundle,
    backend: ThreeJsRenderBackend,
) -> String {
    let bundle_json = serde_json::to_string_pretty(bundle).unwrap_or_else(|_| "{}".into());
    let webgpu_enabled = backend.uses_webgpu_tsl();

    let mut ts = String::with_capacity(16 * 1024);
    ts.push_str(&format!(
        "// Foreplay Dual-Engine Godot 4 -> Three.js 0.186 Extensions Runtime\n\
         // Generated automatically by foreplay-threejs::godot_extensions.\n\
         // Target backend: {backend:?} (WebGPU indirect: {webgpu_enabled})\n\n\
         import * as THREE from 'three';\n\
         import {{ DecalGeometry }} from 'three/addons/geometries/DecalGeometry.js';\n\
         import {{ SignalBus }} from './signals';\n\
         import {{ FeelStore }} from './feel';\n\n\
         export const GODOT_EXTENSIONS_MANIFEST = {bundle_json} as const;\n\n\
         export interface CsmCascadeRig {{\n\
             light: THREE.DirectionalLight;\n\
             cascadeLights: THREE.DirectionalLight[];\n\
             splitRatios: number[];\n\
             maxDistance: number;\n\
             update: (camera: THREE.PerspectiveCamera) => void;\n\
         }}\n\n\
         export interface BoxProjectedProbeHandle {{\n\
             nodeId: number;\n\
             cubeCamera: THREE.CubeCamera;\n\
             pmremTarget: THREE.WebGLRenderTarget | null;\n\
             boxMin: THREE.Vector3;\n\
             boxMax: THREE.Vector3;\n\
             boxProjection: boolean;\n\
             bake: (renderer: THREE.WebGLRenderer, scene: THREE.Scene) => void;\n\
         }}\n\n\
         export interface MultiMeshIndirectHandle {{\n\
             nodeId: number;\n\
             mesh: THREE.InstancedMesh;\n\
             baseMatrices: Float32Array;\n\
             visibleRemap: Uint32Array;\n\
             lodDistances: number[];\n\
             useWebGpuIndirect: boolean;\n\
             cullAndCompact: (camera: THREE.PerspectiveCamera) => number;\n\
         }}\n\n\
         export interface GodotExtensionsRuntime {{\n\
             csmRigs: CsmCascadeRig[];\n\
             probes: BoxProjectedProbeHandle[];\n\
             multiMeshes: MultiMeshIndirectHandle[];\n\
             curves: Map<number, THREE.CatmullRomCurve3>;\n\
             materials: Map<number, THREE.MeshPhysicalMaterial | THREE.ShaderMaterial>;\n\
             tick: (dt: number, elapsedSeconds: number) => void;\n\
         }}\n\n"
    ));

    // Easing / transition math (all 12 Godot transitions x 4 ease directions).
    ts.push_str(
        "function evalTransition(kind: string, t: number): number {\n\
         \x20   const x = Math.max(0, Math.min(1, t));\n\
         \x20   switch (kind) {\n\
         \x20       case 'Sine': return 1 - Math.cos((x * Math.PI) / 2);\n\
         \x20       case 'Quad': return x * x;\n\
         \x20       case 'Cubic': return x * x * x;\n\
         \x20       case 'Quart': return x * x * x * x;\n\
         \x20       case 'Quint': return x * x * x * x * x;\n\
         \x20       case 'Expo': return x === 0 ? 0 : Math.pow(2, 10 * x - 10);\n\
         \x20       case 'Circ': return 1 - Math.sqrt(Math.max(0, 1 - x * x));\n\
         \x20       case 'Back': { const c1 = 1.70158; const c3 = c1 + 1; return c3 * x * x * x - c1 * x * x; }\n\
         \x20       case 'Elastic': {\n\
         \x20           if (x === 0 || x === 1) return x;\n\
         \x20           const c4 = (2 * Math.PI) / 3;\n\
         \x20           return -Math.pow(2, 10 * x - 10) * Math.sin((x * 10 - 10.75) * c4);\n\
         \x20       }\n\
         \x20       case 'Bounce': {\n\
         \x20           const bOut = (u: number) => {\n\
         \x20               const n1 = 7.5625, d1 = 2.75;\n\
         \x20               if (u < 1 / d1) return n1 * u * u;\n\
         \x20               if (u < 2 / d1) { const k = u - 1.5 / d1; return n1 * k * k + 0.75; }\n\
         \x20               if (u < 2.5 / d1) { const k = u - 2.25 / d1; return n1 * k * k + 0.9375; }\n\
         \x20               const k = u - 2.625 / d1; return n1 * k * k + 0.984375;\n\
         \x20           };\n\
         \x20           return 1 - bOut(1 - x);\n\
         \x20       }\n\
         \x20       case 'Spring': return 1 - Math.exp(-6 * x) * Math.cos(12 * x);\n\
         \x20       default: return x;\n\
         \x20   }\n\
         }\n\n\
         export function evaluateGodotEase(transition: string, ease: string, t: number): number {\n\
         \x20   const x = Math.max(0, Math.min(1, t));\n\
         \x20   switch (ease) {\n\
         \x20       case 'Out': return 1 - evalTransition(transition, 1 - x);\n\
         \x20       case 'InOut': return x < 0.5\n\
         \x20           ? 0.5 * evalTransition(transition, x * 2)\n\
         \x20           : 1 - 0.5 * evalTransition(transition, (1 - x) * 2);\n\
         \x20       case 'OutIn': return x < 0.5\n\
         \x20           ? 0.5 * (1 - evalTransition(transition, 1 - x * 2))\n\
         \x20           : 0.5 + 0.5 * evalTransition(transition, (x - 0.5) * 2);\n\
         \x20       default: return evalTransition(transition, x);\n\
         \x20   }\n\
         }\n\n\
         function applyDotProperty(target: any, path: string, value: number): void {\n\
         \x20   const segs = path.split('.');\n\
         \x20   let obj = target;\n\
         \x20   for (let i = 0; i < segs.length - 1; i++) {\n\
         \x20       if (!obj || typeof obj !== 'object') return;\n\
         \x20       obj = obj[segs[i]];\n\
         \x20   }\n\
         \x20   const leaf = segs[segs.length - 1];\n\
         \x20   if (obj && leaf in obj) obj[leaf] = value;\n\
         }\n\n\
         function readDotProperty(target: any, path: string, fallback: number): number {\n\
         \x20   const segs = path.split('.');\n\
         \x20   let obj = target;\n\
         \x20   for (const s of segs) {\n\
         \x20       if (!obj || typeof obj !== 'object') return fallback;\n\
         \x20       obj = obj[s];\n\
         \x20   }\n\
         \x20   return typeof obj === 'number' ? obj : fallback;\n\
         }\n\n",
    );

    // Emit material factories for every extracted `.gdshader` material.
    for mat in &bundle.shader_materials {
        ts.push_str(&emit_gdshader_material_factory_ts(mat));
    }

    // Main initialization & per-frame tick function.
    ts.push_str(
        "export function initGodotExtensions(\n\
         \x20   scene: THREE.Scene,\n\
         \x20   renderer: THREE.WebGLRenderer,\n\
         \x20   camera: THREE.PerspectiveCamera,\n\
         \x20   nodes: Map<number, THREE.Object3D | HTMLElement>,\n\
         \x20   signals: SignalBus,\n\
         \x20   feel: FeelStore,\n\
         ): GodotExtensionsRuntime {\n\
         \x20   void feel;\n\
         \x20   const csmRigs: CsmCascadeRig[] = [];\n\
         \x20   const probes: BoxProjectedProbeHandle[] = [];\n\
         \x20   const multiMeshes: MultiMeshIndirectHandle[] = [];\n\
         \x20   const curves = new Map<number, THREE.CatmullRomCurve3>();\n\
         \x20   const materials = new Map<number, THREE.MeshPhysicalMaterial | THREE.ShaderMaterial>();\n\
         \x20   const tickCallbacks: Array<(dt: number, elapsed: number) => void> = [];\n\n",
    );

    // 1. DirectionalLight CSM + SpotLight + PointLight
    for light in &bundle.lights {
        let color_hex = rgba_to_hex(light.color);
        let id = light.node_id;
        match &light.kind {
            GodotLightKind::DirectionalCsm {
                csm_cascades,
                shadow_max_distance,
                split_ratios,
                shadow_bias,
                shadow_normal_bias,
                ..
            } => {
                let splits_json =
                    serde_json::to_string(split_ratios).unwrap_or_else(|_| "[1]".into());
                ts.push_str(&format!(
                    "    // DirectionalLight CSM [{id}: {}] ({csm_cascades} cascades)\n\
                     \x20   {{\n\
                     \x20       const baseLight = new THREE.DirectionalLight({color_hex}, {intensity});\n\
                     \x20       baseLight.position.set({px}, {py}, {pz});\n\
                     \x20       baseLight.castShadow = {cast};\n\
                     \x20       baseLight.shadow.mapSize.set({sz}, {sz});\n\
                     \x20       baseLight.shadow.bias = {shadow_bias};\n\
                     \x20       baseLight.shadow.normalBias = {shadow_normal_bias};\n\
                     \x20       const splits = {splits_json};\n\
                     \x20       const cascadeLights: THREE.DirectionalLight[] = [baseLight];\n\
                     \x20       for (let c = 1; c < {csm_cascades}; c++) {{\n\
                     \x20           const cl = new THREE.DirectionalLight({color_hex}, 0);\n\
                     \x20           cl.castShadow = {cast};\n\
                     \x20           cl.shadow.mapSize.set({sz}, {sz});\n\
                     \x20           cl.shadow.bias = {shadow_bias};\n\
                     \x20           cl.shadow.normalBias = {shadow_normal_bias};\n\
                     \x20           scene.add(cl);\n\
                     \x20           cascadeLights.push(cl);\n\
                     \x20       }}\n\
                     \x20       scene.add(baseLight);\n\
                     \x20       const rig: CsmCascadeRig = {{\n\
                     \x20           light: baseLight,\n\
                     \x20           cascadeLights,\n\
                     \x20           splitRatios: splits,\n\
                     \x20           maxDistance: {shadow_max_distance},\n\
                     \x20           update(cam: THREE.PerspectiveCamera) {{\n\
                     \x20               let prev = cam.near;\n\
                     \x20               for (let i = 0; i < cascadeLights.length; i++) {{\n\
                     \x20                   const farDist = Math.min(cam.far, this.maxDistance) * (splits[i] ?? 1.0);\n\
                     \x20                   const span = Math.max(4.0, (farDist - prev) * 0.65);\n\
                     \x20                   const sc = cascadeLights[i].shadow.camera;\n\
                     \x20                   sc.left = -span; sc.right = span; sc.top = span; sc.bottom = -span;\n\
                     \x20                   sc.near = 0.5; sc.far = Math.max(50, farDist * 2.0);\n\
                     \x20                   sc.updateProjectionMatrix();\n\
                     \x20                   prev = farDist;\n\
                     \x20               }}\n\
                     \x20           }},\n\
                     \x20       }};\n\
                     \x20       csmRigs.push(rig);\n\
                     \x20       nodes.set({id}, baseLight);\n\
                     \x20   }}\n\n",
                    light.node_name,
                    intensity = light.intensity,
                    px = light.position[0],
                    py = light.position[1],
                    pz = light.position[2],
                    cast = light.cast_shadow,
                    sz = light.shadow_map_size,
                ));
            }
            GodotLightKind::Spot {
                range,
                angle_deg,
                penumbra,
                decay,
            } => {
                let angle_rad = angle_deg.to_radians();
                ts.push_str(&format!(
                    "    // SpotLight3D [{id}: {}]\n\
                     \x20   {{\n\
                     \x20       const sl = new THREE.SpotLight({color_hex}, {intensity}, {range}, {angle_rad}, {penumbra}, {decay});\n\
                     \x20       sl.position.set({px}, {py}, {pz});\n\
                     \x20       sl.castShadow = {cast};\n\
                     \x20       sl.shadow.mapSize.set({sz}, {sz});\n\
                     \x20       scene.add(sl);\n\
                     \x20       nodes.set({id}, sl);\n\
                     \x20   }}\n\n",
                    light.node_name,
                    intensity = light.intensity,
                    px = light.position[0],
                    py = light.position[1],
                    pz = light.position[2],
                    cast = light.cast_shadow,
                    sz = light.shadow_map_size,
                ));
            }
            GodotLightKind::Point { range, decay } => {
                ts.push_str(&format!(
                    "    // OmniLight3D [{id}: {}]\n\
                     \x20   {{\n\
                     \x20       const pl = new THREE.PointLight({color_hex}, {intensity}, {range}, {decay});\n\
                     \x20       pl.position.set({px}, {py}, {pz});\n\
                     \x20       pl.castShadow = {cast};\n\
                     \x20       pl.shadow.mapSize.set({sz}, {sz});\n\
                     \x20       scene.add(pl);\n\
                     \x20       nodes.set({id}, pl);\n\
                     \x20   }}\n\n",
                    light.node_name,
                    intensity = light.intensity,
                    px = light.position[0],
                    py = light.position[1],
                    pz = light.position[2],
                    cast = light.cast_shadow,
                    sz = light.shadow_map_size,
                ));
            }
        }
    }

    // 2. ReflectionProbes (PMREMGenerator + Box Projection)
    for probe in &bundle.reflection_probes {
        let id = probe.node_id;
        let hx = probe.size[0] * 0.5;
        let hy = probe.size[1] * 0.5;
        let hz = probe.size[2] * 0.5;
        ts.push_str(&format!(
            "    // ReflectionProbe [{id}: {}] (PMREMGenerator + box projection={box_proj})\n\
             \x20   {{\n\
             \x20       const cubeRt = new THREE.WebGLCubeRenderTarget({res}, {{ generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }});\n\
             \x20       const cubeCamera = new THREE.CubeCamera(0.1, {far_d}, cubeRt);\n\
             \x20       cubeCamera.position.set({px}, {py}, {pz});\n\
             \x20       const boxMin = new THREE.Vector3({min_x}, {min_y}, {min_z});\n\
             \x20       const boxMax = new THREE.Vector3({max_x}, {max_y}, {max_z});\n\
             \x20       scene.add(cubeCamera);\n\
             \x20       const handle: BoxProjectedProbeHandle = {{\n\
             \x20           nodeId: {id},\n\
             \x20           cubeCamera,\n\
             \x20           pmremTarget: null,\n\
             \x20           boxMin,\n\
             \x20           boxMax,\n\
             \x20           boxProjection: {box_proj},\n\
             \x20           bake(r: THREE.WebGLRenderer, s: THREE.Scene) {{\n\
             \x20               const pmrem = new THREE.PMREMGenerator(r);\n\
             \x20               cubeCamera.update(r, s);\n\
             \x20               this.pmremTarget = pmrem.fromCubemap(cubeRt.texture);\n\
             \x20               s.environment = this.pmremTarget.texture;\n\
             \x20               s.environmentIntensity = {intensity};\n\
             \x20               pmrem.dispose();\n\
             \x20           }},\n\
             \x20       }};\n\
             \x20       probes.push(handle);\n\
             \x20       nodes.set({id}, cubeCamera);\n\
             \x20   }}\n\n",
            probe.node_name,
            res = probe.resolution,
            far_d = if probe.max_distance > 1.0 { probe.max_distance } else { 500.0 },
            px = probe.position[0] + probe.origin_offset[0],
            py = probe.position[1] + probe.origin_offset[1],
            pz = probe.position[2] + probe.origin_offset[2],
            min_x = probe.position[0] - hx,
            min_y = probe.position[1] - hy,
            min_z = probe.position[2] - hz,
            max_x = probe.position[0] + hx,
            max_y = probe.position[1] + hy,
            max_z = probe.position[2] + hz,
            box_proj = probe.box_projection,
            intensity = probe.intensity,
        ));
    }

    // 3. FogVolume & FogExp2 / FogLinear
    for fog in &bundle.fogs {
        let id = fog.node_id;
        let color_hex = rgba_to_hex(fog.albedo);
        match fog.mode {
            FogExtensionMode::FogExp2 => {
                ts.push_str(&format!(
                    "    // Global FogExp2 [{id}: {}]\n\
                     \x20   scene.fog = new THREE.FogExp2({color_hex}, {density});\n\n",
                    fog.node_name,
                    density = fog.density,
                ));
            }
            FogExtensionMode::FogLinear => {
                ts.push_str(&format!(
                    "    // Global Linear Fog [{id}: {}]\n\
                     \x20   scene.fog = new THREE.Fog({color_hex}, {near}, {far});\n\n",
                    fog.node_name,
                    near = fog.near,
                    far = fog.far,
                ));
            }
            FogExtensionMode::Volume => {
                let fog_name_js = crate::js_string_literal(&fog.node_name);
                ts.push_str(&format!(
                    "    // Volumetric FogVolume [{id}: {name}] ({shape:?})\n\
                     \x20   {{\n\
                     \x20       const fogGeom = new THREE.BoxGeometry({sx}, {sy}, {sz});\n\
                     \x20       const fogMat = new THREE.ShaderMaterial({{\n\
                     \x20           transparent: true,\n\
                     \x20           depthWrite: false,\n\
                     \x20           side: THREE.BackSide,\n\
                     \x20           uniforms: {{\n\
                     \x20               uAlbedo: {{ value: new THREE.Color({color_hex}) }},\n\
                     \x20               uDensity: {{ value: {density} }},\n\
                     \x20               uEdgeFade: {{ value: {edge_fade} }},\n\
                     \x20               uAnisotropy: {{ value: {aniso} }},\n\
                     \x20           }},\n\
                     \x20           vertexShader: `varying vec3 vLocal; void main() {{ vLocal = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}`,\n\
                     \x20           fragmentShader: `uniform vec3 uAlbedo; uniform float uDensity; uniform float uEdgeFade; varying vec3 vLocal; void main() {{ float radial = clamp(1.0 - length(vLocal) * uEdgeFade, 0.0, 1.0); float alpha = 1.0 - exp(-uDensity * radial * 4.0); gl_FragColor = vec4(uAlbedo, clamp(alpha, 0.0, 0.85)); }}`,\n\
                     \x20       }});\n\
                     \x20       const fogMesh = new THREE.Mesh(fogGeom, fogMat);\n\
                     \x20       fogMesh.position.set({px}, {py}, {pz});\n\
                     \x20       fogMesh.name = {fog_name_js};\n\
                     \x20       scene.add(fogMesh);\n\
                     \x20       nodes.set({id}, fogMesh);\n\
                     \x20   }}\n\n",
                    name = fog.node_name,
                    shape = fog.shape,
                    sx = fog.size[0],
                    sy = fog.size[1],
                    sz = fog.size[2],
                    density = fog.density,
                    edge_fade = fog.edge_fade,
                    aniso = fog.anisotropy,
                    px = fog.position[0],
                    py = fog.position[1],
                    pz = fog.position[2],
                ));
            }
        }
    }

    // 4. Projected Decals (DecalGeometry)
    for decal in &bundle.decals {
        let id = decal.node_id;
        let mod_hex = rgba_to_hex(decal.modulate);
        let decal_name_js = crate::js_string_literal(&decal.node_name);
        ts.push_str(&format!(
            "    // Projected Decal [{id}: {name}] (DecalGeometry)\n\
             \x20   {{\n\
             \x20       const decalPos = new THREE.Vector3({px}, {py}, {pz});\n\
             \x20       const decalOrient = new THREE.Euler({rx}, {ry}, {rz});\n\
             \x20       const decalSize = new THREE.Vector3({sx}, {sy}, {sz});\n\
             \x20       const decalMat = new THREE.MeshStandardMaterial({{\n\
             \x20           color: {mod_hex},\n\
             \x20           transparent: true,\n\
             \x20           opacity: {alpha},\n\
             \x20           depthTest: true,\n\
             \x20           depthWrite: false,\n\
             \x20           polygonOffset: true,\n\
             \x20           polygonOffsetFactor: -4,\n\
             \x20       }});\n\
             \x20       let targetMesh: THREE.Mesh | null = null;\n\
             \x20       scene.traverse((obj) => {{ if (!targetMesh && obj instanceof THREE.Mesh) targetMesh = obj; }});\n\
             \x20       const decalGeom = targetMesh ? new DecalGeometry(targetMesh, decalPos, decalOrient, decalSize) : new THREE.BoxGeometry({sx}, {sy}, {sz});\n\
             \x20       const decalMesh = new THREE.Mesh(decalGeom, decalMat);\n\
             \x20       decalMesh.name = {decal_name_js};\n\
             \x20       decalMesh.userData.cullMask = {cull_mask};\n\
             \x20       scene.add(decalMesh);\n\
             \x20       nodes.set({id}, decalMesh);\n\
             \x20   }}\n\n",
            name = decal.node_name,
            px = decal.position[0],
            py = decal.position[1],
            pz = decal.position[2],
            rx = decal.rotation[0],
            ry = decal.rotation[1],
            rz = decal.rotation[2],
            sx = decal.size[0],
            sy = decal.size[1],
            sz = decal.size[2],
            alpha = decal.modulate[3],
            cull_mask = decal.cull_mask,
        ));
    }

    // 5. MultiMesh3D (InstancedMesh + packed 3x4 + INSTANCE_CUSTOM + WebGPU indirect culling)
    for mm in &bundle.multimeshes {
        let id = mm.node_id;
        let count = mm.instance_count.max(1);
        let lods_json =
            serde_json::to_string(&mm.lod_distances).unwrap_or_else(|_| "[45,140,400]".into());
        let instances_json = serde_json::to_string(&mm.instances).unwrap_or_else(|_| "[]".into());
        let geom_expr = match mm.mesh_primitive.as_str() {
            "sphere" => format!(
                "new THREE.SphereGeometry({}, 16, 12)",
                mm.mesh_size[0] * 0.5
            ),
            "cylinder" => format!(
                "new THREE.CylinderGeometry({}, {}, {}, 16)",
                mm.mesh_size[0] * 0.5,
                mm.mesh_size[0] * 0.5,
                mm.mesh_size[1]
            ),
            "plane" => format!(
                "new THREE.PlaneGeometry({}, {})",
                mm.mesh_size[0], mm.mesh_size[2]
            ),
            _ => format!(
                "new THREE.BoxGeometry({}, {}, {})",
                mm.mesh_size[0], mm.mesh_size[1], mm.mesh_size[2]
            ),
        };
        let use_indirect = webgpu_enabled && mm.use_webgpu_indirect;
        let mm_name_js = crate::js_string_literal(&mm.node_name);
        ts.push_str(&format!(
            "    // MultiMesh3D [{id}: {}] (InstancedMesh, count={count}, webgpuIndirect={use_indirect})\n\
             \x20   {{\n\
             \x20       const mmGeom = {geom_expr};\n\
             \x20       const mmMat = new THREE.MeshStandardMaterial({{ roughness: 0.45, metalness: 0.1 }});\n\
             \x20       const mmMesh = new THREE.InstancedMesh(mmGeom, mmMat, {count});\n\
             \x20       mmMesh.name = {mm_name_js};\n\
             \x20       mmMesh.position.set({px}, {py}, {pz});\n\
             \x20       const rawInstances: Array<{{ transform_3x4: number[]; color: number[]; custom_data: number[] }}> = {instances_json};\n\
             \x20       const customDataAttr = new Float32Array({count} * 4);\n\
             \x20       const baseMatrices = new Float32Array({count} * 16);\n\
             \x20       const m4 = new THREE.Matrix4();\n\
             \x20       const cTmp = new THREE.Color();\n\
             \x20       for (let i = 0; i < {count}; i++) {{\n\
             \x20           const rec = rawInstances[i];\n\
             \x20           if (rec) {{\n\
             \x20               const r = rec.transform_3x4;\n\
             \x20               m4.set(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], 0, 0, 0, 1);\n\
             \x20               cTmp.setRGB(rec.color[0], rec.color[1], rec.color[2]);\n\
             \x20               customDataAttr.set(rec.custom_data, i * 4);\n\
             \x20           }} else {{\n\
             \x20               m4.makeTranslation((i % 16) * 2.0, 0, Math.floor(i / 16) * 2.0);\n\
             \x20               cTmp.setRGB(1, 1, 1);\n\
             \x20           }}\n\
             \x20           mmMesh.setMatrixAt(i, m4);\n\
             \x20           mmMesh.setColorAt(i, cTmp);\n\
             \x20           m4.toArray(baseMatrices, i * 16);\n\
             \x20       }}\n\
             \x20       mmGeom.setAttribute('instanceCustom', new THREE.InstancedBufferAttribute(customDataAttr, 4));\n\
             \x20       mmMesh.instanceMatrix.needsUpdate = true;\n\
             \x20       if (mmMesh.instanceColor) mmMesh.instanceColor.needsUpdate = true;\n\
             \x20       scene.add(mmMesh);\n\
             \x20       nodes.set({id}, mmMesh);\n\
             \x20       const visibleRemap = new Uint32Array({count});\n\
             \x20       const frustum = new THREE.Frustum();\n\
             \x20       const projScreen = new THREE.Matrix4();\n\
             \x20       const sphere = new THREE.Sphere(new THREE.Vector3(), 1.5);\n\
             \x20       const handle: MultiMeshIndirectHandle = {{\n\
             \x20           nodeId: {id},\n\
             \x20           mesh: mmMesh,\n\
             \x20           baseMatrices,\n\
             \x20           visibleRemap,\n\
             \x20           lodDistances: {lods_json},\n\
             \x20           useWebGpuIndirect: {use_indirect},\n\
             \x20           cullAndCompact(cam: THREE.PerspectiveCamera): number {{\n\
             \x20               projScreen.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);\n\
             \x20               frustum.setFromProjectionMatrix(projScreen);\n\
             \x20               const maxDist = this.lodDistances[this.lodDistances.length - 1] ?? 400;\n\
             \x20               let visible = 0;\n\
             \x20               for (let i = 0; i < {count}; i++) {{\n\
             \x20                   const off = i * 16;\n\
             \x20                   sphere.center.set(baseMatrices[off + 12], baseMatrices[off + 13], baseMatrices[off + 14]);\n\
             \x20                   if (sphere.center.distanceTo(cam.position) <= maxDist && frustum.intersectsSphere(sphere)) {{\n\
             \x20                       visibleRemap[visible] = i;\n\
             \x20                       m4.fromArray(baseMatrices, off);\n\
             \x20                       mmMesh.setMatrixAt(visible, m4);\n\
             \x20                       visible++;\n\
             \x20                   }}\n\
             \x20               }}\n\
             \x20               mmMesh.count = visible;\n\
             \x20               mmMesh.instanceMatrix.needsUpdate = true;\n\
             \x20               return visible;\n\
             \x20           }},\n\
             \x20       }};\n\
             \x20       multiMeshes.push(handle);\n\
             \x20   }}\n\n",
            mm.node_name,
            px = mm.position[0],
            py = mm.position[1],
            pz = mm.position[2],
        ));
    }

    // 6. GPUParticles3D runtime
    for p in &bundle.particles {
        let id = p.node_id;
        let c_start = rgba_to_hex(p.color_start);
        let p_name_js = crate::js_string_literal(&p.node_name);
        ts.push_str(&format!(
            "    // GPUParticles3D [{id}: {name}] (amount={amount}, lifetime={lifetime}s)\n\
             \x20   {{\n\
             \x20       const count = {amount};\n\
             \x20       const positions = new Float32Array(count * 3);\n\
             \x20       const velocities = new Float32Array(count * 3);\n\
             \x20       const ages = new Float32Array(count);\n\
             \x20       for (let i = 0; i < count; i++) {{\n\
             \x20           ages[i] = (i / count) * {lifetime};\n\
             \x20           velocities[i * 3] = {dx} * {vmin};\n\
             \x20           velocities[i * 3 + 1] = {dy} * {vmax};\n\
             \x20           velocities[i * 3 + 2] = {dz} * {vmin};\n\
             \x20       }}\n\
             \x20       const pGeom = new THREE.BufferGeometry();\n\
             \x20       pGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));\n\
             \x20       const pMat = new THREE.PointsMaterial({{ color: {c_start}, size: {scale_max}, transparent: true }});\n\
             \x20       const pPoints = new THREE.Points(pGeom, pMat);\n\
             \x20       pPoints.position.set({px}, {py}, {pz});\n\
             \x20       pPoints.name = {p_name_js};\n\
             \x20       scene.add(pPoints);\n\
             \x20       nodes.set({id}, pPoints);\n\
             \x20       tickCallbacks.push((dt: number) => {{\n\
             \x20           if (!{emitting}) return;\n\
             \x20           for (let i = 0; i < count; i++) {{\n\
             \x20               ages[i] += dt;\n\
             \x20               if (ages[i] >= {lifetime}) {{\n\
             \x20                   ages[i] = 0;\n\
             \x20                   positions[i * 3] = 0; positions[i * 3 + 1] = 0; positions[i * 3 + 2] = 0;\n\
             \x20                   velocities[i * 3] = {dx} * {vmin};\n\
             \x20                   velocities[i * 3 + 1] = {dy} * {vmax};\n\
             \x20                   velocities[i * 3 + 2] = {dz} * {vmin};\n\
             \x20               }}\n\
             \x20               velocities[i * 3] += {gx} * dt;\n\
             \x20               velocities[i * 3 + 1] += {gy} * dt;\n\
             \x20               velocities[i * 3 + 2] += {gz} * dt;\n\
             \x20               positions[i * 3] += velocities[i * 3] * dt;\n\
             \x20               positions[i * 3 + 1] += velocities[i * 3 + 1] * dt;\n\
             \x20               positions[i * 3 + 2] += velocities[i * 3 + 2] * dt;\n\
             \x20           }}\n\
             \x20           (pGeom.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;\n\
             \x20       }});\n\
             \x20   }}\n\n",
            name = p.node_name,
            amount = p.amount,
            lifetime = p.lifetime,
            dx = p.direction[0],
            dy = p.direction[1],
            dz = p.direction[2],
            vmin = p.initial_velocity_min,
            vmax = p.initial_velocity_max,
            scale_max = p.scale_max,
            px = p.position[0],
            py = p.position[1],
            pz = p.position[2],
            emitting = p.emitting,
            gx = p.gravity[0],
            gy = p.gravity[1],
            gz = p.gravity[2],
        ));
    }

    // 7. Curve3D (CatmullRomCurve3) + PathFollow3D
    for curve in &bundle.curves {
        let id = curve.node_id;
        let pts_ts: Vec<String> = curve
            .points
            .iter()
            .map(|pt| {
                format!(
                    "new THREE.Vector3({}, {}, {})",
                    pt.position[0], pt.position[1], pt.position[2]
                )
            })
            .collect();
        let pts_list = if pts_ts.is_empty() {
            "new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -10)".to_string()
        } else {
            pts_ts.join(", ")
        };
        let curve_type_js = crate::js_string_literal(&curve.curve_type);
        ts.push_str(&format!(
            "    // Curve3D / Path3D [{id}: {name}]\n\
             \x20   curves.set({id}, new THREE.CatmullRomCurve3([{pts_list}], {closed}, {curve_type_js}));\n\n",
            name = curve.node_name,
            closed = curve.closed,
        ));
    }

    for pf in &bundle.path_followers {
        let id = pf.node_id;
        let path_id = pf.path_node_id.unwrap_or(0);
        let pf_name_js = crate::js_string_literal(&pf.node_name);
        ts.push_str(&format!(
            "    // PathFollow3D [{id}: {}] -> Curve3D [{path_id}]\n\
             \x20   {{\n\
             \x20       const curve = curves.get({path_id});\n\
             \x20       const follower = (nodes.get({id}) as THREE.Object3D | undefined) ?? new THREE.Group();\n\
             \x20       follower.name = {pf_name_js};\n\
             \x20       if (!nodes.has({id})) {{ scene.add(follower); nodes.set({id}, follower); }}\n\
             \x20       let ratio = {ratio};\n\
             \x20       const lookTarget = new THREE.Vector3();\n\
             \x20       if (curve) {{\n\
             \x20           const length = Math.max(curve.getLength(), 1e-4);\n\
             \x20           tickCallbacks.push((dt: number) => {{\n\
             \x20               ratio += ({speed} * dt) / length;\n\
             \x20               ratio = {loop_path} ? ((ratio % 1) + 1) % 1 : Math.min(1, Math.max(0, ratio));\n\
             \x20               const pt = curve.getPointAt(ratio);\n\
             \x20               const tangent = curve.getTangentAt(ratio);\n\
             \x20               follower.position.copy(pt);\n\
             \x20               follower.position.x += {h_off};\n\
             \x20               follower.position.y += {v_off};\n\
             \x20               if ({orient}) {{\n\
             \x20                   lookTarget.copy(follower.position).add(tangent);\n\
             \x20                   follower.lookAt(lookTarget);\n\
             \x20               }}\n\
             \x20           }});\n\
             \x20       }}\n\
             \x20   }}\n\n",
            pf.node_name,
            ratio = pf.progress_ratio,
            speed = pf.speed,
            loop_path = pf.loop_path,
            h_off = pf.h_offset,
            v_off = pf.v_offset,
            orient = !matches!(pf.rotation_mode, PathFollowRotationMode::None),
        ));
    }

    // 8. Wire .gdshader materials onto their target meshes
    for mat in &bundle.shader_materials {
        let id = mat.node_id;
        ts.push_str(&format!(
            "    // Bind .gdshader material [{id}: {}]\n\
             \x20   {{\n\
             \x20       const mat = createGdShaderMaterial_{id}();\n\
             \x20       materials.set({id}, mat);\n\
             \x20       const host = nodes.get({id});\n\
             \x20       if (host && host instanceof THREE.Mesh) {{ host.material = mat; }}\n\
             \x20   }}\n\n",
            mat.node_name
        ));
    }

    // 9. Tween Timelines
    for tw in &bundle.tweens {
        let id = tw.node_id;
        let steps_json = serde_json::to_string(&tw.steps).unwrap_or_else(|_| "[]".into());
        ts.push_str(&format!(
            "    // Tween Timeline [{id}: {}] (loops={loops}, speedScale={speed})\n\
             \x20   {{\n\
             \x20       const steps: any[] = {steps_json};\n\
             \x20       let stepIndex = 0;\n\
             \x20       let stepElapsed = 0;\n\
             \x20       let startVal: number | null = null;\n\
             \x20       let remainingLoops = {loops};\n\
             \x20       let active = {autostart};\n\
             \x20       tickCallbacks.push((dt: number) => {{\n\
             \x20           if (!active || steps.length === 0) return;\n\
             \x20           const step = steps[stepIndex];\n\
             \x20           if (!step) return;\n\
             \x20           stepElapsed += dt * {speed};\n\
             \x20           if (step.Property) {{\n\
             \x20               const p = step.Property;\n\
             \x20               const target = nodes.get(p.target_node_id);\n\
             \x20               if (stepElapsed < p.delay) return;\n\
             \x20               if (startVal === null) startVal = p.from ?? readDotProperty(target, p.property_path, 0);\n\
             \x20               const u = p.duration > 0 ? Math.min(1, (stepElapsed - p.delay) / p.duration) : 1;\n\
             \x20               const k = evaluateGodotEase(p.transition, p.ease, u);\n\
             \x20               applyDotProperty(target, p.property_path, startVal + (p.to - startVal) * k);\n\
             \x20               if (u >= 1) {{ stepIndex++; stepElapsed = 0; startVal = null; }}\n\
             \x20           }} else if (step.Interval) {{\n\
             \x20               if (stepElapsed >= step.Interval.duration) {{ stepIndex++; stepElapsed = 0; }}\n\
             \x20           }} else if (step.Callback) {{\n\
             \x20               signals.emit(step.Callback.target_node_id, step.Callback.method_name);\n\
             \x20               stepIndex++; stepElapsed = 0;\n\
             \x20           }}\n\
             \x20           if (stepIndex >= steps.length) {{\n\
             \x20               if (remainingLoops === -1 || remainingLoops > 1) {{\n\
             \x20                   if (remainingLoops > 1) remainingLoops--;\n\
             \x20                   stepIndex = 0; stepElapsed = 0; startVal = null;\n\
             \x20               }} else {{\n\
             \x20                   active = false;\n\
             \x20               }}\n\
             \x20           }}\n\
             \x20       }});\n\
             \x20   }}\n\n",
            tw.node_name,
            loops = tw.loops,
            speed = tw.speed_scale,
            autostart = tw.autostart,
        ));
    }

    ts.push_str(
        "    for (const p of probes) p.bake(renderer, scene);\n\n\
         \x20   return {\n\
         \x20       csmRigs,\n\
         \x20       probes,\n\
         \x20       multiMeshes,\n\
         \x20       curves,\n\
         \x20       materials,\n\
         \x20       tick(dt: number, elapsedSeconds: number) {\n\
         \x20           for (const rig of csmRigs) rig.update(camera);\n\
         \x20           for (const mm of multiMeshes) mm.cullAndCompact(camera);\n\
         \x20           for (const cb of tickCallbacks) cb(dt, elapsedSeconds);\n\
         \x20       },\n\
         \x20   };\n\
         }\n",
    );

    ts
}

fn emit_gdshader_material_factory_ts(mat: &GdShaderMaterialSpec) -> String {
    let id = mat.node_id;
    let color_hex = rgba_to_hex(mat.base_color);
    let emissive_hex = rgba_to_hex([mat.emissive[0], mat.emissive[1], mat.emissive[2], 1.0]);
    let side = if mat.double_sided {
        "THREE.DoubleSide"
    } else {
        "THREE.FrontSide"
    };

    match mat.target_material {
        ThreeMaterialTarget::MeshPhysicalMaterial => {
            let alpha_test = mat.alpha_scissor.unwrap_or(0.0);
            format!(
                "export function createGdShaderMaterial_{id}(): THREE.MeshPhysicalMaterial {{\n\
                 \x20   return new THREE.MeshPhysicalMaterial({{\n\
                 \x20       color: {color_hex},\n\
                 \x20       roughness: {rough},\n\
                 \x20       metalness: {metal},\n\
                 \x20       clearcoat: {clearcoat},\n\
                 \x20       transmission: {transmission},\n\
                 \x20       ior: {ior},\n\
                 \x20       emissive: {emissive_hex},\n\
                 \x20       emissiveIntensity: {emissive_intensity},\n\
                 \x20       transparent: {transparent},\n\
                 \x20       opacity: {alpha},\n\
                 \x20       alphaTest: {alpha_test},\n\
                 \x20       side: {side},\n\
                 \x20       wireframe: {wireframe},\n\
                 \x20       blending: {blending},\n\
                 \x20   }});\n\
                 }}\n\n",
                rough = mat.roughness,
                metal = mat.metalness,
                clearcoat = mat.clearcoat,
                transmission = mat.transmission,
                ior = mat.ior,
                emissive_intensity = mat.emissive_intensity,
                transparent = mat.transparent,
                alpha = mat.base_color[3],
                wireframe = mat.wireframe,
                blending = mat.blending,
            )
        }
        ThreeMaterialTarget::ShaderMaterial => {
            let mut uniform_entries = Vec::new();
            let mut glsl_decls = Vec::new();
            for u in &mat.uniforms {
                let (js_val, glsl_ty) = match u.kind {
                    GdShaderUniformKind::Float => (
                        u.default_expr
                            .as_deref()
                            .and_then(parse_scalar_literal)
                            .unwrap_or(0.0)
                            .to_string(),
                        "float",
                    ),
                    GdShaderUniformKind::Int | GdShaderUniformKind::Uint => (
                        (u.default_expr
                            .as_deref()
                            .and_then(parse_scalar_literal)
                            .unwrap_or(0.0) as i64)
                            .to_string(),
                        "int",
                    ),
                    GdShaderUniformKind::Bool => (
                        if u.default_expr.as_deref() == Some("true") {
                            "true".to_string()
                        } else {
                            "false".to_string()
                        },
                        "bool",
                    ),
                    GdShaderUniformKind::Vec2 => ("new THREE.Vector2(0, 0)".into(), "vec2"),
                    GdShaderUniformKind::Vec3 => ("new THREE.Vector3(1, 1, 1)".into(), "vec3"),
                    GdShaderUniformKind::Vec4 => {
                        if u.is_source_color {
                            let rgba = u
                                .default_expr
                                .as_deref()
                                .and_then(parse_vec4_or_vec3_literal)
                                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                            (
                                format!(
                                    "new THREE.Vector4({}, {}, {}, {})",
                                    rgba[0], rgba[1], rgba[2], rgba[3]
                                ),
                                "vec4",
                            )
                        } else {
                            ("new THREE.Vector4(0, 0, 0, 1)".into(), "vec4")
                        }
                    }
                    GdShaderUniformKind::Mat3 => ("new THREE.Matrix3()".into(), "mat3"),
                    GdShaderUniformKind::Mat4 => ("new THREE.Matrix4()".into(), "mat4"),
                    GdShaderUniformKind::Sampler2D => ("null".into(), "sampler2D"),
                    GdShaderUniformKind::SamplerCube => ("null".into(), "samplerCube"),
                };
                uniform_entries.push(format!("            {}: {{ value: {js_val} }},", u.name));
                glsl_decls.push(format!("uniform {glsl_ty} {};", u.name));
            }
            let uniforms_block = uniform_entries.join("\n");
            let glsl_header = glsl_decls.join("\\n");
            format!(
                "export function createGdShaderMaterial_{id}(): THREE.ShaderMaterial {{\n\
                 \x20   return new THREE.ShaderMaterial({{\n\
                 \x20       uniforms: {{\n\
                 \x20           uTime: {{ value: 0.0 }},\n\
                 \x20           uBaseColor: {{ value: new THREE.Color({color_hex}) }},\n\
                 {uniforms_block}\n\
                 \x20       }},\n\
                 \x20       transparent: {transparent},\n\
                 \x20       side: {side},\n\
                 \x20       wireframe: {wireframe},\n\
                 \x20       blending: {blending},\n\
                 \x20       vertexShader: `varying vec2 vUv; varying vec3 vNormal; void main() {{ vUv = uv; vNormal = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}`,\n\
                 \x20       fragmentShader: `{glsl_header}\\nuniform vec3 uBaseColor; varying vec2 vUv; varying vec3 vNormal; void main() {{ float ndl = max(dot(normalize(vNormal), normalize(vec3(0.4, 0.8, 0.3))), 0.25); gl_FragColor = vec4(uBaseColor * ndl, {alpha}); }}`,\n\
                 \x20   }});\n\
                 }}\n\n",
                transparent = mat.transparent,
                wireframe = mat.wireframe,
                blending = mat.blending,
                alpha = mat.base_color[3],
            )
        }
    }
}

/// Compile an `IrScene` into a complete Three.js + Vite + TypeScript project bundle with
/// `src/godot_extensions.ts` automatically generated and wired into `src/main.ts`.
pub fn compile_ir_with_godot_extensions_to_threejs_project(
    scene: &IrScene,
    gd_scripts: &BTreeMap<NodeId, String>,
    ts_scripts: &BTreeMap<NodeId, String>,
    opts: &ThreeJsExportOptions,
) -> Result<ThreeJsProjectBundle, ThreeJsError> {
    let mut bundle = compile_ir_to_threejs_project(scene, gd_scripts, ts_scripts, opts)?;
    let ext_bundle = extract_godot_extensions_from_scene(scene);
    if !ext_bundle.is_empty() {
        let ext_ts = generate_godot_extensions_ts(&ext_bundle, opts.render_backend());
        bundle
            .files
            .insert("src/godot_extensions.ts".into(), ext_ts);
        if let Some(main_ts) = bundle.files.get_mut("src/main.ts") {
            let wired = main_ts
                .replace(
                    "import { ParametricPolyamourController } from './polyamour_runtime';",
                    "import { ParametricPolyamourController } from './polyamour_runtime';\nimport { initGodotExtensions } from './godot_extensions';",
                )
                .replace(
                    "const polyamour = ParametricPolyamourController.initRuntime(scene, nodes);",
                    "const polyamour = ParametricPolyamourController.initRuntime(scene, nodes);\n            const godotExtensions = initGodotExtensions(scene, renderer, camera, nodes, signalBus, feelStore);",
                )
                .replace(
                    "polyamour.tick(frameDelta, currentTime / 1000.0);",
                    "polyamour.tick(frameDelta, currentTime / 1000.0);\n                godotExtensions.tick(frameDelta, currentTime / 1000.0);",
                );
            *main_ts = wired;
        }
    }
    Ok(bundle)
}

// ============================================================================
// 5. Lossless Bidirectional Three.js JSON & glTF 2.0 Importer / Exporter
// ============================================================================

/// Export an `IrScene` to a lossless Three.js `Object3D.toJSON()` document enriched with
/// Godot 4 extension metadata (`EXT_foreplay_godot`, `InstancedMesh`, `FogExp2`, CSM, probes,
/// decals, particles, curves, `.gdshader` materials, and tweens).
#[must_use]
pub fn export_ir_with_extensions_to_threejs_json(scene: &IrScene) -> String {
    let base_json = export_ir_to_threejs_json(scene);
    let mut doc: Value = serde_json::from_str(&base_json).unwrap_or_else(|_| json!({}));
    let ext = extract_godot_extensions_from_scene(scene);

    if let Some(obj) = doc.get_mut("object").and_then(Value::as_object_mut) {
        if let Some(fog) = ext.fogs.iter().find(|f| {
            matches!(
                f.mode,
                FogExtensionMode::FogExp2 | FogExtensionMode::FogLinear
            )
        }) {
            let fog_color = rgba_to_u32(fog.albedo);
            obj.insert(
                "fog".into(),
                match fog.mode {
                    FogExtensionMode::FogExp2 => json!({
                        "type": "FogExp2",
                        "color": fog_color,
                        "density": fog.density,
                    }),
                    _ => json!({
                        "type": "Fog",
                        "color": fog_color,
                        "near": fog.near,
                        "far": fog.far,
                    }),
                },
            );
        }

        if let Some(user_data) = obj.get_mut("userData").and_then(Value::as_object_mut) {
            user_data.insert(
                "EXT_foreplay_godot".into(),
                serde_json::to_value(&ext).unwrap_or(Value::Null),
            );
        }
    }

    serde_json::to_string_pretty(&doc).unwrap_or(base_json)
}

/// Export an `IrScene` to a standards-compliant glTF 2.0 `.gltf` JSON document supporting
/// `KHR_lights_punctual`, `EXT_mesh_gpu_instancing`, PBR extensions, and lossless `extras.foreplay`.
#[must_use]
pub fn export_ir_to_gltf_json(scene: &IrScene) -> String {
    let sorted = sort_nodes_parent_first(scene);
    let mut node_index_by_id: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (idx, n) in sorted.iter().enumerate() {
        node_index_by_id.insert(n.id, idx);
    }

    let mut children_by_parent: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
    let mut root_indices = Vec::new();
    for (idx, n) in sorted.iter().enumerate() {
        if let Some(p) = n.parent
            && node_index_by_id.contains_key(&p)
        {
            children_by_parent.entry(p).or_default().push(idx);
        } else {
            root_indices.push(idx);
        }
    }

    let ext_bundle = extract_godot_extensions_from_scene(scene);
    let mut khr_lights = Vec::new();
    let mut light_idx_by_node: BTreeMap<u32, usize> = BTreeMap::new();
    for light in &ext_bundle.lights {
        let light_idx = khr_lights.len();
        light_idx_by_node.insert(light.node_id, light_idx);
        let color = [light.color[0], light.color[1], light.color[2]];
        let entry = match &light.kind {
            GodotLightKind::DirectionalCsm {
                csm_cascades,
                shadow_max_distance,
                cascade_lambda,
                split_ratios,
                ..
            } => json!({
                "name": light.node_name,
                "type": "directional",
                "color": color,
                "intensity": light.intensity,
                "extras": {
                    "csm_cascades": csm_cascades,
                    "shadow_max_distance": shadow_max_distance,
                    "cascade_lambda": cascade_lambda,
                    "csm_split_ratios": split_ratios,
                    "shadow_map_size": light.shadow_map_size,
                    "cast_shadow": light.cast_shadow,
                }
            }),
            GodotLightKind::Spot {
                range,
                angle_deg,
                penumbra,
                ..
            } => {
                let outer = angle_deg.to_radians();
                let inner = (outer * (1.0 - penumbra.clamp(0.0, 0.99))).max(0.0);
                json!({
                    "name": light.node_name,
                    "type": "spot",
                    "color": color,
                    "intensity": light.intensity,
                    "range": range,
                    "spot": {
                        "innerConeAngle": inner,
                        "outerConeAngle": outer,
                    }
                })
            }
            GodotLightKind::Point { range, .. } => json!({
                "name": light.node_name,
                "type": "point",
                "color": color,
                "intensity": light.intensity,
                "range": range,
            }),
        };
        khr_lights.push(entry);
    }

    let multimesh_by_node: BTreeMap<u32, &MultiMesh3DSpec> = ext_bundle
        .multimeshes
        .iter()
        .map(|m| (m.node_id, m))
        .collect();

    let mut gltf_materials = Vec::new();
    let mut mat_idx_by_node: BTreeMap<u32, usize> = BTreeMap::new();
    let mut extensions_used: BTreeSet<&'static str> = BTreeSet::new();

    for mat in &ext_bundle.shader_materials {
        let idx = gltf_materials.len();
        mat_idx_by_node.insert(mat.node_id, idx);
        let mut mat_ext = serde_json::Map::new();
        if mat.clearcoat > 0.0 {
            extensions_used.insert("KHR_materials_clearcoat");
            mat_ext.insert(
                "KHR_materials_clearcoat".into(),
                json!({ "clearcoatFactor": mat.clearcoat }),
            );
        }
        if mat.transmission > 0.0 {
            extensions_used.insert("KHR_materials_transmission");
            mat_ext.insert(
                "KHR_materials_transmission".into(),
                json!({ "transmissionFactor": mat.transmission }),
            );
        }
        if (mat.ior - 1.5).abs() > 1e-4 {
            extensions_used.insert("KHR_materials_ior");
            mat_ext.insert("KHR_materials_ior".into(), json!({ "ior": mat.ior }));
        }
        let mut m = json!({
            "name": format!("{}_mat", mat.node_name),
            "pbrMetallicRoughness": {
                "baseColorFactor": mat.base_color,
                "metallicFactor": mat.metalness,
                "roughnessFactor": mat.roughness,
            },
            "emissiveFactor": mat.emissive,
            "doubleSided": mat.double_sided,
            "alphaMode": if mat.alpha_scissor.is_some() {
                "MASK"
            } else if mat.transparent {
                "BLEND"
            } else {
                "OPAQUE"
            },
            "extras": {
                "gdshader_source": mat.source_gdshader,
            }
        });
        if let Some(cutoff) = mat.alpha_scissor {
            m["alphaCutoff"] = json!(cutoff);
        }
        if !mat_ext.is_empty() {
            m["extensions"] = Value::Object(mat_ext);
        }
        gltf_materials.push(m);
    }

    if !khr_lights.is_empty() {
        extensions_used.insert("KHR_lights_punctual");
    }
    if !multimesh_by_node.is_empty() {
        extensions_used.insert("EXT_mesh_gpu_instancing");
    }

    let mut gltf_nodes = Vec::with_capacity(sorted.len());
    for node in &sorted {
        let pos = get_vec3(&node.properties, "position", [0.0, 0.0, 0.0]);
        let scale = get_vec3(&node.properties, "scale", [1.0, 1.0, 1.0]);
        let quat = if let Some(IrValue::Quat(q)) = node.properties.get("quaternion") {
            *q
        } else if let Some(IrValue::Vec3(r)) = node.properties.get("rotation") {
            let q = Quat::from_euler(EulerRot::XYZ, r[0], r[1], r[2]);
            [q.x, q.y, q.z, q.w]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };

        let mut gltf_node = json!({
            "name": node.name,
            "translation": pos,
            "rotation": quat,
            "scale": scale,
            "extras": {
                "foreplay": {
                    "id": { "index": node.id.index, "generation": node.id.generation.get() },
                    "class_name": node.class_name,
                    "groups": node.groups,
                    "properties": node.properties,
                }
            }
        });

        if let Some(children) = children_by_parent.get(&node.id)
            && !children.is_empty()
        {
            gltf_node["children"] = json!(children);
        }

        let mut node_ext = serde_json::Map::new();
        if let Some(&l_idx) = light_idx_by_node.get(&node.id.index) {
            node_ext.insert("KHR_lights_punctual".into(), json!({ "light": l_idx }));
        }
        if let Some(mm) = multimesh_by_node.get(&node.id.index) {
            node_ext.insert(
                "EXT_mesh_gpu_instancing".into(),
                json!({
                    "attributes": {
                        "TRANSLATION": 0,
                        "ROTATION": 1,
                        "SCALE": 2
                    },
                    "extras": {
                        "foreplay_multimesh": mm
                    }
                }),
            );
        }
        if let Some(&m_idx) = mat_idx_by_node.get(&node.id.index) {
            gltf_node["extras"]["foreplay"]["material_index"] = json!(m_idx);
        }
        if !node_ext.is_empty() {
            gltf_node["extensions"] = Value::Object(node_ext);
        }

        gltf_nodes.push(gltf_node);
    }

    let mut root = json!({
        "asset": {
            "version": "2.0",
            "generator": "Foreplay ThreeJs glTF Extension Exporter"
        },
        "scene": 0,
        "scenes": [{
            "name": scene.name,
            "nodes": root_indices,
            "extras": {
                "foreplay": {
                    "feel_overrides": scene.feel_overrides,
                    "connections": scene.connections,
                    "extensions_bundle": ext_bundle
                }
            }
        }],
        "nodes": gltf_nodes,
        "materials": gltf_materials,
    });

    if !extensions_used.is_empty() {
        root["extensionsUsed"] = json!(extensions_used.into_iter().collect::<Vec<_>>());
    }
    if !khr_lights.is_empty() {
        root["extensions"] = json!({
            "KHR_lights_punctual": {
                "lights": khr_lights
            }
        });
    }

    serde_json::to_string_pretty(&root).unwrap_or_else(|_| "{}".into())
}

/// Lossless importer handling BOTH glTF 2.0 `.gltf` JSON documents (with `KHR_lights_punctual`,
/// `EXT_mesh_gpu_instancing`, PBR materials, and `extras.foreplay`) AND Three.js `Object3D.toJSON()`
/// / `3jse.scene.json` documents (with `FogExp2`/`Fog`, `InstancedMesh`, `Points`, CSM, etc.).
pub fn import_threejs_or_gltf_to_ir(json_str: &str) -> Result<IrScene, ThreeJsError> {
    crate::validate_json_nesting_depth(json_str, crate::MAX_JSON_NESTING_DEPTH)?;
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| ThreeJsError::InvalidScene(format!("Invalid JSON document: {e}")))?;

    // Detect glTF 2.0 document by `asset.version` + `nodes` array.
    if root.get("asset").and_then(|a| a.get("version")).is_some()
        && root.get("nodes").and_then(Value::as_array).is_some()
    {
        return import_gltf_document(&root);
    }

    // Standard Three.js / 3JSE scene import, then enrich with Three.js extension fields (fog, etc.).
    let mut scene = import_threejs_json_to_ir(json_str)?;

    if let Some(obj) = root.get("object")
        && let Some(fog_val) = obj.get("fog").and_then(Value::as_object)
    {
        let already_has_fog = scene
            .nodes
            .values()
            .any(|n| n.class_name == "FogVolume" || n.class_name == "WorldEnvironment");
        if !already_has_fog {
            let mut id_alloc =
                crate::NodeIdAllocator::from_existing(scene.nodes.keys().copied());
            let fog_id = id_alloc.alloc_fresh()?;
            let mut props = BTreeMap::new();
            props.insert("fog_enabled".into(), IrValue::Bool(true));
            let fog_type = fog_val
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("FogExp2");
            if fog_type == "FogExp2" {
                props.insert("fog_mode".into(), IrValue::String("exp2".into()));
                if let Some(d) = fog_val.get("density").and_then(Value::as_f64) {
                    props.insert("density".into(), IrValue::F64(d));
                }
            } else {
                props.insert("fog_mode".into(), IrValue::String("linear".into()));
                if let Some(near) = fog_val.get("near").and_then(Value::as_f64) {
                    props.insert("fog_near".into(), IrValue::F64(near));
                }
                if let Some(far) = fog_val.get("far").and_then(Value::as_f64) {
                    props.insert("fog_far".into(), IrValue::F64(far));
                }
            }
            if let Some(c_u32) = fog_val.get("color").and_then(Value::as_u64) {
                props.insert("albedo".into(), IrValue::Color(u32_to_rgba(c_u32 as u32)));
            }
            scene.nodes.insert(
                fog_id,
                IrNode {
                    id: fog_id,
                    name: "WorldEnvironment".into(),
                    class_name: "WorldEnvironment".into(),
                    parent: None,
                    instance_scene: None,
                    properties: props,
                    groups: vec!["environment".into()],
                },
            );
        }
    }

    Ok(scene)
}

fn import_gltf_document(root: &Value) -> Result<IrScene, ThreeJsError> {
    let scenes_arr = root.get("scenes").and_then(Value::as_array);
    let active_scene_idx = root.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
    let scene_entry = scenes_arr.and_then(|arr| arr.get(active_scene_idx));

    let scene_name = scene_entry
        .and_then(|s| s.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("GltfImportedScene")
        .to_string();

    let mut scene = IrScene::new(scene_name);

    if let Some(fp) = scene_entry
        .and_then(|s| s.get("extras"))
        .and_then(|e| e.get("foreplay"))
    {
        if let Some(overrides) = fp.get("feel_overrides").and_then(Value::as_object) {
            for (k, v) in overrides {
                if let Some(f) = v.as_f64() {
                    scene.feel_overrides.insert(k.clone(), f);
                }
            }
        }
        if let Some(conns) = fp.get("connections").and_then(Value::as_array) {
            for c in conns {
                if let Ok(conn) = serde_json::from_value(c.clone()) {
                    scene.connections.push(conn);
                }
            }
        }
    }

    let khr_lights = root
        .get("extensions")
        .and_then(|e| e.get("KHR_lights_punctual"))
        .and_then(|k| k.get("lights"))
        .and_then(Value::as_array);

    let gltf_materials = root.get("materials").and_then(Value::as_array);
    let gltf_nodes = root
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| ThreeJsError::InvalidScene("glTF missing 'nodes' array".into()))?;

    // First pass: assign NodeIds and parent relationships from glTF `children` indices.
    let mut node_ids: Vec<NodeId> = Vec::with_capacity(gltf_nodes.len());
    let mut parent_by_gltf_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut id_alloc = crate::NodeIdAllocator::new();

    for (idx, n_val) in gltf_nodes.iter().enumerate() {
        let explicit_id = n_val
            .get("extras")
            .and_then(|e| e.get("foreplay"))
            .and_then(|f| f.get("id"))
            .and_then(|id_obj| {
                let i = u32::try_from(id_obj.get("index")?.as_u64()?).ok()?;
                let g = u32::try_from(
                    id_obj
                        .get("generation")
                        .and_then(Value::as_u64)
                        .unwrap_or(1),
                )
                .ok()?;
                NodeId::new(i, g)
            });
        let nid = if let Some(explicit) = explicit_id {
            id_alloc.register_explicit(explicit);
            explicit
        } else {
            id_alloc.alloc_fresh()?
        };
        node_ids.push(nid);

        if let Some(children) = n_val.get("children").and_then(Value::as_array) {
            for child_v in children {
                if let Some(c_idx) = child_v
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&c| c < gltf_nodes.len())
                {
                    parent_by_gltf_idx.insert(c_idx, idx);
                }
            }
        }
    }

    // Second pass: construct IrNode with TRS/matrix, KHR_lights_punctual, EXT_mesh_gpu_instancing, materials.
    for (idx, n_val) in gltf_nodes.iter().enumerate() {
        let node_id = node_ids[idx];
        let parent = parent_by_gltf_idx.get(&idx).map(|&p_idx| node_ids[p_idx]);
        let name = n_val
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("GltfNode_{idx}"));

        let fp_meta = n_val.get("extras").and_then(|e| e.get("foreplay"));
        let mut properties = BTreeMap::new();
        if let Some(props_obj) = fp_meta
            .and_then(|f| f.get("properties"))
            .and_then(Value::as_object)
        {
            for (k, v) in props_obj {
                if let Ok(ir_v) = serde_json::from_value::<IrValue>(v.clone()) {
                    properties.insert(k.clone(), ir_v);
                }
            }
        }

        // Transform from glTF `matrix` or `translation`/`rotation`/`scale`.
        if let Some(mat_arr) = n_val.get("matrix").and_then(Value::as_array)
            && mat_arr.len() == 16
        {
            let mut cols = [0.0_f32; 16];
            for (c_i, v) in mat_arr.iter().enumerate() {
                cols[c_i] = v.as_f64().unwrap_or(0.0) as f32;
            }
            let (t, r, s) = decompose_cols_matrix(&cols)?;
            properties.insert("position".into(), IrValue::Vec3([t.x, t.y, t.z]));
            properties.insert("quaternion".into(), IrValue::Quat([r.x, r.y, r.z, r.w]));
            properties.insert("scale".into(), IrValue::Vec3([s.x, s.y, s.z]));
        } else {
            if let Some(t) = parse_f32_3(n_val.get("translation")) {
                properties
                    .entry("position".into())
                    .or_insert(IrValue::Vec3(t));
            }
            if let Some(q) = parse_f32_4(n_val.get("rotation")) {
                properties
                    .entry("quaternion".into())
                    .or_insert(IrValue::Quat(q));
            }
            if let Some(s) = parse_f32_3(n_val.get("scale")) {
                properties.entry("scale".into()).or_insert(IrValue::Vec3(s));
            }
        }

        let mut inferred_class = if n_val.get("mesh").is_some() {
            "MeshInstance3D".to_string()
        } else if n_val.get("camera").is_some() {
            "Camera3D".to_string()
        } else {
            "Node3D".to_string()
        };

        // KHR_lights_punctual import
        if let Some(light_idx) = n_val
            .get("extensions")
            .and_then(|e| e.get("KHR_lights_punctual"))
            .and_then(|k| k.get("light"))
            .and_then(Value::as_u64)
            && let Some(l_def) = khr_lights.and_then(|arr| arr.get(light_idx as usize))
        {
            let l_type = l_def.get("type").and_then(Value::as_str).unwrap_or("point");
            inferred_class = match l_type {
                "directional" => "DirectionalLight3D".into(),
                "spot" => "SpotLight3D".into(),
                _ => "OmniLight3D".into(),
            };
            if let Some(col) = parse_f32_3(l_def.get("color")) {
                properties
                    .entry("light_color".into())
                    .or_insert(IrValue::Color([col[0], col[1], col[2], 1.0]));
            }
            if let Some(intensity) = l_def.get("intensity").and_then(Value::as_f64) {
                properties
                    .entry("light_energy".into())
                    .or_insert(IrValue::F64(intensity));
            }
            if let Some(range) = l_def.get("range").and_then(Value::as_f64) {
                let key = if l_type == "spot" {
                    "spot_range"
                } else {
                    "omni_range"
                };
                properties.entry(key.into()).or_insert(IrValue::F64(range));
            }
            if let Some(spot) = l_def.get("spot")
                && let Some(outer) = spot.get("outerConeAngle").and_then(Value::as_f64)
            {
                properties
                    .entry("spot_angle".into())
                    .or_insert(IrValue::F64(outer.to_degrees()));
                if let Some(inner) = spot.get("innerConeAngle").and_then(Value::as_f64)
                    && outer > 1e-6
                {
                    let penumbra = (1.0 - inner / outer).clamp(0.0, 1.0);
                    properties
                        .entry("spot_penumbra".into())
                        .or_insert(IrValue::F64(penumbra));
                }
            }
            if let Some(csm) = l_def.get("extras") {
                if let Some(cascades) = csm.get("csm_cascades").and_then(Value::as_i64) {
                    properties
                        .entry("shadow_csm_cascades".into())
                        .or_insert(IrValue::I64(cascades));
                }
                if let Some(md) = csm.get("shadow_max_distance").and_then(Value::as_f64) {
                    properties
                        .entry("directional_shadow_max_distance".into())
                        .or_insert(IrValue::F64(md));
                }
            }
        }

        // EXT_mesh_gpu_instancing import
        if let Some(inst_ext) = n_val
            .get("extensions")
            .and_then(|e| e.get("EXT_mesh_gpu_instancing"))
        {
            inferred_class = "MultiMeshInstance3D".into();
            if let Some(mm_val) = inst_ext
                .get("extras")
                .and_then(|e| e.get("foreplay_multimesh"))
                && let Ok(mm_spec) = serde_json::from_value::<MultiMesh3DSpec>(mm_val.clone())
            {
                properties
                    .entry("instance_count".into())
                    .or_insert(IrValue::I64(mm_spec.instance_count as i64));
                properties
                    .entry("use_webgpu_indirect".into())
                    .or_insert(IrValue::Bool(mm_spec.use_webgpu_indirect));
            }
        }

        // Linked glTF material PBR / gdshader metadata import
        if let Some(m_idx) = fp_meta
            .and_then(|f| f.get("material_index"))
            .and_then(Value::as_u64)
            && let Some(mat_val) = gltf_materials.and_then(|arr| arr.get(m_idx as usize))
            && let Some(src) = mat_val
                .get("extras")
                .and_then(|e| e.get("gdshader_source"))
                .and_then(Value::as_str)
        {
            properties
                .entry("gdshader_source".into())
                .or_insert(IrValue::String(src.to_string()));
        }

        let class_name = fp_meta
            .and_then(|f| f.get("class_name"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or(inferred_class);

        let groups = fp_meta
            .and_then(|f| f.get("groups"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        scene.nodes.insert(
            node_id,
            IrNode {
                id: node_id,
                name,
                class_name,
                parent,
                instance_scene: None,
                properties,
                groups,
            },
        );
    }

    Ok(scene)
}

// ============================================================================
// 6. Internal Property Extraction & Formatting Helpers
// ============================================================================

fn sort_nodes_parent_first(scene: &IrScene) -> Vec<&IrNode> {
    crate::sort_nodes_parent_first(scene)
}

fn get_f64(props: &BTreeMap<String, IrValue>, key: &str, default: f64) -> f64 {
    match props.get(key) {
        Some(IrValue::F64(v)) => *v,
        Some(IrValue::I64(v)) => *v as f64,
        _ => default,
    }
}

fn get_i64(props: &BTreeMap<String, IrValue>, key: &str, default: i64) -> i64 {
    match props.get(key) {
        Some(IrValue::I64(v)) => *v,
        Some(IrValue::F64(v)) => *v as i64,
        _ => default,
    }
}

fn get_u32(props: &BTreeMap<String, IrValue>, key: &str, default: u32) -> u32 {
    match props.get(key) {
        Some(IrValue::I64(v)) if *v >= 0 => *v as u32,
        Some(IrValue::F64(v)) if *v >= 0.0 => *v as u32,
        _ => default,
    }
}

fn get_bool(props: &BTreeMap<String, IrValue>, key: &str, default: bool) -> bool {
    match props.get(key) {
        Some(IrValue::Bool(b)) => *b,
        _ => default,
    }
}

fn get_str<'a>(props: &'a BTreeMap<String, IrValue>, key: &str, default: &'a str) -> &'a str {
    match props.get(key) {
        Some(IrValue::String(s)) => s.as_str(),
        _ => default,
    }
}

fn get_opt_str(props: &BTreeMap<String, IrValue>, key: &str) -> Option<String> {
    match props.get(key) {
        Some(IrValue::String(s)) | Some(IrValue::ResourcePath(s)) if !s.is_empty() => {
            Some(s.clone())
        }
        _ => None,
    }
}

fn get_vec3(props: &BTreeMap<String, IrValue>, key: &str, default: [f32; 3]) -> [f32; 3] {
    match props.get(key) {
        Some(IrValue::Vec3(v)) => *v,
        _ => default,
    }
}

fn get_color(props: &BTreeMap<String, IrValue>, key: &str, default: [f32; 4]) -> [f32; 4] {
    match props
        .get(key)
        .or_else(|| props.get("color"))
        .or_else(|| props.get("material_color"))
    {
        Some(IrValue::Color(c)) => *c,
        _ => default,
    }
}

fn get_f64_vec(props: &BTreeMap<String, IrValue>, key: &str) -> Option<Vec<f64>> {
    match props.get(key) {
        Some(IrValue::Array(arr)) => {
            let vals: Vec<f64> = arr
                .iter()
                .filter_map(|v| match v {
                    IrValue::F64(f) => Some(*f),
                    IrValue::I64(i) => Some(*i as f64),
                    _ => None,
                })
                .collect();
            if vals.is_empty() { None } else { Some(vals) }
        }
        _ => None,
    }
}

fn extract_multimesh_instances(props: &BTreeMap<String, IrValue>) -> Vec<MultiMeshInstanceRecord> {
    if let Some(IrValue::String(json_s)) = props.get("multimesh_instances_json")
        && let Ok(parsed) = serde_json::from_str::<Vec<MultiMeshInstanceRecord>>(json_s)
    {
        return parsed;
    }

    if let Some(IrValue::Array(arr)) = props.get("instances") {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let IrValue::Map(m) = item {
                let mut rec = MultiMeshInstanceRecord::default();
                if let Some(IrValue::Vec3(pos)) = m.get("position") {
                    let scale = match m.get("scale") {
                        Some(IrValue::Vec3(s)) => Vec3::new(s[0], s[1], s[2]),
                        _ => Vec3::ONE,
                    };
                    let rot = match m.get("quaternion") {
                        Some(IrValue::Quat(q)) => Quat::from_xyzw(q[0], q[1], q[2], q[3]),
                        _ => Quat::IDENTITY,
                    };
                    let mat = Mat4::from_scale_rotation_translation(
                        scale,
                        rot,
                        Vec3::new(pos[0], pos[1], pos[2]),
                    );
                    rec.transform_3x4 = [
                        mat.x_axis.x,
                        mat.y_axis.x,
                        mat.z_axis.x,
                        mat.w_axis.x, //
                        mat.x_axis.y,
                        mat.y_axis.y,
                        mat.z_axis.y,
                        mat.w_axis.y, //
                        mat.x_axis.z,
                        mat.y_axis.z,
                        mat.z_axis.z,
                        mat.w_axis.z,
                    ];
                }
                if let Some(IrValue::Color(c)) = m.get("color") {
                    rec.color = *c;
                }
                if let Some(IrValue::Quat(cd)) = m.get("custom_data") {
                    rec.custom_data = *cd;
                } else if let Some(IrValue::Color(cd)) = m.get("custom_data") {
                    rec.custom_data = *cd;
                }
                out.push(rec);
            }
        }
        return out;
    }

    Vec::new()
}

fn extract_curve_points(props: &BTreeMap<String, IrValue>) -> Vec<Curve3DPointSpec> {
    if let Some(IrValue::String(json_s)) = props.get("curve_points_json")
        && let Ok(parsed) = serde_json::from_str::<Vec<Curve3DPointSpec>>(json_s)
    {
        return parsed;
    }
    if let Some(IrValue::Array(arr)) = props.get("points") {
        return arr
            .iter()
            .filter_map(|v| match v {
                IrValue::Vec3(p) => Some(Curve3DPointSpec {
                    position: *p,
                    in_tangent: [0.0; 3],
                    out_tangent: [0.0; 3],
                    tilt: 0.0,
                }),
                IrValue::Map(m) => {
                    let pos = get_vec3(m, "position", [0.0; 3]);
                    Some(Curve3DPointSpec {
                        position: pos,
                        in_tangent: get_vec3(m, "in_tangent", [0.0; 3]),
                        out_tangent: get_vec3(m, "out_tangent", [0.0; 3]),
                        tilt: get_f64(m, "tilt", 0.0),
                    })
                }
                _ => None,
            })
            .collect();
    }
    Vec::new()
}

fn extract_tween_steps(props: &BTreeMap<String, IrValue>) -> Vec<TweenStepSpec> {
    if let Some(IrValue::String(json_s)) = props.get("tween_steps_json")
        && let Ok(parsed) = serde_json::from_str::<Vec<TweenStepSpec>>(json_s)
    {
        return parsed;
    }
    Vec::new()
}

fn rgba_to_u32(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0) as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0) as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0) as u32;
    (r << 16) | (g << 8) | b
}

fn rgba_to_hex(c: [f32; 4]) -> String {
    format!("0x{:06x}", rgba_to_u32(c))
}

fn u32_to_rgba(raw: u32) -> [f32; 4] {
    [
        ((raw >> 16) & 0xff) as f32 / 255.0,
        ((raw >> 8) & 0xff) as f32 / 255.0,
        (raw & 0xff) as f32 / 255.0,
        1.0,
    ]
}

fn parse_f32_3(val: Option<&Value>) -> Option<[f32; 3]> {
    let arr = val?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

fn parse_f32_4(val: Option<&Value>) -> Option<[f32; 4]> {
    let arr = val?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
        arr[3].as_f64()? as f32,
    ])
}

// ============================================================================
// 7. Comprehensive Unit & Bidirectional Roundtrip Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_full_godot_extension_scene() -> IrScene {
        let mut scene = IrScene::new("GodotThreeFullParity");
        scene.feel_overrides.insert("sun_intensity".into(), 2.2);

        // 1. DirectionalLight3D with 4 CSM cascades
        let sun_id = NodeId::new(1, 1).unwrap();
        let mut sun_props = BTreeMap::new();
        sun_props.insert("position".into(), IrValue::Vec3([20.0, 40.0, 15.0]));
        sun_props.insert("light_color".into(), IrValue::Color([1.0, 0.96, 0.88, 1.0]));
        sun_props.insert("light_energy".into(), IrValue::F64(2.4));
        sun_props.insert("shadow_csm_cascades".into(), IrValue::I64(4));
        sun_props.insert(
            "directional_shadow_max_distance".into(),
            IrValue::F64(180.0),
        );
        scene.nodes.insert(
            sun_id,
            IrNode {
                id: sun_id,
                name: "SunCSM".into(),
                class_name: "DirectionalLight3D".into(),
                parent: None,
                instance_scene: None,
                properties: sun_props,
                groups: vec!["lighting".into()],
            },
        );

        // 2. SpotLight3D + OmniLight3D
        let spot_id = NodeId::new(2, 1).unwrap();
        let mut spot_props = BTreeMap::new();
        spot_props.insert("position".into(), IrValue::Vec3([0.0, 6.0, 2.0]));
        spot_props.insert("spot_range".into(), IrValue::F64(22.0));
        spot_props.insert("spot_angle".into(), IrValue::F64(38.0));
        spot_props.insert("spot_penumbra".into(), IrValue::F64(0.35));
        scene.nodes.insert(
            spot_id,
            IrNode {
                id: spot_id,
                name: "StreetSpot".into(),
                class_name: "SpotLight3D".into(),
                parent: None,
                instance_scene: None,
                properties: spot_props,
                groups: vec![],
            },
        );

        let omni_id = NodeId::new(3, 1).unwrap();
        let mut omni_props = BTreeMap::new();
        omni_props.insert("position".into(), IrValue::Vec3([-4.0, 2.5, -3.0]));
        omni_props.insert("omni_range".into(), IrValue::F64(14.0));
        omni_props.insert("light_energy".into(), IrValue::F64(3.5));
        scene.nodes.insert(
            omni_id,
            IrNode {
                id: omni_id,
                name: "LanternOmni".into(),
                class_name: "OmniLight3D".into(),
                parent: None,
                instance_scene: None,
                properties: omni_props,
                groups: vec![],
            },
        );

        // 3. ReflectionProbe (PMREMGenerator + box projection)
        let probe_id = NodeId::new(4, 1).unwrap();
        let mut probe_props = BTreeMap::new();
        probe_props.insert("position".into(), IrValue::Vec3([0.0, 3.0, 0.0]));
        probe_props.insert("size".into(), IrValue::Vec3([24.0, 12.0, 24.0]));
        probe_props.insert("box_projection".into(), IrValue::Bool(true));
        probe_props.insert("resolution".into(), IrValue::I64(256));
        scene.nodes.insert(
            probe_id,
            IrNode {
                id: probe_id,
                name: "HallwayProbe".into(),
                class_name: "ReflectionProbe".into(),
                parent: None,
                instance_scene: None,
                properties: probe_props,
                groups: vec![],
            },
        );

        // 4. FogVolume + WorldEnvironment FogExp2
        let fog_vol_id = NodeId::new(5, 1).unwrap();
        let mut fog_vol_props = BTreeMap::new();
        fog_vol_props.insert("position".into(), IrValue::Vec3([0.0, 1.5, -10.0]));
        fog_vol_props.insert("size".into(), IrValue::Vec3([18.0, 5.0, 18.0]));
        fog_vol_props.insert("shape".into(), IrValue::String("ellipsoid".into()));
        fog_vol_props.insert("density".into(), IrValue::F64(0.18));
        scene.nodes.insert(
            fog_vol_id,
            IrNode {
                id: fog_vol_id,
                name: "SwampMist".into(),
                class_name: "FogVolume".into(),
                parent: None,
                instance_scene: None,
                properties: fog_vol_props,
                groups: vec![],
            },
        );

        let env_id = NodeId::new(6, 1).unwrap();
        let mut env_props = BTreeMap::new();
        env_props.insert("fog_enabled".into(), IrValue::Bool(true));
        env_props.insert("fog_mode".into(), IrValue::String("exp2".into()));
        env_props.insert("density".into(), IrValue::F64(0.015));
        env_props.insert("albedo".into(), IrValue::Color([0.45, 0.55, 0.68, 1.0]));
        scene.nodes.insert(
            env_id,
            IrNode {
                id: env_id,
                name: "AtmosphereEnv".into(),
                class_name: "WorldEnvironment".into(),
                parent: None,
                instance_scene: None,
                properties: env_props,
                groups: vec![],
            },
        );

        // 5. Projected Decal
        let decal_id = NodeId::new(7, 1).unwrap();
        let mut decal_props = BTreeMap::new();
        decal_props.insert("position".into(), IrValue::Vec3([2.0, 0.05, -2.0]));
        decal_props.insert("size".into(), IrValue::Vec3([2.5, 1.0, 2.5]));
        decal_props.insert("modulate".into(), IrValue::Color([0.9, 0.25, 0.1, 0.85]));
        scene.nodes.insert(
            decal_id,
            IrNode {
                id: decal_id,
                name: "SkidMarkDecal".into(),
                class_name: "Decal".into(),
                parent: None,
                instance_scene: None,
                properties: decal_props,
                groups: vec![],
            },
        );

        // 6. MultiMeshInstance3D with packed 3x4 transforms + COLOR + INSTANCE_CUSTOM
        let mm_id = NodeId::new(8, 1).unwrap();
        let mut mm_props = BTreeMap::new();
        let insts = vec![
            MultiMeshInstanceRecord {
                transform_3x4: [1.0, 0.0, 0.0, -3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -6.0],
                color: [0.2, 0.8, 0.3, 1.0],
                custom_data: [0.5, 1.0, 0.0, 0.0],
            },
            MultiMeshInstanceRecord {
                transform_3x4: [1.5, 0.0, 0.0, 3.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 1.5, -8.0],
                color: [0.3, 0.7, 0.2, 1.0],
                custom_data: [0.9, 0.5, 0.2, 1.0],
            },
        ];
        mm_props.insert("instance_count".into(), IrValue::I64(2));
        mm_props.insert("use_webgpu_indirect".into(), IrValue::Bool(true));
        mm_props.insert(
            "multimesh_instances_json".into(),
            IrValue::String(serde_json::to_string(&insts).unwrap()),
        );
        scene.nodes.insert(
            mm_id,
            IrNode {
                id: mm_id,
                name: "ForestMultiMesh".into(),
                class_name: "MultiMeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: mm_props,
                groups: vec!["instanced".into()],
            },
        );

        // 7. GPUParticles3D
        let part_id = NodeId::new(9, 1).unwrap();
        let mut part_props = BTreeMap::new();
        part_props.insert("amount".into(), IrValue::I64(256));
        part_props.insert("lifetime".into(), IrValue::F64(1.8));
        part_props.insert("emission_shape".into(), IrValue::String("sphere".into()));
        part_props.insert("emission_sphere_radius".into(), IrValue::F64(1.2));
        scene.nodes.insert(
            part_id,
            IrNode {
                id: part_id,
                name: "SparksGPU".into(),
                class_name: "GPUParticles3D".into(),
                parent: None,
                instance_scene: None,
                properties: part_props,
                groups: vec![],
            },
        );

        // 8. Path3D (Curve3D) + PathFollow3D
        let path_id = NodeId::new(10, 1).unwrap();
        let mut path_props = BTreeMap::new();
        path_props.insert(
            "points".into(),
            IrValue::Array(vec![
                IrValue::Vec3([0.0, 1.0, 0.0]),
                IrValue::Vec3([5.0, 2.0, -5.0]),
                IrValue::Vec3([0.0, 3.0, -12.0]),
            ]),
        );
        path_props.insert("closed".into(), IrValue::Bool(true));
        scene.nodes.insert(
            path_id,
            IrNode {
                id: path_id,
                name: "CameraRail".into(),
                class_name: "Path3D".into(),
                parent: None,
                instance_scene: None,
                properties: path_props,
                groups: vec![],
            },
        );

        let follow_id = NodeId::new(11, 1).unwrap();
        let mut follow_props = BTreeMap::new();
        follow_props.insert("speed".into(), IrValue::F64(6.5));
        follow_props.insert("loop".into(), IrValue::Bool(true));
        follow_props.insert("rotation_mode".into(), IrValue::String("oriented".into()));
        scene.nodes.insert(
            follow_id,
            IrNode {
                id: follow_id,
                name: "DroneFollower".into(),
                class_name: "PathFollow3D".into(),
                parent: Some(path_id),
                instance_scene: None,
                properties: follow_props,
                groups: vec![],
            },
        );

        // 9. MeshInstance3D with `.gdshader` (MeshPhysicalMaterial target) + custom ShaderMaterial target
        let glass_id = NodeId::new(12, 1).unwrap();
        let mut glass_props = BTreeMap::new();
        glass_props.insert(
            "gdshader_source".into(),
            IrValue::String(
                "shader_type spatial;\n\
                 render_mode cull_disabled;\n\
                 uniform vec4 albedo_color : source_color = vec4(0.2, 0.7, 0.95, 0.65);\n\
                 uniform float roughness : hint_range(0.0, 1.0, 0.01) = 0.08;\n\
                 uniform float clearcoat : hint_range(0.0, 1.0) = 0.9;\n\
                 uniform float transmission : hint_range(0.0, 1.0) = 0.8;\n\
                 uniform float ior = 1.45;\n\
                 void fragment() { ALBEDO = albedo_color.rgb; ROUGHNESS = roughness; }\n"
                    .into(),
            ),
        );
        scene.nodes.insert(
            glass_id,
            IrNode {
                id: glass_id,
                name: "GlassCanopy".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: glass_props,
                groups: vec![],
            },
        );

        let holo_id = NodeId::new(13, 1).unwrap();
        let mut holo_props = BTreeMap::new();
        holo_props.insert(
            "gdshader_source".into(),
            IrValue::String(
                "shader_type spatial;\n\
                 render_mode blend_add, unshaded;\n\
                 uniform vec4 tint_color : source_color = vec4(0.1, 1.0, 0.8, 0.5);\n\
                 uniform sampler2D screen_tex : hint_screen_texture;\n\
                 void vertex() { VERTEX.y += sin(TIME); }\n\
                 void fragment() { ALBEDO = tint_color.rgb; ALPHA = tint_color.a; }\n"
                    .into(),
            ),
        );
        scene.nodes.insert(
            holo_id,
            IrNode {
                id: holo_id,
                name: "HologramScreen".into(),
                class_name: "MeshInstance3D".into(),
                parent: None,
                instance_scene: None,
                properties: holo_props,
                groups: vec![],
            },
        );

        // 10. Tween Timeline
        let tween_id = NodeId::new(14, 1).unwrap();
        let mut tween_props = BTreeMap::new();
        let steps = vec![
            TweenStepSpec::Property {
                target_node_id: glass_id.index,
                property_path: "position.y".into(),
                from: Some(0.0),
                to: 3.5,
                duration: 1.25,
                delay: 0.1,
                transition: TweenTransitionKind::Elastic,
                ease: TweenEaseKind::Out,
                parallel: false,
            },
            TweenStepSpec::Interval {
                duration: 0.5,
                parallel: false,
            },
            TweenStepSpec::Callback {
                target_node_id: glass_id.index,
                method_name: "on_lift_complete".into(),
                parallel: false,
            },
        ];
        tween_props.insert("loops".into(), IrValue::I64(-1));
        tween_props.insert(
            "tween_steps_json".into(),
            IrValue::String(serde_json::to_string(&steps).unwrap()),
        );
        scene.nodes.insert(
            tween_id,
            IrNode {
                id: tween_id,
                name: "CanopyLiftTween".into(),
                class_name: "Tween".into(),
                parent: None,
                instance_scene: None,
                properties: tween_props,
                groups: vec![],
            },
        );

        scene
    }

    #[test]
    fn extracts_and_generates_complete_threejs_webgpu_godot_extensions() {
        let scene = build_full_godot_extension_scene();
        let ext = extract_godot_extensions_from_scene(&scene);

        assert_eq!(ext.lights.len(), 3);
        assert_eq!(ext.reflection_probes.len(), 1);
        assert_eq!(ext.fogs.len(), 2);
        assert_eq!(ext.decals.len(), 1);
        assert_eq!(ext.multimeshes.len(), 1);
        assert_eq!(ext.multimeshes[0].instances.len(), 2);
        assert_eq!(ext.particles.len(), 1);
        assert_eq!(ext.curves.len(), 1);
        assert_eq!(ext.curves[0].points.len(), 3);
        assert_eq!(ext.path_followers.len(), 1);
        assert_eq!(ext.path_followers[0].path_node_id, Some(10));
        assert_eq!(ext.shader_materials.len(), 2);
        assert_eq!(ext.tweens.len(), 1);

        // Verify .gdshader target selection: PBR-only -> MeshPhysicalMaterial; custom vertex/screen -> ShaderMaterial.
        let glass_mat = ext
            .shader_materials
            .iter()
            .find(|m| m.node_name == "GlassCanopy")
            .unwrap();
        assert_eq!(
            glass_mat.target_material,
            ThreeMaterialTarget::MeshPhysicalMaterial
        );
        assert!((glass_mat.clearcoat - 0.9).abs() < 1e-6);
        assert!((glass_mat.transmission - 0.8).abs() < 1e-6);
        assert!((glass_mat.ior - 1.45).abs() < 1e-6);
        assert!(glass_mat.double_sided);

        let holo_mat = ext
            .shader_materials
            .iter()
            .find(|m| m.node_name == "HologramScreen")
            .unwrap();
        assert_eq!(
            holo_mat.target_material,
            ThreeMaterialTarget::ShaderMaterial
        );
        assert_eq!(holo_mat.blending, "THREE.AdditiveBlending");
        assert!(holo_mat.unshaded);

        let bundle = compile_ir_with_godot_extensions_to_threejs_project(
            &scene,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &ThreeJsExportOptions::default(),
        )
        .expect("extended project compilation must succeed");

        let ext_ts = bundle
            .files
            .get("src/godot_extensions.ts")
            .expect("src/godot_extensions.ts must be emitted");
        for expected in [
            "CsmCascadeRig",
            "new THREE.SpotLight",
            "new THREE.PointLight",
            "new THREE.PMREMGenerator",
            "boxProjection: true",
            "new THREE.FogExp2",
            "DecalGeometry",
            "new THREE.InstancedMesh",
            "instanceCustom",
            "useWebGpuIndirect: true",
            "new THREE.CatmullRomCurve3",
            "new THREE.MeshPhysicalMaterial",
            "new THREE.ShaderMaterial",
            "evaluateGodotEase",
            "case 'Elastic':",
            "case 'Spring':",
            "on_lift_complete",
        ] {
            assert!(
                ext_ts.contains(expected),
                "expected `{expected}` in generated src/godot_extensions.ts"
            );
        }

        let main_ts = &bundle.files["src/main.ts"];
        assert!(main_ts.contains("initGodotExtensions"));
        assert!(main_ts.contains("godotExtensions.tick("));
    }

    #[test]
    fn lossless_threejs_json_and_gltf_2_0_roundtrip_preserves_all_extensions() {
        let scene = build_full_godot_extension_scene();

        // 1. Three.js Object3D.toJSON() + EXT_foreplay_godot roundtrip
        let three_json = export_ir_with_extensions_to_threejs_json(&scene);
        assert!(three_json.contains("EXT_foreplay_godot"));
        assert!(three_json.contains("FogExp2"));
        let from_three = import_threejs_or_gltf_to_ir(&three_json)
            .expect("Three.js JSON with extensions must re-import");
        assert_eq!(from_three.nodes.len(), scene.nodes.len());
        let ext_three = extract_godot_extensions_from_scene(&from_three);
        assert_eq!(ext_three.lights.len(), 3);
        assert_eq!(ext_three.reflection_probes.len(), 1);
        assert_eq!(ext_three.decals.len(), 1);
        assert_eq!(ext_three.multimeshes.len(), 1);
        assert_eq!(ext_three.curves.len(), 1);
        assert_eq!(ext_three.tweens.len(), 1);

        // 2. glTF 2.0 JSON (KHR_lights_punctual + EXT_mesh_gpu_instancing + KHR_materials_*) roundtrip
        let gltf_json = export_ir_to_gltf_json(&scene);
        assert!(gltf_json.contains("KHR_lights_punctual"));
        assert!(gltf_json.contains("EXT_mesh_gpu_instancing"));
        assert!(gltf_json.contains("KHR_materials_clearcoat"));
        assert!(gltf_json.contains("KHR_materials_transmission"));
        assert!(gltf_json.contains("KHR_materials_ior"));

        let from_gltf =
            import_threejs_or_gltf_to_ir(&gltf_json).expect("glTF 2.0 JSON must re-import cleanly");
        assert_eq!(from_gltf.name, scene.name);
        assert_eq!(from_gltf.nodes.len(), scene.nodes.len());
        assert_eq!(from_gltf.feel_overrides.get("sun_intensity"), Some(&2.2));

        let ext_gltf = extract_godot_extensions_from_scene(&from_gltf);
        assert_eq!(ext_gltf, extract_godot_extensions_from_scene(&scene));
    }

    #[test]
    fn imports_external_vanilla_gltf_with_khr_lights_punctual_and_threejs_fog() {
        // Pure third-party glTF 2.0 (no Foreplay extras) with KHR_lights_punctual directional & spot lights.
        let vanilla_gltf = r#"{
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "name": "ExternalGltf", "nodes": [0, 1] }],
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {
                "KHR_lights_punctual": {
                    "lights": [
                        { "name": "KeySun", "type": "directional", "color": [1.0, 0.9, 0.8], "intensity": 3.0 },
                        { "name": "StageSpot", "type": "spot", "color": [0.2, 0.6, 1.0], "intensity": 5.0, "range": 30.0, "spot": { "innerConeAngle": 0.25, "outerConeAngle": 0.5 } }
                    ]
                }
            },
            "nodes": [
                { "name": "SunNode", "translation": [0.0, 10.0, 0.0], "extensions": { "KHR_lights_punctual": { "light": 0 } } },
                { "name": "SpotNode", "translation": [3.0, 5.0, 2.0], "extensions": { "KHR_lights_punctual": { "light": 1 } } }
            ]
        }"#;

        let ir = import_threejs_or_gltf_to_ir(vanilla_gltf).expect("vanilla glTF must import");
        assert_eq!(ir.name, "ExternalGltf");
        assert_eq!(ir.nodes.len(), 2);
        let ext = extract_godot_extensions_from_scene(&ir);
        assert_eq!(ext.lights.len(), 2);
        assert!(matches!(
            ext.lights[0].kind,
            GodotLightKind::DirectionalCsm {
                csm_cascades: 4,
                ..
            }
        ));
        assert!(
            matches!(ext.lights[1].kind, GodotLightKind::Spot { range, .. } if (range - 30.0).abs() < 1e-6)
        );

        // Vanilla Three.js Object3D JSON with scene-level FogExp2 (no WorldEnvironment node).
        let vanilla_three = r#"{
            "metadata": { "version": 4.5, "type": "Object" },
            "object": {
                "uuid": "root-scene",
                "type": "Scene",
                "name": "FoggyThreeScene",
                "fog": { "type": "FogExp2", "color": 4485000, "density": 0.042 },
                "children": []
            }
        }"#;
        let foggy_ir =
            import_threejs_or_gltf_to_ir(vanilla_three).expect("vanilla Three.js fog import");
        let foggy_ext = extract_godot_extensions_from_scene(&foggy_ir);
        assert_eq!(foggy_ext.fogs.len(), 1);
        assert_eq!(foggy_ext.fogs[0].mode, FogExtensionMode::FogExp2);
        assert!((foggy_ext.fogs[0].density - 0.042).abs() < 1e-6);
    }

    #[test]
    fn pssm_csm_split_ratios_are_strictly_increasing_and_terminate_at_one() {
        let splits = compute_csm_split_ratios(4, 0.1, 200.0, 0.75);
        assert_eq!(splits.len(), 4);
        for w in splits.windows(2) {
            assert!(w[0] > 0.0 && w[0] < w[1]);
        }
        assert!((splits[3] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn gltf_u32_max_node_id_followed_by_auto_node_returns_err_without_panic() {
        let gltf_json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "scene": 0,
                "scenes": [{{ "name": "HostileMaxId", "nodes": [0, 1] }}],
                "nodes": [
                    {{
                        "name": "MaxIdNode",
                        "extras": {{ "foreplay": {{ "id": {{ "index": {}, "generation": 1 }} }} }}
                    }},
                    {{
                        "name": "NextAutoNode"
                    }}
                ]
            }}"#,
            u32::MAX
        );
        let err = import_threejs_or_gltf_to_ir(&gltf_json)
            .expect_err("glTF node with u32::MAX followed by auto node must return Err");
        assert!(matches!(err, ThreeJsError::InvalidScene(_)));

        // Also test Three.js scene with u32::MAX node + fog auto-allocation returns Err cleanly
        let three_fog_max = format!(
            r#"{{
                "metadata": {{ "version": 4.5, "type": "Object" }},
                "object": {{
                    "uuid": "root-scene",
                    "type": "Scene",
                    "name": "FogMaxId",
                    "fog": {{ "type": "FogExp2", "color": 4485000, "density": 0.042 }},
                    "children": [
                        {{
                            "type": "Group",
                            "name": "MaxChild",
                            "userData": {{ "foreplayId": {{ "index": {}, "generation": 1 }} }}
                        }}
                    ]
                }}
            }}"#,
            u32::MAX
        );
        let fog_err = import_threejs_or_gltf_to_ir(&three_fog_max)
            .expect_err("Three.js fog allocation after u32::MAX node must return Err");
        assert!(matches!(fog_err, ThreeJsError::InvalidScene(_)));
    }
}
